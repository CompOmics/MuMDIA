//! Shared spectrum reading: load the normalized spectra artifacts (Stage 0
//! output) back into memory for the seed search and extractor. Downstream
//! stages consume this artifact set, never the raw vendor file (docs/04_convert.md).
//!
//! Both loaders stream: the scalar columns are decoded one column at a time and the
//! two peak-list columns one batch of scans at a time, so nothing but the scans being
//! built is resident. The old `Table::read` path held the whole artifact as Arrow
//! batches (the peak lists twice: Arrow plus the `Vec<Peak>`s) until the function
//! returned.

use anyhow::{anyhow, Context, Result};
use arrow::array::Array;
use arrow::datatypes::DataType;
use arrow::record_batch::RecordBatch;
use mumdia_core::types::{IsolationWindow, Ms2Scan, Peak};
use mumdia_io::table::{ListF32, TableFile};
use rayon::prelude::*;

/// Most parts a spectra table is decoded in at once ([`TableFile::row_parts`]).
///
/// Every concurrent part decoder costs working set of its own: its page and dictionary
/// buffers, and the allocator's per-thread pages for the peak lists it builds, which stay
/// with the scans for the whole stage. Measured on the AIF MS2 table (465,806 scans, 39.6M
/// peaks) inside a 16-thread seed: 1 part 534-575 ms decode and 1,098-1,108 MB seed peak,
/// 4 parts 256-274 ms and 1,137-1,179 MB, 8 parts 171 ms and 1,239 MB, 16 parts 123-140
/// ms and 1,334-1,341 MB, so about 14 MB per part. Eight keeps most of the speed-up at a
/// bounded cost on any host; the thread count alone would put it at 1.8 GB on 128 threads.
/// The extract stage's peak did not move (its own parallel allocations reuse those pages).
const DECODE_PARTS_MAX: usize = 8;

/// Scans per decoded batch of the peak-list columns. Scan rows are long lists (thousands
/// of peaks), so keep this small: 1024 scans x ~2,000 peaks x 4 B is ~8 MB per column.
const SCAN_BATCH_ROWS: usize = 1024;

/// An MS1 scan with centroided peaks.
#[derive(Clone, Debug)]
pub struct Ms1Scan {
    pub scan_index: u32,
    pub rt_seconds: f64,
    /// Peak m/z, f32 exactly as the spectra artifact stores it. Consumers widen to f64 at
    /// the comparison (`extract::sum_near`), which yields the very values the previous
    /// `Vec<f64>` copy held, at two-thirds of the footprint.
    pub mz: Vec<f32>,
    pub intensity: Vec<f32>,
    /// Per-peak 1/K0 (V s cm^-2), parallel to `mz`, for spectra that carry ion mobility
    /// (spectra v2, the native diaPASEF reader). `None` on 3D spectra, where nothing is
    /// decoded or allocated for it.
    pub im: Option<Vec<f32>>,
}

/// The named peak-list column of one batch as a borrowed view ([`ListF32`]), whichever
/// offset width it was written with.
///
/// `convert` writes the peak columns as `LargeListF32` (64-bit offsets), because a
/// 32-bit arrow list offset saturates above 2^31-1 total values and the builder then
/// unwraps a `None` deep inside arrow. A reader that downcasts only to `ListArray`
/// therefore fails with `column 'mz' is not a list` -- which is exactly how this was
/// found, by CI, after the writer moved and the reader did not. Accepting both is the
/// right shape regardless: spectra artifacts written by an earlier version carry `List`,
/// and there is no reason to refuse them.
///
/// The view resolves the offsets and the child values once per batch; reaching a row
/// through `ListArray::value(k)` built an `Arc`'d `ArrayRef` per row per column and threw
/// it away after the copy (2x per row, measured in mumdia-io's
/// `bench_list_view_against_the_per_row_arrayref`).
pub(crate) fn list_col<'a>(b: &'a RecordBatch, name: &str) -> Result<ListF32<'a>> {
    let i = b
        .schema()
        .index_of(name)
        .map_err(|_| anyhow!("column '{name}' not found"))?;
    let col = b.column(i);
    if !matches!(col.data_type(), DataType::List(_) | DataType::LargeList(_)) {
        return Err(anyhow!(
            "column '{name}' is not a float list (arrow type {:?}); expected List or \
             LargeList of f32",
            col.data_type()
        ));
    }
    ListF32::of(col, name)
}

/// Footer key of a `spectra_ms2.parquet` that [`thin_ms2`] thinned (`output.retain =
/// evidence`), and its value: only the apex scans keep their peak lists.
pub const THINNED_KEY: &str = "mumdia.thinned";
pub const THINNED_APEX_SCANS: &str = "apex_scans";

/// Refuse a spectra table [`thin_ms2`] thinned. Its other scans read as empty spectra, which
/// a search or a localisation would take for scans without signal. Every reader of the peak
/// lists calls this; a reader of the scalar columns ([`load_q1_sweep`]) does not need to.
pub(crate) fn refuse_thinned(t: &TableFile) -> Result<()> {
    match t.metadata_value(THINNED_KEY) {
        None => Ok(()),
        Some(how) => Err(anyhow!(
            "{} was thinned by output.retain = evidence, the default tier of `run` and \
             `run-experiment` ({THINNED_KEY} = {how}): only the apex scans of the run's scored \
             rows keep their peaks, and every other scan is empty. `mumdia convert` on the \
             input writes the full table again, and a search run with `--retain viewer` or \
             `--retain all` keeps it",
            t.path()
        )),
    }
}

/// What [`thin_ms2`] did to a table.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Thinned {
    /// The rows of the table, all kept.
    pub scans: u64,
    /// The rows that kept their peak lists.
    pub scans_kept: u64,
    pub peaks_before: u64,
    pub peaks_after: u64,
    /// Distinct apex retention times that no scan carried.
    pub apex_unmatched: u64,
}

/// One peak-list column with the list of every row `keep` rejects made empty. A kept row
/// keeps its list as stored, null included. Returns the column and its peaks before and
/// after.
fn thin_list<O: arrow::array::OffsetSizeTrait>(
    col: &arrow::array::ArrayRef,
    keep: &[bool],
) -> Result<(arrow::array::ArrayRef, u64, u64)> {
    use arrow::array::{make_array, GenericListArray, MutableArrayData};
    let l = col
        .as_any()
        .downcast_ref::<GenericListArray<O>>()
        .ok_or_else(|| anyhow!("a peak column is not the list its type names"))?;
    let (DataType::List(field) | DataType::LargeList(field)) = l.data_type() else {
        unreachable!("downcast above");
    };
    let child = l.values().to_data();
    let mut values = MutableArrayData::new(vec![&child], false, 0);
    let off = l.value_offsets();
    let mut lens = Vec::with_capacity(keep.len());
    let (mut before, mut after) = (0u64, 0u64);
    for (k, &kept) in keep.iter().enumerate() {
        let (a, b) = (off[k].as_usize(), off[k + 1].as_usize());
        let n = if l.is_null(k) { 0 } else { b - a };
        before += n as u64;
        if kept && n > 0 {
            values.try_extend(0, a, b)?;
            after += n as u64;
            lens.push(n);
        } else {
            lens.push(0);
        }
    }
    let nulls = l.nulls().map(|n| {
        arrow::buffer::NullBuffer::from_iter(
            keep.iter()
                .enumerate()
                .map(|(k, &kept)| !kept || n.is_valid(k)),
        )
    });
    let out = GenericListArray::<O>::try_new(
        field.clone(),
        arrow::buffer::OffsetBuffer::from_lengths(lens),
        make_array(values.freeze()),
        nulls,
    )?;
    Ok((std::sync::Arc::new(out), before, after))
}

/// Thin the MS2 spectra table `path` in place (`output.retain = evidence`): every row and
/// every scalar column stays as it is, in order, and the peak lists (`mz`, `intensity`, and
/// `im` when the table has it) are emptied for every row whose `rt_seconds` is not, bit for
/// bit, one of `apex_rt_bits`. A viewer can then still draw the spectrum at each scored
/// row's apex from a fraction of the bytes.
///
/// Streamed: one batch of scans is resident, the thinned table is written to a temporary
/// file beside `path` with the engine's writer defaults and the source's row-group size and
/// list offset width, and renamed over it. The footer gains [`THINNED_KEY`], which
/// [`load_ms2`] refuses.
/// [`thin_ms2`] over a flat slice of apex `rt_seconds` bit patterns (compatibility shim
/// until the sorted streaming implementation lands in the follow-up engine PR).
pub(crate) fn thin_ms2_sorted(path: &str, apex_rt_bits: &[u64]) -> Result<Thinned> {
    let set: std::collections::BTreeSet<u64> = apex_rt_bits.iter().copied().collect();
    thin_ms2(path, &set)
}

pub fn thin_ms2(path: &str, apex_rt_bits: &std::collections::BTreeSet<u64>) -> Result<Thinned> {
    use mumdia_io::table::{BatchWriter, WriteOptions};
    let t = TableFile::open(path).with_context(|| format!("thinning {path}"))?;
    refuse_thinned(&t)?;
    let idx = |name: &str| {
        t.schema
            .index_of(name)
            .map_err(|_| anyhow!("thinning {path}: no {name} column"))
    };
    let (rt_i, mz_i) = (idx("rt_seconds")?, idx("mz")?);
    let mut lists = vec![mz_i, idx("intensity")?];
    lists.extend(idx("im").ok());
    let row_group_rows = t.row_group_rows().into_iter().max().unwrap_or(1).max(1);
    let mut w = BatchWriter::with_options(
        path,
        t.schema.clone(),
        WriteOptions::new()
            .row_group_rows(row_group_rows)
            .metadata(THINNED_KEY, THINNED_APEX_SCANS),
    )?;
    let mut st = Thinned::default();
    let mut matched = std::collections::BTreeSet::new();
    t.for_each_batch(None, SCAN_BATCH_ROWS, |b| {
        let rt = b
            .column(rt_i)
            .as_any()
            .downcast_ref::<arrow::array::Float64Array>()
            .ok_or_else(|| anyhow!("thinning {path}: rt_seconds is not f64"))?;
        let keep: Vec<bool> = (0..rt.len())
            .map(|k| {
                let bits = rt.value(k).to_bits();
                let hit = rt.is_valid(k) && apex_rt_bits.contains(&bits);
                if hit {
                    matched.insert(bits);
                }
                hit
            })
            .collect();
        st.scans += keep.len() as u64;
        st.scans_kept += keep.iter().filter(|&&k| k).count() as u64;
        let mut cols = b.columns().to_vec();
        for &i in &lists {
            let (col, before, after) = match cols[i].data_type() {
                DataType::List(_) => thin_list::<i32>(&cols[i], &keep)?,
                DataType::LargeList(_) => thin_list::<i64>(&cols[i], &keep)?,
                other => {
                    return Err(anyhow!(
                        "thinning {path}: column '{}' is {other:?}, not a list",
                        b.schema().field(i).name()
                    ))
                }
            };
            if i == mz_i {
                st.peaks_before += before;
                st.peaks_after += after;
            }
            cols[i] = col;
        }
        w.write(&RecordBatch::try_new(b.schema(), cols)?)
    })
    .with_context(|| format!("thinning {path}"))?;
    // The batch reader (and its handle on `path`) is gone; publish over the full table.
    w.close().with_context(|| format!("thinning {path}"))?;
    st.apex_unmatched = (apex_rt_bits.len() - matched.len()) as u64;
    Ok(st)
}

/// Load MS2 scans (spectra_ms2.parquet) into memory, RT-sorted.
///
/// Decoded in parallel: the table is cut into row-contiguous parts
/// ([`TableFile::row_parts`]; `convert` writes an offset index, so even its one row group
/// splits at page granularity), each part decodes its own rows, and the parts are
/// concatenated in order before the (stable) retention-time sort. Row order before the
/// sort is therefore file order, as in a serial decode, and the result is the same `Vec`
/// bit for bit at any thread count (`the_parallel_decode_returns_the_written_scans`).
pub fn load_ms2(path: &str) -> Result<Vec<Ms2Scan>> {
    let t0 = std::time::Instant::now();
    let t = TableFile::open(path).with_context(|| format!("loading ms2 {path}"))?;
    refuse_thinned(&t)?;
    let parts = t.row_parts(rayon::current_num_threads().min(DECODE_PARTS_MAX))?;
    let decoded: Vec<Result<Vec<Ms2Scan>>> = parts.par_iter().map(decode_ms2).collect();
    let mut out = Vec::with_capacity(t.nrows);
    // The first error in part order is the one the serial decode would have hit first.
    for d in decoded {
        out.extend(d?);
    }
    out.sort_by(|a, b| a.rt_seconds.total_cmp(&b.rt_seconds));
    let peak_bytes: usize = out
        .iter()
        .map(|s| std::mem::size_of_val(s.peaks.as_slice()))
        .sum();
    let im_bytes: usize = out
        .iter()
        .filter_map(|s| s.im.as_deref())
        .map(std::mem::size_of_val)
        .sum();
    let mut parts_mem = vec![
        ("peaks", peak_bytes),
        ("scan_spine", std::mem::size_of_val(out.as_slice())),
    ];
    if im_bytes > 0 {
        parts_mem.push(("peak_im", im_bytes));
    }
    crate::memlog::report("ms2 scans", &parts_mem);
    // The decode's own wall time. The stage logs bracket it together with the library load
    // and the index build, so without this line no log could say which of the three a seed
    // or an extract spent its load phase on.
    tracing::info!(
        ms2 = path,
        scans = out.len(),
        peaks = peak_bytes / std::mem::size_of::<Peak>(),
        parts = parts.len(),
        elapsed_ms = t0.elapsed().as_millis() as u64,
        "spectra: decoded MS2"
    );
    Ok(out)
}

/// The Q1 sweep a spectra_ms2 v3 table records (`convert.isolation_half_width` on a
/// scanning-quadrupole acquisition): per MS2 row, in file order, its `scan_index`, the cycle
/// (sweep) it belongs to and its step in that sweep.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Q1SweepCols {
    pub scan_index: Vec<u32>,
    pub cycle: Vec<u32>,
    pub step: Vec<u32>,
}

/// [`Q1SweepCols`] of `path`, or `None` for a v1 or v2 table, which records no sweep. Only
/// the three scalar columns are decoded. [`load_ms2`] ignores both columns, so every
/// spectra_ms2 version loads there.
pub fn load_q1_sweep(path: &str) -> Result<Option<Q1SweepCols>> {
    let t = TableFile::open(path).with_context(|| format!("loading ms2 {path}"))?;
    if !(t.has_column("q1_cycle") && t.has_column("q1_step")) {
        return Ok(None);
    }
    Ok(Some(Q1SweepCols {
        scan_index: t.u32("scan_index")?,
        cycle: t.u32("q1_cycle")?,
        step: t.u32("q1_step")?,
    }))
}

/// The MS2 scans of one part, in file order.
fn decode_ms2(t: &TableFile) -> Result<Vec<Ms2Scan>> {
    let scan_index = t.u32("scan_index")?;
    let rt = t.f64("rt_seconds")?;
    let wlo = t.f64("window_lower")?;
    let whi = t.f64("window_upper")?;
    let wtarget = t.f64("window_target")?;
    // The window's 1/K0 bounds (spectra v2, a diaPASEF source), which tell apart slots that
    // share an m/z range (`IsolationWindow::key`). Absent in a v1 artifact: no mobility.
    let window_im = |name: &str| -> Result<Vec<Option<f32>>> {
        if t.has_column(name) {
            t.opt_f32(name)
        } else {
            Ok(vec![None; t.nrows])
        }
    };
    let (wim_lo, wim_hi) = (window_im("window_im_lower")?, window_im("window_im_upper")?);
    // The per-peak 1/K0 list of v2, decoded only when the artifact has it, so a 3D run
    // allocates nothing for it and every scan's `im` is `None`.
    let has_im = t.has_column("im");
    // The "id" column is NOT read. It stays in the artifact, where an external consumer can
    // find the mzML native id of any scan by `scan_index`, but decoding it here built one
    // String per scan (~72 B of header plus payload each, ~17 MB and 233 k allocations on
    // an AIF run) that no stage ever looked at.
    //
    // Build the per-scan peak lists in a single pass over the "mz"/"intensity" lists,
    // without the intermediate Vec<Vec<f32>> that list_f32() would materialize. m/z is
    // copied at the artifact's own f32 width and widened by the consumers at the
    // comparison, which is exact; the widening used to happen here and cost 8 B per peak
    // for nothing. The row counter `i` tracks the same batch-then-row order the scalar
    // getters used, so it stays aligned.
    let mut out = Vec::with_capacity(t.nrows);
    let mut i = 0usize;
    let lists: &[&str] = if has_im {
        &["mz", "intensity", "im"]
    } else {
        &["mz", "intensity"]
    };
    t.for_each_batch(Some(lists), SCAN_BATCH_ROWS, |b| {
        let mza = list_col(b, "mz")?;
        let ina = list_col(b, "intensity")?;
        let ima = if has_im {
            Some(list_col(b, "im")?)
        } else {
            None
        };
        for k in 0..mza.len() {
            // A null list is an empty slice, so a scan with either list null is empty.
            let (mf, iff) = (mza.row_slice(k, "mz")?, ina.row_slice(k, "intensity")?);
            let n = mf.len().min(iff.len());
            let peaks: Vec<Peak> = mf[..n]
                .iter()
                .zip(&iff[..n])
                .map(|(&mz, &intensity)| Peak { mz, intensity })
                .collect();
            let im = match &ima {
                Some(a) => {
                    let v = a.row_slice(k, "im")?;
                    if v.len() < n {
                        return Err(anyhow!(
                            "scan {}: {} 1/K0 values for {n} peaks",
                            scan_index[i],
                            v.len()
                        ));
                    }
                    Some(v[..n].to_vec())
                }
                None => None,
            };
            out.push(Ms2Scan {
                scan_index: scan_index[i],
                rt_seconds: rt[i],
                window: IsolationWindow {
                    target_mz: wtarget[i],
                    lower_mz: wlo[i],
                    upper_mz: whi[i],
                    im_lower: wim_lo[i],
                    im_upper: wim_hi[i],
                },
                peaks,
                im,
            });
            i += 1;
        }
        Ok(())
    })?;
    Ok(out)
}

/// The full peak lists of the rows `rows` (file row positions, ascending, distinct) of the
/// spectra table `ms2`, in that order. Cut and decoded in parallel as [`load_ms2`] cuts it;
/// a part without one of the rows is not decoded.
pub(crate) fn read_ms2_rows(ms2: &str, rows: &[u32]) -> Result<Vec<Vec<Peak>>> {
    let t = TableFile::open(ms2)?;
    refuse_thinned(&t)?;
    let parts = t.row_parts(rayon::current_num_threads().min(DECODE_PARTS_MAX))?;
    let mut first = Vec::with_capacity(parts.len());
    let mut acc = 0usize;
    for p in &parts {
        first.push(acc);
        acc += p.nrows;
    }
    let got: Vec<Result<Vec<Vec<Peak>>>> = parts
        .par_iter()
        .zip(first.par_iter())
        .map(|(p, &f0)| {
            let a = rows.partition_point(|&r| (r as usize) < f0);
            let b = rows.partition_point(|&r| (r as usize) < f0 + p.nrows);
            let mut out = Vec::with_capacity(b - a);
            if a == b {
                return Ok(out);
            }
            let mut k = a;
            let mut row = f0;
            p.for_each_batch(Some(&["mz", "intensity"]), 1024, |batch| {
                let mza = list_col(batch, "mz")?;
                let ina = list_col(batch, "intensity")?;
                for i in 0..mza.len() {
                    if k < b && rows[k] as usize == row {
                        let (mz, inten) = (mza.row_slice(i, "mz")?, ina.row_slice(i, "intensity")?);
                        let n = mz.len().min(inten.len());
                        out.push(
                            mz[..n]
                                .iter()
                                .zip(&inten[..n])
                                .map(|(&mz, &intensity)| Peak { mz, intensity })
                                .collect(),
                        );
                        k += 1;
                    }
                    row += 1;
                }
                Ok(())
            })?;
            Ok(out)
        })
        .collect();
    let mut all = Vec::with_capacity(rows.len());
    for g in got {
        all.extend(g?);
    }
    Ok(all)
}

/// Index of the peak of `peaks` (m/z ascending) nearest `target` within `tol_ppm`, or `None`
/// when no peak lies inside the window. A tie keeps the first, lower-m/z peak: only a
/// strictly smaller distance replaces the current best.
///
/// The one nearest-peak rule of the seed: its calibrant ppm deviations and its 1/K0 points
/// (`search_seed`) both take the peak this returns, so a 4D run's 1/K0 comes from the very
/// peak whose deviation calibrates the mass, and a 3D run's calibrants are what they were.
/// The m/z are widened from f32 once, which is exact, so the window bounds, the walk and the
/// distance are computed on the doubles a widened-at-load peak carried.
pub fn nearest_peak(peaks: &[Peak], target: f64, tol_ppm: f64) -> Option<usize> {
    nearest_by(peaks, |pk| pk.mz, target, tol_ppm, |_| true)
}

/// [`nearest_peak`] among the peaks `keep` admits (by peak index): a nearer peak it refuses
/// does not hide a farther one inside the tolerance. With `keep` always true it is
/// [`nearest_peak`].
pub fn nearest_peak_where(
    peaks: &[Peak],
    target: f64,
    tol_ppm: f64,
    keep: impl Fn(usize) -> bool,
) -> Option<usize> {
    nearest_by(peaks, |pk| pk.mz, target, tol_ppm, keep)
}

/// [`nearest_peak`] on a bare m/z list (ascending), as an artifact's list column holds it.
pub fn nearest_mz(mz: &[f32], target: f64, tol_ppm: f64) -> Option<usize> {
    nearest_by(mz, |&m| m, target, tol_ppm, |_| true)
}

/// The rule of [`nearest_peak`] on any slice ascending in the m/z `mz` reads, over the
/// indices `keep` admits.
fn nearest_by<T>(
    xs: &[T],
    mz: impl Fn(&T) -> f32,
    target: f64,
    tol_ppm: f64,
    keep: impl Fn(usize) -> bool,
) -> Option<usize> {
    let (lo, hi) = mumdia_core::constants::ppm_bounds(target, tol_ppm);
    let mut j = xs.partition_point(|x| (mz(x) as f64) < lo);
    let (mut best_d, mut best) = (f64::MAX, None);
    while j < xs.len() && (mz(&xs[j]) as f64) <= hi {
        let d = (mz(&xs[j]) as f64 - target).abs();
        if d < best_d && keep(j) {
            best_d = d;
            best = Some(j);
        }
        j += 1;
    }
    best
}

/// Index of the peak of the MS1 scan `scan` within `tol_ppm` of `target` whose 1/K0 lies
/// nearest `near`, or the most intense such peak when `near` is `None`. `None` on a scan
/// without per-peak 1/K0 or without an in-tolerance peak. A tie keeps the lower index: only
/// a strictly smaller distance, or a strictly larger intensity, replaces the best.
///
/// The one rule for picking a precursor's MS1 peak on 4D data, where the most intense peak
/// within a few ppm is often another ion in another mobility band: extract's
/// `ms1_apex_im` (nearest the apex 1/K0) and the MS1 mass calibration (`ms1cal`, nearest
/// the seed's `observed_im`). The m/z are widened from f32 once, which is exact.
pub fn ms1_peak_near(
    scan: &Ms1Scan,
    target: f64,
    tol_ppm: f64,
    near: Option<f64>,
) -> Option<usize> {
    let im = scan.im.as_deref()?;
    let (lo, hi) = mumdia_core::constants::ppm_bounds(target, tol_ppm);
    let mut i = scan.mz.partition_point(|&m| (m as f64) < lo);
    let mut best: Option<(f64, usize)> = None; // (cost, peak index)
    while i < scan.mz.len() && (scan.mz[i] as f64) <= hi {
        let cost = match near {
            Some(n) => (im[i] as f64 - n).abs(),
            None => -(scan.intensity[i] as f64),
        };
        if best.is_none_or(|(bc, _)| cost < bc) {
            best = Some((cost, i));
        }
        i += 1;
    }
    best.map(|b| b.1)
}

/// Load MS1 scans (spectra_ms1.parquet), RT-sorted. Decoded in parallel parts exactly as
/// [`load_ms2`] is.
pub fn load_ms1(path: &str) -> Result<Vec<Ms1Scan>> {
    let t0 = std::time::Instant::now();
    let t = TableFile::open(path).with_context(|| format!("loading ms1 {path}"))?;
    let parts = t.row_parts(rayon::current_num_threads().min(DECODE_PARTS_MAX))?;
    let decoded: Vec<Result<Vec<Ms1Scan>>> = parts.par_iter().map(decode_ms1).collect();
    let mut out = Vec::with_capacity(t.nrows);
    for d in decoded {
        out.extend(d?);
    }
    out.sort_by(|a, b| a.rt_seconds.total_cmp(&b.rt_seconds));
    let mz_bytes: usize = out
        .iter()
        .map(|s| std::mem::size_of_val(s.mz.as_slice()))
        .sum();
    let int_bytes: usize = out
        .iter()
        .map(|s| std::mem::size_of_val(s.intensity.as_slice()))
        .sum();
    let im_bytes: usize = out
        .iter()
        .filter_map(|s| s.im.as_deref())
        .map(std::mem::size_of_val)
        .sum();
    let mut parts_mem = vec![
        ("mz", mz_bytes),
        ("intensity", int_bytes),
        ("scan_spine", std::mem::size_of_val(out.as_slice())),
    ];
    if im_bytes > 0 {
        parts_mem.push(("peak_im", im_bytes));
    }
    crate::memlog::report("ms1 scans", &parts_mem);
    tracing::info!(
        ms1 = path,
        scans = out.len(),
        peaks = mz_bytes / std::mem::size_of::<f32>(),
        parts = parts.len(),
        elapsed_ms = t0.elapsed().as_millis() as u64,
        "spectra: decoded MS1"
    );
    Ok(out)
}

/// The MS1 scans of one part, in file order.
fn decode_ms1(t: &TableFile) -> Result<Vec<Ms1Scan>> {
    let scan_index = t.u32("scan_index")?;
    let rt = t.f64("rt_seconds")?;
    // mz and intensity are copied straight out of each row's slice of the batch's values
    // (no widening, no intermediate Vec<Vec<f32>>).
    // The per-peak 1/K0 list of v2, decoded only when the artifact has it, so a 3D run
    // allocates nothing for it and every scan's `im` is `None`.
    let has_im = t.has_column("im");
    let lists: &[&str] = if has_im {
        &["mz", "intensity", "im"]
    } else {
        &["mz", "intensity"]
    };
    let mut out = Vec::with_capacity(t.nrows);
    let mut i = 0usize;
    t.for_each_batch(Some(lists), SCAN_BATCH_ROWS, |b| {
        let mza = list_col(b, "mz")?;
        let ina = list_col(b, "intensity")?;
        let ima = if has_im {
            Some(list_col(b, "im")?)
        } else {
            None
        };
        for k in 0..mza.len() {
            // Truncate to the shorter list, as `load_ms2` does. The two list columns are
            // decoded independently and either can be null, so a spectra artifact whose
            // m/z and intensity lists disagree in length would otherwise be carried into
            // `sum_near` and the MS1 isotope features, where the loop bound comes from one
            // array and the body indexes the other. A null list is an empty slice.
            //
            // The length is taken from the decoded slices before either is copied: each
            // list was previously copied whole and then copied again truncated, which on a
            // run with MS1 scans of tens of thousands of peaks is two allocations per scan
            // per column that are freed immediately.
            let (mf, iff) = (mza.row_slice(k, "mz")?, ina.row_slice(k, "intensity")?);
            let n = mf.len().min(iff.len());
            let im = match &ima {
                Some(a) => {
                    let v = a.row_slice(k, "im")?;
                    if v.len() < n {
                        return Err(anyhow!(
                            "MS1 scan {}: {} 1/K0 values for {n} peaks",
                            scan_index[i],
                            v.len()
                        ));
                    }
                    Some(v[..n].to_vec())
                }
                None => None,
            };
            out.push(Ms1Scan {
                scan_index: scan_index[i],
                rt_seconds: rt[i],
                mz: mf[..n].to_vec(),
                intensity: iff[..n].to_vec(),
                im,
            });
            i += 1;
        }
        Ok(())
    })?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `ms1_apex_im`'s rule: the in-tolerance peak nearest the given 1/K0, the most intense
    /// without one, ties to the lower index, and nothing on a scan without 1/K0.
    #[test]
    fn ms1_peak_near_picks_the_peak_nearest_the_fragment_mobility() {
        let s = Ms1Scan {
            scan_index: 0,
            rt_seconds: 0.0,
            mz: vec![500.0, 500.0005, 500.001, 600.0],
            intensity: vec![1.0, 2.0, 4.0, 9.0],
            im: Some(vec![0.8, 1.0, 1.2, 0.95]),
        };
        let near = |n| ms1_peak_near(&s, 500.0005, 10.0, n);
        assert_eq!(near(Some(0.97)), Some(1));
        assert_eq!(near(None), Some(2), "the most intense in tolerance");
        assert_eq!(near(Some(0.6)), Some(0));
        assert_eq!(near(Some(1.1)), Some(1), "a tie keeps the lower index");
        assert_eq!(ms1_peak_near(&s, 700.0, 10.0, None), None);
        let flat = Ms1Scan { im: None, ..s };
        assert_eq!(ms1_peak_near(&flat, 500.0005, 10.0, None), None);
    }

    /// The 1/K0 gate's apex read (`extract::apex_im_stats`): an interferent nearer in m/z but
    /// outside the candidate's mobility window does not hide the fragment's own peak.
    #[test]
    fn a_refused_nearer_peak_does_not_hide_an_admitted_one() {
        let pk = |mz: f32| Peak { mz, intensity: 1.0 };
        // Target 500.000: the interferent at +1 ppm, the fragment's own peak at -6 ppm.
        let peaks = [pk(499.997), pk(500.0005), pk(500.02)];
        let im = [0.92f32, 1.30, 0.92];
        let in_window = |j: usize| (im[j] - 0.92).abs() <= 0.03;
        assert_eq!(nearest_peak(&peaks, 500.0, 10.0), Some(1));
        assert!(
            !in_window(1),
            "the nearest peak is in another mobility band"
        );
        assert_eq!(
            nearest_peak_where(&peaks, 500.0, 10.0, in_window),
            Some(0),
            "the in-window peak inside the tolerance is taken"
        );
        // Nothing admitted inside the tolerance: none, never a peak outside it.
        assert_eq!(nearest_peak_where(&peaks, 500.0, 2.0, in_window), None);
        // Without a refusal it is the plain nearest-peak rule, ties to the lower m/z included.
        assert_eq!(nearest_peak_where(&peaks, 500.0, 10.0, |_| true), Some(1));
        let tie = [pk(499.999), pk(500.001)];
        assert_eq!(
            nearest_peak_where(&tie, 500.0, 10.0, |_| true),
            nearest_peak(&tie, 500.0, 10.0)
        );
    }
    use mumdia_io::table::{write_table, Col};

    /// Scan `i` of [`write_spectra`]: its retention time (out of order, with ties), the
    /// lower bound of its 25 m/z isolation window, and its m/z (`which` 0) and intensity
    /// (`which` 1) lists, null for some scans and of unequal length for most.
    fn rt_of(i: usize) -> f64 {
        ((i * 7919) % 97) as f64 * 1.5
    }

    fn win_of(i: usize) -> f64 {
        400.0 + (i % 8) as f64 * 25.0
    }

    fn list_of(i: usize, which: usize) -> Option<Vec<f32>> {
        if i % 29 == 3 && which == 0 || i % 31 == 5 && which == 1 {
            return None;
        }
        let len = (i * 13 + which) % 9 + usize::from(i.is_multiple_of(17) && which == 1);
        Some(
            (0..len)
                .map(|k| 100.0 + i as f32 * 0.37 + k as f32 * 11.0)
                .collect(),
        )
    }

    /// A spectra table shaped like `convert`'s (LargeList peak columns), with the awkward
    /// rows the loaders must keep: null lists, lists of unequal length, empty lists, and
    /// retention times out of order with ties, written in `row_group` rows per group and
    /// small data pages, with or without an offset index. `list32` writes 32-bit list
    /// offsets, as an older convert did.
    fn write_spectra(path: &str, n: usize, row_group: usize, offset_index: bool, list32: bool) {
        use arrow::array::{
            Float32Builder, Float64Array, LargeListBuilder, ListBuilder, UInt32Array,
        };
        use arrow::datatypes::Field;
        use parquet::arrow::ArrowWriter;
        use parquet::file::properties::{EnabledStatistics, WriterProperties};
        use std::sync::Arc;
        let rt: Vec<f64> = (0..n).map(rt_of).collect();
        let fill = list_of;
        let list_field = Arc::new(Field::new_list_field(DataType::Float32, true));
        let lt = if list32 {
            DataType::List(list_field.clone())
        } else {
            DataType::LargeList(list_field.clone())
        };
        let mut lists: Vec<arrow::array::ArrayRef> = Vec::new();
        for which in 0..2 {
            if list32 {
                let mut b = ListBuilder::new(Float32Builder::new());
                for i in 0..n {
                    match fill(i, which) {
                        Some(v) => {
                            b.values().append_slice(&v);
                            b.append(true);
                        }
                        None => b.append(false),
                    }
                }
                lists.push(Arc::new(b.finish()));
            } else {
                let mut b = LargeListBuilder::new(Float32Builder::new());
                for i in 0..n {
                    match fill(i, which) {
                        Some(v) => {
                            b.values().append_slice(&v);
                            b.append(true);
                        }
                        None => b.append(false),
                    }
                }
                lists.push(Arc::new(b.finish()));
            }
        }
        let schema = Arc::new(arrow::datatypes::Schema::new(vec![
            Field::new("scan_index", DataType::UInt32, false),
            Field::new("rt_seconds", DataType::Float64, false),
            Field::new("window_lower", DataType::Float64, false),
            Field::new("window_upper", DataType::Float64, false),
            Field::new("window_target", DataType::Float64, false),
            Field::new("mz", lt.clone(), true),
            Field::new("intensity", lt, true),
        ]));
        let win = win_of;
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(UInt32Array::from((0..n as u32).collect::<Vec<_>>())),
                Arc::new(Float64Array::from(rt)),
                Arc::new(Float64Array::from((0..n).map(win).collect::<Vec<_>>())),
                Arc::new(Float64Array::from(
                    (0..n).map(|i| win(i) + 25.0).collect::<Vec<_>>(),
                )),
                Arc::new(Float64Array::from(
                    (0..n).map(|i| win(i) + 12.5).collect::<Vec<_>>(),
                )),
                lists[0].clone(),
                lists[1].clone(),
            ],
        )
        .unwrap();
        let mut props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(row_group))
            .set_data_page_row_count_limit(23)
            .set_write_batch_size(23);
        if !offset_index {
            props = props
                .set_statistics_enabled(EnabledStatistics::Chunk)
                .set_offset_index_disabled(true);
        }
        let mut w = ArrowWriter::try_new(
            std::fs::File::create(path).unwrap(),
            schema,
            Some(props.build()),
        )
        .unwrap();
        w.write(&batch).unwrap();
        w.close().unwrap();
    }

    /// A scan as bits: index, RT, window (target, lower, upper), peaks.
    type ScanBits = (u32, u64, [u64; 3], Vec<(u32, u32)>);

    fn ms2_bits(v: &[Ms2Scan]) -> Vec<ScanBits> {
        v.iter()
            .map(|s| {
                (
                    s.scan_index,
                    s.rt_seconds.to_bits(),
                    [
                        s.window.target_mz.to_bits(),
                        s.window.lower_mz.to_bits(),
                        s.window.upper_mz.to_bits(),
                    ],
                    s.peaks
                        .iter()
                        .map(|p| (p.mz.to_bits(), p.intensity.to_bits()))
                        .collect(),
                )
            })
            .collect()
    }

    fn ms1_bits(v: &[Ms1Scan]) -> Vec<(u32, u64, Vec<u32>, Vec<u32>)> {
        v.iter()
            .map(|s| {
                (
                    s.scan_index,
                    s.rt_seconds.to_bits(),
                    s.mz.iter().map(|x| x.to_bits()).collect(),
                    s.intensity.iter().map(|x| x.to_bits()).collect(),
                )
            })
            .collect()
    }

    /// The parallel decode (row parts, the borrowed list view) returns the scans
    /// `write_spectra` wrote: scan `i` at `rt_of(i)` in window `win_of(i)`, a null list
    /// read as an empty scan, the peaks zipped and cut to the shorter list, in a stable
    /// retention-time sort (file order on ties). On many row groups, on one row group
    /// split at page granularity through its offset index, on one group without an index,
    /// and with 32-bit list offsets.
    #[test]
    fn the_parallel_decode_returns_the_written_scans() {
        let dir = std::env::temp_dir().join(format!("mumdia_spectra_par_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let n = 3_000usize;
        let mut want2: Vec<(f64, ScanBits)> = (0..n)
            .map(|i| {
                let peaks = match (list_of(i, 0), list_of(i, 1)) {
                    (Some(mz), Some(x)) => mz
                        .iter()
                        .zip(&x)
                        .map(|(m, x)| (m.to_bits(), x.to_bits()))
                        .collect(),
                    _ => Vec::new(),
                };
                let w = win_of(i);
                let window = [(w + 12.5).to_bits(), w.to_bits(), (w + 25.0).to_bits()];
                (rt_of(i), (i as u32, rt_of(i).to_bits(), window, peaks))
            })
            .collect();
        want2.sort_by(|a, b| a.0.total_cmp(&b.0));
        let want2: Vec<ScanBits> = want2.into_iter().map(|(_, s)| s).collect();
        let want1: Vec<(u32, u64, Vec<u32>, Vec<u32>)> = want2
            .iter()
            .map(|(i, rt, _, peaks)| {
                let (mz, intensity) = peaks.iter().copied().unzip();
                (*i, *rt, mz, intensity)
            })
            .collect();
        assert!(
            want2.iter().any(|s| s.3.is_empty()),
            "the fixture must hold empty scans"
        );
        for (tag, rg, oi, l32) in [
            ("many", 211usize, true, false),
            ("one_indexed", n, true, false),
            ("one_flat", n, false, false),
            ("list32", 500, true, true),
        ] {
            let p = dir
                .join(format!("{tag}.parquet"))
                .to_str()
                .unwrap()
                .to_string();
            write_spectra(&p, n, rg, oi, l32);
            for threads in [1usize, 3, 8] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                let (got2, got1) = pool.install(|| (load_ms2(&p).unwrap(), load_ms1(&p).unwrap()));
                assert_eq!(ms2_bits(&got2), want2, "{tag} ms2 @ {threads}");
                assert_eq!(ms1_bits(&got1), want1, "{tag} ms1 @ {threads}");
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `thin_ms2` (`output.retain = evidence`) on a v3 table written by the engine's writer,
    /// in several row groups, at both list offset widths and with a per-peak `im` list: every
    /// scalar column is as written, an apex row keeps its lists, every other row's lists are
    /// empty, the list type is the source's, the footer carries the marker, `load_ms2`
    /// refuses the table and `load_q1_sweep` still reads it.
    #[test]
    fn thinning_keeps_the_rows_and_the_apex_scans_peaks_and_marks_the_table() {
        use mumdia_io::table::TableWriter;
        let dir = std::env::temp_dir().join(format!("mumdia_thin_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let n = 300usize;
        // Retention times in pairs, as the slots of one diaPASEF frame share one.
        let rt: Vec<f64> = (0..n).map(|i| (i / 2) as f64 * 0.37 + 0.1).collect();
        let peaks = |i: usize, which: usize| -> Vec<f32> {
            (0..(i * 5 + which) % 7)
                .map(|k| 100.0 + i as f32 + k as f32 * (which + 1) as f32)
                .collect()
        };
        let apex = |i: usize| (i / 2).is_multiple_of(5);
        let mut apex_bits: std::collections::BTreeSet<u64> = (0..n)
            .filter(|&i| apex(i))
            .map(|i| rt[i].to_bits())
            .collect();
        // An apex no scan carries, and one that differs from a scan's in the last bit.
        apex_bits.insert(12345.678f64.to_bits());
        apex_bits.insert(rt[3].to_bits() + 1);
        for large in [false, true] {
            let path = dir
                .join(format!("ms2_{large}.parquet"))
                .to_str()
                .unwrap()
                .to_string();
            let list = |name: &str, which: usize| {
                let v: Vec<Vec<f32>> = (0..n).map(|i| peaks(i, which)).collect();
                if large {
                    Col::LargeListF32(name.into(), v)
                } else {
                    Col::ListF32(name.into(), v)
                }
            };
            let mut cols = vec![
                Col::U32("scan_index".into(), (0..n as u32).rev().collect()),
                Col::Str("id".into(), (0..n).map(|i| format!("scan={i}")).collect()),
                Col::F64("rt_seconds".into(), rt.clone()),
                Col::F64("window_lower".into(), (0..n).map(win_of).collect()),
                Col::F64(
                    "window_upper".into(),
                    (0..n).map(|i| win_of(i) + 25.0).collect(),
                ),
                Col::F64(
                    "window_target".into(),
                    (0..n).map(|i| win_of(i) + 12.5).collect(),
                ),
                list("mz", 0),
                list("intensity", 0),
                Col::U32("q1_cycle".into(), (0..n as u32).map(|i| i / 8).collect()),
                Col::U32("q1_step".into(), (0..n as u32).map(|i| i % 8).collect()),
            ];
            if large {
                cols.push(list("im", 0));
            }
            let mut w = TableWriter::new(&path).with_row_group_rows(64);
            w.write_cols(cols).unwrap();
            w.close().unwrap();
            let scalars = |t: &TableFile| {
                (
                    t.u32("scan_index").unwrap(),
                    t.str("id").unwrap(),
                    [
                        "rt_seconds",
                        "window_lower",
                        "window_upper",
                        "window_target",
                    ]
                    .map(|c| {
                        t.f64(c)
                            .unwrap()
                            .into_iter()
                            .map(f64::to_bits)
                            .collect::<Vec<_>>()
                    }),
                )
            };
            let before = TableFile::open(&path).unwrap();
            let (want_scalars, want_sweep, want_schema) = (
                scalars(&before),
                load_q1_sweep(&path).unwrap().unwrap(),
                before.schema.clone(),
            );
            assert_eq!(before.row_group_rows().len(), 5);
            assert_eq!(load_ms2(&path).unwrap().len(), n);

            let st = thin_ms2(&path, &apex_bits).unwrap();
            let kept: Vec<usize> = (0..n).filter(|&i| apex(i)).collect();
            assert_eq!(
                st,
                Thinned {
                    scans: n as u64,
                    scans_kept: kept.len() as u64,
                    peaks_before: (0..n).map(|i| peaks(i, 0).len() as u64).sum(),
                    peaks_after: kept.iter().map(|&i| peaks(i, 0).len() as u64).sum(),
                    apex_unmatched: 2,
                }
            );
            assert!(st.scans_kept > 0 && st.peaks_after > 0 && st.peaks_after < st.peaks_before);

            let after = TableFile::open(&path).unwrap();
            assert_eq!(after.nrows, n);
            assert_eq!(
                after.schema.fields(),
                want_schema.fields(),
                "large = {large}"
            );
            assert_eq!(after.row_group_rows(), before.row_group_rows());
            assert_eq!(scalars(&after), want_scalars);
            assert_eq!(
                after.metadata_value(THINNED_KEY).as_deref(),
                Some(THINNED_APEX_SCANS)
            );
            let lists: &[&str] = if large {
                &["mz", "intensity", "im"]
            } else {
                &["mz", "intensity"]
            };
            for name in lists {
                let got = after.list_f32(name).unwrap();
                for (i, g) in got.iter().enumerate() {
                    let want = if apex(i) { peaks(i, 0) } else { Vec::new() };
                    assert_eq!(g, &want, "{name} row {i}, large = {large}");
                }
            }
            // The sweep is scalar columns: a `quant` re-run of a scanning-quadrupole run reads it.
            assert_eq!(load_q1_sweep(&path).unwrap().unwrap(), want_sweep);
            // Every reader of the peaks refuses the table, and so does a second thinning.
            for err in [
                load_ms2(&path).unwrap_err(),
                read_ms2_rows(&path, &[0]).unwrap_err(),
                thin_ms2(&path, &apex_bits).unwrap_err(),
            ] {
                let msg = format!("{err:#}");
                assert!(
                    msg.contains("was thinned by output.retain = evidence")
                        && msg.contains("only the apex scans")
                        && msg
                            .contains("`mumdia convert` on the input writes the full table again"),
                    "{msg}"
                );
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The MS1 loader truncates a scan to the shorter of its two peak lists and keeps the
    /// scans in retention-time order. Both are contracts the isotope features depend on:
    /// they take the loop bound from one array and index the other.
    #[test]
    fn ms1_scans_are_rt_sorted_and_truncated_to_the_shorter_list() {
        let dir = std::env::temp_dir().join(format!("mumdia_ms1_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("ms1.parquet").to_str().unwrap().to_string();
        write_table(
            &path,
            vec![
                Col::U32("scan_index".into(), vec![7, 3]),
                Col::F64("rt_seconds".into(), vec![20.0, 10.0]),
                // The second scan carries one more intensity than it has m/z values.
                Col::ListF32("mz".into(), vec![vec![100.0, 200.0], vec![300.0]]),
                Col::ListF32("intensity".into(), vec![vec![1.0, 2.0], vec![3.0, 4.0]]),
            ],
        )
        .unwrap();
        let scans = load_ms1(&path).unwrap();
        assert_eq!(scans.len(), 2);
        assert_eq!(scans[0].scan_index, 3, "sorted by retention time");
        assert_eq!(scans[0].mz, vec![300.0]);
        assert_eq!(scans[0].intensity, vec![3.0], "truncated to the m/z count");
        assert_eq!(scans[1].mz, vec![100.0, 200.0]);
        assert_eq!(scans[1].intensity, vec![1.0, 2.0]);
    }

    /// The MS2 loader hands each peak m/z on at the artifact's own f32 width, and a
    /// consumer's `peak.mz as f64` is the same f64 the loader used to store in the peak.
    ///
    /// This pins the OLD behaviour of the narrowed field. The loader ran
    /// `mz: mf.value(j) as f64` and every consumer read that f64; it now runs
    /// `mz: mf.value(j)` and every consumer says `as f64`. The two differ only if
    /// `f32 -> f64` were lossy, so the assertion is written as the old expression against
    /// the new one, over values chosen to be awkward at f32: a decimal that is not
    /// representable, a value at the top of the fragment m/z range where f32 spacing is
    /// ~1.2e-4, and the subnormal boundary.
    #[test]
    fn ms2_peak_mz_is_the_artifact_f32_and_widens_to_the_f64_the_loader_used_to_store() {
        let dir = std::env::temp_dir().join(format!("mumdia_ms2_mz_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("ms2.parquet").to_str().unwrap().to_string();
        let mzs: Vec<f32> = vec![0.1, 133.107_1, 1_999.999_9, f32::MIN_POSITIVE, 700.325_44];
        write_table(
            &path,
            vec![
                Col::U32("scan_index".into(), vec![1]),
                Col::Str("id".into(), vec!["controllerType=0 scan=1".into()]),
                Col::F64("rt_seconds".into(), vec![12.5]),
                Col::F64("window_lower".into(), vec![400.0]),
                Col::F64("window_upper".into(), vec![410.0]),
                Col::F64("window_target".into(), vec![405.0]),
                Col::ListF32("mz".into(), vec![mzs.clone()]),
                Col::ListF32("intensity".into(), vec![vec![1.0; mzs.len()]]),
            ],
        )
        .unwrap();
        let scans = load_ms2(&path).unwrap();
        assert_eq!(scans.len(), 1);
        assert_eq!(scans[0].scan_index, 1);
        assert_eq!(scans[0].peaks.len(), mzs.len());
        for (p, &m) in scans[0].peaks.iter().zip(&mzs) {
            assert_eq!(p.mz.to_bits(), m.to_bits(), "stored f32 was not preserved");
            // `m as f64` is exactly what the loader wrote into the old `mz: f64` field.
            assert_eq!(
                (p.mz as f64).to_bits(),
                (m as f64).to_bits(),
                "widening at the consumer does not reproduce the old stored f64"
            );
        }
        // The artifact still carries the native id; the in-memory scan no longer does.
        assert!(TableFile::open(&path).unwrap().str("id").is_ok());
    }
}
