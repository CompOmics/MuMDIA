//! Sidecar clients over the file contract (docs/13_sidecars.md): write an input
//! Parquet, invoke the Python worker as a subprocess, read the output Parquet.
//! The contract is the files and their schema, so a sidecar can be replaced by a
//! native implementation without changing callers.

use std::collections::HashMap;
use std::ops::Range;
use std::process::Command;
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use arrow::array::{
    Array, ArrayRef, Float32Array, Float64Array, Int32Array, StringBuilder, UInt32Array,
};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use mumdia_io::table::{
    require_no_nulls, BatchWriter, StrBatch, TableFile, WRITE_TABLE_CHUNK_ROWS,
};
use rayon::prelude::*;
use tracing::{info, warn};

use crate::stages::rescore::{keep_handoff, remove_sidecar_files};

/// Packed `(ion_type, ordinal, frag_charge)` key in 4 bytes:
/// - bit 24: ion flag (`0` = `'b'`, `1` = `'y'`)
/// - bits 8..24: `ordinal` (`u16`, 0..=65535)
/// - bits 0..8: `frag_charge` (`u8`, 1..=255)
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PackedFragKey(pub u32);

impl PackedFragKey {
    #[inline]
    pub const fn new(ion_byte: u8, ordinal: u16, charge: u8) -> Self {
        let ion_bit: u32 = if ion_byte == b'y' { 1 } else { 0 };
        Self((ion_bit << 24) | ((ordinal as u32) << 8) | (charge as u32))
    }

    #[inline]
    pub const fn ion_byte(self) -> u8 {
        if (self.0 >> 24) != 0 {
            b'y'
        } else {
            b'b'
        }
    }

    #[inline]
    pub const fn ion_str(self) -> &'static str {
        if (self.0 >> 24) != 0 {
            "y"
        } else {
            "b"
        }
    }

    #[inline]
    pub const fn ordinal(self) -> u16 {
        ((self.0 >> 8) & 0xFFFF) as u16
    }

    #[inline]
    pub const fn charge(self) -> u8 {
        (self.0 & 0xFF) as u8
    }
}

/// One predicted fragment entry (8 bytes, no padding).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FragPred {
    pub key: PackedFragKey,
    pub intensity: f32,
}

const _: () = assert!(std::mem::size_of::<FragPred>() == 8);

/// Compact flat CSR fragment-intensity table (zero per-candidate HashMaps).
/// Each covered candidate `id` owns a `key`-sorted slice `&[FragPred]` inside `entries`.
#[derive(Debug)]
pub struct FragmentIntensityCsr {
    lookup: RequestedIds,
    /// Per dense slot: `(start, len)` in `entries`; `len == 0` means absent.
    spans: Vec<(usize, u32)>,
    entries: Vec<FragPred>,
    covered: usize,
}

/// Alias preserved for caller readability.
pub type FragmentIntensityMap = FragmentIntensityCsr;

impl FragmentIntensityCsr {
    pub fn len(&self) -> usize {
        self.covered
    }

    pub fn is_empty(&self) -> bool {
        self.covered == 0
    }

    /// Key-sorted predicted fragments for `id`, or `None` if absent.
    #[inline]
    pub fn get(&self, id: u32) -> Option<&[FragPred]> {
        let slot = self.lookup.slot(id)?;
        let (start, len) = self.spans[slot];
        (len > 0).then(|| &self.entries[start..start + len as usize])
    }

    /// Linear predicted intensity for `(id, ion_byte, ordinal, charge)`.
    #[inline]
    pub fn get_intensity(&self, id: u32, ion_byte: u8, ordinal: u16, charge: u8) -> Option<f32> {
        let slice = self.get(id)?;
        let key = PackedFragKey::new(ion_byte, ordinal, charge);
        slice
            .binary_search_by_key(&key, |p| p.key)
            .ok()
            .map(|i| slice[i].intensity)
    }
}

#[derive(Debug)]
enum RequestedIds {
    /// `ids` was `0..n` (true for every `predict-frag` call): 0 bytes allocated, O(1) check.
    Dense(u32),
    /// General fallback for arbitrary/non-contiguous `ids`: maps id -> dense slot `0..slots`.
    Sparse {
        map: HashMap<u32, u32>,
        requested_len: usize,
    },
}

impl RequestedIds {
    fn from_slice(ids: &[u32]) -> Self {
        if ids.len() <= u32::MAX as usize && ids.iter().enumerate().all(|(i, &id)| id as usize == i)
        {
            Self::Dense(ids.len() as u32)
        } else {
            let mut map = HashMap::with_capacity(ids.len());
            for &id in ids {
                let next = map.len() as u32;
                map.entry(id).or_insert(next);
            }
            Self::Sparse {
                map,
                requested_len: ids.len(),
            }
        }
    }

    fn dense(n: usize) -> Self {
        debug_assert!(n <= u32::MAX as usize);
        Self::Dense(n as u32)
    }

    #[inline]
    fn slot(&self, id: u32) -> Option<usize> {
        match self {
            Self::Dense(n) => (id < *n).then_some(id as usize),
            Self::Sparse { map, .. } => map.get(&id).map(|&s| s as usize),
        }
    }

    #[inline]
    fn num_slots(&self) -> usize {
        match self {
            Self::Dense(n) => *n as usize,
            Self::Sparse { map, .. } => map.len(),
        }
    }

    #[inline]
    fn requested_len(&self) -> usize {
        match self {
            Self::Dense(n) => *n as usize,
            Self::Sparse { requested_len, .. } => *requested_len,
        }
    }
}

#[derive(Debug)]
struct BitSet(Vec<u64>);

impl BitSet {
    fn new(bits: usize) -> Self {
        Self(vec![0u64; bits.div_ceil(64)])
    }

    #[inline]
    fn get(&self, i: usize) -> bool {
        (self.0[i >> 6] & (1u64 << (i & 63))) != 0
    }

    #[inline]
    fn set(&mut self, i: usize) {
        self.0[i >> 6] |= 1u64 << (i & 63);
    }
}

/// 16M buffered rows x 12 B = 192 MB hard memory ceiling.
/// MS2PIP chunks (~4-5M rows) and AlphaPeptDeep chunks (~4-8M rows) flush well below this.
const STREAM_FRAG_MAX_BUF_ROWS: usize = 16_000_000;
const STREAM_FRAG_BATCH_ROWS: usize = 65_536;

#[derive(Clone, Copy)]
struct RawFragRow {
    id: u32,
    key: PackedFragKey,
    intensity: f32,
}

const _: () = assert!(std::mem::size_of::<RawFragRow>() == 12);

/// Cap MS2PIP worker processes to 20 (physical cores & RAM allowing).
/// Crucially, `scripts/ms2pip_worker.py` sets `chunk = max(100_000, 5_000 * procs)`:
/// keeping `procs <= 20` also keeps the worker's parent chunk at its 100k floor (~8-9 GiB)
/// instead of scaling linearly to 640k (56 GiB) on 128-vCPU HPC nodes.
const MS2PIP_MAX_PROCESSES: usize = 20;
/// Conservative per-worker RAM budget for MS2PIP (~1.5 GiB/worker including parent chunk share).
const MS2PIP_PER_WORKER_BYTES: u64 = 1_536 << 20;

/// Cap AlphaPeptDeep CPU multiprocessing pool to 16 workers (each PyTorch worker holds
/// model weights + inference buffers, ~2.5-3 GiB/worker; 32-64 workers hit 94-212 GiB).
const PEPTDEEP_MAX_PROCESSES: usize = 16;
const PEPTDEEP_PER_WORKER_BYTES: u64 = 3 << 30;

/// Pure worker-pool sizing logic:
/// - Never exceeds `requested` (`rayon::current_num_threads().max(1)`).
/// - Never exceeds physical cores (`crate::sched::physical_cores()`) when readable on Linux.
/// - Never exceeds `hard_cap` (`MS2PIP_MAX_PROCESSES` / `PEPTDEEP_MAX_PROCESSES`).
/// - Reserves 25% headroom from `available_bytes` (cgroup-aware `crate::sched::memory_reading()`)
///   and caps workers to `(available_bytes * 3 / 4) / per_worker_bytes`, floor 1.
/// - `env_override == Some(0)` bypasses `physical_cores`/`hard_cap`/`available_bytes` (returns `requested.max(1)`).
/// - `env_override == Some(k)` caps `requested.max(1)` at `k`.
fn bounded_worker_processes(
    requested: usize,
    physical_cores: Option<usize>,
    available_bytes: Option<u64>,
    per_worker_bytes: u64,
    hard_cap: usize,
    env_override: Option<usize>,
) -> usize {
    let req = requested.max(1);
    if let Some(ov) = env_override {
        return if ov == 0 { req } else { req.min(ov) };
    }
    let mut cap = req.min(hard_cap.max(1));
    if let Some(phys) = physical_cores {
        cap = cap.min(phys.max(1));
    }
    if let Some(avail) = available_bytes {
        let usable = (avail / 4).saturating_mul(3);
        let ram_cap = (usable / per_worker_bytes.max(1)) as usize;
        cap = cap.min(ram_cap.max(1));
    }
    cap.max(1)
}

fn resolve_worker_processes(per_worker_bytes: u64, hard_cap: usize) -> usize {
    let requested = rayon::current_num_threads().max(1);
    let phys = crate::sched::physical_cores();
    let avail = crate::sched::memory_reading().map(|m| m.available);
    bounded_worker_processes(requested, phys, avail, per_worker_bytes, hard_cap, None)
}

/// On-disk output of a fragment-intensity worker (`ms2pip_worker.py` / `peptdeep_worker.py`).
/// Streamed directly into `predict_frag` via [`Self::stream_intensities`] without
/// materializing the full table, then cleaned up via [`Self::cleanup`] on success
/// (intentionally retained on error so the user can reproduce failed commands).
pub struct FragmentWorkerOutput {
    inp: String,
    outp: String,
    who: &'static str,
    n_requested: usize,
}

impl FragmentWorkerOutput {
    pub fn stream_intensities(
        &self,
        on_chunk: impl FnMut(&[(u32, Range<usize>)], &[FragPred]) -> Result<()>,
    ) -> Result<usize> {
        stream_fragment_intensities_impl(
            &self.outp,
            &RequestedIds::dense(self.n_requested),
            self.who,
            on_chunk,
        )
    }

    pub fn cleanup(self) {
        remove_sidecar_files(&[&self.inp, &self.outp], keep_handoff());
    }
}

enum FragWorkerKind {
    Ms2pip {
        model: String,
    },
    Peptdeep {
        model: String,
        nce: f64,
        instrument: String,
    },
}

/// A fragment-intensity sidecar call whose chunked request Parquet is already on disk,
/// ready to execute on the current thread or a scoped worker thread without borrowing
/// caller buffers.
pub struct PreparedFragCall {
    kind: FragWorkerKind,
    python: String,
    script: String,
    inp: String,
    outp: String,
    n_requested: usize,
}

impl PreparedFragCall {
    pub fn exec(self) -> Result<FragmentWorkerOutput> {
        let who = match &self.kind {
            FragWorkerKind::Ms2pip { model } => {
                exec_ms2pip_to_file(
                    &self.python,
                    &self.script,
                    &self.inp,
                    &self.outp,
                    model,
                    self.n_requested,
                )?;
                "MS2PIP"
            }
            FragWorkerKind::Peptdeep {
                model,
                nce,
                instrument,
            } => {
                exec_peptdeep_to_file(
                    &self.python,
                    &self.script,
                    &self.inp,
                    &self.outp,
                    model,
                    *nce,
                    instrument,
                    self.n_requested,
                )?;
                "AlphaPeptDeep"
            }
        };
        Ok(FragmentWorkerOutput {
            inp: self.inp,
            outp: self.outp,
            who,
            n_requested: self.n_requested,
        })
    }
}

/// Write an MS2PIP request table in `WRITE_TABLE_CHUNK_ROWS` chunks without cloning all
/// peptidoforms into one contiguous `Vec<String>`.
pub fn prepare_ms2pip_call<'a>(
    python: &str,
    script: &str,
    workdir: &str,
    nrows: usize,
    pep_at: impl FnMut(usize) -> &'a str,
    charge_at: impl FnMut(usize) -> i32,
    model: &str,
) -> Result<PreparedFragCall> {
    let (inp, outp) = write_fragment_request_chunked(
        workdir,
        "ms2pip",
        nrows,
        |i| i as u32,
        pep_at,
        charge_at,
        None,
    )?;
    Ok(PreparedFragCall {
        kind: FragWorkerKind::Ms2pip {
            model: model.to_string(),
        },
        python: python.to_string(),
        script: script.to_string(),
        inp,
        outp,
        n_requested: nrows,
    })
}

/// Write an AlphaPeptDeep request table in `WRITE_TABLE_CHUNK_ROWS` chunks without cloning
/// all peptidoforms into one contiguous `Vec<String>`.
#[allow(clippy::too_many_arguments)]
pub fn prepare_peptdeep_call<'a>(
    python: &str,
    script: &str,
    workdir: &str,
    nrows: usize,
    pep_at: impl FnMut(usize) -> &'a str,
    charge_at: impl FnMut(usize) -> i32,
    model: &str,
    nce: f64,
    instrument: &str,
) -> Result<PreparedFragCall> {
    let (inp, outp) = write_fragment_request_chunked(
        workdir,
        "peptdeep",
        nrows,
        |i| i as u32,
        pep_at,
        charge_at,
        None,
    )?;
    Ok(PreparedFragCall {
        kind: FragWorkerKind::Peptdeep {
            model: model.to_string(),
            nce,
            instrument: instrument.to_string(),
        },
        python: python.to_string(),
        script: script.to_string(),
        inp,
        outp,
        n_requested: nrows,
    })
}

fn exec_ms2pip_to_file(
    python: &str,
    script: &str,
    inp: &str,
    outp: &str,
    model: &str,
    n_requested: usize,
) -> Result<()> {
    let requested_threads = rayon::current_num_threads().max(1);
    let procs = resolve_worker_processes(MS2PIP_PER_WORKER_BYTES, MS2PIP_MAX_PROCESSES);
    let processes = procs.to_string();
    info!(
        n = n_requested,
        model,
        requested_threads,
        processes = procs,
        "sidecar: running MS2PIP"
    );
    run_worker(
        python,
        script,
        &[inp, outp, model, &processes],
        WorkerThreadEnv::PinnedSingle,
    )
    .context("MS2PIP worker failed")
}

#[allow(clippy::too_many_arguments)]
fn exec_peptdeep_to_file(
    python: &str,
    script: &str,
    inp: &str,
    outp: &str,
    model: &str,
    nce: f64,
    instrument: &str,
    n_requested: usize,
) -> Result<()> {
    let nce_s = nce.to_string();
    let requested_threads = rayon::current_num_threads().max(1);
    let procs = resolve_worker_processes(PEPTDEEP_PER_WORKER_BYTES, PEPTDEEP_MAX_PROCESSES);
    let processes = procs.to_string();
    let threading = if procs > 1 {
        WorkerThreadEnv::PinnedSingle
    } else {
        let torch_t = requested_threads.min(crate::sched::physical_cores().unwrap_or(usize::MAX));
        WorkerThreadEnv::SingleProcessTorch(torch_t)
    };
    info!(
        n = n_requested,
        model,
        nce,
        instrument,
        requested_threads,
        processes = procs,
        "sidecar: running AlphaPeptDeep"
    );
    run_worker(
        python,
        script,
        &[inp, outp, model, &nce_s, instrument, &processes],
        threading,
    )
    .context("AlphaPeptDeep worker failed")
}

/// Resolve a sidecar worker script path so a deployed binary finds its workers
/// regardless of the working directory: try the configured dir relative to the
/// the binary's own directory, then `<exe_dir>/scripts`, and the current working
/// directory LAST. Falls back to the directory-relative path (so the eventual error
/// names it) if none of those exist.
///
/// The working directory used to be tried first. `python::resolve_script_dir` was
/// reordered away from exactly that and documents why at length: the shipped default is
/// the relative `"scripts"`, which both sidecar example configs carry, so unpacking a
/// dataset archive, `cd`-ing into it and running with an example config executed any
/// worker the archive happened to contain. That resolver only claims a directory holding
/// `deeplc_worker.py`, so a directory with any of the other
/// workers reached this function still relative, and this function ran it (docs/31 F3).
/// An absolute directory is taken as given: naming one is how a user is unambiguous.
pub fn resolve_script(dir: &str, worker: &str) -> String {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|e| e.parent().map(|p| p.to_path_buf()));
    resolve_script_in(dir, worker, exe_dir.as_deref())
}

/// [`resolve_script`] with the executable's directory supplied, so the ordering can be
/// tested without a second binary.
fn resolve_script_in(dir: &str, worker: &str, exe_dir: Option<&std::path::Path>) -> String {
    let dir_rel = format!("{dir}/{worker}");
    if std::path::Path::new(dir).is_absolute() {
        return dir_rel;
    }
    if let Some(base) = exe_dir {
        for cand in [
            base.join(dir).join(worker),
            base.join("scripts").join(worker),
        ] {
            if cand.exists() {
                return cand.to_string_lossy().into_owned();
            }
        }
    }
    dir_rel
}

/// MS2PIP: predict singly-charged b/y intensities per (peptidoform, charge).
/// Returns compact CSR predictions keyed by `(id, PackedFragKey)`.
pub fn run_ms2pip(
    python: &str,
    script: &str,
    workdir: &str,
    ids: &[u32],
    peptidoforms: &[String],
    charges: &[i32],
    model: &str,
) -> Result<FragmentIntensityMap> {
    let (inp, outp) = fragment_request(workdir, "ms2pip", ids, peptidoforms, charges, None)?;
    exec_ms2pip_to_file(python, script, &inp, &outp, model, ids.len())?;
    let map = read_fragment_intensities(&outp, ids, "MS2PIP")?;
    remove_sidecar_files(&[&inp, &outp], keep_handoff());
    Ok(map)
}

#[inline]
fn push_pep_checked(
    builder: &mut StringBuilder,
    utf8_bytes: &mut usize,
    s: &str,
    path: &str,
) -> Result<()> {
    let next = utf8_bytes
        .checked_add(s.len())
        .filter(|&n| n <= i32::MAX as usize)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "write_table: column 'peptidoform' exceeds 2 GiB of text in one chunk of {path}; \
                 write it in smaller chunks"
            )
        })?;
    *utf8_bytes = next;
    builder.append_value(s);
    Ok(())
}

/// Stream the `id, peptidoform, charge` request (optionally plus one `Float64` column)
/// in `WRITE_TABLE_CHUNK_ROWS` chunks. Always writes at least one chunk so an empty
/// request still records its schema.
fn write_fragment_request_chunked<'a>(
    workdir: &str,
    tag: &str,
    nrows: usize,
    mut id_at: impl FnMut(usize) -> u32,
    mut pep_at: impl FnMut(usize) -> &'a str,
    mut charge_at: impl FnMut(usize) -> i32,
    mut extra: Option<(&str, &mut dyn FnMut(usize) -> f64)>,
) -> Result<(String, String)> {
    std::fs::create_dir_all(workdir).ok();
    let call = request_tag();
    let inp = format!("{workdir}/{tag}_in_{call}.parquet");
    let outp = format!("{workdir}/{tag}_out_{call}.parquet");
    let mut fields = vec![
        Field::new("id", DataType::UInt32, false),
        Field::new("peptidoform", DataType::Utf8, false),
        Field::new("charge", DataType::Int32, false),
    ];
    if let Some((name, _)) = extra.as_ref() {
        fields.push(Field::new(*name, DataType::Float64, false));
    }
    let schema = Arc::new(Schema::new(fields));
    let mut w = BatchWriter::new(&inp, schema.clone())?;
    let mut written = 0usize;
    loop {
        let k = (nrows - written).min(WRITE_TABLE_CHUNK_ROWS);
        let end = written + k;
        let mut ids_c = Vec::with_capacity(k);
        let mut pep_builder = StringBuilder::with_capacity(k, k.saturating_mul(24));
        let mut chg_c = Vec::with_capacity(k);
        let mut utf8_bytes = 0usize;
        for i in written..end {
            ids_c.push(id_at(i));
            push_pep_checked(&mut pep_builder, &mut utf8_bytes, pep_at(i), &inp)?;
            chg_c.push(charge_at(i));
        }
        let mut arrays: Vec<ArrayRef> = vec![
            Arc::new(UInt32Array::from(ids_c)),
            Arc::new(pep_builder.finish()),
            Arc::new(Int32Array::from(chg_c)),
        ];
        if let Some((_, ref mut val_at)) = extra {
            let mut vals_c = Vec::with_capacity(k);
            for i in written..end {
                vals_c.push(val_at(i));
            }
            arrays.push(Arc::new(Float64Array::from(vals_c)));
        }
        let batch = RecordBatch::try_new(schema.clone(), arrays)
            .with_context(|| format!("building request batch for {inp}"))?;
        w.write(&batch)?;
        written = end;
        if written >= nrows {
            break;
        }
    }
    w.close()?;
    Ok((inp, outp))
}

/// Write the `id, peptidoform, charge` request the fragment-intensity workers and the
/// IM2Deep worker read, and name the output file. Returns `(input, output)`. `extra` appends
/// one Float64 column (`(name, values)`, one value per id): IM2Deep takes the precursor m/z
/// to convert its CCS to 1/K0. Without it the file is the three-column request.
///
/// Per-invocation names. Fixed ones made two concurrent runs clobber each other, and
/// silently rather than loudly: the readback key is a row index into each process's own
/// request, so two runs over tables of the SAME row count -- which is the most likely
/// reason to run two at once -- swapped each other's results instead of erroring.
/// `align_sidecar_scores` catches a coverage mismatch, not an equal-length swap. The
/// PIN/NN path was already PID-qualified for exactly this reason; these were not.
fn fragment_request(
    workdir: &str,
    tag: &str,
    ids: &[u32],
    peptidoforms: &[String],
    charges: &[i32],
    extra: Option<(&str, &[f64])>,
) -> Result<(String, String)> {
    let mut extra_fn;
    let extra_arg = match extra {
        Some((name, values)) => {
            extra_fn = |i: usize| values[i];
            Some((name, &mut extra_fn as &mut dyn FnMut(usize) -> f64))
        }
        None => None,
    };
    write_fragment_request_chunked(
        workdir,
        tag,
        ids.len(),
        |i| ids[i],
        |i| peptidoforms[i].as_str(),
        |i| charges[i],
        extra_arg,
    )
}

/// The part of a request's file names that no other request shares: the process id and a
/// counter of this process. The process id alone was shared by two requests of one worker
/// made in one process (two library builds in the desktop, a test binary's threads), and
/// the second then read the first one's answer wherever the row counts agreed.
fn request_tag() -> String {
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    format!(
        "{}_{}",
        std::process::id(),
        COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    )
}

/// Dense scalar readback for `0..n` requests (4.125 B/unique for `f32`, 8.125 B/unique
/// for `f64`, zero HashMaps).
#[derive(Debug)]
pub struct DenseScalars<T> {
    values: Vec<T>,
    present: BitSet,
}

impl<T: Copy> DenseScalars<T> {
    #[inline]
    pub fn get(&self, id: u32) -> Option<T> {
        let idx = id as usize;
        (idx < self.values.len() && self.present.get(idx)).then(|| self.values[idx])
    }
}

trait ArrowScalar: Copy + Default + Into<f64> + std::fmt::Display {
    fn arrow_type_name() -> &'static str;
    fn read_col<F>(col: &ArrayRef, name: &str, path: &str, f: F) -> Result<()>
    where
        F: FnMut(usize, Self) -> Result<()>;
}

impl ArrowScalar for f32 {
    fn arrow_type_name() -> &'static str {
        "f32"
    }

    fn read_col<F>(col: &ArrayRef, name: &str, path: &str, mut f: F) -> Result<()>
    where
        F: FnMut(usize, Self) -> Result<()>,
    {
        let a = col.as_any().downcast_ref::<Float32Array>().ok_or_else(|| {
            anyhow::anyhow!(
                "column '{name}' in {path} is not {}",
                Self::arrow_type_name()
            )
        })?;
        let vals = a.values();
        let has_nulls = a.null_count() > 0;
        for (k, &v) in vals.iter().enumerate() {
            let val = if has_nulls && a.is_null(k) {
                f32::NAN
            } else {
                v
            };
            f(k, val)?;
        }
        Ok(())
    }
}

impl ArrowScalar for f64 {
    fn arrow_type_name() -> &'static str {
        "f64"
    }

    fn read_col<F>(col: &ArrayRef, name: &str, path: &str, mut f: F) -> Result<()>
    where
        F: FnMut(usize, Self) -> Result<()>,
    {
        let a = col.as_any().downcast_ref::<Float64Array>().ok_or_else(|| {
            anyhow::anyhow!(
                "column '{name}' in {path} is not {}",
                Self::arrow_type_name()
            )
        })?;
        let vals = a.values();
        let has_nulls = a.null_count() > 0;
        for (k, &v) in vals.iter().enumerate() {
            let val = if has_nulls && a.is_null(k) {
                f64::NAN
            } else {
                v
            };
            f(k, val)?;
        }
        Ok(())
    }
}

fn stream_id_scalars<T: ArrowScalar>(
    out_path: &str,
    req: &RequestedIds,
    who: &str,
    noun: &str,
    column: &str,
    finite_positive: bool,
    mut on_row: impl FnMut(u32, usize, T) -> Result<()>,
) -> Result<()> {
    let t = TableFile::open(out_path)?;
    let cols = ["id", column];
    let reader = t.batches(Some(&cols), STREAM_FRAG_BATCH_ROWS)?;
    let mut row_offset = 0usize;
    for batch in reader {
        let batch = batch?;
        let schema = batch.schema();
        let i_id = schema
            .index_of("id")
            .with_context(|| format!("missing column 'id' in {out_path}"))?;
        let i_val = schema
            .index_of(column)
            .with_context(|| format!("missing column '{column}' in {out_path}"))?;
        let c_id = batch
            .column(i_id)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| anyhow::anyhow!("column 'id' in {out_path} is not u32"))?;
        require_no_nulls(c_id, "id", out_path, row_offset)?;
        let ids_slice = c_id.values();
        T::read_col(batch.column(i_val), column, out_path, |k, value| {
            let id = ids_slice[k];
            let Some(slot) = req.slot(id) else {
                bail!(
                    "{who} worker returned id {id}, which was not among the {} {noun} requested",
                    req.requested_len()
                );
            };
            let v: f64 = value.into();
            if !v.is_finite() {
                bail!(
                    "{who} worker returned a {column} of {value} for id {id}; it must be a finite number"
                );
            }
            if finite_positive && v <= 0.0 {
                bail!(
                    "{who} worker returned a {column} of {value} for id {id}; it must be finite and positive"
                );
            }
            on_row(id, slot, value)
        })?;
        row_offset += batch.num_rows();
    }
    Ok(())
}

fn read_id_scalars_dense<T: ArrowScalar>(
    out_path: &str,
    n_requested: usize,
    who: &str,
    noun: &str,
    column: &str,
    finite_positive: bool,
) -> Result<DenseScalars<T>> {
    anyhow::ensure!(
        n_requested <= u32::MAX as usize,
        "{who} request has {n_requested} {noun}; exceeds u32::MAX"
    );
    let req = RequestedIds::dense(n_requested);
    let mut values = vec![T::default(); n_requested];
    let mut present = BitSet::new(n_requested);
    stream_id_scalars(
        out_path,
        &req,
        who,
        noun,
        column,
        finite_positive,
        |id, slot, value| {
            if present.get(slot) {
                bail!("{who} worker returned id {id} more than once");
            }
            present.set(slot);
            values[slot] = value;
            Ok(())
        },
    )?;
    Ok(DenseScalars { values, present })
}

/// Read a worker's `id -> value` table: one scalar per requested id, such as DeepLC's
/// `predicted_rt` or IM2Deep's `predicted_im`.
///
/// Shared for the same reason as [`read_fragment_intensities`]. Returned ids must be
/// requested ones, each at most once: a repeated id used to overwrite silently and an
/// unrequested one was kept. Coverage, the ids with no row, is the caller's to decide, and
/// predict-frag drops those candidates with their pairs rather than substituting a value
/// (docs/29 #17). A value that is not a finite number is refused for every worker: a NaN
/// retention time used to enter the library as one. `finite_positive` also refuses a value
/// at or below zero, for a quantity that cannot be anything else (1/K0); a retention time
/// can be negative on a model's scale, so DeepLC's readback leaves that part off. `who`
/// names the worker and `noun` what was requested, in the errors.
fn read_id_scalars<T: ArrowScalar>(
    out_path: &str,
    ids: &[u32],
    who: &str,
    noun: &str,
    column: &str,
    finite_positive: bool,
) -> Result<HashMap<u32, T>> {
    let req = RequestedIds::from_slice(ids);
    let mut seen = BitSet::new(req.num_slots());
    let mut map: HashMap<u32, T> = HashMap::new();
    stream_id_scalars(
        out_path,
        &req,
        who,
        noun,
        column,
        finite_positive,
        |id, slot, value| {
            if seen.get(slot) {
                bail!("{who} worker returned id {id} more than once");
            }
            seen.set(slot);
            map.insert(id, value);
            Ok(())
        },
    )?;
    Ok(map)
}

fn stat_u32(v: Option<f64>) -> Option<u32> {
    let x = v?;
    if x.is_finite() && x >= 0.0 && x <= f64::from(u32::MAX) && x.fract() == 0.0 {
        Some(x as u32)
    } else {
        None
    }
}

fn parse_ion_type(s: &str, who: &str) -> Result<u8> {
    match s {
        "b" => Ok(b'b'),
        "y" => Ok(b'y'),
        other => bail!("{who} worker returned ion type '{other}'; the contract is 'b' or 'y'"),
    }
}

struct StreamFragState {
    buf: Vec<RawFragRow>,
    carry: Vec<RawFragRow>,
    preds: Vec<FragPred>,
    groups: Vec<(u32, Range<usize>)>,
    dispatched: BitSet,
    covered: usize,
    dict_ion: Vec<u8>,
}

impl StreamFragState {
    fn new(num_slots: usize) -> Self {
        Self {
            buf: Vec::new(),
            carry: Vec::new(),
            preds: Vec::new(),
            groups: Vec::new(),
            dispatched: BitSet::new(num_slots),
            covered: 0,
            dict_ion: Vec::new(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_frag_batch(
    batch: &arrow::array::RecordBatch,
    out_path: &str,
    has_fch: bool,
    row_offset: usize,
    req: &RequestedIds,
    who: &str,
    active_range: &Range<usize>,
    state: &mut StreamFragState,
) -> Result<()> {
    let schema = batch.schema();
    let i_id = schema
        .index_of("id")
        .with_context(|| format!("missing column 'id' in {out_path}"))?;
    let i_ion = schema
        .index_of("ion_type")
        .with_context(|| format!("missing column 'ion_type' in {out_path}"))?;
    let i_ord = schema
        .index_of("ordinal")
        .with_context(|| format!("missing column 'ordinal' in {out_path}"))?;
    let i_int = schema
        .index_of("intensity")
        .with_context(|| format!("missing column 'intensity' in {out_path}"))?;
    let i_fch = if has_fch {
        Some(
            schema
                .index_of("frag_charge")
                .with_context(|| format!("missing column 'frag_charge' in {out_path}"))?,
        )
    } else {
        None
    };

    let c_id = batch
        .column(i_id)
        .as_any()
        .downcast_ref::<UInt32Array>()
        .ok_or_else(|| anyhow::anyhow!("column 'id' in {out_path} is not u32"))?;
    let c_ion = StrBatch::of(batch.column(i_ion))
        .ok_or_else(|| anyhow::anyhow!("column 'ion_type' in {out_path} is not utf8"))?;
    let c_ord = batch
        .column(i_ord)
        .as_any()
        .downcast_ref::<Int32Array>()
        .ok_or_else(|| anyhow::anyhow!("column 'ordinal' in {out_path} is not i32"))?;
    let c_int = batch
        .column(i_int)
        .as_any()
        .downcast_ref::<Float32Array>()
        .ok_or_else(|| anyhow::anyhow!("column 'intensity' in {out_path} is not f32"))?;
    let c_fch = match i_fch {
        Some(idx) => Some(
            batch
                .column(idx)
                .as_any()
                .downcast_ref::<Int32Array>()
                .ok_or_else(|| anyhow::anyhow!("column 'frag_charge' in {out_path} is not i32"))?,
        ),
        None => None,
    };

    require_no_nulls(c_id, "id", out_path, row_offset)?;
    require_no_nulls(c_ord, "ordinal", out_path, row_offset)?;
    if let Some(fch) = c_fch {
        require_no_nulls(fch, "frag_charge", out_path, row_offset)?;
    }
    if let StrBatch::Plain(a) = c_ion {
        require_no_nulls(a, "ion_type", out_path, row_offset)?;
    } else if let StrBatch::Dict { values, .. } = c_ion {
        state.dict_ion.clear();
        state.dict_ion.resize(values.len(), 0u8);
    }

    let ids_slice = c_id.values();
    let ords_slice = c_ord.values();
    let ints_slice = c_int.values();
    let int_has_nulls = c_int.null_count() > 0;
    let fch_slice = c_fch.map(|a| a.values());

    let nrows = batch.num_rows();
    for k in 0..nrows {
        let id = ids_slice[k];
        let Some(slot) = req.slot(id) else {
            bail!(
                "{who} worker returned id {id}, which was not among the {} peptidoforms requested",
                req.requested_len()
            );
        };
        let ib = match c_ion {
            StrBatch::Plain(a) => parse_ion_type(a.value(k), who)?,
            StrBatch::Dict {
                keys,
                key_nulls,
                values,
            } => {
                if key_nulls.is_some_and(|n| n.is_null(k)) {
                    bail!(
                        "column 'ion_type' has a NULL at row {} in {out_path}",
                        row_offset + k
                    );
                }
                let dk = usize::try_from(keys[k])
                    .ok()
                    .filter(|&idx| idx < values.len())
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "column 'ion_type' has invalid dictionary key {} at row {} in {out_path}",
                            keys[k],
                            row_offset + k
                        )
                    })?;
                match state.dict_ion[dk] {
                    0 => {
                        if values.is_null(dk) {
                            bail!(
                                "column 'ion_type' has a NULL at row {} in {out_path}",
                                row_offset + k
                            );
                        }
                        let parsed = parse_ion_type(values.value(dk), who)?;
                        state.dict_ion[dk] = parsed;
                        parsed
                    }
                    cached => cached,
                }
            }
        };
        let ordinal = u16::try_from(ords_slice[k]).map_err(|_| {
            anyhow::anyhow!(
                "{who} worker returned ordinal {} for a fragment of id {id}; it must be \
                 between 0 and {}",
                ords_slice[k],
                u16::MAX
            )
        })?;
        let z = fch_slice.map_or(1u8, |c| c[k].clamp(1, 255) as u8);
        let intensity = if int_has_nulls && c_int.is_null(k) {
            f32::NAN
        } else {
            ints_slice[k]
        };
        if slot >= active_range.start && slot < active_range.end {
            if state.dispatched.get(slot) {
                bail!(
                    "{who} worker output {out_path} has inconsistent row-group id statistics \
                     (id {id} appeared after earlier watermark)"
                );
            }
            state.buf.push(RawFragRow {
                id,
                key: PackedFragKey::new(ib, ordinal, z),
                intensity,
            });
        }
    }
    Ok(())
}

fn flush_ready_rows(
    watermark: u64,
    req: &RequestedIds,
    who: &str,
    state: &mut StreamFragState,
    on_chunk: &mut impl FnMut(&[(u32, Range<usize>)], &[FragPred]) -> Result<()>,
) -> Result<()> {
    debug_assert!(state.carry.is_empty());
    if state.buf.is_empty() {
        return Ok(());
    }
    let all_ready = state.buf.iter().all(|r| u64::from(r.id) < watermark);
    if !all_ready {
        state.carry.clear();
        let mut write = 0usize;
        for read in 0..state.buf.len() {
            let row = state.buf[read];
            if u64::from(row.id) < watermark {
                state.buf[write] = row;
                write += 1;
            } else {
                state.carry.push(row);
            }
        }
        state.buf.truncate(write);
        if state.buf.is_empty() {
            std::mem::swap(&mut state.buf, &mut state.carry);
            return Ok(());
        }
    }

    state.buf.par_sort_unstable_by_key(|r| (r.id, r.key));
    state.preds.clear();
    state.preds.reserve(state.buf.len());
    state.groups.clear();
    let mut i = 0usize;
    while i < state.buf.len() {
        let id = state.buf[i].id;
        let start = state.preds.len();
        let mut prev_key: Option<PackedFragKey> = None;
        while i < state.buf.len() && state.buf[i].id == id {
            let r = state.buf[i];
            if prev_key == Some(r.key) {
                bail!(
                    "{who} worker returned fragment {}{} charge {} of id {} more than once",
                    r.key.ion_str(),
                    r.key.ordinal(),
                    r.key.charge(),
                    r.id
                );
            }
            prev_key = Some(r.key);
            state.preds.push(FragPred {
                key: r.key,
                intensity: r.intensity,
            });
            i += 1;
        }
        let slot = req.slot(id).expect("validated id");
        state.dispatched.set(slot);
        state.covered += 1;
        state.groups.push((id, start..state.preds.len()));
    }
    on_chunk(&state.groups, &state.preds)?;
    state.preds.clear();
    state.groups.clear();
    state.buf.clear();
    if !all_ready {
        std::mem::swap(&mut state.buf, &mut state.carry);
    }
    Ok(())
}

fn stream_fragment_intensities_with_limit(
    out_path: &str,
    req: &RequestedIds,
    who: &str,
    max_buf_rows: usize,
    mut on_chunk: impl FnMut(&[(u32, Range<usize>)], &[FragPred]) -> Result<()>,
) -> Result<usize> {
    let t = TableFile::open(out_path)?;
    let has_fch = t.has_column("frag_charge");
    let cols: &[&str] = if has_fch {
        &["id", "ion_type", "ordinal", "intensity", "frag_charge"]
    } else {
        &["id", "ion_type", "ordinal", "intensity"]
    };
    if t.nrows == 0 {
        let reader = t.batches_dict(Some(cols), STREAM_FRAG_BATCH_ROWS, &["ion_type"])?;
        for b in reader {
            let _ = b?;
        }
        return Ok(0);
    }

    let rg_stats = t.row_group_stats("id")?;
    let rg_parts = t.row_group_parts()?;
    let num_rgs = rg_parts.len();
    let max_buf = max_buf_rows.max(1);

    let mut suffix_min = vec![0u64; num_rgs + 1];
    suffix_min[num_rgs] = u64::from(u32::MAX) + 1;
    for g in (0..num_rgs).rev() {
        suffix_min[g] = stat_u32(rg_stats.get(g).and_then(|s| s.min))
            .map_or(0, |m| suffix_min[g + 1].min(u64::from(m)));
    }

    let watermark_viable = if rg_parts.is_empty() {
        false
    } else if t.nrows <= max_buf {
        true
    } else if rg_parts.len() != rg_stats.len() {
        false
    } else {
        let mut viable = true;
        let mut sim_rows = 0usize;
        for (g, stat) in rg_stats.iter().enumerate() {
            sim_rows = sim_rows.saturating_add(stat.rows);
            if sim_rows > max_buf {
                viable = false;
                break;
            }
            let flush_clear = g + 1 == num_rgs
                || stat_u32(stat.max)
                    .map(u64::from)
                    .is_some_and(|cm| cm < suffix_min[g + 1]);
            if flush_clear {
                sim_rows = 0;
            }
        }
        viable
    };

    let n_slots = req.num_slots();
    let mut state = StreamFragState::new(n_slots);

    if watermark_viable {
        let active_range = 0..n_slots;
        let mut row_offset = 0usize;
        for (g, part) in rg_parts.iter().enumerate() {
            let reader = part.batches_dict(Some(cols), STREAM_FRAG_BATCH_ROWS, &["ion_type"])?;
            for b in reader {
                let batch = b?;
                decode_frag_batch(
                    &batch,
                    out_path,
                    has_fch,
                    row_offset,
                    req,
                    who,
                    &active_range,
                    &mut state,
                )?;
                row_offset += batch.num_rows();
            }
            let next_min = suffix_min[g + 1];
            let cur_max = rg_stats.get(g).and_then(|s| stat_u32(s.max)).map(u64::from);
            if g + 1 == num_rgs {
                flush_ready_rows(u64::from(u32::MAX) + 1, req, who, &mut state, &mut on_chunk)?;
            } else if next_min > 0 && cur_max.is_some_and(|cm| cm <= next_min) {
                flush_ready_rows(next_min, req, who, &mut state, &mut on_chunk)?;
            }
        }
    } else {
        // Bounded multi-pass slot-range partition fallback for globally shuffled or stats-less
        // Parquet files exceeding `max_buf_rows`.
        let n_passes = if n_slots == 0 {
            1
        } else {
            t.nrows.div_ceil(max_buf).max(2).min(n_slots)
        };
        let is_dense = matches!(req, RequestedIds::Dense(_));
        for pass in 0..n_passes {
            let pass_start = if n_slots == 0 {
                0
            } else {
                pass * n_slots / n_passes
            };
            let pass_end = if n_slots == 0 {
                0
            } else {
                (pass + 1) * n_slots / n_passes
            };
            if pass > 0 && pass_start >= pass_end {
                continue;
            }
            let active_range = pass_start..pass_end;
            let mut row_offset = 0usize;
            for (g, part) in rg_parts.iter().enumerate() {
                let rg_rows = rg_stats.get(g).map_or(0, |s| s.rows);
                if pass > 0 && is_dense {
                    if let (Some(lo), Some(hi)) = (
                        rg_stats.get(g).and_then(|s| stat_u32(s.min)).map(u64::from),
                        rg_stats.get(g).and_then(|s| stat_u32(s.max)).map(u64::from),
                    ) {
                        if hi < pass_start as u64 || lo >= pass_end as u64 {
                            row_offset += rg_rows;
                            continue;
                        }
                    }
                }
                let reader =
                    part.batches_dict(Some(cols), STREAM_FRAG_BATCH_ROWS, &["ion_type"])?;
                for b in reader {
                    let batch = b?;
                    decode_frag_batch(
                        &batch,
                        out_path,
                        has_fch,
                        row_offset,
                        req,
                        who,
                        &active_range,
                        &mut state,
                    )?;
                    row_offset += batch.num_rows();
                }
            }
            flush_ready_rows(u64::from(u32::MAX) + 1, req, who, &mut state, &mut on_chunk)?;
        }
    }

    Ok(state.covered)
}

fn stream_fragment_intensities_impl(
    out_path: &str,
    req: &RequestedIds,
    who: &str,
    on_chunk: impl FnMut(&[(u32, Range<usize>)], &[FragPred]) -> Result<()>,
) -> Result<usize> {
    stream_fragment_intensities_with_limit(out_path, req, who, STREAM_FRAG_MAX_BUF_ROWS, on_chunk)
}

/// Read the five-column fragment-intensity table both workers write into a compact CSR.
///
/// Shared rather than copied, so a predictor added later cannot arrive with its own
/// slightly different idea of the contract. `who` names the worker in the errors.
fn read_fragment_intensities(
    out_path: &str,
    ids: &[u32],
    who: &str,
) -> Result<FragmentIntensityCsr> {
    let req = RequestedIds::from_slice(ids);
    let mut spans = vec![(0usize, 0u32); req.num_slots()];
    let mut entries: Vec<FragPred> = Vec::new();
    let covered = stream_fragment_intensities_impl(out_path, &req, who, |groups, preds| {
        for &(id, ref range) in groups {
            let slot = req.slot(id).expect("validated id");
            let start = entries.len();
            let len = u32::try_from(range.len()).map_err(|_| {
                anyhow::anyhow!(
                    "{who} worker returned {} fragments for id {id}; exceeds u32::MAX",
                    range.len()
                )
            })?;
            entries.extend_from_slice(&preds[range.clone()]);
            spans[slot] = (start, len);
        }
        Ok(())
    })?;
    Ok(FragmentIntensityCsr {
        lookup: req,
        spans,
        entries,
        covered,
    })
}

/// AlphaPeptDeep fragment intensities: the same contract as [`run_ms2pip`], a different
/// model behind it.
///
/// Positional contract: `peptdeep_worker.py <in> <out> <model> <nce> <instrument>
/// <processes>`. The device is chosen by `MUMDIA_PEPTDEEP_DEVICE` (auto|cuda|cpu) in the
/// worker, matching `MUMDIA_NN_DEVICE` in the rescorer rather than adding a second
/// convention; the worker prints the device it actually got, because on a whole-proteome
/// library the difference is an order of magnitude and a CPU-only torch looks the same
/// from outside.
#[allow(clippy::too_many_arguments)]
pub fn run_peptdeep(
    python: &str,
    script: &str,
    workdir: &str,
    ids: &[u32],
    peptidoforms: &[String],
    charges: &[i32],
    model: &str,
    nce: f64,
    instrument: &str,
) -> Result<FragmentIntensityMap> {
    let (inp, outp) = fragment_request(workdir, "peptdeep", ids, peptidoforms, charges, None)?;
    exec_peptdeep_to_file(
        python,
        script,
        &inp,
        &outp,
        model,
        nce,
        instrument,
        ids.len(),
    )?;
    let map = read_fragment_intensities(&outp, ids, "AlphaPeptDeep")?;
    remove_sidecar_files(&[&inp, &outp], keep_handoff());
    Ok(map)
}

/// Installed version of a Python distribution as the interpreter reports it
/// (`crate::python::module_version`, read from package metadata so the probe does not
/// import the package). None when the interpreter cannot be run or the distribution is
/// not installed.
pub fn module_version(python: &str, module: &str) -> Option<String> {
    crate::python::module_version(std::path::Path::new(python), module)
}

/// Refuse a DeepLC interpreter older than `MIN_DEEPLC_VERSION`. The default
/// retention-time workflow calibrates base-model predictions per run without a
/// fine-tune, and that rests on the base model not memorising its anchors, which
/// 4.0.0a2 did (docs/08 section 4b). Both worker scripts repeat the check, but
/// failing here is cheaper than failing after the input table has been written.
pub fn require_deeplc_version(python: &str) -> Result<String> {
    require_version(python, "deeplc", mumdia_core::constants::MIN_DEEPLC_VERSION)
}

/// Refuse an interpreter whose `module` is older than `floor`, and return the version it
/// reports. The one check behind every sidecar version floor (`Role::version_floor`):
/// discovery and `doctor` judge with the same `python::judge_version`.
pub fn require_version(python: &str, module: &str, floor: (u32, u32, u32)) -> Result<String> {
    use crate::python::{fmt_version, judge_version, FloorCheck};
    let want = fmt_version(floor);
    match judge_version(module_version(python, module), floor) {
        FloorCheck::Met(v) => Ok(v),
        FloorCheck::TooOld(v) => bail!(
            "{module} {v} at {python} is older than the required {want}; \
             upgrade with `pip install '{module}>={want}'`"
        ),
        FloorCheck::Unknown => bail!(
            "cannot determine the {module} version through {python} \
             (is {module} >= {want} installed there?)"
        ),
    }
}

/// `deeplc-<version>-<suffix>` when the interpreter answers, `deeplc-<suffix>` when there
/// is none to ask: the manifest's RT identity should say which DeepLC release produced the
/// library, not only the recipe (docs/30, model identity).
pub fn deeplc_identity(python: Option<&str>, suffix: &str) -> String {
    model_identity(python, "deeplc", suffix)
}

/// `<module>-<version>-<suffix>` when the interpreter answers, `<module>-<suffix>` when there
/// is none to ask: the identity a library or a manifest records for a sidecar model, naming
/// the installed release as well as the recipe.
pub fn model_identity(python: Option<&str>, module: &str, suffix: &str) -> String {
    match python.and_then(|py| module_version(py, module)) {
        Some(v) => format!("{module}-{v}-{suffix}"),
        None => format!("{module}-{suffix}"),
    }
}

/// Read the `<lib_out>.summary.json` the fine-tune worker writes beside a rewritten
/// library and warn when rows kept their imported iRT, so a mixed RT source is visible
/// in the log rather than only in the file (docs/30 R6).
fn warn_on_retained_imported(lib_out: &str) {
    let path = format!("{lib_out}.summary.json");
    let Ok(v) = mumdia_io::json::read_json::<serde_json::Value>(&path) else {
        return;
    };
    let n = |k: &str| v.get(k).and_then(|x| x.as_u64()).unwrap_or(0);
    let retained = n("retained_imported");
    if retained > 0 {
        warn!(
            rows = n("rows"),
            repredicted = n("repredicted"),
            retained_imported = retained,
            retained_non_standard = n("retained_non_standard"),
            retained_no_prediction = n("retained_no_prediction"),
            summary = %path,
            "sidecar: the rewritten library keeps the imported iRT on some rows, so its RT \
             source is mixed; see the summary for the counts"
        );
    }
}

/// Refuse a calibrated library that kept any row's input iRT, when that input was the
/// native placeholder a deferred FASTA build wrote (`predict_frag.defer_deeplc_to_multihead`):
/// such a row would keep an iRT from another model, on another scale, where the default
/// build would have had DeepLC's. Reads `<lib_out>.summary.json`.
pub fn require_every_row_repredicted(lib_out: &str) -> Result<()> {
    let path = format!("{lib_out}.summary.json");
    let v: serde_json::Value = mumdia_io::json::read_json(&path)
        .with_context(|| format!("reading {path} to check the deferred DeepLC pass"))?;
    let n = |k: &str| v.get(k).and_then(|x| x.as_u64());
    let retained = n("retained_imported")
        .ok_or_else(|| anyhow::anyhow!("{path} does not report retained_imported"))?;
    if retained > 0 {
        bail!(
            "the multi-head calibration kept the input iRT of {retained} of {} library rows \
             ({} with non-standard residues, {} without a finite prediction), and under \
             predict_frag.defer_deeplc_to_multihead that input is the native model's \
             placeholder, not a DeepLC prediction. Set predict_frag.defer_deeplc_to_multihead \
             = false to predict the library with DeepLC first; {path} has the counts",
            n("rows").unwrap_or(0),
            n("retained_non_standard").unwrap_or(0),
            n("retained_no_prediction").unwrap_or(0),
        );
    }
    info!(
        rows = n("rows").unwrap_or(0),
        library = lib_out,
        "sidecar: the multi-head calibration re-predicted every library row, so the deferred \
         DeepLC pass was not needed"
    );
    Ok(())
}

/// A DeepLC sidecar call whose chunked request Parquet is already on disk.
pub struct PreparedDeeplcCall {
    python: String,
    script: String,
    inp: String,
    outp: String,
    n_requested: usize,
}

impl PreparedDeeplcCall {
    pub fn exec(self) -> Result<DenseScalars<f32>> {
        exec_deeplc_to_file(
            &self.python,
            &self.script,
            &self.inp,
            &self.outp,
            self.n_requested,
        )?;
        let out = read_id_scalars_dense::<f32>(
            &self.outp,
            self.n_requested,
            "DeepLC",
            "peptidoforms",
            "predicted_rt",
            false,
        )?;
        remove_sidecar_files(&[&self.inp, &self.outp], keep_handoff());
        Ok(out)
    }
}

fn write_deeplc_request_chunked<'a>(
    workdir: &str,
    nrows: usize,
    mut id_at: impl FnMut(usize) -> u32,
    mut pep_at: impl FnMut(usize) -> &'a str,
) -> Result<(String, String)> {
    std::fs::create_dir_all(workdir).ok();
    let call = request_tag();
    let inp = format!("{workdir}/deeplc_in_{call}.parquet");
    let outp = format!("{workdir}/deeplc_out_{call}.parquet");
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::UInt32, false),
        Field::new("peptidoform", DataType::Utf8, false),
    ]));
    let mut w = BatchWriter::new(&inp, schema.clone())?;
    let mut written = 0usize;
    loop {
        let k = (nrows - written).min(WRITE_TABLE_CHUNK_ROWS);
        let end = written + k;
        let mut ids_c = Vec::with_capacity(k);
        let mut pep_builder = StringBuilder::with_capacity(k, k.saturating_mul(24));
        let mut utf8_bytes = 0usize;
        for i in written..end {
            ids_c.push(id_at(i));
            push_pep_checked(&mut pep_builder, &mut utf8_bytes, pep_at(i), &inp)?;
        }
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(UInt32Array::from(ids_c)),
                Arc::new(pep_builder.finish()),
            ],
        )
        .with_context(|| format!("building request batch for {inp}"))?;
        w.write(&batch)?;
        written = end;
        if written >= nrows {
            break;
        }
    }
    w.close()?;
    Ok((inp, outp))
}

/// Write a DeepLC request table in `WRITE_TABLE_CHUNK_ROWS` chunks without cloning all
/// peptidoforms into one contiguous `Vec<String>`.
pub fn prepare_deeplc_call<'a>(
    python: &str,
    script: &str,
    workdir: &str,
    nrows: usize,
    pep_at: impl FnMut(usize) -> &'a str,
) -> Result<PreparedDeeplcCall> {
    require_deeplc_version(python)?;
    let (inp, outp) = write_deeplc_request_chunked(workdir, nrows, |i| i as u32, pep_at)?;
    Ok(PreparedDeeplcCall {
        python: python.to_string(),
        script: script.to_string(),
        inp,
        outp,
        n_requested: nrows,
    })
}

fn exec_deeplc_to_file(
    python: &str,
    script: &str,
    inp: &str,
    outp: &str,
    n_requested: usize,
) -> Result<()> {
    // The worker sizes torch's CPU pool from this, capped at the physical cores available
    // to it (`MUMDIA_DEEPLC_THREAD_CAP`). Without it torch took its own default, which
    // ignored the engine's `--threads` (docs/13, "DeepLC thread cap").
    let threads = rayon::current_num_threads().max(1).to_string();
    info!(n = n_requested, threads = %threads, "sidecar: running DeepLC");
    run_worker(
        python,
        script,
        &[inp, outp, &threads],
        WorkerThreadEnv::PinnedSingle,
    )
    .context("DeepLC worker failed")
}

/// DeepLC: predict retention time per peptidoform. Returns `id -> predicted_rt`.
pub fn run_deeplc(
    python: &str,
    script: &str,
    workdir: &str,
    ids: &[u32],
    peptidoforms: &[String],
) -> Result<HashMap<u32, f32>> {
    require_deeplc_version(python)?;
    let (inp, outp) =
        write_deeplc_request_chunked(workdir, ids.len(), |i| ids[i], |i| peptidoforms[i].as_str())?;
    exec_deeplc_to_file(python, script, &inp, &outp, ids.len())?;
    let map = read_id_scalars(&outp, ids, "DeepLC", "peptidoforms", "predicted_rt", false)?;
    remove_sidecar_files(&[&inp, &outp], keep_handoff());
    Ok(map)
}

/// An IM2Deep sidecar call whose chunked request Parquet is already on disk.
pub struct PreparedIm2deepCall {
    python: String,
    script: String,
    inp: String,
    outp: String,
    n_requested: usize,
}

impl PreparedIm2deepCall {
    pub fn exec(self) -> Result<DenseScalars<f64>> {
        exec_im2deep_to_file(
            &self.python,
            &self.script,
            &self.inp,
            &self.outp,
            self.n_requested,
        )?;
        let out = read_id_scalars_dense::<f64>(
            &self.outp,
            self.n_requested,
            "IM2Deep",
            "precursors",
            "predicted_im",
            true,
        )?;
        remove_sidecar_files(&[&self.inp, &self.outp], keep_handoff());
        Ok(out)
    }
}

/// Write an IM2Deep request table in `WRITE_TABLE_CHUNK_ROWS` chunks without cloning all
/// peptidoforms into one contiguous `Vec<String>`.
pub fn prepare_im2deep_call<'a>(
    python: &str,
    script: &str,
    workdir: &str,
    nrows: usize,
    pep_at: impl FnMut(usize) -> &'a str,
    charge_at: impl FnMut(usize) -> i32,
    mut mz_at: impl FnMut(usize) -> f64,
) -> Result<PreparedIm2deepCall> {
    require_version(
        python,
        "im2deep",
        mumdia_core::constants::MIN_IM2DEEP_VERSION,
    )?;
    let (inp, outp) = write_fragment_request_chunked(
        workdir,
        "im2deep",
        nrows,
        |i| i as u32,
        pep_at,
        charge_at,
        Some(("precursor_mz", &mut mz_at)),
    )?;
    Ok(PreparedIm2deepCall {
        python: python.to_string(),
        script: script.to_string(),
        inp,
        outp,
        n_requested: nrows,
    })
}

fn exec_im2deep_to_file(
    python: &str,
    script: &str,
    inp: &str,
    outp: &str,
    n_requested: usize,
) -> Result<()> {
    // The worker caps torch's CPU pool at the physical cores available to it
    // (`MUMDIA_IM2DEEP_THREAD_CAP`), as the DeepLC workers do.
    let threads = rayon::current_num_threads().max(1).to_string();
    info!(n = n_requested, threads = %threads, "sidecar: running IM2Deep");
    run_worker(
        python,
        script,
        &[inp, outp, &threads],
        WorkerThreadEnv::PinnedSingle,
    )
    .context("IM2Deep worker failed")
}

/// IM2Deep: one predicted 1/K0 (V s cm^-2) per (peptidoform, charge), from the worker's
/// CCS converted at the given precursor m/z. Returns `id -> predicted_im`. Positional
/// contract: `im2deep_worker.py <in.parquet> <out.parquet> <threads>`; the request is the
/// fragment workers' `id, peptidoform, charge` table plus `precursor_mz`.
pub fn run_im2deep(
    python: &str,
    script: &str,
    workdir: &str,
    ids: &[u32],
    peptidoforms: &[String],
    charges: &[i32],
    precursor_mz: &[f64],
) -> Result<HashMap<u32, f64>> {
    require_version(
        python,
        "im2deep",
        mumdia_core::constants::MIN_IM2DEEP_VERSION,
    )?;
    let (inp, outp) = fragment_request(
        workdir,
        "im2deep",
        ids,
        peptidoforms,
        charges,
        Some(("precursor_mz", precursor_mz)),
    )?;
    exec_im2deep_to_file(python, script, &inp, &outp, ids.len())?;
    let map = read_id_scalars(&outp, ids, "IM2Deep", "precursors", "predicted_im", true)?;
    remove_sidecar_files(&[&inp, &outp], keep_handoff());
    Ok(map)
}

/// DeepLC multitask fine-tune: adapt the RT model to this run's confident seed
/// PSMs and rewrite the supplied library's `predicted_irt`. Positional contract:
/// `deeplc_finetune.py <lib_in> <seed> <lib_out>`.
///
/// Training keeps the worker's bounded pool (`--threads`, default 8: the documented
/// OpenMP crash was the backward pass). The whole-library prediction after it is
/// forward-only and gets `threads` (`--predict-threads`), which the worker caps at the
/// physical cores available to it; before, it ran on the 8 training threads. On a host
/// with more than 8 physical cores that moves the output in the last bits whether or not
/// the cap binds, and `DEEPLC_FT_THREADS` now bounds training only (docs/13, "DeepLC
/// thread cap").
#[allow(clippy::too_many_arguments)]
pub fn run_deeplc_finetune(
    python: &str,
    script: &str,
    lib_in: &str,
    seed: &str,
    lib_out: &str,
    epochs: usize,
    patience: usize,
    q_train: f64,
    batch: usize,
    window_holdout_frac: f64,
    rng_seed: u64,
    threads: usize,
    shards: usize,
) -> Result<()> {
    require_deeplc_version(python)?;
    info!(
        lib_in,
        seed,
        lib_out,
        epochs,
        patience,
        q_train,
        batch,
        window_holdout_frac,
        rng_seed,
        threads,
        shards,
        "sidecar: running DeepLC multitask fine-tune"
    );
    let ep = epochs.to_string();
    let pa = patience.to_string();
    let qt = q_train.to_string();
    let ba = batch.to_string();
    let hf = window_holdout_frac.to_string();
    // Seed the fine-tune. Unseeded, the draw varies enough to change results: the
    // held-out RT window p95 moved 150-211 s across two draws of one benchmark arm,
    // worth about 2 percent of peptides, which made single-run comparisons of
    // window sizing or library variants unreadable. Kernel-level nondeterminism
    // remains, so this narrows the variance rather than removing it
    // (docs/14_build_test_deploy_gotchas.md).
    let rs = rng_seed.to_string();
    let pt = threads.max(1).to_string();
    let mut args = vec![
        lib_in,
        seed,
        lib_out,
        "--epochs",
        &ep,
        "--patience",
        &pa,
        "--q-train",
        &qt,
        "--batch",
        &ba,
        "--window-holdout-frac",
        &hf,
        "--seed",
        &rs,
        "--predict-threads",
        &pt,
    ];
    let sh = shards.to_string();
    push_shards(&mut args, shards, &sh);
    run_worker(python, script, &args, WorkerThreadEnv::PinnedSingle)
        .context("DeepLC fine-tune failed")?;
    warn_on_retained_imported(lib_out);
    Ok(())
}

/// Multi-head calibration of the library's `predicted_irt` against this run's anchors.
///
/// The fine-tune worker in its third mode: same positional contract, same reference
/// (the confident seed PSMs), but instead of transfer-learning it fits DeepLC 4.6.0's
/// `LatentIRLSCalibration` over the base model's shared trunk projection and writes the
/// calibrated retention times into the library. `search_anchors` says that `seed` holds the
/// anchors of a bootstrap search: those have few misidentifications, and the worker then
/// fits `MultiHeadRidgeCalibration` over `n_heads` heads (`--calibration ridge`). See
/// `RtImTrainConfig::multihead_calibration` for why one head plus a monotone curve is not
/// the same thing. Positional contract:
/// `deeplc_finetune.py <lib_in> <seed> <lib_out> --multihead <n_heads>`. `threads` sizes
/// both torch pools, and the worker caps it at the physical cores available to it.
/// `shards` is `rt_im_train.deeplc_predict_shards`.
#[allow(clippy::too_many_arguments)]
pub fn run_deeplc_multihead(
    python: &str,
    script: &str,
    lib_in: &str,
    seed: &str,
    lib_out: &str,
    n_heads: usize,
    search_anchors: bool,
    q_train: f64,
    window_holdout_frac: f64,
    threads: usize,
    shards: usize,
    projection_cache: Option<&crate::cache::CacheDir>,
) -> Result<()> {
    require_deeplc_version(python)?;
    info!(
        lib_in,
        seed,
        lib_out,
        n_heads,
        search_anchors,
        q_train,
        threads,
        shards,
        "sidecar: calibrating DeepLC over multiple heads"
    );
    let nh = n_heads.to_string();
    let qt = q_train.to_string();
    let hf = window_holdout_frac.to_string();
    let th = threads.max(1).to_string();
    let mut args = vec![
        lib_in,
        seed,
        lib_out,
        "--multihead",
        &nh,
        "--q-train",
        &qt,
        "--window-holdout-frac",
        &hf,
        "--threads",
        &th,
        "--predict-threads",
        &th,
    ];
    if search_anchors {
        args.extend_from_slice(&["--calibration", "ridge"]);
    }
    let sh = shards.to_string();
    push_shards(&mut args, shards, &sh);
    push_projection_cache(&mut args, projection_cache);
    run_worker(python, script, &args, WorkerThreadEnv::PinnedSingle)
        .context("DeepLC multi-head calibration failed")?;
    warn_on_retained_imported(lib_out);
    Ok(())
}

/// DeepLC base-model re-prediction of an imported library's `predicted_irt`: the
/// fine-tune worker with `--no-finetune`, so the table rewrite (targets predicted on their
/// peptidoform, decoys on the DECOY_-stripped sequence, rows with non-standard residues
/// keeping the imported value) is the one the fine-tune path uses. Positional contract:
/// `deeplc_finetune.py <lib_in> - <lib_out> --no-finetune`. Prediction is forward-only,
/// so it asks for the engine's full thread count rather than the fine-tune's bounded pool,
/// and the worker caps that at the physical cores available to it: past them a second
/// hyperthread on a busy core slows every OpenMP-parallel op (the multi-head step took
/// 10:41 at 96 threads and 18:09 at 128 on a 64-core host).
pub fn run_deeplc_repredict(
    python: &str,
    script: &str,
    lib_in: &str,
    lib_out: &str,
    threads: usize,
    shards: usize,
    projection_cache: Option<&crate::cache::CacheDir>,
) -> Result<()> {
    require_deeplc_version(python)?;
    info!(
        lib_in,
        lib_out,
        threads,
        shards,
        "sidecar: re-predicting the library iRT with the DeepLC base model"
    );
    let th = threads.max(1).to_string();
    let mut args = vec![
        lib_in,
        "-",
        lib_out,
        "--no-finetune",
        "--threads",
        &th,
        "--predict-threads",
        &th,
    ];
    let sh = shards.to_string();
    push_shards(&mut args, shards, &sh);
    push_projection_cache(&mut args, projection_cache);
    run_worker(python, script, &args, WorkerThreadEnv::PinnedSingle)
        .context("DeepLC library re-prediction failed")?;
    warn_on_retained_imported(lib_out);
    Ok(())
}

/// What a band-list DeepLC call ([`run_deeplc_bands`]) does to every band.
pub enum BandAdaptation<'a> {
    /// The multi-head calibration against `seed`, fitted once for all the bands.
    Multihead {
        seed: &'a str,
        n_heads: usize,
        q_train: f64,
        window_holdout_frac: f64,
    },
    /// The base-model re-prediction.
    Repredict,
}

/// One DeepLC worker for all the bands of a grouped run (`groups.rt_adaptation =
/// once_per_run`): `deeplc_finetune.py - <seed|-> - --bands <tsv>`, where `tsv` lists
/// `lib_in<TAB>lib_out` per band. The worker fits the calibration once, predicts the union
/// of the bands' unique sequences once, and writes each `lib_out` with the rewrite a
/// single-table call applies, each with its own `<lib_out>.summary.json`. `threads` and
/// `shards` mean what they mean for [`run_deeplc_multihead`].
#[allow(clippy::too_many_arguments)]
pub fn run_deeplc_bands(
    python: &str,
    script: &str,
    pairs: &[(String, String)],
    tsv: &str,
    mode: BandAdaptation,
    threads: usize,
    shards: usize,
    projection_cache: Option<&crate::cache::CacheDir>,
) -> Result<()> {
    require_deeplc_version(python)?;
    if pairs.is_empty() {
        bail!("no band to adapt");
    }
    let mut body = String::new();
    for (lib_in, lib_out) in pairs {
        if lib_in.contains(['\t', '\n', '\r']) || lib_out.contains(['\t', '\n', '\r']) {
            bail!("a band path contains a tab or a line break: {lib_in} -> {lib_out}");
        }
        body.push_str(lib_in);
        body.push('\t');
        body.push_str(lib_out);
        body.push('\n');
    }
    std::fs::write(tsv, body).with_context(|| format!("writing the band list {tsv}"))?;
    let th = threads.max(1).to_string();
    let sh = shards.to_string();
    let (nh, qt, hf);
    let mut args: Vec<&str> = Vec::new();
    match mode {
        BandAdaptation::Multihead {
            seed,
            n_heads,
            q_train,
            window_holdout_frac,
        } => {
            nh = n_heads.to_string();
            qt = q_train.to_string();
            hf = window_holdout_frac.to_string();
            info!(
                bands = pairs.len(),
                seed,
                n_heads,
                q_train,
                threads,
                shards,
                "sidecar: calibrating DeepLC over multiple heads once for every band"
            );
            args.extend_from_slice(&[
                "-",
                seed,
                "-",
                "--bands",
                tsv,
                "--multihead",
                &nh,
                "--q-train",
                &qt,
                "--window-holdout-frac",
                &hf,
            ]);
        }
        BandAdaptation::Repredict => {
            info!(
                bands = pairs.len(),
                threads,
                shards,
                "sidecar: re-predicting the band libraries' iRT with the DeepLC base model \
                 in one pass"
            );
            args.extend_from_slice(&["-", "-", "-", "--bands", tsv, "--no-finetune"]);
        }
    }
    args.extend_from_slice(&["--threads", &th, "--predict-threads", &th]);
    push_shards(&mut args, shards, &sh);
    push_projection_cache(&mut args, projection_cache);
    run_worker(python, script, &args, WorkerThreadEnv::PinnedSingle)
        .context("DeepLC band adaptation failed")?;
    for (_, lib_out) in pairs {
        if !std::path::Path::new(lib_out).exists() {
            bail!("the DeepLC band worker exited 0 but wrote no {lib_out}");
        }
        warn_on_retained_imported(lib_out);
    }
    Ok(())
}

/// Append `--projection-cache <dir>` (`rt_im_train.deeplc_projection_cache`), and
/// `--projection-cache-default` when the directory is the engine's default (`"auto"`,
/// `crate::cache`): the worker then reports in a plain line, not a warning, that a DeepLC
/// older than 4.5.0 cannot use it, since the default asks for the cache only where it is
/// available. Nothing when the cache is off.
fn push_projection_cache<'a>(args: &mut Vec<&'a str>, dir: Option<&'a crate::cache::CacheDir>) {
    let Some(dir) = dir else {
        return;
    };
    let Some(path) = dir.path.to_str() else {
        warn!(
            dir = %dir.path.display(),
            "rt_im_train.deeplc_projection_cache: the directory is not valid UTF-8; predicting \
             without the projection cache"
        );
        return;
    };
    args.push("--projection-cache");
    args.push(path);
    if dir.auto {
        args.push("--projection-cache-default");
    }
}

/// Append `--shards <n>` for a sharded whole-library prediction
/// (`rt_im_train.deeplc_predict_shards`). `1`, one process, passes nothing, so that argument
/// list is the one an older `deeplc_finetune.py` accepts; the default `0` (automatic) passes
/// `--shards 0` and the worker picks the count.
fn push_shards<'a>(args: &mut Vec<&'a str>, shards: usize, rendered: &'a str) {
    if shards != 1 {
        args.push("--shards");
        args.push(rendered);
    }
}

/// BLAS / OpenMP thread-pool environment policy injected into every spawned Python worker,
/// overriding any `OMP_NUM_THREADS=N` exported by `main.rs::apply_threads` so multi-process
/// pools never multiply `P * N` threads and OpenBLAS GNU-OpenMP never collides with PyTorch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WorkerThreadEnv {
    /// Pin OMP, MKL, OpenBLAS, vecLib and NumExpr all to 1 thread.
    /// Used for:
    /// - Multi-process pools (`ms2pip_worker.py`, `peptdeep_worker.py` with `procs > 1`)
    /// - Workers that explicitly size PyTorch via `torch.set_num_threads(cli_arg)` after
    ///   importing numpy/torch (`deeplc_worker.py`, `im2deep_worker.py`, `deeplc_finetune.py`,
    ///   matching `deeplc_finetune.py:48-51`).
    PinnedSingle,
    /// Single-process PyTorch worker that also receives OMP/MKL env vars for CPU intra-op
    /// threads (`peptdeep_worker.py` when `procs == 1`, alongside its own
    /// `_configure_torch_threads` / `torch.set_num_threads` call), while keeping
    /// OpenBLAS/vecLib/NumExpr pinned to 1.
    SingleProcessTorch(usize),
}

fn apply_worker_env(cmd: &mut Command, threading: WorkerThreadEnv) {
    cmd.env("PYTHONUTF8", "1").env("PYTHONIOENCODING", "utf-8");
    match threading {
        WorkerThreadEnv::PinnedSingle => {
            cmd.env("OMP_NUM_THREADS", "1")
                .env("MKL_NUM_THREADS", "1")
                .env("OPENBLAS_NUM_THREADS", "1")
                .env("VECLIB_MAXIMUM_THREADS", "1")
                .env("NUMEXPR_NUM_THREADS", "1");
        }
        WorkerThreadEnv::SingleProcessTorch(threads) => {
            let t = threads.max(1).to_string();
            cmd.env("OMP_NUM_THREADS", &t)
                .env("MKL_NUM_THREADS", &t)
                .env("OPENBLAS_NUM_THREADS", "1")
                .env("VECLIB_MAXIMUM_THREADS", "1")
                .env("NUMEXPR_NUM_THREADS", "1");
        }
    }
}

/// Invoke a Python worker: `python script arg...`, with UTF-8 I/O and explicit
/// BLAS/OpenMP thread-pool caps for every worker. On Windows a worker whose output is
/// piped (the desktop) writes the ANSI code page otherwise, and fails on a printed path
/// that code page cannot encode; DeepLC/Keras crashed on the cp1252 console the same way.
fn run_worker(python: &str, script: &str, args: &[&str], threading: WorkerThreadEnv) -> Result<()> {
    let mut cmd = Command::new(python);
    cmd.arg(script);
    for a in args {
        cmd.arg(a);
    }
    apply_worker_env(&mut cmd, threading);
    // No worker reads its input, and one that tried (a library asking a question, a
    // debugger prompt) would wait on the terminal of a run nobody is watching.
    cmd.stdin(std::process::Stdio::null());
    // Output is INHERITED, not captured, on purpose: the NN rescorer prints
    // per-iteration progress across hours and a user watching a run needs to see
    // it live. The cost is that on failure the worker's traceback has already
    // scrolled past, so the error has to say enough to act on: which interpreter,
    // which script, and with what arguments. It previously said only
    // "exited with status", which named neither the environment nor the call.
    let status = cmd
        .status()
        .with_context(|| format!("spawning {python} {script}"))?;
    if !status.success() {
        let argv = args
            .iter()
            .map(|a| {
                if a.contains(' ') {
                    format!("\"{a}\"")
                } else {
                    (*a).to_string()
                }
            })
            .collect::<Vec<_>>()
            .join(" ");
        let diagnosis = failure_diagnosis(python, script);
        bail!(
            "sidecar worker failed: {script} exited with {status}.\n\
             interpreter: {python}\n\
             command: {python} {script} {argv}\n\
             The worker's own output, including any Python traceback, is above this \
             error. Reproduce it by running that command directly. \
             `mumdia doctor --config <config>` checks the environment.{diagnosis}"
        );
    }
    Ok(())
}

/// The torch-backed modules a worker imports first, which a failed run re-imports to
/// explain itself. Empty for a worker that never loads torch.
fn torch_modules_of(script: &str) -> &'static [&'static str] {
    let name = std::path::Path::new(script)
        .file_name()
        .map(|n| n.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    if name.starts_with("deeplc") {
        &["deeplc", "torch"]
    } else if name.starts_with("im2deep") {
        &["im2deep", "torch"]
    } else if name.starts_with("peptdeep") {
        &["peptdeep", "torch"]
    } else if name.starts_with("nn_rescore") {
        &["torch"]
    } else {
        &[]
    }
}

/// What to add to the error of a failed torch-backed worker: the result of a real import
/// of what it imports, and the fix when that names one (`python::load_failure_hint`).
/// Empty when the imports load, so the error is unchanged for every other failure.
///
/// Worker output is inherited rather than captured (see `run_worker`), so the engine
/// never holds the worker's traceback; a fresh import in the same interpreter reproduces
/// a load failure deterministically and costs a few seconds only on a path that has
/// already failed. This is what reaches a user who never runs `doctor`: a torch whose
/// DLLs cannot initialise on Windows otherwise ends a search minutes in with an
/// `OSError: [WinError 1114]` and no hint that the Visual C++ runtime is the cause.
pub fn failure_diagnosis(python: &str, script: &str) -> String {
    let modules = torch_modules_of(script);
    if modules.is_empty() {
        return String::new();
    }
    let probed = crate::python::import_probe(
        std::path::Path::new(python),
        modules,
        crate::python::FAILURE_PROBE_TIMEOUT,
    );
    describe_failure_probe(probed.ok())
}

/// The text `failure_diagnosis` appends for a probe result; split out to be tested
/// without an interpreter.
fn describe_failure_probe(probe: Option<crate::python::ImportProbe>) -> String {
    match probe {
        Some(crate::python::ImportProbe::Unloadable { module, detail }) => {
            let hint = crate::python::load_failure_hint(&detail)
                .map(|h| format!("\n{h}"))
                .unwrap_or_default();
            format!(
                "\nA fresh `import {module}` in this interpreter fails as well, so the \
                 environment cannot load it:\n{detail}{hint}"
            )
        }
        _ => String::new(),
    }
}

#[cfg(test)]
mod failure_diagnosis_tests {
    use super::{describe_failure_probe, torch_modules_of};
    use crate::python::{ImportProbe, VC_RUNTIME_HINT};

    #[test]
    fn only_torch_backed_workers_are_probed_after_a_failure() {
        assert_eq!(
            torch_modules_of("C:/Program Files/MuMDIA/binaries/scripts/deeplc_finetune.py"),
            &["deeplc", "torch"]
        );
        assert_eq!(
            torch_modules_of("scripts/deeplc_worker.py"),
            &["deeplc", "torch"]
        );
        assert_eq!(torch_modules_of("scripts/nn_rescore_worker.py"), &["torch"]);
        assert_eq!(
            torch_modules_of("scripts/im2deep_worker.py"),
            &["im2deep", "torch"]
        );
        assert!(torch_modules_of("scripts/ms2pip_worker.py").is_empty());
    }

    #[test]
    fn a_dll_failure_adds_the_traceback_and_the_runtime_hint() {
        let detail = "OSError: [WinError 1114] A dynamic link library (DLL) initialization \
                      routine failed. Error loading \"C:\\env\\torch\\lib\\c10.dll\""
            .to_string();
        let text = describe_failure_probe(Some(ImportProbe::Unloadable {
            module: "deeplc".into(),
            detail: detail.clone(),
        }));
        assert!(text.contains("`import deeplc`"));
        assert!(text.contains(&detail));
        assert!(text.ends_with(VC_RUNTIME_HINT));
        // Another import failure is reported without a hint that does not apply.
        let text = describe_failure_probe(Some(ImportProbe::Unloadable {
            module: "torch".into(),
            detail: "ImportError: numpy.core.multiarray failed to import".into(),
        }));
        assert!(text.contains("numpy.core.multiarray"));
        assert!(!text.contains("Visual C++"));
        // Imports that load, a hung probe and an interpreter that cannot start add nothing.
        assert_eq!(describe_failure_probe(Some(ImportProbe::Loaded)), "");
        assert_eq!(
            describe_failure_probe(Some(ImportProbe::TimedOut { seconds: 60 })),
            ""
        );
        assert_eq!(describe_failure_probe(None), "");
    }
}

#[cfg(test)]
mod placeholder_tests {
    use super::require_every_row_repredicted;

    #[test]
    fn a_deferred_build_fails_when_the_calibration_kept_a_row() {
        let dir = std::env::temp_dir().join(format!("mumdia_placeholder_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let lib = dir.join("lib.parquet").to_str().unwrap().to_string();
        let summary = format!("{lib}.summary.json");
        std::fs::write(
            &summary,
            r#"{"rows": 10, "repredicted": 10, "retained_imported": 0}"#,
        )
        .unwrap();
        require_every_row_repredicted(&lib).unwrap();
        std::fs::write(
            &summary,
            r#"{"rows": 10, "repredicted": 9, "retained_imported": 1,
                "retained_non_standard": 0, "retained_no_prediction": 1}"#,
        )
        .unwrap();
        let e = require_every_row_repredicted(&lib).unwrap_err().to_string();
        assert!(e.contains("1 of 10"), "{e}");
        assert!(e.contains("defer_deeplc_to_multihead"), "{e}");
        // No summary, or one without the count, is not a pass.
        std::fs::write(&summary, r#"{"rows": 10}"#).unwrap();
        assert!(require_every_row_repredicted(&lib).is_err());
        std::fs::remove_file(&summary).unwrap();
        assert!(require_every_row_repredicted(&lib).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod scalar_reader_tests {
    use super::{
        apply_worker_env, bounded_worker_processes, fragment_request, push_pep_checked,
        read_fragment_intensities, read_id_scalars, read_id_scalars_dense,
        stream_fragment_intensities_with_limit, write_deeplc_request_chunked,
        write_fragment_request_chunked, RequestedIds, WorkerThreadEnv, MS2PIP_MAX_PROCESSES,
        MS2PIP_PER_WORKER_BYTES, PEPTDEEP_MAX_PROCESSES, PEPTDEEP_PER_WORKER_BYTES,
    };
    use arrow::array::{ArrayBuilder, StringBuilder};
    use mumdia_io::table::{write_table, Col, TableFile, TableWriter, WRITE_TABLE_CHUNK_ROWS};

    fn scratch(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("mumdia_scalars_{}_{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn table_f64(dir: &std::path::Path, name: &str, ids: Vec<u32>, v: Vec<f64>) -> String {
        let p = dir
            .join(format!("{name}.parquet"))
            .to_string_lossy()
            .into_owned();
        write_table(
            &p,
            vec![
                Col::U32("id".into(), ids),
                Col::F64("predicted_im".into(), v),
            ],
        )
        .unwrap();
        p
    }

    fn im(path: &str, ids: &[u32]) -> anyhow::Result<std::collections::HashMap<u32, f64>> {
        read_id_scalars(path, ids, "IM2Deep", "precursors", "predicted_im", true)
    }

    fn write_frag_rgs(
        dir: &std::path::Path,
        name: &str,
        rg_rows: usize,
        rows: &[(u32, &str, i32, f32, i32)],
    ) -> String {
        let p = dir
            .join(format!("{name}.parquet"))
            .to_string_lossy()
            .into_owned();
        let mut w = TableWriter::new(&p).with_row_group_rows(rg_rows);
        for chunk in rows.chunks(rg_rows) {
            w.write_cols(vec![
                Col::U32("id".into(), chunk.iter().map(|r| r.0).collect()),
                Col::Str(
                    "ion_type".into(),
                    chunk.iter().map(|r| r.1.to_string()).collect(),
                ),
                Col::I32("ordinal".into(), chunk.iter().map(|r| r.2).collect()),
                Col::F32("intensity".into(), chunk.iter().map(|r| r.3).collect()),
                Col::I32("frag_charge".into(), chunk.iter().map(|r| r.4).collect()),
            ])
            .unwrap();
        }
        w.close().unwrap();
        p
    }

    #[test]
    fn the_reader_checks_the_subset_each_id_once_and_optionally_the_value() {
        let dir = scratch("checks");
        // A subset of the request is fine: coverage is the caller's to judge.
        let ok = table_f64(&dir, "ok", vec![0, 2], vec![0.8, 1.1]);
        let m = im(&ok, &[0, 1, 2]).unwrap();
        assert_eq!((m[&0], m[&2], m.len()), (0.8, 1.1, 2));
        let stray = table_f64(&dir, "stray", vec![0, 9], vec![0.8, 1.1]);
        let e = im(&stray, &[0, 1]).unwrap_err().to_string();
        assert!(
            e.contains("id 9") && e.contains("2 precursors requested"),
            "{e}"
        );
        let dup = table_f64(&dir, "dup", vec![0, 0], vec![0.8, 0.9]);
        assert!(im(&dup, &[0])
            .unwrap_err()
            .to_string()
            .contains("more than once"));
        for (name, bad) in [
            ("nan", f64::NAN),
            ("zero", 0.0),
            ("neg", -0.5),
            ("inf", f64::INFINITY),
        ] {
            let p = table_f64(&dir, name, vec![0], vec![bad]);
            assert!(im(&p, &[0]).is_err(), "{name}");
            // With the sign check off, as DeepLC's readback runs, zero and a negative
            // value pass (a retention time on a model's scale) and a value that is not a
            // finite number still does not.
            let off = read_id_scalars::<f64>(&p, &[0], "x", "y", "predicted_im", false);
            assert_eq!(off.is_ok(), bad.is_finite(), "{name}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_deeplc_readback_keeps_its_values_and_its_messages() {
        // `run_deeplc` reads through the shared reader with the check off: a negative or
        // zero retention time on the model's scale comes back unchanged, bit for bit.
        let dir = scratch("deeplc");
        let p = dir.join("out.parquet").to_string_lossy().into_owned();
        let rt = vec![-3.25f32, 0.0, 1234.567];
        write_table(
            &p,
            vec![
                Col::U32("id".into(), vec![0, 1, 2]),
                Col::F32("predicted_rt".into(), rt.clone()),
            ],
        )
        .unwrap();
        let read = |ids: &[u32]| {
            read_id_scalars::<f32>(&p, ids, "DeepLC", "peptidoforms", "predicted_rt", false)
        };
        let m = read(&[0, 1, 2]).unwrap();
        for (i, v) in rt.iter().enumerate() {
            assert_eq!(m[&(i as u32)].to_bits(), v.to_bits());
        }
        let e = read(&[0, 1]).unwrap_err().to_string();
        assert_eq!(
            e,
            "DeepLC worker returned id 2, which was not among the 2 peptidoforms requested"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dense_scalars_streaming_matches_read_id_scalars_and_errors() {
        let dir = scratch("dense_scalars");
        let ok_f64 = table_f64(&dir, "ok_f64", vec![0, 2], vec![0.8, 1.1]);
        let hm = im(&ok_f64, &[0, 1, 2]).unwrap();
        let dense =
            read_id_scalars_dense::<f64>(&ok_f64, 3, "IM2Deep", "precursors", "predicted_im", true)
                .unwrap();
        assert_eq!(dense.get(0), Some(hm[&0]));
        assert_eq!(dense.get(1), None);
        assert_eq!(dense.get(2), Some(hm[&2]));
        assert_eq!(dense.get(99), None);

        let rt_path = dir.join("rt.parquet").to_string_lossy().into_owned();
        let rt_vals = vec![-2.5f32, 0.0, 42.25];
        write_table(
            &rt_path,
            vec![
                Col::U32("id".into(), vec![0, 2, 1]),
                Col::F32("predicted_rt".into(), rt_vals.clone()),
            ],
        )
        .unwrap();
        let hm_rt = read_id_scalars::<f32>(
            &rt_path,
            &[0, 1, 2],
            "DeepLC",
            "peptidoforms",
            "predicted_rt",
            false,
        )
        .unwrap();
        let dense_rt = read_id_scalars_dense::<f32>(
            &rt_path,
            3,
            "DeepLC",
            "peptidoforms",
            "predicted_rt",
            false,
        )
        .unwrap();
        for id in 0..3u32 {
            assert_eq!(dense_rt.get(id).unwrap().to_bits(), hm_rt[&id].to_bits());
        }

        let stray = table_f64(&dir, "stray", vec![0, 3], vec![0.8, 1.1]);
        assert!(read_id_scalars_dense::<f64>(
            &stray,
            3,
            "IM2Deep",
            "precursors",
            "predicted_im",
            true,
        )
        .unwrap_err()
        .to_string()
        .contains("id 3"));

        let dup = table_f64(&dir, "dup", vec![1, 1], vec![0.8, 0.9]);
        assert!(read_id_scalars_dense::<f64>(
            &dup,
            3,
            "IM2Deep",
            "precursors",
            "predicted_im",
            true,
        )
        .unwrap_err()
        .to_string()
        .contains("more than once"));

        for (name, bad) in [("nan", f64::NAN), ("inf", f64::INFINITY), ("zero", 0.0)] {
            let p = table_f64(&dir, name, vec![0], vec![bad]);
            assert!(read_id_scalars_dense::<f64>(
                &p,
                1,
                "IM2Deep",
                "precursors",
                "predicted_im",
                true,
            )
            .is_err());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn two_requests_of_one_worker_never_share_their_files() {
        let dir = scratch("names");
        let w = dir.to_string_lossy().into_owned();
        let peps = vec!["PEPTIDEK".to_string()];
        let a = fragment_request(&w, "ms2pip", &[0], &peps, &[2], None).unwrap();
        let b = fragment_request(&w, "ms2pip", &[0], &peps, &[2], None).unwrap();
        assert_ne!(a.0, b.0, "the request");
        assert_ne!(a.1, b.1, "the answer");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_fragment_table_off_the_contract_is_refused_by_value() {
        let dir = scratch("fragments");
        let table = |name: &str, ion: &str, ordinal: i32| -> String {
            let p = dir
                .join(format!("{name}.parquet"))
                .to_string_lossy()
                .into_owned();
            write_table(
                &p,
                vec![
                    Col::U32("id".into(), vec![0, 0]),
                    Col::Str("ion_type".into(), vec!["b".into(), ion.into()]),
                    Col::I32("ordinal".into(), vec![1, ordinal]),
                    Col::F32("intensity".into(), vec![0.5, 0.25]),
                ],
            )
            .unwrap();
            p
        };
        let ok = read_fragment_intensities(&table("ok", "y", 3), &[0], "MS2PIP").unwrap();
        assert_eq!(ok.get_intensity(0, b'y', 3, 1), Some(0.25));
        assert_eq!(ok.get_intensity(0, b'b', 1, 1), Some(0.5));
        // The whole value names the series: these were all read by their first byte.
        for ion in ["b-H2O", "bx", "B", "", "a"] {
            let e = read_fragment_intensities(&table("ion", ion, 3), &[0], "MS2PIP")
                .unwrap_err()
                .to_string();
            assert!(e.contains(&format!("ion type '{ion}'")), "{e}");
        }
        // An ordinal that does not fit the key wrapped into another fragment's.
        for ordinal in [-1, 65_536, 70_000] {
            let e = read_fragment_intensities(&table("ord", "y", ordinal), &[0], "MS2PIP")
                .unwrap_err()
                .to_string();
            assert!(e.contains(&format!("ordinal {ordinal}")), "{e}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn streaming_fragment_reader_handles_ms2pip_contiguous_and_peptdeep_interleaved_chunks() {
        let dir = scratch("stream_layouts");
        // MS2PIP layout: contiguous per id, with boundary-touching id 1 split across RG 0 and RG 1.
        let ms2pip_rows = vec![
            (0, "b", 2, 0.1, 1),
            (0, "y", 3, 0.2, 1),
            (1, "b", 2, 0.3, 1),
            (1, "y", 3, 0.4, 1),
            (1, "b", 3, 0.5, 2),
            (2, "b", 2, 0.6, 1),
            (2, "y", 3, f32::NAN, 1),
            (3, "y", 4, 0.7, 2),
            (3, "b", 2, 0.8, 1),
            (4, "b", 2, 0.9, 1),
            (4, "y", 3, 1.0, 1),
            (4, "y", 4, 0.25, 1),
        ];
        let mp = write_frag_rgs(&dir, "ms2pip", 4, &ms2pip_rows);
        assert_eq!(
            TableFile::open(&mp)
                .unwrap()
                .row_group_stats("id")
                .unwrap()
                .len(),
            3
        );
        let csr = read_fragment_intensities(&mp, &[0, 1, 2, 3, 4], "MS2PIP").unwrap();
        assert_eq!(csr.len(), 5);
        assert!(!csr.is_empty());
        assert_eq!(csr.get_intensity(1, b'b', 2, 1), Some(0.3));
        assert_eq!(csr.get_intensity(1, b'y', 3, 1), Some(0.4));
        assert_eq!(csr.get_intensity(1, b'b', 3, 2), Some(0.5));
        assert!(csr.get_intensity(2, b'y', 3, 1).unwrap().is_nan());
        assert_eq!(csr.get_intensity(4, b'y', 4, 1), Some(0.25));

        // Duplicate split across boundary-touching row groups must be rejected.
        let mut ms2pip_dup = ms2pip_rows.clone();
        ms2pip_dup[4] = (1, "b", 2, 0.99, 1);
        let mp_dup = write_frag_rgs(&dir, "ms2pip_dup", 4, &ms2pip_dup);
        assert!(
            read_fragment_intensities(&mp_dup, &[0, 1, 2, 3, 4], "MS2PIP")
                .unwrap_err()
                .to_string()
                .contains("more than once")
        );

        // Unrequested id must be rejected.
        assert!(read_fragment_intensities(&mp, &[0, 1, 2, 3], "MS2PIP")
            .unwrap_err()
            .to_string()
            .contains("id 4"));

        // AlphaPeptDeep layout: chunk 0 covers ids 0..=2 across 2 overlapping RGs (series interleaved
        // + zero_z2 sentinel); chunk 1 covers disjoint ids 3..=4.
        let peptdeep_rows = vec![
            // RG 0 (chunk 0: b_z1 then b_z2)
            (0, "b", 2, 0.11, 1),
            (1, "b", 2, 0.12, 1),
            (2, "b", 2, 0.13, 1),
            (0, "b", 2, 0.21, 2),
            (1, "b", 2, 0.22, 2),
            (2, "b", 2, 0.23, 2),
            // RG 1 (chunk 0: y_z1 then zero_z2 sentinel)
            (0, "y", 3, 0.31, 1),
            (1, "y", 3, 0.32, 1),
            (2, "y", 3, 0.33, 1),
            (0, "b", 1, 0.0, 2),
            (1, "b", 1, 0.0, 2),
            (2, "b", 1, 0.0, 2),
            // RG 2 (chunk 1: disjoint ids 3..=4)
            (3, "b", 2, 0.41, 1),
            (4, "b", 2, 0.42, 1),
            (3, "y", 3, 0.51, 1),
            (4, "y", 3, 0.52, 1),
            (3, "b", 1, 0.0, 2),
            (4, "b", 1, 0.0, 2),
        ];
        let pd = write_frag_rgs(&dir, "peptdeep", 6, &peptdeep_rows);
        let req = RequestedIds::dense(5);
        let mut seen_chunks = 0usize;
        let mut got = std::collections::BTreeMap::new();
        let covered = stream_fragment_intensities_with_limit(
            &pd,
            &req,
            "AlphaPeptDeep",
            12,
            |groups, preds| {
                seen_chunks += 1;
                for &(id, ref range) in groups {
                    let entries: Vec<_> = preds[range.clone()]
                        .iter()
                        .map(|p| {
                            (
                                p.key.ion_byte(),
                                p.key.ordinal(),
                                p.key.charge(),
                                p.intensity.to_bits(),
                            )
                        })
                        .collect();
                    got.insert(id, entries);
                }
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(covered, 5);
        assert_eq!(seen_chunks, 2);
        assert_eq!(got[&1].len(), 4);
        assert_eq!(got[&3].len(), 3);

        // Duplicate split across interleaved series / RGs inside one chunk must fail.
        let mut pd_dup = peptdeep_rows.clone();
        pd_dup[7] = (1, "b", 2, 0.99, 1);
        let pd_dup_path = write_frag_rgs(&dir, "peptdeep_dup", 6, &pd_dup);
        assert!(stream_fragment_intensities_with_limit(
            &pd_dup_path,
            &req,
            "AlphaPeptDeep",
            12,
            |_, _| Ok(()),
        )
        .unwrap_err()
        .to_string()
        .contains("more than once"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn streaming_fragment_reader_multipass_fallback_matches_single_pass() {
        let dir = scratch("multipass");
        let rows = vec![
            // RG 0
            (0, "b", 2, 0.1, 1),
            (2, "y", 3, 0.2, 1),
            (4, "b", 2, 0.3, 2),
            (1, "y", 4, 0.4, 1),
            // RG 1
            (3, "b", 2, 0.5, 1),
            (0, "y", 3, 0.6, 2),
            (2, "b", 2, 0.7, 1),
            (4, "y", 3, 0.8, 1),
            // RG 2
            (1, "b", 2, 0.9, 1),
            (3, "y", 3, 1.0, 2),
            (0, "b", 3, 0.15, 1),
            (2, "y", 4, 0.25, 2),
        ];
        let p = write_frag_rgs(&dir, "shuffled", 4, &rows);
        let req = RequestedIds::dense(5);
        let collect = |limit: usize| {
            let mut out = std::collections::BTreeMap::new();
            let covered = stream_fragment_intensities_with_limit(
                &p,
                &req,
                "MS2PIP",
                limit,
                |groups, preds| {
                    for &(id, ref range) in groups {
                        let entries: Vec<_> = preds[range.clone()]
                            .iter()
                            .map(|fp| {
                                (
                                    fp.key.ion_byte(),
                                    fp.key.ordinal(),
                                    fp.key.charge(),
                                    fp.intensity.to_bits(),
                                )
                            })
                            .collect();
                        assert!(out.insert(id, entries).is_none());
                    }
                    Ok(())
                },
            )
            .unwrap();
            (covered, out)
        };
        let (cov_single, map_single) = collect(100);
        let (cov_multi, map_multi) = collect(4);
        assert_eq!(cov_single, 5);
        assert_eq!(cov_multi, 5);
        assert_eq!(map_multi, map_single);

        // Duplicate split across RG 0 and RG 2 must still be caught in multi-pass mode.
        let mut dup_rows = rows.clone();
        dup_rows[10] = (0, "b", 2, 0.99, 1);
        let dup_path = write_frag_rgs(&dir, "shuffled_dup", 4, &dup_rows);
        assert!(stream_fragment_intensities_with_limit(
            &dup_path,
            &req,
            "MS2PIP",
            4,
            |_, _| Ok(())
        )
        .unwrap_err()
        .to_string()
        .contains("more than once"));

        // Unrequested id in RG 2 must be caught during pass 0 even outside pass 0's slot range.
        let req_small = RequestedIds::dense(4);
        assert!(
            stream_fragment_intensities_with_limit(&p, &req_small, "MS2PIP", 4, |_, _| Ok(()))
                .unwrap_err()
                .to_string()
                .contains("id 4")
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bounded_worker_processes_caps_by_ram_physical_cores_and_hard_cap() {
        let gib = 1u64 << 30;
        // 16 GB laptop (10 GiB avail, 8 cores).
        assert_eq!(
            bounded_worker_processes(
                8,
                Some(8),
                Some(10 * gib),
                MS2PIP_PER_WORKER_BYTES,
                MS2PIP_MAX_PROCESSES,
                None
            ),
            5
        );
        assert_eq!(
            bounded_worker_processes(
                8,
                Some(8),
                Some(10 * gib),
                PEPTDEEP_PER_WORKER_BYTES,
                PEPTDEEP_MAX_PROCESSES,
                None
            ),
            2
        );
        // 64 GB node (56 GiB avail, 32 physical / 64 logical).
        assert_eq!(
            bounded_worker_processes(
                64,
                Some(32),
                Some(56 * gib),
                MS2PIP_PER_WORKER_BYTES,
                MS2PIP_MAX_PROCESSES,
                None
            ),
            20
        );
        assert_eq!(
            bounded_worker_processes(
                64,
                Some(32),
                Some(56 * gib),
                PEPTDEEP_PER_WORKER_BYTES,
                PEPTDEEP_MAX_PROCESSES,
                None
            ),
            14
        );
        // 128 GB / 64-core / 128-vCPU HPC node.
        assert_eq!(
            bounded_worker_processes(
                128,
                Some(64),
                Some(112 * gib),
                MS2PIP_PER_WORKER_BYTES,
                MS2PIP_MAX_PROCESSES,
                None
            ),
            20
        );
        assert_eq!(
            bounded_worker_processes(
                128,
                Some(64),
                Some(112 * gib),
                PEPTDEEP_PER_WORKER_BYTES,
                PEPTDEEP_MAX_PROCESSES,
                None
            ),
            16
        );
        // Tight 8 GiB cgroup on 128-core host.
        assert_eq!(
            bounded_worker_processes(
                128,
                Some(128),
                Some(8 * gib),
                MS2PIP_PER_WORKER_BYTES,
                MS2PIP_MAX_PROCESSES,
                None
            ),
            4
        );
        assert_eq!(
            bounded_worker_processes(
                128,
                Some(128),
                Some(8 * gib),
                PEPTDEEP_PER_WORKER_BYTES,
                PEPTDEEP_MAX_PROCESSES,
                None
            ),
            2
        );
        // Requested = 1 and very low RAM both floor at 1.
        assert_eq!(
            bounded_worker_processes(
                1,
                Some(32),
                Some(64 * gib),
                MS2PIP_PER_WORKER_BYTES,
                MS2PIP_MAX_PROCESSES,
                None
            ),
            1
        );
        assert_eq!(
            bounded_worker_processes(
                16,
                Some(16),
                Some(gib),
                PEPTDEEP_PER_WORKER_BYTES,
                PEPTDEEP_MAX_PROCESSES,
                None
            ),
            1
        );
        // Missing host readings still apply hard_cap.
        assert_eq!(
            bounded_worker_processes(
                64,
                None,
                None,
                MS2PIP_PER_WORKER_BYTES,
                MS2PIP_MAX_PROCESSES,
                None
            ),
            20
        );
        // Override parameterization retained for unit tests.
        assert_eq!(
            bounded_worker_processes(
                32,
                Some(8),
                Some(2 * gib),
                PEPTDEEP_PER_WORKER_BYTES,
                PEPTDEEP_MAX_PROCESSES,
                Some(0)
            ),
            32
        );
        assert_eq!(
            bounded_worker_processes(
                32,
                Some(8),
                Some(2 * gib),
                PEPTDEEP_PER_WORKER_BYTES,
                PEPTDEEP_MAX_PROCESSES,
                Some(4)
            ),
            4
        );
    }

    #[test]
    fn apply_worker_env_overrides_inherited_omp_and_sets_blas_caps() {
        let envs_of = |threading: WorkerThreadEnv| {
            let mut cmd = std::process::Command::new("python");
            cmd.env("OMP_NUM_THREADS", "64")
                .env("OPENBLAS_NUM_THREADS", "64");
            apply_worker_env(&mut cmd, threading);
            cmd.get_envs()
                .map(|(k, v)| {
                    (
                        k.to_string_lossy().into_owned(),
                        v.map(|val| val.to_string_lossy().into_owned()),
                    )
                })
                .collect::<std::collections::BTreeMap<_, _>>()
        };

        let single = envs_of(WorkerThreadEnv::PinnedSingle);
        for key in [
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        ] {
            assert_eq!(
                single.get(key).and_then(|v| v.as_deref()),
                Some("1"),
                "{key}"
            );
        }
        assert_eq!(
            single.get("PYTHONUTF8").and_then(|v| v.as_deref()),
            Some("1")
        );
        assert_eq!(
            single.get("PYTHONIOENCODING").and_then(|v| v.as_deref()),
            Some("utf-8")
        );

        let torch = envs_of(WorkerThreadEnv::SingleProcessTorch(8));
        assert_eq!(
            torch.get("OMP_NUM_THREADS").and_then(|v| v.as_deref()),
            Some("8")
        );
        assert_eq!(
            torch.get("MKL_NUM_THREADS").and_then(|v| v.as_deref()),
            Some("8")
        );
        for key in [
            "OPENBLAS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        ] {
            assert_eq!(
                torch.get(key).and_then(|v| v.as_deref()),
                Some("1"),
                "{key}"
            );
        }
        assert_eq!(
            torch.get("PYTHONUTF8").and_then(|v| v.as_deref()),
            Some("1")
        );
        assert_eq!(
            torch.get("PYTHONIOENCODING").and_then(|v| v.as_deref()),
            Some("utf-8")
        );
    }

    #[test]
    fn the_request_gains_an_extra_column_only_when_asked() {
        let dir = scratch("request");
        let w = dir.to_string_lossy().into_owned();
        let peps = vec!["PEPTIDEK".to_string(), "SAMPLER".to_string()];
        let (inp, _) = fragment_request(&w, "plain", &[0, 1], &peps, &[2, 3], None).unwrap();
        assert_eq!(
            mumdia_io::table::column_names(&inp).unwrap(),
            ["id", "peptidoform", "charge"]
        );
        let (inp, _) = fragment_request(
            &w,
            "mz",
            &[0, 1],
            &peps,
            &[2, 3],
            Some(("precursor_mz", &[450.5, 401.2])),
        )
        .unwrap();
        let t = TableFile::open(&inp).unwrap();
        assert_eq!(t.f64("precursor_mz").unwrap(), vec![450.5, 401.2]);
        assert_eq!(t.i32("charge").unwrap(), vec![2, 3]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn chunked_request_writers_match_table_writer_byte_for_byte() {
        let dir = scratch("chunked_parity");
        let w = dir.to_string_lossy().into_owned();
        let pool = ["PEPTIDEK", "A[UNIMOD:4]CDEFGR", "SAMPLER", "γK"];

        for nrows in [0usize, 10, WRITE_TABLE_CHUNK_ROWS + 3] {
            // 1. DeepLC request: [id, peptidoform]
            let (got_dl, _) =
                write_deeplc_request_chunked(&w, nrows, |i| i as u32 * 2, |i| pool[i % pool.len()])
                    .unwrap();
            let ref_dl = dir
                .join(format!("ref_dl_{nrows}.parquet"))
                .to_string_lossy()
                .into_owned();
            let mut tw = TableWriter::new(&ref_dl);
            let mut written = 0usize;
            loop {
                let k = (nrows - written).min(WRITE_TABLE_CHUNK_ROWS);
                let end = written + k;
                tw.write_cols(vec![
                    Col::U32("id".into(), (written..end).map(|i| i as u32 * 2).collect()),
                    Col::Str(
                        "peptidoform".into(),
                        (written..end)
                            .map(|i| pool[i % pool.len()].to_string())
                            .collect(),
                    ),
                ])
                .unwrap();
                written = end;
                if written >= nrows {
                    break;
                }
            }
            tw.close().unwrap();
            assert_eq!(
                std::fs::read(&got_dl).unwrap(),
                std::fs::read(&ref_dl).unwrap(),
                "deeplc nrows={nrows}"
            );
            let gt = TableFile::open(&got_dl).unwrap();
            let rt = TableFile::open(&ref_dl).unwrap();
            assert_eq!(gt.schema, rt.schema, "deeplc schema nrows={nrows}");
            assert!(gt.schema.fields().iter().all(|f| !f.is_nullable()));

            // 2. Fragment request (no extra): [id, peptidoform, charge]
            let (got_fr, _) = write_fragment_request_chunked(
                &w,
                "frag",
                nrows,
                |i| i as u32 + 1,
                |i| pool[i % pool.len()],
                |i| 2 + (i % 3) as i32,
                None,
            )
            .unwrap();
            let ref_fr = dir
                .join(format!("ref_fr_{nrows}.parquet"))
                .to_string_lossy()
                .into_owned();
            let mut tw = TableWriter::new(&ref_fr);
            let mut written = 0usize;
            loop {
                let k = (nrows - written).min(WRITE_TABLE_CHUNK_ROWS);
                let end = written + k;
                tw.write_cols(vec![
                    Col::U32("id".into(), (written..end).map(|i| i as u32 + 1).collect()),
                    Col::Str(
                        "peptidoform".into(),
                        (written..end)
                            .map(|i| pool[i % pool.len()].to_string())
                            .collect(),
                    ),
                    Col::I32(
                        "charge".into(),
                        (written..end).map(|i| 2 + (i % 3) as i32).collect(),
                    ),
                ])
                .unwrap();
                written = end;
                if written >= nrows {
                    break;
                }
            }
            tw.close().unwrap();
            assert_eq!(
                std::fs::read(&got_fr).unwrap(),
                std::fs::read(&ref_fr).unwrap(),
                "frag nrows={nrows}"
            );
            let gt = TableFile::open(&got_fr).unwrap();
            let rt = TableFile::open(&ref_fr).unwrap();
            assert_eq!(gt.schema, rt.schema, "frag schema nrows={nrows}");
            assert!(gt.schema.fields().iter().all(|f| !f.is_nullable()));

            // 3. IM2Deep request (with extra): [id, peptidoform, charge, precursor_mz]
            let mut mz_fn = |i: usize| 400.0 + i as f64 * 0.125;
            let (got_im, _) = write_fragment_request_chunked(
                &w,
                "im",
                nrows,
                |i| i as u32,
                |i| pool[i % pool.len()],
                |i| 2 + (i % 3) as i32,
                Some(("precursor_mz", &mut mz_fn)),
            )
            .unwrap();
            let ref_im = dir
                .join(format!("ref_im_{nrows}.parquet"))
                .to_string_lossy()
                .into_owned();
            let mut tw = TableWriter::new(&ref_im);
            let mut written = 0usize;
            loop {
                let k = (nrows - written).min(WRITE_TABLE_CHUNK_ROWS);
                let end = written + k;
                tw.write_cols(vec![
                    Col::U32("id".into(), (written..end).map(|i| i as u32).collect()),
                    Col::Str(
                        "peptidoform".into(),
                        (written..end)
                            .map(|i| pool[i % pool.len()].to_string())
                            .collect(),
                    ),
                    Col::I32(
                        "charge".into(),
                        (written..end).map(|i| 2 + (i % 3) as i32).collect(),
                    ),
                    Col::F64(
                        "precursor_mz".into(),
                        (written..end).map(|i| 400.0 + i as f64 * 0.125).collect(),
                    ),
                ])
                .unwrap();
                written = end;
                if written >= nrows {
                    break;
                }
            }
            tw.close().unwrap();
            assert_eq!(
                std::fs::read(&got_im).unwrap(),
                std::fs::read(&ref_im).unwrap(),
                "im nrows={nrows}"
            );
            let gt = TableFile::open(&got_im).unwrap();
            let rt = TableFile::open(&ref_im).unwrap();
            assert_eq!(gt.schema, rt.schema, "im schema nrows={nrows}");
            assert!(gt.schema.fields().iter().all(|f| !f.is_nullable()));
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn push_pep_checked_and_dense_u32_limit_guard_against_overflow() {
        let mut builder = StringBuilder::with_capacity(2, 16);
        let mut utf8_bytes = 0usize;
        push_pep_checked(&mut builder, &mut utf8_bytes, "PEPTIDEK", "req.parquet").unwrap();
        assert_eq!(utf8_bytes, 8);
        assert_eq!(builder.len(), 1);

        let mut near_i32 = i32::MAX as usize - 2;
        let err = push_pep_checked(&mut builder, &mut near_i32, "ABC", "req.parquet")
            .unwrap_err()
            .to_string();
        assert!(err.contains("exceeds 2 GiB"), "{err}");
        assert_eq!(near_i32, i32::MAX as usize - 2);
        assert_eq!(builder.len(), 1);

        let mut near_usize = usize::MAX - 1;
        let err = push_pep_checked(&mut builder, &mut near_usize, "AB", "req.parquet")
            .unwrap_err()
            .to_string();
        assert!(err.contains("exceeds 2 GiB"), "{err}");
        assert_eq!(near_usize, usize::MAX - 1);
        assert_eq!(builder.len(), 1);

        #[cfg(target_pointer_width = "64")]
        {
            let err = read_id_scalars_dense::<f32>(
                "unused.parquet",
                (u32::MAX as usize) + 1,
                "DeepLC",
                "peptidoforms",
                "predicted_rt",
                false,
            )
            .unwrap_err()
            .to_string();
            assert!(err.contains("exceeds u32::MAX"), "{err}");
        }
    }
}

#[cfg(test)]
mod shard_arg_tests {
    use super::push_shards;

    #[test]
    fn one_shard_adds_nothing_so_an_older_worker_still_parses_the_call() {
        let mut args = vec!["lib_in", "-", "lib_out"];
        push_shards(&mut args, 1, "1");
        assert_eq!(args, ["lib_in", "-", "lib_out"]);
    }

    #[test]
    fn several_or_automatic_shards_are_passed_through() {
        for (n, rendered) in [(4usize, "4"), (0, "0")] {
            let mut args = vec!["lib_in"];
            push_shards(&mut args, n, rendered);
            assert_eq!(args, ["lib_in", "--shards", rendered]);
        }
    }
}

#[cfg(test)]
mod resolve_tests {
    use super::resolve_script_in;
    use std::path::Path;

    fn scratch(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("mumdia_resolve_{}_{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn the_shipped_directory_beside_the_binary_wins_over_the_working_directory() {
        // docs/31 F3. Both locations hold a worker of the same name; the one that ships
        // with the binary must win, because the working directory can be an untrusted
        // dataset the user merely unpacked and `cd`-ed into.
        let exe = scratch("exe");
        std::fs::create_dir_all(exe.join("scripts")).unwrap();
        std::fs::write(exe.join("scripts").join("ms2pip_worker.py"), b"# shipped").unwrap();
        let got = resolve_script_in("scripts", "ms2pip_worker.py", Some(&exe));
        assert_eq!(
            got,
            exe.join("scripts")
                .join("ms2pip_worker.py")
                .to_string_lossy()
        );
        assert_ne!(got, "scripts/ms2pip_worker.py");
        let _ = std::fs::remove_dir_all(&exe);
    }

    #[test]
    fn an_absolute_directory_is_taken_as_given() {
        let abs = if cfg!(windows) {
            "C:/opt/mumdia/scripts"
        } else {
            "/opt/mumdia/scripts"
        };
        let exe = scratch("abs");
        std::fs::create_dir_all(exe.join("scripts")).unwrap();
        std::fs::write(exe.join("scripts").join("deeplc_worker.py"), b"# shipped").unwrap();
        assert_eq!(
            resolve_script_in(abs, "deeplc_worker.py", Some(&exe)),
            format!("{abs}/deeplc_worker.py"),
            "naming a directory outright is how a user is unambiguous"
        );
        let _ = std::fs::remove_dir_all(&exe);
    }

    #[test]
    fn nothing_beside_the_binary_falls_back_to_the_relative_path_for_the_error() {
        let exe = scratch("empty");
        assert_eq!(
            resolve_script_in("scripts", "deeplc_worker.py", Some(&exe)),
            "scripts/deeplc_worker.py"
        );
        assert_eq!(
            resolve_script_in("scripts", "deeplc_worker.py", None::<&Path>),
            "scripts/deeplc_worker.py"
        );
        let _ = std::fs::remove_dir_all(&exe);
    }
}
