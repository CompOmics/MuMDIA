//! The isobar columns of `peptides.tsv` and `precursors.tsv` (`output.isobars`).
//!
//! A reported precursor can have near-isobars in the library: target peptidoforms of the same
//! charge and mass that elute at a similar time and share most fragments (I/L, residues in
//! another order, a modification on another residue, GG for N). The spectra then hardly tell
//! them apart. This lists them beside the row and changes nothing else: no score, q-value,
//! quantity or row.
//!
//! Two peptides of one mass share the b and y fragments of a bond exactly when their prefix
//! masses agree there, so the sequences decide the overlap and no fragment table is read.

use super::{col_i32, col_str, write_tsv, REPORT_BATCH_ROWS};
use crate::stages::rt_im_train::p01_p99_f32_stream;
use anyhow::{anyhow, Context, Result};
use arrow::array::{Array, Float32Array};
use mumdia_core::constants::residue_mass;
use mumdia_core::mass::parse_peptidoform;
use mumdia_io::table::{StrBatch, TableFile};
use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead, BufReader, Write};

/// Mass tolerance of the precursor and of the shared fragments.
const PPM: f64 = 10.0;
/// Largest distance in predicted retention time, as a share of the library's 1-99% range.
const RT_SHARE: f64 = 0.05;
/// Smallest share of the reported peptide's bonds whose fragments the other one has too. Below
/// it a pair keeps a median of 5 or more library fragments of its own (docs/12).
const MIN_SHARED: f64 = 0.7;
/// Peptidoforms named in `isobars`; `n_isobars` counts all of them.
const MAX_LISTED: usize = 10;

struct Reported {
    /// Prefix masses, one per bond.
    bonds: Vec<f64>,
    mz: f64,
    irt: f64,
    in_library: bool,
    /// (shared share, peptidoform) of each near-isobar.
    found: Vec<(f64, String)>,
}

/// The prefix mass at every bond and the precursor m/z of `pf`, or `None` when it does not
/// parse.
fn bonds(pf: &str, charge: i32) -> Option<(Vec<f64>, f64)> {
    let p = parse_peptidoform(pf).ok()?;
    let mut m = p.n_term_mod;
    let mut out = Vec::with_capacity(p.residues.len());
    for (&r, md) in p.residues.iter().zip(&p.mods) {
        m += residue_mass(r)? + md;
        out.push(m);
    }
    out.pop();
    Some((out, p.precursor_mz(charge)))
}

/// The share of `a`'s bonds that `b` has at the same prefix mass (both ascending).
fn shared_share(a: &[f64], b: &[f64], tol: f64) -> f64 {
    let (mut j, mut n) = (0, 0);
    for &x in a {
        while j < b.len() && b[j] < x - tol {
            j += 1;
        }
        if j < b.len() && b[j] <= x + tol {
            n += 1;
            j += 1;
        }
    }
    n as f64 / a.len().max(1) as f64
}

/// The `precursor` and `charge` columns of a report's header line.
fn key_columns(header: &str, path: &str) -> Result<(usize, usize)> {
    let at = |name: &str| {
        header
            .split('\t')
            .position(|c| c == name)
            .ok_or_else(|| anyhow!("{path} has no `{name}` column"))
    };
    Ok((at("precursor")?, at("charge")?))
}

fn key_of(line: &str, (pf, z): (usize, usize)) -> Result<(&str, i32)> {
    let cell = |i: usize| line.split('\t').nth(i).context("short report row");
    Ok((cell(pf)?, cell(z)?.parse()?))
}

fn lines(path: &str) -> Result<std::io::Lines<BufReader<std::fs::File>>> {
    let f = std::fs::File::open(path).with_context(|| format!("open {path}"))?;
    Ok(BufReader::new(f).lines())
}

/// Append `n_isobars` and `isobars` to `peptides.tsv` and `precursors.tsv`, from the target peptidoforms of
/// `library` (a library precursor table). Both cells are empty for a row that is not in it.
pub fn add_isobar_columns(peptides: &str, precursors: Option<&str>, library: &str) -> Result<()> {
    let tsvs: Vec<&str> = std::iter::once(peptides).chain(precursors).collect();
    let mut rows: Vec<Reported> = Vec::new();
    let mut ids: HashMap<String, Vec<(i32, usize)>> = HashMap::new();
    for path in &tsvs {
        let mut it = lines(path)?;
        let cols = key_columns(&it.next().context("empty report")??, path)?;
        for line in it {
            let line = line?;
            let (pf, z) = key_of(&line, cols)?;
            if ids.get(pf).is_some_and(|v| v.iter().any(|x| x.0 == z)) {
                continue;
            }
            let Some((bonds, mz)) = bonds(pf, z) else {
                continue;
            };
            ids.entry(pf.to_string()).or_default().push((z, rows.len()));
            rows.push(Reported {
                bonds,
                mz,
                irt: f64::NAN,
                in_library: false,
                found: Vec::new(),
            });
        }
    }

    let lib = TableFile::open(library)?;
    let rt_tol = p01_p99_f32_stream(&lib)?.map_or(f64::INFINITY, |(lo, hi)| (hi - lo) * RT_SHARE);
    for_each_target(&lib, library, |pf, z, _, irt| {
        if let Some(&(_, i)) = ids.get(pf).and_then(|v| v.iter().find(|x| x.0 == z)) {
            (rows[i].irt, rows[i].in_library) = (irt, true);
        }
    })?;

    let mut by_charge: BTreeMap<i32, Vec<(f64, usize)>> = BTreeMap::new();
    for &(z, i) in ids.values().flatten() {
        if rows[i].in_library {
            by_charge.entry(z).or_default().push((rows[i].mz, i));
        }
    }
    for v in by_charge.values_mut() {
        v.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    }
    for_each_target(&lib, library, |pf, z, mz, irt| {
        let Some(near) = by_charge.get(&z) else {
            return;
        };
        let (lo, hi) = (mz * (1.0 - PPM * 1e-6), mz * (1.0 + PPM * 1e-6));
        let own = || ids.get(pf).and_then(|v| v.iter().find(|x| x.0 == z));
        let mut parsed: Option<Option<(Vec<f64>, f64)>> = None;
        for &(_, i) in near[near.partition_point(|x| x.0 < lo)..]
            .iter()
            .take_while(|x| x.0 <= hi)
        {
            // An unknown retention time does not rule an isobar out.
            if (rows[i].irt - irt).abs() > rt_tol || own().is_some_and(|x| x.1 == i) {
                continue;
            }
            let Some((other, _)) = parsed.get_or_insert_with(|| bonds(pf, z)) else {
                return;
            };
            let share = shared_share(&rows[i].bonds, other, mz * z as f64 * PPM * 1e-6);
            if share >= MIN_SHARED {
                rows[i].found.push((share, pf.to_string()));
            }
        }
    })?;
    for r in &mut rows {
        r.found
            .sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        r.found.dedup_by(|a, b| a.1 == b.1);
    }

    for path in tsvs {
        let mut it = lines(path)?;
        let header = it.next().context("empty report")??;
        let cols = key_columns(&header, path)?;
        write_tsv(path, |w| {
            writeln!(w, "{header}\tn_isobars\tisobars")?;
            for line in it {
                let line = line?;
                let (pf, z) = key_of(&line, cols)?;
                let r = ids
                    .get(pf)
                    .and_then(|v| v.iter().find(|x| x.0 == z))
                    .map(|x| &rows[x.1])
                    .filter(|r| r.in_library);
                match r {
                    Some(r) => {
                        let names: Vec<&str> = r
                            .found
                            .iter()
                            .take(MAX_LISTED)
                            .map(|f| f.1.as_str())
                            .collect();
                        writeln!(w, "{line}\t{}\t{}", r.found.len(), names.join(";"))?;
                    }
                    None => writeln!(w, "{line}\t\t")?,
                }
            }
            Ok(())
        })?;
    }
    tracing::info!(
        precursors = rows.len(),
        not_in_library = rows.iter().filter(|r| !r.in_library).count(),
        with_isobars = rows.iter().filter(|r| !r.found.is_empty()).count(),
        library,
        "report: isobar columns added"
    );
    Ok(())
}

/// Every target of a library precursor table: peptidoform, charge, m/z, predicted iRT.
fn for_each_target(
    lib: &TableFile,
    path: &str,
    mut f: impl FnMut(&str, i32, f64, f64),
) -> Result<()> {
    let cols = [
        "peptidoform",
        "charge",
        "precursor_mz",
        "label",
        "predicted_irt",
    ];
    let mut first = 0;
    for b in lib.batches(Some(&cols), REPORT_BATCH_ROWS)? {
        let b = b?;
        let pf = col_str(&b, "peptidoform", path, first)?;
        let label = b
            .column_by_name("label")
            .and_then(StrBatch::of)
            .ok_or_else(|| anyhow!("{path}: `label` is not a string column"))?;
        let is_target = |k: usize| match &label {
            StrBatch::Plain(a) => a.is_valid(k) && a.value(k) == "target",
            StrBatch::Dict {
                keys,
                key_nulls,
                values,
            } => {
                key_nulls.is_none_or(|n| n.is_valid(k))
                    && values.value(keys[k] as usize) == "target"
            }
        };
        let z = col_i32(&b, "charge", path, first)?;
        let mz = super::col_f64(&b, "precursor_mz")?;
        let irt = b
            .column_by_name("predicted_irt")
            .and_then(|c| c.as_any().downcast_ref::<Float32Array>())
            .ok_or_else(|| anyhow!("{path}: `predicted_irt` is not f32"))?;
        for k in 0..b.num_rows() {
            if is_target(k) {
                let t = if irt.is_null(k) {
                    f32::NAN
                } else {
                    irt.value(k)
                };
                f(pf.value(k), z.value(k), mz.value(k), t as f64);
            }
        }
        first += b.num_rows();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use mumdia_io::table::{write_table, Col};

    #[test]
    fn lists_near_isobars_only_and_keeps_the_rest_of_the_row() {
        let dir = std::env::temp_dir().join(format!("mumdia_isobars_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = |n: &str| dir.join(n).display().to_string();
        let lib: Vec<(&str, i32, &str, f32)> = vec![
            ("PEPTIDEK", 2, "target", 50.0),
            ("PEPTLDEK", 2, "target", 51.0), // I/L: every bond shared
            ("EPPTIDEK", 2, "target", 49.0), // first two swapped: 6 of 7 bonds
            ("EDITPEPK", 2, "target", 50.0), // same mass, 1 of 7 bonds
            ("PEPTIDLK", 2, "target", 50.0), // another mass
            ("PEPTLEDK", 2, "target", 90.0), // elutes elsewhere
            ("PPETIDEK", 2, "decoy", 50.0),  // not a target
            ("PEPTLDEK", 3, "target", 50.0), // another charge
            ("AAAGGGK", 2, "target", 0.0),
            ("GGNAAAK", 2, "target", 100.0),
        ];
        let mz = |pf: &str, z| parse_peptidoform(pf).unwrap().precursor_mz(z);
        write_table(
            &p("lib.parquet"),
            vec![
                Col::Str(
                    "peptidoform".into(),
                    lib.iter().map(|r| r.0.into()).collect(),
                ),
                Col::I32("charge".into(), lib.iter().map(|r| r.1).collect()),
                Col::F64(
                    "precursor_mz".into(),
                    lib.iter().map(|r| mz(r.0, r.1)).collect(),
                ),
                Col::Str("label".into(), lib.iter().map(|r| r.2.into()).collect()),
                Col::F32("predicted_irt".into(), lib.iter().map(|r| r.3).collect()),
            ],
        )
        .unwrap();
        let tsv = p("precursors.tsv");
        std::fs::write(
            &tsv,
            "precursor\tx\tcharge\tgenes\nPEPTIDEK\ta\t2\t\nAAAGGGK\tb\t2\tG\nPEPTIDER\tc\t2\tG\n",
        )
        .unwrap();
        add_isobar_columns(&tsv, None, &p("lib.parquet")).unwrap();
        assert_eq!(
            std::fs::read_to_string(&tsv).unwrap(),
            "precursor\tx\tcharge\tgenes\tn_isobars\tisobars\n\
             PEPTIDEK\ta\t2\t\t2\tPEPTLDEK;EPPTIDEK\n\
             AAAGGGK\tb\t2\tG\t0\t\n\
             PEPTIDER\tc\t2\tG\t\t\n"
        );
    }

    #[test]
    fn bonds_see_modified_residues_and_equal_mass_residues() {
        let share = |a: &str, b: &str| {
            let (x, mz) = bonds(a, 2).unwrap();
            shared_share(&x, &bonds(b, 2).unwrap().0, mz * 2.0 * PPM * 1e-6)
        };
        // the other site: only the bonds between the two residues differ
        let site = share("AS[Phospho]GTLLEK", "ASGT[Phospho]LLEK");
        assert!((site - 5.0 / 7.0).abs() < 1e-9, "{site}");
        // N is GG: every bond of the shorter one is a bond of the longer one
        assert_eq!(share("ANLLEK", "AGGLLEK"), 1.0);
    }
}
