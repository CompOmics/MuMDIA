//! End-to-end tests of the stage on a planted fixture: a scored table and MS2 spectra written
//! to parquet, with
//!
//! - a co-eluting isomer pair (LSDGATPEK, sites S2 and T6) on one peak, the spectra carrying
//!   the ladder of the S2 placement only;
//! - a separated pair (VTDGNSPEK, T2 at 300 s and S6 at 400 s), each apex carrying its own
//!   placement's ladder;
//! - a peptide whose spectra carry the ladder of a placement on the decoy residue
//!   (VADGSPTLK with the site on A2), searched as S5;
//! - a peptide with a single candidate residue (GDPSLK), whose site the sequence fixes;
//! - a decoy and a row above `q_max`.

use super::*;
use mumdia_core::config::{Config, ModPosition};
use mumdia_io::table::write_table;

struct Fixture {
    dir: std::path::PathBuf,
    scored: String,
    spectra: String,
}

fn scratch(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("mumdia_localise_{name}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The z = 1 b/y m/z of `pf` with the localised `name` on `sites`.
fn ladder_of(pf: &str, name: &str, sites: &[usize]) -> Vec<f64> {
    let s = hypotheses::split(pf, name).unwrap();
    ions::build(&s, &[sites.to_vec()], 1)
        .ions
        .iter()
        .map(|i| i.mz)
        .collect()
}

/// Rows: (peptidoform, label, base_peptide_id, apex_rt, score, run_psm_q).
type FixtureRow = (&'static str, &'static str, u32, f64, f64, f64);

fn rows() -> Vec<FixtureRow> {
    vec![
        ("LS[Phospho]DGATPEK", "target", 1, 100.0, 0.9, 0.001),
        ("LSDGAT[Phospho]PEK", "target", 1, 100.4, 0.5, 0.002),
        ("VT[Phospho]DGNSPEK", "target", 2, 300.0, 0.8, 0.001),
        ("VTDGNS[Phospho]PEK", "target", 2, 400.0, 0.7, 0.001),
        ("VADGS[Phospho]PTLK", "target", 3, 500.0, 0.6, 0.003),
        ("GDPS[Phospho]LK", "target", 4, 600.0, 0.6, 0.003),
        ("PEPTIDEK", "target", 5, 700.0, 0.9, 0.001),
        ("KEPTAGDS[Phospho]L", "decoy", 1, 150.0, 0.1, 0.5),
        ("KEPNGDTS[Phospho]V", "decoy", 2, 160.0, 0.05, 0.6),
    ]
}

/// Ladders planted at each apex: (apex, peptidoform, true sites).
fn planted() -> Vec<(f64, &'static str, Vec<usize>)> {
    vec![
        (100.0, "LS[Phospho]DGATPEK", vec![1]),
        (300.0, "VT[Phospho]DGNSPEK", vec![1]),
        (400.0, "VT[Phospho]DGNSPEK", vec![5]),
        (500.0, "VADGS[Phospho]PTLK", vec![1]),
        (600.0, "GDPS[Phospho]LK", vec![3]),
    ]
}

fn fixture(name: &str) -> Fixture {
    let planted: Vec<(f64, &str, &str, Vec<usize>)> = planted()
        .into_iter()
        .map(|(apex, pf, sites)| (apex, pf, "Phospho", sites))
        .collect();
    fixture_of(name, &rows(), &planted)
}

/// A scored table of `r` and spectra carrying, at each apex of `planted` (apex, peptidoform,
/// modification, true slots), the ladder of that placement.
fn fixture_of(name: &str, r: &[FixtureRow], planted: &[(f64, &str, &str, Vec<usize>)]) -> Fixture {
    fixture_full(name, r, planted, 0, None)
}

/// [`fixture_of`] for run `source`, with elution bounds `apex -/+ half` on every row when
/// `bounds` is given.
fn fixture_full(
    name: &str,
    r: &[FixtureRow],
    planted: &[(f64, &str, &str, Vec<usize>)],
    source: u32,
    bounds: Option<f64>,
) -> Fixture {
    fixture_from(name, r, planted, source, bounds, 0.0)
}

/// [`fixture_full`] on an instrument that records no peak below `min_mz`.
fn fixture_from(
    name: &str,
    r: &[FixtureRow],
    planted: &[(f64, &str, &str, Vec<usize>)],
    source: u32,
    bounds: Option<f64>,
    min_mz: f32,
) -> Fixture {
    let dir = scratch(name);
    let scored = dir.join("scored.parquet").to_str().unwrap().to_string();
    let spectra = dir
        .join("spectra_ms2.parquet")
        .to_str()
        .unwrap()
        .to_string();
    let mut cols = vec![
        Col::U32("candidate_id".into(), (0..r.len() as u32).collect()),
        Col::Str(
            "peptidoform".into(),
            r.iter().map(|x| x.0.to_string()).collect(),
        ),
        Col::I32("charge".into(), vec![2; r.len()]),
        Col::Str("label".into(), r.iter().map(|x| x.1.to_string()).collect()),
        Col::Str("protein".into(), vec!["P1".to_string(); r.len()]),
        Col::U32("base_peptide_id".into(), r.iter().map(|x| x.2).collect()),
        Col::F64("apex_rt".into(), r.iter().map(|x| x.3).collect()),
        Col::F64("score".into(), r.iter().map(|x| x.4).collect()),
        Col::F64("run_psm_q".into(), r.iter().map(|x| x.5).collect()),
        Col::U32("source".into(), vec![source; r.len()]),
        Col::I32("selected_peak_rank".into(), vec![0; r.len()]),
    ];
    if let Some(half) = bounds {
        cols.push(Col::F64(
            "elution_lo".into(),
            r.iter().map(|x| x.3 - half).collect(),
        ));
        cols.push(Col::F64(
            "elution_hi".into(),
            r.iter().map(|x| x.3 + half).collect(),
        ));
    }
    write_table(&scored, cols).unwrap();
    // One wide window, a scan a second around every planted apex, each planted ladder
    // present in the five scans nearest its apex, and a fixed scatter of unrelated peaks.
    let ladders: Vec<(f64, Vec<f64>)> = planted
        .iter()
        .map(|(apex, pf, modname, sites)| (*apex, ladder_of(pf, modname, sites)))
        .collect();
    let mut times: Vec<f64> = ladders
        .iter()
        .flat_map(|(apex, _)| (-10i32..=10).map(move |k| apex + k as f64))
        .collect();
    times.sort_by(f64::total_cmp);
    times.dedup();
    let mut rt = Vec::new();
    let mut mz: Vec<Vec<f32>> = Vec::new();
    let mut it: Vec<Vec<f32>> = Vec::new();
    for t in times {
        let nearest = ladders
            .iter()
            .map(|(apex, _)| t - apex)
            .min_by(|a, b| a.abs().total_cmp(&b.abs()))
            .unwrap_or(0.0);
        let k = nearest.round() as f32;
        let mut peaks: Vec<(f32, f32)> = (0..40)
            .map(|j| (150.0 + j as f32 * 23.71 + k * 0.013, 50.0))
            .collect();
        for (apex, lad) in &ladders {
            let d = (t - apex).abs();
            if d <= 2.0 + 1e-9 {
                for &m in lad {
                    peaks.push((m as f32, 1000.0 / (1.0 + d as f32)));
                }
            }
        }
        peaks.retain(|p| p.0 >= min_mz);
        peaks.sort_by(|a, b| a.0.total_cmp(&b.0));
        rt.push(t);
        mz.push(peaks.iter().map(|p| p.0).collect());
        it.push(peaks.iter().map(|p| p.1).collect());
    }
    let ns = rt.len();
    write_table(
        &spectra,
        vec![
            Col::U32("scan_index".into(), (0..ns as u32).collect()),
            Col::Str("id".into(), (0..ns).map(|i| format!("scan={i}")).collect()),
            Col::F64("rt_seconds".into(), rt),
            Col::F64("window_lower".into(), vec![300.0; ns]),
            Col::F64("window_upper".into(), vec![1500.0; ns]),
            Col::F64("window_target".into(), vec![900.0; ns]),
            Col::ListF32("mz".into(), mz),
            Col::ListF32("intensity".into(), it),
        ],
    )
    .unwrap();
    Fixture {
        dir,
        scored,
        spectra,
    }
}

fn rule(residue: char, name: &str, position: ModPosition) -> ResidueMod {
    ResidueMod {
        residue,
        name: name.into(),
        position,
    }
}

fn run_on(f: &Fixture, out: &str, cfg: &LocaliseConfig) -> LocaliseSummary {
    let phospho: Vec<ResidueMod> = "STY"
        .chars()
        .map(|c| rule(c, "Phospho", ModPosition::Anywhere))
        .collect();
    run_with(f, out, cfg, &phospho, None)
}

fn run_with(
    f: &Fixture,
    out: &str,
    cfg: &LocaliseConfig,
    variable_mods: &[ResidueMod],
    fasta: Option<&str>,
) -> LocaliseSummary {
    run_excision(f, out, cfg, variable_mods, fasta, true)
}

/// [`run_with`] under the given `digest.n_term_met_excision`.
fn run_excision(
    f: &Fixture,
    out: &str,
    cfg: &LocaliseConfig,
    variable_mods: &[ResidueMod],
    fasta: Option<&str>,
    n_term_met_excision: bool,
) -> LocaliseSummary {
    let base = Config::default();
    run(LocaliseParams {
        scored: &f.scored,
        spectra_ms2: &f.spectra,
        mass_cal: None,
        psms_extracted: None,
        source: None,
        out,
        cfg,
        variable_mods,
        fasta,
        n_term_met_excision,
        fallback_tol_ppm: base.extract.frag_tol_ppm,
        config_hash: "test",
    })
    .unwrap()
}

struct Out {
    pform: Vec<String>,
    status: Vec<String>,
    peak: Vec<Option<i32>>,
    rep: Vec<bool>,
    best: Vec<String>,
    min_sp: Vec<Option<f64>>,
    own: Vec<Option<f64>>,
    localised: Vec<bool>,
    group_q: Vec<f64>,
    group: Vec<u32>,
    label: Vec<String>,
}

fn read(path: &str) -> Out {
    let t = TableFile::open(path).unwrap();
    Out {
        pform: t.str("peptidoform").unwrap(),
        status: t.str("status").unwrap(),
        peak: t.opt_i32("isomer_peak_id").unwrap(),
        rep: t.bool("is_peak_representative").unwrap(),
        best: t
            .opt_str("best_site_peptidoform")
            .unwrap()
            .into_iter()
            .map(Option::unwrap_or_default)
            .collect(),
        min_sp: t.opt_f64("min_site_prob").unwrap(),
        own: t.opt_f64("peptidoform_probability").unwrap(),
        localised: t.bool("localised").unwrap(),
        group_q: t.f64("isomer_group_q").unwrap(),
        group: t.u32("isomer_group_id").unwrap(),
        label: t.str("label").unwrap(),
    }
}

fn row_of(o: &Out, pf: &str) -> usize {
    o.pform.iter().position(|p| p == pf).unwrap()
}

#[test]
fn planted_isomers_are_localised_and_the_table_is_deterministic() {
    let f = fixture("planted");
    let cfg = LocaliseConfig::default();
    let out = f.dir.join("loc.parquet").to_str().unwrap().to_string();
    let s = run_on(&f, &out, &cfg);
    // the unmodified row is not in the table
    assert_eq!(s.rows, 8);
    let o = read(&out);
    assert!(!o.pform.iter().any(|p| p == "PEPTIDEK"));

    // co-eluting pair: one peak, one representative (the higher score), localised to S2
    let a = row_of(&o, "LS[Phospho]DGATPEK");
    let b = row_of(&o, "LSDGAT[Phospho]PEK");
    assert_eq!(o.status[a], "localised", "{:?}", o.status);
    assert_eq!(o.status[b], "localised");
    assert_eq!(o.best[a], "LS[Phospho]DGATPEK");
    assert_eq!(o.best[b], "LS[Phospho]DGATPEK");
    assert!(o.rep[a] && !o.rep[b]);
    assert_eq!(o.peak[a], o.peak[b]);
    assert!(o.peak[a].is_some());
    assert!(o.min_sp[a].unwrap() >= 0.75);
    assert!(o.own[b].unwrap() < 0.25, "{:?}", o.own[b]);
    assert!(o.localised[a] && o.localised[b]);

    // separated pair: two peaks, each localised to its own planted site
    let c = row_of(&o, "VT[Phospho]DGNSPEK");
    let d = row_of(&o, "VTDGNS[Phospho]PEK");
    assert!(o.rep[c] && o.rep[d]);
    assert_ne!(o.peak[c], o.peak[d]);
    assert_eq!(o.best[c], "VT[Phospho]DGNSPEK");
    assert_eq!(o.best[d], "VTDGNS[Phospho]PEK");
    assert_eq!(o.status[c], "localised");
    assert_eq!(o.status[d], "localised");

    // the decoy residue wins where the planted ladder puts the site on A
    let e = row_of(&o, "VADGS[Phospho]PTLK");
    assert_eq!(o.status[e], "decoy_residue");
    assert_eq!(o.best[e], "VA[Phospho]DGSPTLK");
    assert!(!o.localised[e]);

    // a single candidate residue: fixed by the sequence
    let g = row_of(&o, "GDPS[Phospho]LK");
    assert_eq!(o.status[g], "unambiguous");
    assert!(o.localised[g]);

    // decoys above q_max are not attempted
    for (i, l) in o.label.iter().enumerate() {
        if l == "decoy" {
            assert_eq!(o.status[i], "not_attempted_q");
            assert_eq!(o.peak[i], None);
        }
    }
    // isomer groups: one per (base peptide, composition, label); picked q on one row each
    assert_eq!(o.group[a], o.group[b]);
    assert_eq!(o.group[c], o.group[d]);
    assert_ne!(o.group[a], o.group[c]);
    let winners_a = [a, b].iter().filter(|&&i| o.group_q[i] < 1.0).count();
    assert_eq!(winners_a, 1);

    // deterministic: a second run writes the same bytes
    let out2 = f.dir.join("loc2.parquet").to_str().unwrap().to_string();
    let s2 = run_on(&f, &out2, &cfg);
    assert_eq!(s.written.content_hash, s2.written.content_hash);
    let _ = std::fs::remove_dir_all(&f.dir);
}

/// Without a decoy residue the A placement is not scored, so VADGSPTLK has a choice of S5
/// and T7 only and cannot be called `decoy_residue`.
#[test]
fn no_decoy_residue_scores_no_decoy_placement() {
    let f = fixture("nodecoy");
    let cfg = LocaliseConfig {
        decoy_residue: String::new(),
        ..LocaliseConfig::default()
    };
    let out = f.dir.join("loc.parquet").to_str().unwrap().to_string();
    run_on(&f, &out, &cfg);
    let o = read(&out);
    let e = row_of(&o, "VADGS[Phospho]PTLK");
    assert_ne!(o.status[e], "decoy_residue");
    assert!(!o.best[e].contains("A[Phospho]"));
    let _ = std::fs::remove_dir_all(&f.dir);
}

/// Acetyl with a protein N-terminal rule (residue `*`) and a K rule: the N-terminus is a
/// placement of its own, never a residue `*`, and is a hypothesis only for a peptide that
/// starts a protein (a row carries it there, or the FASTA says so).
///
/// - SAKPEDLTGR, both forms accepted on one peak, spectra carrying the N-terminal ladder:
///   localised to the N-terminus;
/// - GVKDLPETR, only the K form in the table, spectra carrying the K ladder: without the
///   FASTA the N-terminus is no hypothesis and the site is fixed by the sequence; with a
///   FASTA in which it starts a protein after the initiator methionine it is a hypothesis,
///   and the K placement wins it.
#[test]
fn terminal_rules_are_an_n_terminal_placement() {
    let r: Vec<FixtureRow> = vec![
        ("[Acetyl]-SAKPEDLTGR", "target", 1, 100.0, 0.9, 0.001),
        ("SAK[Acetyl]PEDLTGR", "target", 1, 100.3, 0.6, 0.002),
        ("GVK[Acetyl]DLPETR", "target", 2, 300.0, 0.8, 0.001),
    ];
    let planted = vec![
        (100.0, "[Acetyl]-SAKPEDLTGR", "Acetyl", vec![10]),
        (300.0, "GVK[Acetyl]DLPETR", "Acetyl", vec![2]),
    ];
    let f = fixture_of("nterm", &r, &planted);
    let cfg = LocaliseConfig {
        mods: vec!["Acetyl".into()],
        ..LocaliseConfig::default()
    };
    let rules = vec![
        rule('*', "Acetyl", ModPosition::ProteinNTerm),
        rule('K', "Acetyl", ModPosition::Anywhere),
    ];
    let out = f.dir.join("loc.parquet").to_str().unwrap().to_string();
    let s = run_with(&f, &out, &cfg, &rules, None);
    assert_eq!(s.rows, 3, "both Acetyl forms are in the table");
    let o = read(&out);
    let t = TableFile::open(&out).unwrap();
    let sites = t.opt_str("site_probabilities").unwrap();
    let a = row_of(&o, "[Acetyl]-SAKPEDLTGR");
    let b = row_of(&o, "SAK[Acetyl]PEDLTGR");
    assert_eq!(o.peak[a], o.peak[b]);
    assert_eq!(o.status[a], "localised", "{:?}", sites[a]);
    assert_eq!(o.best[a], "[Acetyl]-SAKPEDLTGR");
    assert_eq!(o.best[b], "[Acetyl]-SAKPEDLTGR");
    // the candidate slots: the decoy residue A2, K3 and the N-terminus; no `*`
    let cells: Vec<&str> = sites[a]
        .as_deref()
        .unwrap()
        .split(';')
        .map(|c| c.split(':').next().unwrap())
        .collect();
    assert_eq!(cells, vec!["A2", "K3", "N-term"]);
    let g = row_of(&o, "GVK[Acetyl]DLPETR");
    assert_eq!(o.status[g], "unambiguous");
    let report: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{out}.report.json")).unwrap())
            .unwrap();
    assert_eq!(report["params"]["candidate_residues"][0], "K");
    assert_eq!(report["params"]["n_term"][0], "protein_n_term");

    // with a FASTA in which GVKDLPETR starts a protein after its methionine
    let fasta = f.dir.join("p.fasta").to_str().unwrap().to_string();
    std::fs::write(&fasta, ">P1\nMGVKDLPETRSAKPEDLTGR\n").unwrap();
    let out2 = f.dir.join("loc2.parquet").to_str().unwrap().to_string();
    run_with(&f, &out2, &cfg, &rules, Some(&fasta));
    let o2 = read(&out2);
    let g2 = row_of(&o2, "GVK[Acetyl]DLPETR");
    assert_eq!(o2.status[g2], "localised");
    assert_eq!(o2.best[g2], "GVK[Acetyl]DLPETR");
    // SAKPEDLTGR does not start P1, but its N-terminal form is in the table
    assert_eq!(
        o2.best[row_of(&o2, "SAK[Acetyl]PEDLTGR")],
        "[Acetyl]-SAKPEDLTGR"
    );
    // a digest without initiator-methionine excision never took the peptide after the
    // methionine as a protein start: its N-terminus is no placement, and K is fixed again
    let out2b = f.dir.join("loc2b.parquet").to_str().unwrap().to_string();
    run_excision(&f, &out2b, &cfg, &rules, Some(&fasta), false);
    let o2b = read(&out2b);
    assert_eq!(o2b.status[row_of(&o2b, "GVK[Acetyl]DLPETR")], "unambiguous");

    // a terminal rule alone: no residue candidate, the N-terminus only
    let only_term = vec![rule('*', "Acetyl", ModPosition::PeptideNTerm)];
    let out3 = f.dir.join("loc3.parquet").to_str().unwrap().to_string();
    run_with(&f, &out3, &cfg, &only_term, None);
    let rep3: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{out3}.report.json")).unwrap())
            .unwrap();
    assert_eq!(rep3["params"]["candidate_residues"][0], "");
    assert_eq!(rep3["params"]["n_term"][0], "peptide_n_term");
    let o3 = read(&out3);
    // no residue rule, so K is no candidate: the peak's placements are the N-terminus and the
    // decoy A2, and the N-terminus is fixed by the sequence
    let a3 = row_of(&o3, "[Acetyl]-SAKPEDLTGR");
    assert_eq!(o3.status[a3], "unambiguous");
    assert_eq!(o3.best[a3], "[Acetyl]-SAKPEDLTGR");
    let _ = std::fs::remove_dir_all(&f.dir);
}

/// A site outside the configured rules (Y, with Phospho configured on S and T only, as for
/// an imported library searched under another configuration) stays a placement of its peak:
/// the peak is not called on the one configured residue left.
#[test]
fn an_identified_site_outside_the_rules_stays_a_placement() {
    let r: Vec<FixtureRow> = vec![("AGY[Phospho]SPEK", "target", 1, 100.0, 0.9, 0.001)];
    let planted = vec![(100.0, "AGY[Phospho]SPEK", "Phospho", vec![2])];
    let f = fixture_of("offrule", &r, &planted);
    let rules: Vec<ResidueMod> = "ST"
        .chars()
        .map(|c| rule(c, "Phospho", ModPosition::Anywhere))
        .collect();
    let out = f.dir.join("loc.parquet").to_str().unwrap().to_string();
    run_with(&f, &out, &LocaliseConfig::default(), &rules, None);
    let o = read(&out);
    let t = TableFile::open(&out).unwrap();
    let sites = t.opt_str("site_probabilities").unwrap();
    let a = row_of(&o, "AGY[Phospho]SPEK");
    let cells: Vec<&str> = sites[a]
        .as_deref()
        .unwrap()
        .split(';')
        .map(|c| c.split(':').next().unwrap())
        .collect();
    assert_eq!(cells, vec!["A1", "Y3", "S4"]);
    assert_ne!(o.status[a], "unambiguous");
    assert_eq!(o.best[a], "AGY[Phospho]SPEK", "{:?}", sites[a]);
    let _ = std::fs::remove_dir_all(&f.dir);
}

/// Two isomers 9 s apart with overlapping elution bounds: the 5 s rule makes two peaks; the
/// elution-bounds rule makes one when their shared fragments show one peak, and two when the
/// shared-fragment profile dips between the apexes.
#[test]
fn the_elution_bounds_rule_merges_one_peak_and_keeps_two() {
    let r: Vec<FixtureRow> = vec![
        ("VT[Phospho]DGNSPEK", "target", 2, 300.0, 0.8, 0.001),
        ("VTDGNS[Phospho]PEK", "target", 2, 309.0, 0.7, 0.001),
    ];
    let peaks_of = |name: &str, planted: &[(f64, &str, &str, Vec<usize>)], rule: &str| {
        let f = fixture_full(name, &r, planted, 0, Some(10.0));
        let cfg: LocaliseConfig = serde_json::from_value(serde_json::json!({
            "peak_rule": rule
        }))
        .unwrap();
        let out = f.dir.join("loc.parquet").to_str().unwrap().to_string();
        run_on(&f, &out, &cfg);
        let o = read(&out);
        let _ = std::fs::remove_dir_all(&f.dir);
        (o.peak[0], o.peak[1], o.best.clone())
    };
    let one = vec![(300.0, "VT[Phospho]DGNSPEK", "Phospho", vec![1])];
    let (a, b, _) = peaks_of("eb_one_tol", &one, "apex_tolerance");
    assert_ne!(a, b);
    let (a, b, best) = peaks_of("eb_one", &one, "elution_bounds");
    assert_eq!(a, b);
    assert_eq!(best[1], "VT[Phospho]DGNSPEK");
    let two = vec![
        (300.0, "VT[Phospho]DGNSPEK", "Phospho", vec![1]),
        (309.0, "VT[Phospho]DGNSPEK", "Phospho", vec![5]),
    ];
    let (a, b, best) = peaks_of("eb_two", &two, "elution_bounds");
    assert_ne!(a, b);
    assert_eq!(best[0], "VT[Phospho]DGNSPEK");
    assert_eq!(best[1], "VTDGNS[Phospho]PEK");
}

/// The fitted temperature leaves the planted calls standing and is recorded in the report;
/// it is on the grid.
#[test]
fn auto_temperature_runs_on_the_fixture() {
    let f = fixture("nl_auto");
    let cfg: LocaliseConfig = serde_json::from_value(serde_json::json!({
        "temperature": "auto"
    }))
    .unwrap();
    assert_eq!(cfg.fixed_temperature(), None);
    let out = f.dir.join("loc.parquet").to_str().unwrap().to_string();
    let s = run_on(&f, &out, &cfg);
    assert!((0.25..=8.0).contains(&s.temperature), "{}", s.temperature);
    let o = read(&out);
    assert_eq!(
        o.best[row_of(&o, "LSDGAT[Phospho]PEK")],
        "LS[Phospho]DGATPEK"
    );
    let rep: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{out}.report.json")).unwrap())
            .unwrap();
    assert_eq!(rep["stats"]["temperature"]["mode"], "auto");
    assert_eq!(rep["schema_version"], 2);
    assert_eq!(
        rep["stats"]["detection_rate_by_class"]
            .as_array()
            .unwrap()
            .len(),
        8
    );
    let _ = std::fs::remove_dir_all(&f.dir);
}

/// Two runs of an experiment: run 1 lacks VADGSPTLK and has the other peptides at the same
/// retention times. The consensus peaks sum both runs' log-likelihoods where both observed
/// the peak (one consensus peak per separated isomer), and only run 0's for VADGSPTLK; the
/// per-run tables are those `run` writes for each run alone at the same temperature.
#[test]
fn the_runs_of_an_experiment_combine_into_consensus_peaks() {
    let planted: Vec<(f64, &str, &str, Vec<usize>)> = planted()
        .into_iter()
        .map(|(apex, pf, sites)| (apex, pf, "Phospho", sites))
        .collect();
    let r0 = rows();
    let r1: Vec<FixtureRow> = rows()
        .into_iter()
        .filter(|x| !x.0.starts_with("VADGS"))
        .collect();
    let f0 = fixture_full("x_r0", &r0, &planted, 0, None);
    let f1 = fixture_full("x_r1", &r1, &planted, 1, None);
    // a fixed run temperature: the per-run tables then equal those of `run` alone
    let cfg = LocaliseConfig {
        temperature: 1.0,
        ..LocaliseConfig::default()
    };
    let phospho: Vec<ResidueMod> = "STY"
        .chars()
        .map(|c| rule(c, "Phospho", ModPosition::Anywhere))
        .collect();
    let base = Config::default();
    let out0 = f0.dir.join("loc.parquet").to_str().unwrap().to_string();
    let out1 = f1.dir.join("loc.parquet").to_str().unwrap().to_string();
    let outx = f0.dir.join("loc_x.parquet").to_str().unwrap().to_string();
    let params = |f: &Fixture, out: &str, s: u32| -> (String, String, String, u32) {
        (f.scored.clone(), f.spectra.clone(), out.to_string(), s)
    };
    let inputs = [params(&f0, &out0, 0), params(&f1, &out1, 1)];
    let s = run_experiment(ExperimentLocaliseParams {
        runs: inputs
            .iter()
            .map(|(scored, spectra, out, src)| LocaliseParams {
                scored,
                spectra_ms2: spectra,
                mass_cal: None,
                psms_extracted: None,
                source: Some(*src),
                out,
                cfg: &cfg,
                variable_mods: &phospho,
                fasta: None,
                n_term_met_excision: true,
                fallback_tol_ppm: base.extract.frag_tol_ppm,
                config_hash: "test",
            })
            .collect(),
        out: Some(&outx),
        config_hash: "test",
    })
    .unwrap();
    let c = s.combined.as_ref().unwrap();
    assert!(c.consensus_peaks > 0);
    let x = TableFile::open(&outx).unwrap();
    let pf = x.str("peptidoform").unwrap();
    let n_runs = x.u32("n_runs").unwrap();
    let best = x.opt_str("best_site_peptidoform").unwrap();
    let status = x.str("status").unwrap();
    let label = x.str("label").unwrap();
    let at = |p: &str| pf.iter().position(|q| q == p).unwrap();
    let ls = at("LS[Phospho]DGATPEK");
    assert_eq!(n_runs[ls], 2);
    assert_eq!(status[ls], "localised");
    assert_eq!(best[ls].as_deref(), Some("LS[Phospho]DGATPEK"));
    // the separated pair: two consensus peaks, each from both runs, each its own site
    let vt = at("VT[Phospho]DGNSPEK");
    let vs = at("VTDGNS[Phospho]PEK");
    assert_ne!(vt, vs);
    assert_eq!((n_runs[vt], n_runs[vs]), (2, 2));
    assert_eq!(best[vs].as_deref(), Some("VTDGNS[Phospho]PEK"));
    // observed in run 0 only
    let va = at("VADGS[Phospho]PTLK");
    assert_eq!(n_runs[va], 1);
    assert_eq!(status[va], "decoy_residue");
    // one run's evidence is read at the run temperature (the experiment temperature stays at
    // its prior here), so the consensus peak has the probability its run gave it; a peak two
    // runs observed is read at the square root of two times that
    let xmin = x.opt_f64("min_site_prob").unwrap();
    let run0 = TableFile::open(&out0).unwrap();
    let run0_pf = run0.str("peptidoform").unwrap();
    let run0_min = run0.opt_f64("min_site_prob").unwrap();
    let in_run0 = |p: &str| run0_min[run0_pf.iter().position(|q| q == p).unwrap()];
    assert_eq!(xmin[va], in_run0("VADGS[Phospho]PTLK"));
    let report: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{outx}.report.json")).unwrap())
            .unwrap();
    let xt = &report["stats"]["experiment_temperature"];
    assert_eq!(xt["mode"], "auto");
    assert_eq!(xt["value"], 1.0, "{xt}");
    assert_eq!(xt["per_peak"], "value * sqrt(n_runs)");
    // (both runs carry the same ladder, so the sum is sharper than either run alone)
    assert!(xmin[ls] >= in_run0("LS[Phospho]DGATPEK"), "{:?}", xmin[ls]);
    // decoys above q_max are no peaks, so no consensus peaks
    assert!(label.iter().all(|l| l == "target"));
    // the per-run tables equal `run` on each run alone at the same (fixed) temperature
    let alone = f1.dir.join("alone.parquet").to_str().unwrap().to_string();
    let a1 = run(LocaliseParams {
        scored: &f1.scored,
        spectra_ms2: &f1.spectra,
        mass_cal: None,
        psms_extracted: None,
        source: Some(1),
        out: &alone,
        cfg: &cfg,
        variable_mods: &phospho,
        fasta: None,
        n_term_met_excision: true,
        fallback_tol_ppm: base.extract.frag_tol_ppm,
        config_hash: "test",
    })
    .unwrap();
    assert_eq!(a1.written.content_hash, s.runs[1].written.content_hash);
    // deterministic
    let outx2 = f0.dir.join("loc_x2.parquet").to_str().unwrap().to_string();
    let s2 = run_experiment(ExperimentLocaliseParams {
        runs: inputs
            .iter()
            .map(|(scored, spectra, _, src)| LocaliseParams {
                scored,
                spectra_ms2: spectra,
                mass_cal: None,
                psms_extracted: None,
                source: Some(*src),
                out: if *src == 0 { &out0 } else { &out1 },
                cfg: &cfg,
                variable_mods: &phospho,
                fasta: None,
                n_term_met_excision: true,
                fallback_tol_ppm: base.extract.frag_tol_ppm,
                config_hash: "test",
            })
            .collect(),
        out: Some(&outx2),
        config_hash: "test",
    })
    .unwrap();
    assert_eq!(
        s2.combined.unwrap().written.content_hash,
        c.written.content_hash
    );
    let _ = std::fs::remove_dir_all(&f0.dir);
    let _ = std::fs::remove_dir_all(&f1.dir);
}

#[test]
fn flr_curve_is_monotone_and_counts_decoy_wins() {
    // probabilities descending: 0.99 real, 0.95 decoy, 0.9 real, 0.8 real; single sites, so
    // the posterior of the placement is the site probability
    let peaks = vec![
        (0.9, 0.9, false),
        (0.99, 0.99, false),
        (0.8, 0.8, false),
        (0.95, 0.95, true),
    ];
    let c = flr_curve(&peaks, 3.0);
    // at 0.99: one real, err 0.01
    assert!((c[1].0 - 0.01).abs() < 1e-12);
    assert_eq!(c[1].1, Some(0.0));
    // at 0.8: three real (err 0.01 + 0.1 + 0.2), one decoy x 3 / 3 real
    assert!((c[2].0 - 0.31 / 3.0).abs() < 1e-12);
    assert!((c[2].1.unwrap() - 1.0).abs() < 1e-12);
    // monotone in probability
    let mut by: Vec<(f64, f64)> = peaks.iter().zip(&c).map(|(p, f)| (p.0, f.0)).collect();
    by.sort_by(|a, b| b.0.total_cmp(&a.0));
    for w in by.windows(2) {
        assert!(w[0].1 <= w[1].1 + 1e-15);
    }
    // no decoy positions: no empirical rate
    assert!(flr_curve(&peaks, f64::NAN).iter().all(|x| x.1.is_none()));
    // a rate is at most 1: one real call, one decoy win, three wrong real placements per
    // decoy placement
    let few = vec![(0.9, 0.9, false), (0.95, 0.95, true)];
    assert_eq!(flr_curve(&few, 3.0)[0].1, Some(1.0));
    // two sites: the model's error is that of the placement (posterior 0.7), not of its
    // weaker site (0.8), because that is what a decoy win counts
    let two = vec![(0.8, 0.7, false)];
    assert!((flr_curve(&two, 1.0)[0].0 - 0.3).abs() < 1e-12);
}

/// The factor from decoy-residue wins to wrong real calls counts placements: of the
/// placements a wrong call can land on, those off the decoy residue over those on it.
#[test]
fn the_placement_ratio_counts_wrong_placements() {
    // `k` sites on `real` real and `decoy` decoy-residue positions (the decoy ones last)
    let peak = |real: usize, decoy: usize, k: usize| {
        let positions: Vec<usize> = (0..real + decoy).collect();
        let (hyps_flat, _) = hypotheses::enumerate_flat(&positions, k, usize::MAX).unwrap();
        let on_decoy: Vec<bool> = hyps_flat
            .chunks_exact(k)
            .map(|h| h.iter().any(|&i| (i as usize) >= real))
            .collect();
        PeakResult {
            n_real: on_decoy.iter().filter(|&&d| !d).count(),
            hyps_flat,
            k: k as u16,
            on_decoy,
            ..Default::default()
        }
    };
    let ratio = |p: &PeakResult| placement_ratio(std::iter::once(p.error_shares()));
    // one site: (R - 1) / D, not R / D
    assert!((ratio(&peak(2, 1, 1)) - 1.0).abs() < 1e-12);
    assert!((ratio(&peak(4, 2, 1)) - 1.5).abs() < 1e-12);
    // two sites on four real and two decoy positions: (C(4,2) - 1) / (C(6,2) - C(4,2)) = 5/9
    assert!((ratio(&peak(4, 2, 2)) - 5.0 / 9.0).abs() < 1e-12);
    // three sites on eight and four: (56 - 1) / (220 - 56)
    assert!((ratio(&peak(8, 4, 3)) - 55.0 / 164.0).abs() < 1e-12);
    // a peak without a decoy position has no decoy placement of its own: alone it gives no
    // rate, pooled its wrong calls are all real
    assert!(ratio(&peak(3, 0, 1)).is_nan());
    let pooled = placement_ratio(
        [peak(3, 0, 1), peak(2, 1, 1)]
            .iter()
            .map(PeakResult::error_shares),
    );
    assert!((pooled - (1.0 + 0.5) / 0.5).abs() < 1e-12);
    // each peak weighs one call, however many placements it has
    let mixed = placement_ratio(
        [peak(2, 1, 1), peak(8, 4, 3)]
            .iter()
            .map(PeakResult::error_shares),
    );
    assert!((mixed - (0.5 + 55.0 / 219.0) / (0.5 + 164.0 / 219.0)).abs() < 1e-12);
    // a single placement cannot be called wrong
    assert_eq!(peak(1, 0, 1).error_shares(), (0.0, 0.0));
}

#[test]
fn apex_mobilities_apart_are_two_peaks() {
    assert!(im_apart(Some(0.80), Some(0.90), 0.05));
    assert!(!im_apart(Some(0.80), Some(0.84), 0.05));
    // unknown on either side decides nothing
    assert!(!im_apart(None, Some(0.90), 0.05));
    assert!(!im_apart(Some(0.80), None, 0.05));
}

/// An imported library's decoys carry `DECOY_` before the sequence. They are rows of the
/// table, compete with their targets for the isomer group, and keep the marker on their
/// placement. Dropped, as they were, every target group won its competition and the q was
/// one over the number of targets: GDPSLK, which loses to its decoy here, read 1/3.
#[test]
fn imported_library_decoys_compete_for_the_isomer_group() {
    let r: Vec<FixtureRow> = vec![
        ("LS[Phospho]DGATPEK", "target", 1, 100.0, 0.9, 0.5),
        ("VT[Phospho]DGNSPEK", "target", 2, 300.0, 0.8, 0.5),
        ("GDPS[Phospho]LK", "target", 4, 600.0, 0.6, 0.5),
        ("DECOY_KLS[Phospho]PDG", "decoy", 4, 610.0, 0.7, 0.002),
        ("DECOY_KEPT[Phospho]AGDSL", "decoy", 1, 150.0, 0.1, 0.5),
    ];
    let planted = vec![(100.0, "LS[Phospho]DGATPEK", "Phospho", vec![1])];
    let f = fixture_of("decoymarker", &r, &planted);
    let out = f.dir.join("loc.parquet").to_str().unwrap().to_string();
    let s = run_on(&f, &out, &LocaliseConfig::default());
    assert_eq!(s.rows, 5, "the decoys are rows of the table");
    let o = read(&out);
    assert_eq!(o.label.iter().filter(|l| *l == "decoy").count(), 2);
    let lost = row_of(&o, "GDPS[Phospho]LK");
    let won = row_of(&o, "DECOY_KLS[Phospho]PDG");
    // target and decoy share the q key (base peptide and composition), not the group id
    assert_ne!(o.group[lost], o.group[won]);
    assert_eq!(o.group_q[lost], 1.0, "its decoy scored higher");
    // two target groups above one decoy group: (0 + 1) / 2
    assert_eq!(o.group_q[row_of(&o, "LS[Phospho]DGATPEK")], 0.5);
    assert_eq!(o.group_q[row_of(&o, "VT[Phospho]DGNSPEK")], 0.5);
    // the accepted decoy is localised like a target (one serine: fixed by the sequence) and
    // its placement is named as its row is
    assert_eq!(o.status[won], "unambiguous");
    assert_eq!(o.best[won], "DECOY_KLS[Phospho]PDG");
    assert_eq!(s.isomer_groups_at_1pct, 0);
    let _ = std::fs::remove_dir_all(&f.dir);
}

/// Two accepted rows that differ in where an unlocalised modification sits (the oxidised
/// methionine) are one isomer group, by composition, and two peaks: their fragment ladders
/// differ, so neither is localised on the other's.
#[test]
fn rows_with_another_modification_elsewhere_are_separate_peaks() {
    let r: Vec<FixtureRow> = vec![
        ("S[Phospho]M[Oxidation]TMK", "target", 9, 100.0, 0.9, 0.001),
        ("S[Phospho]MTM[Oxidation]K", "target", 9, 100.2, 0.8, 0.001),
    ];
    let planted = vec![(100.0, "S[Phospho]M[Oxidation]TMK", "Phospho", vec![0])];
    let f = fixture_of("othermod", &r, &planted);
    let out = f.dir.join("loc.parquet").to_str().unwrap().to_string();
    run_on(&f, &out, &LocaliseConfig::default());
    let o = read(&out);
    let (a, b) = (0, 1);
    assert_eq!(o.group[a], o.group[b], "one isomer group");
    assert_ne!(o.peak[a], o.peak[b], "two peaks");
    assert!(o.rep[a] && o.rep[b]);
    // each placement keeps its own row's oxidation
    assert!(o.best[a].contains("M[Oxidation]T"), "{}", o.best[a]);
    assert!(o.best[b].ends_with("M[Oxidation]K"), "{}", o.best[b]);
    let _ = std::fs::remove_dir_all(&f.dir);
}

/// With two localised modifications each has its own picked competition: three acetylated
/// target groups and no acetylated decoy read 1/3, whatever the phospho decoy between them
/// and the phospho targets does to the phospho groups (pooled they read 2/5).
#[test]
fn the_isomer_group_q_is_per_localised_modification() {
    let r: Vec<FixtureRow> = vec![
        ("LS[Phospho]DGATPEK", "target", 1, 100.0, 0.9, 0.5),
        ("VT[Phospho]DGNSPEK", "target", 2, 300.0, 0.8, 0.5),
        ("DECOY_KEPSNGDT[Phospho]V", "decoy", 3, 160.0, 0.5, 0.5),
        ("GVK[Acetyl]DLPETR", "target", 5, 400.0, 0.3, 0.5),
        ("AAK[Acetyl]PEDLR", "target", 6, 500.0, 0.2, 0.5),
        ("LLK[Acetyl]VEDGR", "target", 7, 600.0, 0.1, 0.5),
    ];
    let planted = vec![(100.0, "LS[Phospho]DGATPEK", "Phospho", vec![1])];
    let f = fixture_of("permod", &r, &planted);
    let cfg = LocaliseConfig {
        mods: vec!["Phospho".into(), "Acetyl".into()],
        ..LocaliseConfig::default()
    };
    let mut rules: Vec<ResidueMod> = "STY"
        .chars()
        .map(|c| rule(c, "Phospho", ModPosition::Anywhere))
        .collect();
    rules.push(rule('K', "Acetyl", ModPosition::Anywhere));
    let out = f.dir.join("loc.parquet").to_str().unwrap().to_string();
    run_with(&f, &out, &cfg, &rules, None);
    let o = read(&out);
    for pf in ["GVK[Acetyl]DLPETR", "AAK[Acetyl]PEDLR", "LLK[Acetyl]VEDGR"] {
        assert!(
            (o.group_q[row_of(&o, pf)] - 1.0 / 3.0).abs() < 1e-12,
            "{pf}"
        );
    }
    // the phospho class: two target groups above its one decoy group
    assert_eq!(o.group_q[row_of(&o, "LS[Phospho]DGATPEK")], 0.5);
    let _ = std::fs::remove_dir_all(&f.dir);
}

/// `max_hypotheses` bounds the real placements. Three phosphates on eight S/T/Y are 56
/// placements, and 220 with the four alanines of the decoy residue: that peptide is
/// localised at the default 200, with its decoy placements. Where the decoy placements
/// would exceed four times the bound, the peak is scored on the real ones alone.
#[test]
fn the_hypothesis_bound_counts_real_placements() {
    let four_a = "S[Phospho]AT[Phospho]AS[Phospho]ATASTYSK";
    let eight_a = "S[Phospho]AT[Phospho]AS[Phospho]ATASATAYASAK";
    let r: Vec<FixtureRow> = vec![
        (four_a, "target", 1, 100.0, 0.9, 0.001),
        (eight_a, "target", 2, 300.0, 0.9, 0.001),
    ];
    let planted = vec![
        (100.0, four_a, "Phospho", vec![0, 2, 4]),
        (300.0, eight_a, "Phospho", vec![0, 2, 4]),
    ];
    let f = fixture_of("bound", &r, &planted);
    let table = |max_hypotheses: usize, tag: &str| {
        let cfg = LocaliseConfig {
            max_hypotheses,
            ..LocaliseConfig::default()
        };
        let out = f.dir.join(format!("{tag}.parquet"));
        let out = out.to_str().unwrap().to_string();
        run_on(&f, &out, &cfg);
        let t = TableFile::open(&out).unwrap();
        (
            t.str("status").unwrap(),
            t.u32("n_hypotheses").unwrap(),
            t.opt_str("site_probabilities").unwrap(),
            t.opt_str("best_site_peptidoform").unwrap(),
        )
    };
    // the default 200: both localised with their decoy placements, C(12,3) and C(16,3)
    let (status, n, sites, best) = table(200, "default");
    assert_eq!(n, vec![220, 560]);
    assert!(
        status.iter().all(|s| s != "too_many_hypotheses"),
        "{status:?}"
    );
    assert_eq!(best[0].as_deref(), Some(four_a));
    assert!(sites[1].as_deref().unwrap().contains("A2:"));
    // 56: both still within the bound; 220 is within four times it, 560 is not
    let (status, n, sites, _) = table(56, "exact");
    assert_eq!(n, vec![220, 56]);
    assert!(
        status.iter().all(|s| s != "too_many_hypotheses"),
        "{status:?}"
    );
    assert!(
        !sites[1].as_deref().unwrap().contains('A'),
        "{:?}",
        sites[1]
    );
    // 55: fewer than the real placements
    let (status, n, _, _) = table(55, "below");
    assert_eq!(status, vec!["too_many_hypotheses"; 2]);
    assert_eq!(n, vec![0, 0]);
    let _ = std::fs::remove_dir_all(&f.dir);
}

/// An ion below the m/z range the run recorded is no evidence. On an instrument that records
/// from 150 m/z, b1 (L, 114.09) and y1 (K, 147.11) of LSDGATPEK cannot be seen: they are not
/// counted among the common ions, where they read as two fragments not detected.
#[test]
fn ions_outside_the_recorded_range_are_no_evidence() {
    let r: Vec<FixtureRow> = vec![("LS[Phospho]DGATPEK", "target", 1, 100.0, 0.9, 0.001)];
    let planted = vec![(100.0, "LS[Phospho]DGATPEK", "Phospho", vec![1])];
    let common = |name: &str, min_mz: f32| {
        let f = fixture_from(name, &r, &planted, 0, None, min_mz);
        let out = f.dir.join("loc.parquet").to_str().unwrap().to_string();
        run_on(&f, &out, &LocaliseConfig::default());
        let t = TableFile::open(&out).unwrap();
        let v = (
            t.u32("n_common").unwrap()[0],
            t.u32("n_common_observed").unwrap()[0],
            t.str("status").unwrap()[0].clone(),
        );
        let _ = std::fs::remove_dir_all(&f.dir);
        v
    };
    // b1, b6..b8, y1..y3, y8 are common to the placements on S2, A5 and T6
    assert_eq!(common("range_all", 0.0), (8, 8, "localised".to_string()));
    assert_eq!(common("range_cut", 150.0), (6, 6, "localised".to_string()));
}

#[test]
fn auto_temperature_multi_run_experiment_matches_single_run_at_fitted_temperature() {
    let planted: Vec<(f64, &str, &str, Vec<usize>)> = planted()
        .into_iter()
        .map(|(apex, pf, sites)| (apex, pf, "Phospho", sites))
        .collect();
    let r0 = rows();
    let r1: Vec<FixtureRow> = rows()
        .into_iter()
        .filter(|x| !x.0.starts_with("VADGS"))
        .collect();
    let f0 = fixture_full("xauto_r0", &r0, &planted, 0, None);
    let f1 = fixture_full("xauto_r1", &r1, &planted, 1, None);
    let cfg: LocaliseConfig = serde_json::from_value(serde_json::json!({
        "temperature": "auto"
    }))
    .unwrap();
    assert_eq!(cfg.fixed_temperature(), None);
    let phospho: Vec<ResidueMod> = "STY"
        .chars()
        .map(|c| rule(c, "Phospho", ModPosition::Anywhere))
        .collect();
    let base = Config::default();
    let out0 = f0.dir.join("loc0.parquet").to_str().unwrap().to_string();
    let out1 = f1.dir.join("loc1.parquet").to_str().unwrap().to_string();
    let outx = f0.dir.join("loc_x.parquet").to_str().unwrap().to_string();
    let inputs = [
        (f0.scored.clone(), f0.spectra.clone(), out0.clone(), 0u32),
        (f1.scored.clone(), f1.spectra.clone(), out1.clone(), 1u32),
    ];
    let run_exp = |x_out: &str| {
        run_experiment(ExperimentLocaliseParams {
            runs: inputs
                .iter()
                .map(|(scored, spectra, out, src)| LocaliseParams {
                    scored,
                    spectra_ms2: spectra,
                    mass_cal: None,
                    psms_extracted: None,
                    source: Some(*src),
                    out,
                    cfg: &cfg,
                    variable_mods: &phospho,
                    fasta: None,
                    n_term_met_excision: true,
                    fallback_tol_ppm: base.extract.frag_tol_ppm,
                    config_hash: "test",
                })
                .collect(),
            out: Some(x_out),
            config_hash: "test",
        })
        .unwrap()
    };
    let s1 = run_exp(&outx);
    let outx2 = f0.dir.join("loc_x2.parquet").to_str().unwrap().to_string();
    let s2 = run_exp(&outx2);
    assert_eq!(s1.temperature, s2.temperature);
    assert_eq!(
        s1.runs[0].written.content_hash,
        s2.runs[0].written.content_hash
    );
    assert_eq!(
        s1.runs[1].written.content_hash,
        s2.runs[1].written.content_hash
    );
    assert_eq!(
        s1.combined.as_ref().unwrap().written.content_hash,
        s2.combined.as_ref().unwrap().written.content_hash
    );

    // Each per-run table written via DeferredRun + write_deferred must be byte-identical to
    // single-run `localise::run` at the exact fitted temperature.
    let fixed_cfg = LocaliseConfig {
        temperature: s1.temperature,
        ..cfg.clone()
    };
    for (idx, (scored, spectra, _, src)) in inputs.iter().enumerate() {
        let alone = f0
            .dir
            .join(format!("alone_{idx}.parquet"))
            .to_str()
            .unwrap()
            .to_string();
        let sr = run(LocaliseParams {
            scored,
            spectra_ms2: spectra,
            mass_cal: None,
            psms_extracted: None,
            source: Some(*src),
            out: &alone,
            cfg: &fixed_cfg,
            variable_mods: &phospho,
            fasta: None,
            n_term_met_excision: true,
            fallback_tol_ppm: base.extract.frag_tol_ppm,
            config_hash: "test",
        })
        .unwrap();
        assert_eq!(
            s1.runs[idx].written.content_hash, sr.written.content_hash,
            "run {idx} byte mismatch"
        );
    }

    let o0 = read(&out0);
    assert_eq!(o0.status[row_of(&o0, "LS[Phospho]DGATPEK")], "localised");
    assert_eq!(
        o0.best[row_of(&o0, "VT[Phospho]DGNSPEK")],
        "VT[Phospho]DGNSPEK"
    );
    assert_eq!(
        o0.best[row_of(&o0, "VTDGNS[Phospho]PEK")],
        "VTDGNS[Phospho]PEK"
    );
    assert_eq!(
        o0.status[row_of(&o0, "VADGS[Phospho]PTLK")],
        "decoy_residue"
    );
    assert_eq!(o0.status[row_of(&o0, "GDPS[Phospho]LK")], "unambiguous");
    assert!(o0
        .label
        .iter()
        .zip(&o0.status)
        .filter(|(l, _)| *l == "decoy")
        .all(|(_, st)| st == "not_attempted_q"));

    let _ = std::fs::remove_dir_all(&f0.dir);
    let _ = std::fs::remove_dir_all(&f1.dir);
}

#[test]
fn fixed_temperature_and_single_run_experiment_paths_are_consistent() {
    let planted: Vec<(f64, &str, &str, Vec<usize>)> = planted()
        .into_iter()
        .map(|(apex, pf, sites)| (apex, pf, "Phospho", sites))
        .collect();
    let r = rows();
    let f0 = fixture_full("xpaths_r0", &r, &planted, 0, None);
    let f1 = fixture_full("xpaths_r1", &r, &planted, 1, None);
    let phospho: Vec<ResidueMod> = "STY"
        .chars()
        .map(|c| rule(c, "Phospho", ModPosition::Anywhere))
        .collect();
    let base = Config::default();

    // Fixed temperature with combine_runs = false across two runs.
    let fixed_cfg = LocaliseConfig {
        temperature: 1.5,
        combine_runs: false,
        ..LocaliseConfig::default()
    };
    let out0 = f0.dir.join("f0.parquet").to_str().unwrap().to_string();
    let out1 = f1.dir.join("f1.parquet").to_str().unwrap().to_string();
    let outx = f0.dir.join("fx.parquet").to_str().unwrap().to_string();
    let s_fixed = run_experiment(ExperimentLocaliseParams {
        runs: vec![
            LocaliseParams {
                scored: &f0.scored,
                spectra_ms2: &f0.spectra,
                mass_cal: None,
                psms_extracted: None,
                source: Some(0),
                out: &out0,
                cfg: &fixed_cfg,
                variable_mods: &phospho,
                fasta: None,
                n_term_met_excision: true,
                fallback_tol_ppm: base.extract.frag_tol_ppm,
                config_hash: "test",
            },
            LocaliseParams {
                scored: &f1.scored,
                spectra_ms2: &f1.spectra,
                mass_cal: None,
                psms_extracted: None,
                source: Some(1),
                out: &out1,
                cfg: &fixed_cfg,
                variable_mods: &phospho,
                fasta: None,
                n_term_met_excision: true,
                fallback_tol_ppm: base.extract.frag_tol_ppm,
                config_hash: "test",
            },
        ],
        out: Some(&outx),
        config_hash: "test",
    })
    .unwrap();
    assert!(s_fixed.combined.is_none());
    assert_eq!(s_fixed.temperature, 1.5);
    let alone0 = f0.dir.join("alone0.parquet").to_str().unwrap().to_string();
    let sr0 = run_on(&f0, &alone0, &fixed_cfg);
    assert_eq!(
        s_fixed.runs[0].written.content_hash,
        sr0.written.content_hash
    );

    // Single run under "auto": never combines, matches single-run `localise::run`.
    let auto_cfg: LocaliseConfig = serde_json::from_value(serde_json::json!({
        "temperature": "auto"
    }))
    .unwrap();
    let out_s = f0
        .dir
        .join("single_exp.parquet")
        .to_str()
        .unwrap()
        .to_string();
    let s_single = run_experiment(ExperimentLocaliseParams {
        runs: vec![LocaliseParams {
            scored: &f0.scored,
            spectra_ms2: &f0.spectra,
            mass_cal: None,
            psms_extracted: None,
            source: Some(0),
            out: &out_s,
            cfg: &auto_cfg,
            variable_mods: &phospho,
            fasta: None,
            n_term_met_excision: true,
            fallback_tol_ppm: base.extract.frag_tol_ppm,
            config_hash: "test",
        }],
        out: Some(&outx),
        config_hash: "test",
    })
    .unwrap();
    assert!(s_single.combined.is_none());
    let alone_auto = f0
        .dir
        .join("alone_auto.parquet")
        .to_str()
        .unwrap()
        .to_string();
    let sr_auto = run_on(&f0, &alone_auto, &auto_cfg);
    assert_eq!(s_single.temperature, sr_auto.temperature);
    assert_eq!(
        s_single.runs[0].written.content_hash,
        sr_auto.written.content_hash
    );

    let _ = std::fs::remove_dir_all(&f0.dir);
    let _ = std::fs::remove_dir_all(&f1.dir);
}

#[test]
fn compact_formatters_and_flat_hyp_search_match_legacy() {
    let s = hypotheses::split("[Acetyl]-SAKPEDLTGR", "Acetyl").unwrap();
    let positions = vec![1usize, 2, s.n_term_slot()];
    let positions_u16: Vec<u16> = positions.iter().map(|&p| p as u16).collect();
    let hyps = hypotheses::enumerate(&positions, 1, 100).unwrap();
    let hyp_sites: Vec<u16> = hyps
        .iter()
        .flat_map(|h| h.iter().map(|&p| p as u16))
        .collect();
    let legacy_hyps = hyps
        .iter()
        .map(|h| {
            h.iter()
                .map(|&i| s.slot_label(i))
                .collect::<Vec<_>>()
                .join(",")
        })
        .collect::<Vec<_>>()
        .join(";");
    assert_eq!(hypothesis_text(&s, &hyps), legacy_hyps);
    assert_eq!(hypothesis_text_flat(&s, &hyp_sites, 1), legacy_hyps);

    let mut sp = vec![0.0; s.n_slots()];
    sp[1] = 0.05;
    sp[2] = 0.25;
    sp[s.n_term_slot()] = 0.70;
    let legacy_sites = positions
        .iter()
        .map(|&i| format!("{}:{:.4}", s.slot_label(i), sp[i]))
        .collect::<Vec<_>>()
        .join(";");
    assert_eq!(site_string(&s, &positions, &sp), legacy_sites);
    assert_eq!(site_string_u16(&s, &positions_u16, &sp), legacy_sites);

    let hyps2 = hypotheses::enumerate(&positions, 2, 100).unwrap();
    let hyp_sites2: Vec<u16> = hyps2
        .iter()
        .flat_map(|h| h.iter().map(|&p| p as u16))
        .collect();
    let legacy_hyps2 = hyps2
        .iter()
        .map(|h| {
            h.iter()
                .map(|&i| s.slot_label(i))
                .collect::<Vec<_>>()
                .join(",")
        })
        .collect::<Vec<_>>()
        .join(";");
    assert_eq!(hypothesis_text(&s, &hyps2), legacy_hyps2);
    assert_eq!(hypothesis_text_flat(&s, &hyp_sites2, 2), legacy_hyps2);

    let pk = CombinePeak {
        modi: 0,
        base: "SAKPEDLTGR".into(),
        n_sites: 2,
        decoy: false,
        charge: 2,
        apex_rt: 100.0,
        score: 0.9,
        pform: "[Acetyl]-SAKPEDLTGR".into(),
        protein: "P1".into(),
        split: s,
        bounds: None,
        im: None,
        hyp_sites: hyp_sites2,
        on_decoy: vec![false; hyps2.len()],
        positions: positions_u16,
        ll: vec![0.0; hyps2.len()],
        n_sdi: 0,
        n_sdi_observed: 0,
        n_real: hyps2.len(),
        unscored: None,
    };
    for (idx, h) in hyps2.iter().enumerate() {
        let q: Vec<u16> = h.iter().map(|&p| p as u16).collect();
        assert_eq!(pk.find_hyp_flat(&q), Some(idx));
    }
    assert_eq!(pk.find_hyp_flat(&[0, 1]), None);
    assert_eq!(pk.find_hyp_flat(&[1]), None);
    assert_eq!(pk.find_hyp_flat(&[]), None);
}

#[test]
fn streaming_ms2_and_unsorted_fallback_match_full_load() {
    let dir = scratch("stream_vs_unsorted");
    let scored = dir.join("scored.parquet").to_str().unwrap().to_string();
    let extracted = dir
        .join("psms_extracted.parquet")
        .to_str()
        .unwrap()
        .to_string();
    let sorted_ms2 = dir
        .join("spectra_sorted.parquet")
        .to_str()
        .unwrap()
        .to_string();
    let unsorted_ms2 = dir
        .join("spectra_unsorted.parquet")
        .to_str()
        .unwrap()
        .to_string();
    // Row 0 & 1: wide elution-bound pair sharing b/y ions; row 2 has missing apex_im (triggers
    // `apex_im_of_scans` fallback); row 3 is unaccepted (excluded from `wanted`).
    let r: Vec<FixtureRow> = vec![
        ("LS[Phospho]DGATPEK", "target", 1, 100.0, 0.9, 0.001),
        ("LSDGAT[Phospho]PEK", "target", 1, 108.0, 0.7, 0.002),
        ("VT[Phospho]DGNSPEK", "target", 2, 200.0, 0.85, 0.001),
        ("VTDGNS[Phospho]PEK", "target", 2, 200.5, 0.3, 0.5),
    ];
    write_table(
        &scored,
        vec![
            Col::U32("candidate_id".into(), (0..r.len() as u32).collect()),
            Col::Str(
                "peptidoform".into(),
                r.iter().map(|x| x.0.to_string()).collect(),
            ),
            Col::I32("charge".into(), vec![2; r.len()]),
            Col::Str("label".into(), r.iter().map(|x| x.1.to_string()).collect()),
            Col::Str("protein".into(), vec!["P1".to_string(); r.len()]),
            Col::U32("base_peptide_id".into(), r.iter().map(|x| x.2).collect()),
            Col::F64("apex_rt".into(), r.iter().map(|x| x.3).collect()),
            Col::F64("elution_lo".into(), r.iter().map(|x| x.3 - 12.0).collect()),
            Col::F64("elution_hi".into(), r.iter().map(|x| x.3 + 12.0).collect()),
            Col::F64("score".into(), r.iter().map(|x| x.4).collect()),
            Col::F64("run_psm_q".into(), r.iter().map(|x| x.5).collect()),
            Col::U32("source".into(), vec![0; r.len()]),
            Col::I32("selected_peak_rank".into(), vec![0; r.len()]),
        ],
    )
    .unwrap();
    write_table(
        &extracted,
        vec![
            Col::U32("candidate_id".into(), vec![0, 1, 2, 3]),
            Col::I32("peak_rank".into(), vec![0, 0, 0, 0]),
            Col::OptF64(
                "apex_im".into(),
                vec![Some(0.85), Some(0.85), None, Some(1.05)],
            ),
        ],
    )
    .unwrap();
    let lad_ls = ladder_of("LS[Phospho]DGATPEK", "Phospho", &[1]);
    let lad_vt = ladder_of("VT[Phospho]DGNSPEK", "Phospho", &[1]);
    struct ScanSpec {
        rt: f64,
        lo: f64,
        hi: f64,
        target: f64,
        im_lo: f32,
        im_hi: f32,
        mz: Vec<f32>,
        it: Vec<f32>,
        im: Vec<f32>,
    }
    let mut specs: Vec<ScanSpec> = Vec::new();
    for t in [96.0, 100.0, 104.0, 108.0, 112.0, 198.0, 200.0, 202.0] {
        let mut pk_a: Vec<(f32, f32, f32)> = vec![(180.0, 25.0, 0.85)];
        if t == 100.0 || t == 108.0 {
            for &m in &lad_ls {
                pk_a.push((m as f32, 1000.0, 0.85));
            }
        }
        if t == 200.0 {
            for &m in &lad_vt {
                pk_a.push((m as f32, 1200.0, 0.86));
            }
        }
        pk_a.sort_by(|a, b| a.0.total_cmp(&b.0));
        // Slot A (0.75-0.92) and tied-RT Slot B (0.95-1.15), plus an unrelated window.
        specs.push(ScanSpec {
            rt: t,
            lo: 300.0,
            hi: 1500.0,
            target: 900.0,
            im_lo: 0.75,
            im_hi: 0.92,
            mz: pk_a.iter().map(|p| p.0).collect(),
            it: pk_a.iter().map(|p| p.1).collect(),
            im: pk_a.iter().map(|p| p.2).collect(),
        });
        let mut pk_b: Vec<(f32, f32, f32)> = if t == 104.0 {
            // Empty scan exercises empty-list handling in stats and streaming reader.
            Vec::new()
        } else {
            vec![(220.0, 40.0, 1.05)]
        };
        pk_b.sort_by(|a, b| a.0.total_cmp(&b.0));
        specs.push(ScanSpec {
            rt: t,
            lo: 300.0,
            hi: 1500.0,
            target: 900.0,
            im_lo: 0.95,
            im_hi: 1.15,
            mz: pk_b.iter().map(|p| p.0).collect(),
            it: pk_b.iter().map(|p| p.1).collect(),
            im: pk_b.iter().map(|p| p.2).collect(),
        });
    }
    let write_ms2 = |path: &str, order: &[usize]| {
        write_table(
            path,
            vec![
                Col::U32("scan_index".into(), (0..order.len() as u32).collect()),
                Col::F64(
                    "rt_seconds".into(),
                    order.iter().map(|&i| specs[i].rt).collect(),
                ),
                Col::F64(
                    "window_lower".into(),
                    order.iter().map(|&i| specs[i].lo).collect(),
                ),
                Col::F64(
                    "window_upper".into(),
                    order.iter().map(|&i| specs[i].hi).collect(),
                ),
                Col::F64(
                    "window_target".into(),
                    order.iter().map(|&i| specs[i].target).collect(),
                ),
                Col::OptF32(
                    "window_im_lower".into(),
                    order.iter().map(|&i| Some(specs[i].im_lo)).collect(),
                ),
                Col::OptF32(
                    "window_im_upper".into(),
                    order.iter().map(|&i| Some(specs[i].im_hi)).collect(),
                ),
                Col::ListF32(
                    "mz".into(),
                    order.iter().map(|&i| specs[i].mz.clone()).collect(),
                ),
                Col::ListF32(
                    "intensity".into(),
                    order.iter().map(|&i| specs[i].it.clone()).collect(),
                ),
                Col::ListF32(
                    "im".into(),
                    order.iter().map(|&i| specs[i].im.clone()).collect(),
                ),
            ],
        )
        .unwrap();
    };
    let asc: Vec<usize> = (0..specs.len()).collect();
    let rev: Vec<usize> = (0..specs.len()).rev().collect();
    write_ms2(&sorted_ms2, &asc);
    write_ms2(&unsorted_ms2, &rev);

    let phospho: Vec<ResidueMod> = "STY"
        .chars()
        .map(|c| rule(c, "Phospho", ModPosition::Anywhere))
        .collect();
    let base = Config::default();
    for rule_name in ["apex_tolerance", "elution_bounds"] {
        let cfg: LocaliseConfig = serde_json::from_value(serde_json::json!({
            "peak_rule": rule_name
        }))
        .unwrap();
        let out_s = dir
            .join(format!("sorted_{rule_name}.parquet"))
            .to_str()
            .unwrap()
            .to_string();
        let out_u = dir
            .join(format!("unsorted_{rule_name}.parquet"))
            .to_str()
            .unwrap()
            .to_string();
        let ss = run(LocaliseParams {
            scored: &scored,
            spectra_ms2: &sorted_ms2,
            mass_cal: None,
            psms_extracted: Some(&extracted),
            source: Some(0),
            out: &out_s,
            cfg: &cfg,
            variable_mods: &phospho,
            fasta: None,
            n_term_met_excision: true,
            fallback_tol_ppm: base.extract.frag_tol_ppm,
            config_hash: "test",
        })
        .unwrap();
        let su = run(LocaliseParams {
            scored: &scored,
            spectra_ms2: &unsorted_ms2,
            mass_cal: None,
            psms_extracted: Some(&extracted),
            source: Some(0),
            out: &out_u,
            cfg: &cfg,
            variable_mods: &phospho,
            fasta: None,
            n_term_met_excision: true,
            fallback_tol_ppm: base.extract.frag_tol_ppm,
            config_hash: "test",
        })
        .unwrap();
        assert_eq!(
            ss.written.content_hash, su.written.content_hash,
            "byte mismatch for {rule_name}"
        );
    }

    // Also verify mz_range_from_stats_or_scan on normal, all-empty, and zero-row files.
    let t_norm = TableFile::open(&sorted_ms2).unwrap();
    let got_norm = mz_range_from_stats_or_scan(&t_norm).unwrap();
    let full_scans = crate::spectra::load_ms2(&sorted_ms2).unwrap();
    assert_eq!(got_norm, xic::mz_range(&full_scans));

    let empty_scans_path = dir
        .join("empty_scans.parquet")
        .to_str()
        .unwrap()
        .to_string();
    write_table(
        &empty_scans_path,
        vec![Col::ListF32("mz".into(), vec![Vec::new(), Vec::new()])],
    )
    .unwrap();
    assert_eq!(
        mz_range_from_stats_or_scan(&TableFile::open(&empty_scans_path).unwrap()).unwrap(),
        None
    );

    let zero_rows_path = dir.join("zero_rows.parquet").to_str().unwrap().to_string();
    write_table(&zero_rows_path, vec![Col::ListF32("mz".into(), Vec::new())]).unwrap();
    assert_eq!(
        mz_range_from_stats_or_scan(&TableFile::open(&zero_rows_path).unwrap()).unwrap(),
        None
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn load_apex_im_filters_to_accepted_rows_and_keeps_last_finite() {
    let dir = scratch("apex_im_filter");
    let path = dir
        .join("psms_extracted.parquet")
        .to_str()
        .unwrap()
        .to_string();
    write_table(
        &path,
        vec![
            Col::U32("candidate_id".into(), vec![10, 10, 10, 10, 20, 30]),
            Col::I32("peak_rank".into(), vec![0, 0, 0, 0, 0, 1]),
            Col::OptF64(
                "apex_im".into(),
                vec![
                    Some(0.81),
                    Some(f64::NAN),
                    None,
                    Some(0.89),
                    Some(1.02),
                    Some(0.95),
                ],
            ),
        ],
    )
    .unwrap();
    let mk_row = |cid: u32, rank: i32, q: f64| Row {
        idx: 0,
        candidate_id: cid,
        source: 0,
        pform: "LS[Phospho]DGATPEK".into(),
        charge: 2,
        decoy: false,
        protein: "P1".into(),
        base_peptide_id: 1,
        apex_rt: 100.0,
        elution: None,
        score: 0.9,
        run_psm_q: q,
        peak_rank: rank,
        modi: 0,
        split: hypotheses::split("LS[Phospho]DGATPEK", "Phospho").unwrap(),
        base: "LSDGATPEK".into(),
    };
    let rows = vec![
        mk_row(10, 0, 0.001), // accepted -> last finite 0.89
        mk_row(20, 0, 0.5),   // unaccepted -> ignored
        mk_row(30, 1, 0.01),  // accepted -> 0.95
    ];
    let got = load_apex_im(&path, &rows, 0.01).unwrap();
    assert_eq!(got.len(), 2);
    assert_eq!(got.get(&(10, 0)), Some(&0.89));
    assert_eq!(got.get(&(20, 0)), None);
    assert_eq!(got.get(&(30, 1)), Some(&0.95));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn analyse_single_pass_source_checks() {
    let dir = scratch("single_pass_checks");
    let planted = vec![(100.0, "LS[Phospho]DGATPEK", "Phospho", vec![1])];
    let base_f = fixture_full("single_pass_ms2", &rows(), &planted, 0, None);
    let phospho: Vec<ResidueMod> = "STY"
        .chars()
        .map(|c| rule(c, "Phospho", ModPosition::Anywhere))
        .collect();
    let cfg = LocaliseConfig::default();
    let base = Config::default();

    // 1. Multi-source table: Some(1) succeeds; None fails with "holds 2 sources".
    let multi = dir.join("multi.parquet").to_str().unwrap().to_string();
    write_table(
        &multi,
        vec![
            Col::U32("candidate_id".into(), vec![0, 1]),
            Col::Str(
                "peptidoform".into(),
                vec!["LS[Phospho]DGATPEK".into(), "GDPS[Phospho]LK".into()],
            ),
            Col::I32("charge".into(), vec![2, 2]),
            Col::Str("label".into(), vec!["target".into(), "target".into()]),
            Col::Str("protein".into(), vec!["P1".into(), "P1".into()]),
            Col::U32("base_peptide_id".into(), vec![1, 2]),
            Col::F64("apex_rt".into(), vec![100.0, 200.0]),
            Col::F64("score".into(), vec![0.9, 0.8]),
            Col::F64("run_psm_q".into(), vec![0.001, 0.001]),
            Col::U32("source".into(), vec![0, 1]),
        ],
    )
    .unwrap();
    let out_ok = dir.join("multi_ok.parquet").to_str().unwrap().to_string();
    let s = run(LocaliseParams {
        scored: &multi,
        spectra_ms2: &base_f.spectra,
        mass_cal: None,
        psms_extracted: None,
        source: Some(1),
        out: &out_ok,
        cfg: &cfg,
        variable_mods: &phospho,
        fasta: None,
        n_term_met_excision: true,
        fallback_tol_ppm: base.extract.frag_tol_ppm,
        config_hash: "test",
    })
    .unwrap();
    assert_eq!(s.rows, 1);
    let err = run(LocaliseParams {
        scored: &multi,
        spectra_ms2: &base_f.spectra,
        mass_cal: None,
        psms_extracted: None,
        source: None,
        out: dir.join("multi_err.parquet").to_str().unwrap(),
        cfg: &cfg,
        variable_mods: &phospho,
        fasta: None,
        n_term_met_excision: true,
        fallback_tol_ppm: base.extract.frag_tol_ppm,
        config_hash: "test",
    })
    .err()
    .expect("multi-source without --source must fail");
    assert!(
        err.to_string().contains("holds 2 sources"),
        "unexpected error: {err}"
    );

    // 2. Single-source without `source` column + NULL Float64 treated as NaN.
    let nosrc = dir.join("nosrc.parquet").to_str().unwrap().to_string();
    write_table(
        &nosrc,
        vec![
            Col::U32("candidate_id".into(), vec![0]),
            Col::Str("peptidoform".into(), vec!["LS[Phospho]DGATPEK".into()]),
            Col::I32("charge".into(), vec![2]),
            Col::Str("label".into(), vec!["target".into()]),
            Col::Str("protein".into(), vec!["P1".into()]),
            Col::U32("base_peptide_id".into(), vec![1]),
            Col::OptF64("apex_rt".into(), vec![None]),
            Col::OptF64("score".into(), vec![None]),
            Col::OptF64("run_psm_q".into(), vec![None]),
        ],
    )
    .unwrap();
    let out_ns = dir.join("nosrc_out.parquet").to_str().unwrap().to_string();
    let sns = run(LocaliseParams {
        scored: &nosrc,
        spectra_ms2: &base_f.spectra,
        mass_cal: None,
        psms_extracted: None,
        source: None,
        out: &out_ns,
        cfg: &cfg,
        variable_mods: &phospho,
        fasta: None,
        n_term_met_excision: true,
        fallback_tol_ppm: base.extract.frag_tol_ppm,
        config_hash: "test",
    })
    .unwrap();
    assert_eq!(sns.rows, 1);
    let tns = TableFile::open(&out_ns).unwrap();
    assert!(tns.f64("apex_rt").unwrap()[0].is_nan());
    assert!(tns.f64("score").unwrap()[0].is_nan());
    assert!(tns.f64("run_psm_q").unwrap()[0].is_nan());
    assert_eq!(tns.str("status").unwrap()[0], "not_attempted_q");

    // 3. NULL required column rejected even on an unkept (unmodified) row.
    let bad = dir.join("bad_null.parquet").to_str().unwrap().to_string();
    write_table(
        &bad,
        vec![
            Col::U32("candidate_id".into(), vec![0]),
            Col::Str("peptidoform".into(), vec!["PEPTIDEK".into()]),
            Col::OptI32("charge".into(), vec![None]),
            Col::Str("label".into(), vec!["target".into()]),
            Col::Str("protein".into(), vec!["P1".into()]),
            Col::U32("base_peptide_id".into(), vec![1]),
            Col::F64("apex_rt".into(), vec![100.0]),
            Col::F64("score".into(), vec![0.9]),
            Col::F64("run_psm_q".into(), vec![0.001]),
        ],
    )
    .unwrap();
    let bad_err = run(LocaliseParams {
        scored: &bad,
        spectra_ms2: &base_f.spectra,
        mass_cal: None,
        psms_extracted: None,
        source: None,
        out: dir.join("bad_out.parquet").to_str().unwrap(),
        cfg: &cfg,
        variable_mods: &phospho,
        fasta: None,
        n_term_met_excision: true,
        fallback_tol_ppm: base.extract.frag_tol_ppm,
        config_hash: "test",
    })
    .err()
    .expect("NULL required column must be rejected even on unkept rows");
    let bad_msg = format!("{bad_err:#}");
    assert!(bad_msg.contains("charge"), "unexpected error: {bad_msg}");

    let _ = std::fs::remove_dir_all(&base_f.dir);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn experiment_parallel_auto_and_fixed_match_serial_byte_for_byte() {
    let dir = scratch("exp_par4");
    let fasta = dir.join("prot.fasta").to_str().unwrap().to_string();
    std::fs::write(&fasta, ">P1\nMGVKDLPETRSAKPEDLTGR\n").unwrap();
    let base_rows: Vec<FixtureRow> = vec![
        ("[Acetyl]-SAKPEDLTGR", "target", 1, 100.0, 0.9, 0.001),
        ("SAK[Acetyl]PEDLTGR", "target", 1, 100.4, 0.6, 0.002),
        ("GVK[Acetyl]DLPETR", "target", 2, 250.0, 0.85, 0.001),
    ];
    let planted = vec![
        (100.0, "[Acetyl]-SAKPEDLTGR", "Acetyl", vec![10]),
        (250.0, "GVK[Acetyl]DLPETR", "Acetyl", vec![2]),
    ];
    let rules = vec![
        rule('*', "Acetyl", ModPosition::ProteinNTerm),
        rule('K', "Acetyl", ModPosition::Anywhere),
    ];
    let fixtures: Vec<Fixture> = (0..4u32)
        .map(|src| {
            let r: Vec<FixtureRow> = if src == 2 {
                base_rows
                    .iter()
                    .copied()
                    .filter(|x| !x.0.starts_with("GVK"))
                    .collect()
            } else {
                base_rows.clone()
            };
            fixture_full(&format!("exp_par4_r{src}"), &r, &planted, src, None)
        })
        .collect();
    let base = Config::default();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();

    for (tag, cfg) in [
        (
            "auto",
            serde_json::from_value::<LocaliseConfig>(serde_json::json!({
                "mods": ["Acetyl"],
                "temperature": "auto"
            }))
            .unwrap(),
        ),
        (
            "fixed",
            LocaliseConfig {
                mods: vec!["Acetyl".into()],
                temperature: 1.3,
                ..LocaliseConfig::default()
            },
        ),
    ] {
        let outs: Vec<String> = (0..4)
            .map(|i| {
                dir.join(format!("{tag}_{i}.parquet"))
                    .to_str()
                    .unwrap()
                    .to_string()
            })
            .collect();
        let x_out = dir
            .join(format!("{tag}_x.parquet"))
            .to_str()
            .unwrap()
            .to_string();
        let x_out2 = dir
            .join(format!("{tag}_x2.parquet"))
            .to_str()
            .unwrap()
            .to_string();
        let run_exp = |out_x: &str| {
            pool.install(|| {
                run_experiment(ExperimentLocaliseParams {
                    runs: (0..4)
                        .map(|i| LocaliseParams {
                            scored: &fixtures[i].scored,
                            spectra_ms2: &fixtures[i].spectra,
                            mass_cal: None,
                            psms_extracted: None,
                            source: Some(i as u32),
                            out: &outs[i],
                            cfg: &cfg,
                            variable_mods: &rules,
                            fasta: Some(&fasta),
                            n_term_met_excision: true,
                            fallback_tol_ppm: base.extract.frag_tol_ppm,
                            config_hash: "test",
                        })
                        .collect(),
                    out: Some(out_x),
                    config_hash: "test",
                })
                .unwrap()
            })
        };
        let s1 = run_exp(&x_out);
        let s2 = run_exp(&x_out2);
        assert_eq!(s1.temperature.to_bits(), s2.temperature.to_bits(), "{tag}");
        assert_eq!(
            s1.combined.as_ref().unwrap().written.content_hash,
            s2.combined.as_ref().unwrap().written.content_hash,
            "{tag} combined determinism"
        );
        let serial_cfg = LocaliseConfig {
            temperature: s1.temperature,
            ..cfg.clone()
        };
        for (i, fixture) in fixtures.iter().enumerate().take(4) {
            let alone = dir
                .join(format!("{tag}_alone_{i}.parquet"))
                .to_str()
                .unwrap()
                .to_string();
            let sr = run(LocaliseParams {
                scored: &fixture.scored,
                spectra_ms2: &fixture.spectra,
                mass_cal: None,
                psms_extracted: None,
                source: Some(i as u32),
                out: &alone,
                cfg: &serial_cfg,
                variable_mods: &rules,
                fasta: Some(&fasta),
                n_term_met_excision: true,
                fallback_tol_ppm: base.extract.frag_tol_ppm,
                config_hash: "test",
            })
            .unwrap();
            assert_eq!(
                s1.runs[i].written.content_hash, sr.written.content_hash,
                "{tag} run {i} byte mismatch"
            );
        }
    }

    for f in fixtures {
        let _ = std::fs::remove_dir_all(&f.dir);
    }
    let _ = std::fs::remove_dir_all(&dir);
}
