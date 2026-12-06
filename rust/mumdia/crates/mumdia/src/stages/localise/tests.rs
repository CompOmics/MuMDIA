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
        let hyps = hypotheses::enumerate(&positions, k, usize::MAX).unwrap();
        let on_decoy: Vec<bool> = hyps.iter().map(|h| h.iter().any(|&i| i >= real)).collect();
        PeakResult {
            n_real: on_decoy.iter().filter(|&&d| !d).count(),
            hyps,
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
