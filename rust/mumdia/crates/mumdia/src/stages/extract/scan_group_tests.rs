use super::ScanGroups;
use std::collections::BTreeMap;

type TreeGroups = Vec<(f64, BTreeMap<u16, f32>)>;

/// The per-group trees `ScanGroups` replaced, built verbatim from `(rt, frag, inten)`
/// hits in the order the per-candidate pass builds them.
fn tree_groups(hits: &[(f64, u16, f32)]) -> TreeGroups {
    let mut groups: TreeGroups = Vec::new();
    for &(h_rt, frag, inten) in hits {
        match groups.last_mut() {
            Some((rt, map)) if (*rt - h_rt).abs() < 1e-9 => {
                let e = map.entry(frag).or_insert(0.0);
                if inten > *e {
                    *e = inten;
                }
            }
            _ => {
                let mut m = BTreeMap::new();
                m.insert(frag, inten);
                groups.push((h_rt, m));
            }
        }
    }
    groups
}

fn dense_groups(hits: &[(f64, u16, f32)]) -> ScanGroups {
    let width = hits.iter().map(|h| h.1 as usize + 1).max().unwrap_or(0);
    let mut groups = ScanGroups::new(width);
    for &(h_rt, frag, inten) in hits {
        match groups.rt.last() {
            Some(&rt) if (rt - h_rt).abs() < 1e-9 => {
                let i = groups.len() - 1;
                groups.merge_max(i, frag, inten);
            }
            _ => {
                groups.push_group(h_rt);
                let i = groups.len() - 1;
                groups.insert(i, frag, inten);
            }
        }
    }
    groups
}

/// Every question the per-candidate pass asks of a scan group, asked of both forms.
fn assert_same(tree: &TreeGroups, dense: &ScanGroups, what: &str) {
    assert_eq!(tree.len(), dense.len(), "{what}: group count");
    for (i, (rt, map)) in tree.iter().enumerate() {
        assert_eq!(rt.to_bits(), dense.rt(i).to_bits(), "{what}: rt {i}");
        assert_eq!(map.len(), dense.count(i), "{what}: count {i}");
        let keys: Vec<u16> = map.keys().copied().collect();
        assert_eq!(
            keys,
            dense.frags(i).collect::<Vec<_>>(),
            "{what}: frags {i}"
        );
        let tree_sum: f32 = map.values().sum();
        assert_eq!(
            tree_sum.to_bits(),
            dense.sum(i).to_bits(),
            "{what}: sum {i}"
        );
        for f in 0..(dense.width as u16 + 70) {
            assert_eq!(
                map.get(&f).map(|v| v.to_bits()),
                dense.get(i, f).map(f32::to_bits),
                "{what}: group {i} frag {f}"
            );
        }
    }
}

/// Randomised hit lists with repeated RTs, RTs within 1e-9 s of each other (which the
/// grouping merges), repeated fragments in a group, and intensities that are zero,
/// negative, negative zero and NaN: the cases where "first hit inserts, later hits take
/// the max starting from 0.0" differs from "take the max".
#[test]
fn dense_groups_answer_what_the_trees_answered() {
    let mut state = 0x5ca9_u64;
    let mut next = move |m: u64| -> u64 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) % m.max(1)
    };
    let specials = [0.0f32, -0.0, -3.5, f32::NAN, 1e-40, 7.25];
    for case in 0..300 {
        let width = 1 + next(if case % 5 == 0 { 140 } else { 14 }) as u16;
        let mut rt = 100.0f64;
        let mut hits: Vec<(f64, u16, f32)> = Vec::new();
        for _ in 0..next(80) {
            match next(4) {
                0 => rt += 1.0 + next(3) as f64,
                1 => rt += 1e-10, // same group
                _ => {}
            }
            let inten = if next(6) == 0 {
                specials[next(specials.len() as u64) as usize]
            } else {
                next(1000) as f32 * 0.5
            };
            hits.push((rt, next(width as u64) as u16, inten));
        }
        let tree = tree_groups(&hits);
        let dense = dense_groups(&hits);
        assert_same(&tree, &dense, &format!("case {case}"));

        // The grid projection: a grid holding some of the group RTs and some others.
        let mut grid: Vec<f64> = tree
            .iter()
            .map(|(r, _)| *r)
            .filter(|_| next(3) != 0)
            .collect();
        for _ in 0..next(5) {
            grid.push(95.0 + next(200) as f64 * 0.5);
        }
        grid.sort_by(|a, b| a.total_cmp(b));
        grid.dedup();
        let mut aligned: TreeGroups = grid.iter().map(|&r| (r, BTreeMap::new())).collect();
        let mut j = 0usize;
        for (r, map) in tree.clone() {
            while j < grid.len() && grid[j] < r {
                j += 1;
            }
            if j < grid.len() && grid[j].to_bits() == r.to_bits() {
                aligned[j].1 = map;
                j += 1;
            }
        }
        let mut dense_aligned = ScanGroups::empty_on(&grid, dense.width);
        let mut j = 0usize;
        for i in 0..dense.len() {
            let r = dense.rt(i);
            while j < grid.len() && grid[j] < r {
                j += 1;
            }
            if j < grid.len() && grid[j].to_bits() == r.to_bits() {
                dense_aligned.copy_group(j, &dense, i);
                j += 1;
            }
        }
        assert_same(
            &aligned,
            &dense_aligned,
            &format!("case {case} on the grid"),
        );
        // The union count the promoted-peak gate takes over an envelope.
        if !aligned.is_empty() {
            let lo = next(aligned.len() as u64) as usize;
            let hi = lo + next((aligned.len() - lo) as u64) as usize;
            let mut set = std::collections::HashSet::new();
            for (_, m) in &aligned[lo..=hi] {
                set.extend(m.keys().copied());
            }
            assert_eq!(set.len(), dense_aligned.count_union(lo, hi), "case {case}");
        }
    }
}

#[test]
fn ei15_single_pass_grid_fill_lazy_group_im_and_trimmed_trace_match_two_pass() {
    use super::{
        build_group_im, eval_scan_groups_into, ExtractConfig, ExtractEvalCtx, GridSlots, Guard,
        Hit, Ms1MzDir, Ms1Store, RtScanIndex,
    };
    use crate::index::{Candidate, Library};
    use crate::masscal::MassOffset;
    use crate::stages::rt_im_train::RtWindows;
    use mumdia_core::types::{IsolationWindow, Ms2Scan, Peak};
    use std::collections::HashMap;
    use std::sync::atomic::AtomicU64;

    let mut state = 0xe115_e116_u64;
    let mut next = move |m: u64| -> u64 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) % m.max(1)
    };
    let specials = [0.0f32, -0.0, -3.5, f32::NAN, 1e-40, 7.25];
    let iso = IsolationWindow {
        target_mz: 500.0,
        lower_mz: 490.0,
        upper_mz: 510.0,
        im_lower: None,
        im_upper: None,
    };
    let cfg = ExtractConfig::default();
    let rt_win = RtWindows::from_d3(vec![105.0], vec![[0.0, 1e9]]);
    let guard = Guard {
        win: &rt_win,
        im_gate: false,
        pad: 0.0,
    };
    let mass_off = MassOffset {
        scalar_ppm: 0.0,
        grid_mz: Vec::new(),
        grid_ppm: Vec::new(),
    };
    let ms1: Vec<super::Ms1Scan> = Vec::new();
    let ms1_store = Ms1Store::Slice(&ms1);
    let ms1_dir = Ms1MzDir::empty();
    let rt_scan = RtScanIndex::Empty;
    let contested = HashMap::new();
    let q1t_failed = AtomicU64::new(0);
    let skel = AtomicU64::new(0);
    let smoved = AtomicU64::new(0);
    let gmoved = AtomicU64::new(0);

    for case in 0..80usize {
        let width = 1 + next(if case % 4 == 0 { 140 } else { 14 }) as u16;
        let lib = Library::from_candidates(
            vec![Candidate {
                candidate_id: 0,
                base_peptide_id: 0,
                peptidoform: String::new(),
                charge: 2,
                precursor_mz: 500.0,
                predicted_irt: 0.0,
                is_decoy: false,
                protein: String::new(),
                frag_start: 0,
                n_frag: width as usize,
            }],
            vec![300.0; width as usize],
            vec![1.0; width as usize],
            vec![0; width as usize],
            vec!["y".to_string()],
        );
        let mut rt = 100.0f64;
        let mut scans: Vec<Ms2Scan> = Vec::new();
        let mut hits: Vec<Hit> = Vec::new();
        let n_hits = next(70) as usize;
        for si in 0..n_hits {
            match next(4) {
                0 => rt += 1.0 + next(3) as f64,
                1 => rt += 1e-10,
                _ => {}
            }
            scans.push(Ms2Scan {
                scan_index: si as u32,
                rt_seconds: rt,
                window: iso,
                peaks: vec![Peak {
                    mz: 300.0,
                    intensity: 1.0,
                }],
                im: None,
            });
            let inten = if next(6) == 0 {
                specials[next(specials.len() as u64) as usize]
            } else {
                next(1000) as f32 * 0.5
            };
            hits.push(Hit {
                scan: si as u32,
                frag: next(width as u64) as u16,
                inten,
                obs_mz: 300.0,
                im: (8000 + next(4000)) as u16,
            });
        }
        // Build grid containing some hit RTs and some extra/missing RTs.
        let mut grid_rts: Vec<f64> = scans
            .iter()
            .map(|s| s.rt_seconds)
            .filter(|_| next(3) != 0)
            .collect();
        for _ in 0..next(4) {
            grid_rts.push(98.0 + next(80) as f64 * 0.5);
        }
        grid_rts.sort_by(|a, b| a.total_cmp(b));
        grid_rts.dedup_by(|a, b| a.to_bits() == b.to_bits());
        let windows = if case % 5 == 0 {
            Vec::new()
        } else {
            vec![(490.0, 510.0, grid_rts.clone())]
        };
        let window_im = vec![None; windows.len()];
        let ctx = ExtractEvalCtx {
            cfg: &cfg,
            retrace_skeleton: None,
            lib: &lib,
            win: &rt_win,
            guard,
            mass_off: &mass_off,
            frag_tol: 20.0,
            has_im: false,
            chrom_im: true,
            is_v2: true,
            support_min: 0.0,
            trace_pad_s: 0.0,
            scan_window: 1,
            ms1_scans: &ms1_store,
            ms1_dir: &ms1_dir,
            ms1_rts: &[],
            rt_scan: &rt_scan,
            windows: &windows,
            window_im: &window_im,
            window_max_width: 20.0,
            grid_slots: GridSlots::All,
            grid_slots_on: false,
            q1f_ctx: None,
            q1t: false,
            q1t_failed: &q1t_failed,
            q1_dec_ctx: None,
            frag_dict_charge: &[],
            frag_dict_has_over_u8: false,
            contested: &contested,
            skeleton_rows: &skel,
            support_moved: &smoved,
            gate_score_moved: &gmoved,
        };
        // Two-pass reference (tree + IM).
        let mut sorted_hits = hits.clone();
        sorted_hits.sort_by(|a, b| {
            scans[a.scan as usize]
                .rt_seconds
                .total_cmp(&scans[b.scan as usize].rt_seconds)
        });
        let ref_width = sorted_hits
            .iter()
            .map(|h| h.frag as usize + 1)
            .max()
            .unwrap_or(0);
        let mut ref_groups: Vec<(f64, BTreeMap<u16, f32>, Vec<u16>)> = Vec::new();
        for h in &sorted_hits {
            let h_rt = scans[h.scan as usize].rt_seconds;
            match ref_groups.last_mut() {
                Some((rt, map, imv)) if (*rt - h_rt).abs() < 1e-9 => {
                    let cur = map.get(&h.frag).copied().unwrap_or(0.0);
                    if h.inten > cur {
                        imv[h.frag as usize] = h.im;
                    }
                    let e = map.entry(h.frag).or_insert(0.0);
                    if h.inten > *e {
                        *e = h.inten;
                    }
                }
                _ => {
                    let mut m = BTreeMap::new();
                    m.insert(h.frag, h.inten);
                    let mut imv = vec![0u16; ref_width];
                    imv[h.frag as usize] = h.im;
                    ref_groups.push((h_rt, m, imv));
                }
            }
        }
        let (want_tree, want_im): (TreeGroups, Vec<u16>) = if !windows.is_empty()
            && !grid_rts.is_empty()
        {
            let mut aligned: TreeGroups = grid_rts.iter().map(|&r| (r, BTreeMap::new())).collect();
            let mut aim = vec![0u16; grid_rts.len() * ref_width];
            let mut j = 0usize;
            for (r, map, imv) in ref_groups {
                while j < grid_rts.len() && grid_rts[j].total_cmp(&r).is_lt() {
                    j += 1;
                }
                if j < grid_rts.len() && grid_rts[j].to_bits() == r.to_bits() {
                    aligned[j].1 = map;
                    aim[j * ref_width..(j + 1) * ref_width].copy_from_slice(&imv);
                    j += 1;
                }
            }
            (aligned, aim)
        } else {
            let n = ref_groups.len();
            let mut aim = vec![0u16; n * ref_width];
            let mut tg = Vec::with_capacity(n);
            for (i, (r, map, imv)) in ref_groups.into_iter().enumerate() {
                aim[i * ref_width..(i + 1) * ref_width].copy_from_slice(&imv);
                tg.push((r, map));
            }
            (tg, aim)
        };

        // Single-pass fill + lazy `build_group_im`.
        let mut got_groups = ScanGroups::default();
        let mut got_grid = Vec::new();
        let mut cover = Vec::new();
        let mut keep = Vec::new();
        let got_width = eval_scan_groups_into(
            &ctx,
            &scans,
            0,
            &mut hits,
            0.0,
            1e9,
            &mut got_groups,
            &mut got_grid,
            &mut cover,
            &mut keep,
        );
        assert_eq!(got_width, ref_width, "case {case} width");
        assert_same(&want_tree, &got_groups, &format!("ei15 case {case}"));
        let mut got_im = Vec::new();
        let mut cur_max = Vec::new();
        build_group_im(
            &scans,
            &hits,
            &got_grid,
            got_groups.len(),
            got_width,
            &mut got_im,
            &mut cur_max,
        );
        assert_eq!(got_im, want_im, "ei15 case {case} group_im");

        // `trimmed_trace` == `chromatograms::stored_run` over dense trace bit-for-bit.
        for f in 0..got_width as u16 {
            let dense: Vec<f32> = (0..got_groups.len())
                .map(|gi| got_groups.or_zero(gi, f))
                .collect();
            let (w_lo, w_hi) = crate::chromatograms::stored_run(&dense);
            let (g_lo, g_hi, g_vals) = got_groups.trimmed_trace(f);
            assert_eq!((g_lo, g_hi), (w_lo, w_hi), "case {case} frag {f} span");
            let w_bits: Vec<u32> = dense[w_lo..w_hi].iter().map(|v| v.to_bits()).collect();
            let g_bits: Vec<u32> = g_vals.iter().map(|v| v.to_bits()).collect();
            assert_eq!(g_bits, w_bits, "case {case} frag {f} bits");
        }
    }
}
