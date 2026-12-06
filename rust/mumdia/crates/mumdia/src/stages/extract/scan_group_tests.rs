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
