//! Pout2Prot's protein grouping: a standalone inference beside `mumdia-prozor`. No engine
//! stage calls it; `examples/pout2prot.rs` runs it on peptide and protein pairs.
//!
//! A port of the grouping of Pout2Prot (<https://github.com/compomics/pout2prot>,
//! Apache-2.0): `ProteinGrouping.py`, `ProteinSubGrouping.py` and
//! `OccamsRazorPreprocessor.py`. A group is a set of proteins connected by shared
//! peptides, so every peptide belongs to one group. Anti-Occam keeps every protein; Occam
//! first removes the proteins the others make unnecessary, which can split a group.
//!
//! The port departs from the Python in two places, both in the Occam filter:
//!
//! 1. When the proteins with a peptide of their own explain every peptide (step 5), the
//!    Python removes the remaining representatives but leaves behind any protein that
//!    duplicates a removed one, which also makes the Python answer depend on set iteration
//!    order (hash seed). The port removes those duplicates too, as the Python does in its
//!    other branch; with that fixed, every step operates on peptide-set equivalence classes
//!    and the result is independent of hash seed.
//! 2. The Python tries every combination of the undecided proteins of a group. The port
//!    stops after [`OCCAM_MAX_ATTEMPTS`] combinations in one group and keeps that group's
//!    undecided proteins, which is also where the Python ends when no combination wins.

use std::collections::{BTreeMap, HashMap, HashSet};

/// Combinations the Occam filter tries in one group before it keeps the group's undecided
/// proteins. A group of 40 undecided proteins has 1e11 combinations of 20.
pub const OCCAM_MAX_ATTEMPTS: u64 = 2_000_000;

/// One protein group and the peptides that belong to it.
#[derive(Debug, PartialEq, Eq)]
pub struct Group<'a> {
    /// The group's proteins, sorted.
    pub proteins: Vec<&'a str>,
    /// The same proteins in subgroups. Anti-Occam: two proteins are together when the same
    /// proteins of the group have a peptide set that contains, or is contained in, their
    /// own. Occam: proteins with the same peptides.
    pub subgroups: Vec<Vec<&'a str>>,
    /// Proteins the Occam filter removed that match a peptide of this group, sorted. A
    /// removed protein that linked two groups is listed in both. Empty for anti-Occam.
    pub removed: Vec<&'a str>,
    /// The group's peptides, sorted. Every input peptide is in one group.
    pub peptides: Vec<&'a str>,
}

/// The groups of [`infer`], ordered by their first protein.
#[derive(Debug, PartialEq, Eq)]
pub struct Groups<'a> {
    pub groups: Vec<Group<'a>>,
    /// Anti-Occam groups whose Occam search stopped at [`OCCAM_MAX_ATTEMPTS`].
    pub occam_stopped: usize,
}

/// Group the proteins of `(peptide, protein)` pairs, with (`occam`) or without Occam's
/// razor. Identifiers are opaque; duplicate pairs have no effect.
///
/// ```
/// let g = mumdia::pout2prot::infer([("PEPTIDE", "A"), ("PEPTIDE", "B"), ("OTHER", "A")], true);
/// assert_eq!(g.groups[0].proteins, ["A"]);
/// assert_eq!(g.groups[0].removed, ["B"]);
/// ```
pub fn infer<'a>(edges: impl IntoIterator<Item = (&'a str, &'a str)>, occam: bool) -> Groups<'a> {
    infer_limited(edges, occam, OCCAM_MAX_ATTEMPTS)
}

fn infer_limited<'a>(
    edges: impl IntoIterator<Item = (&'a str, &'a str)>,
    occam: bool,
    max_attempts: u64,
) -> Groups<'a> {
    let raw_edges: Vec<(&'a str, &'a str)> = edges.into_iter().collect();
    if raw_edges.is_empty() {
        return Groups {
            groups: Vec::new(),
            occam_stopped: 0,
        };
    }
    let mut peptides: Vec<&'a str> = raw_edges.iter().map(|e| e.0).collect();
    peptides.sort_unstable();
    peptides.dedup();
    let mut proteins: Vec<&'a str> = raw_edges.iter().map(|e| e.1).collect();
    proteins.sort_unstable();
    proteins.dedup();

    let pep_index: HashMap<&'a str, usize> =
        peptides.iter().enumerate().map(|(i, &s)| (s, i)).collect();
    let prot_index: HashMap<&'a str, usize> =
        proteins.iter().enumerate().map(|(i, &s)| (s, i)).collect();

    let g = Graph::new(
        proteins.len(),
        peptides.len(),
        raw_edges
            .iter()
            .map(|&(pep, prot)| (pep_index[pep], prot_index[prot])),
    );
    let r = pout2prot(&g, occam, max_attempts);
    let named = |ids: &[usize]| ids.iter().map(|&i| proteins[i]).collect::<Vec<_>>();
    let groups = r
        .groups
        .iter()
        .zip(&r.subgroups)
        .map(|(group, subgroups)| {
            let mut peps: Vec<usize> = group
                .iter()
                .flat_map(|&p| g.prot_peps[p].iter().copied())
                .collect();
            peps.sort_unstable();
            peps.dedup();
            let mut removed: Vec<usize> = peps
                .iter()
                .flat_map(|&pep| g.pep_prots[pep].iter().copied())
                .filter(|&p| r.removed[p])
                .collect();
            removed.sort_unstable();
            removed.dedup();
            Group {
                proteins: named(group),
                subgroups: subgroups.iter().map(|s| named(s)).collect(),
                removed: named(&removed),
                peptides: peps.into_iter().map(|i| peptides[i]).collect(),
            }
        })
        .collect();
    Groups {
        groups,
        occam_stopped: r.occam_stopped,
    }
}

/// Proteins and peptides by index. Both name lists and adjacency lists are sorted, so
/// index order is identifier order.
struct Graph {
    prot_peps: Vec<Vec<usize>>,
    pep_prots: Vec<Vec<usize>>,
}

impl Graph {
    fn new(
        n_proteins: usize,
        n_peptides: usize,
        edges: impl IntoIterator<Item = (usize, usize)>,
    ) -> Self {
        let mut g = Graph {
            prot_peps: vec![Vec::new(); n_proteins],
            pep_prots: vec![Vec::new(); n_peptides],
        };
        for (pep, prot) in edges {
            g.prot_peps[prot].push(pep);
            g.pep_prots[pep].push(prot);
        }
        for peps in &mut g.prot_peps {
            peps.sort_unstable();
            peps.dedup();
        }
        for prots in &mut g.pep_prots {
            prots.sort_unstable();
            prots.dedup();
        }
        g
    }
}

/// True when every element of strictly sorted slice `a` appears in strictly sorted slice `b`.
fn is_subset(a: &[usize], b: &[usize]) -> bool {
    if a.len() > b.len() {
        return false;
    }
    let mut j = 0;
    for &x in a {
        while j < b.len() && b[j] < x {
            j += 1;
        }
        if j == b.len() || b[j] != x {
            return false;
        }
        j += 1;
    }
    true
}

/// Pout2Prot's protein groups: the proteins in `keep` that share a peptide, directly or
/// through other kept proteins. Each group sorted, the groups by their first protein.
fn components(g: &Graph, keep: &[bool]) -> Vec<Vec<usize>> {
    let mut seen_prot = vec![false; keep.len()];
    let mut seen_pep = vec![false; g.pep_prots.len()];
    let mut out = Vec::new();
    for start in 0..keep.len() {
        if !keep[start] || seen_prot[start] {
            continue;
        }
        seen_prot[start] = true;
        let mut group = vec![start];
        let mut pending = vec![start];
        while let Some(p) = pending.pop() {
            for &pep in &g.prot_peps[p] {
                if seen_pep[pep] {
                    continue;
                }
                seen_pep[pep] = true;
                for &q in &g.pep_prots[pep] {
                    if keep[q] && !seen_prot[q] {
                        seen_prot[q] = true;
                        group.push(q);
                        pending.push(q);
                    }
                }
            }
        }
        group.sort_unstable();
        out.push(group);
    }
    out
}

/// Proteins of one group with the same key, as sorted lists ordered by their first protein.
fn by_key<K: Ord>(group: &[usize], key: impl Fn(usize) -> K) -> Vec<Vec<usize>> {
    let mut m: BTreeMap<K, Vec<usize>> = BTreeMap::new();
    for &p in group {
        m.entry(key(p)).or_default().push(p);
    }
    let mut v: Vec<Vec<usize>> = m.into_values().collect();
    v.sort();
    v
}

/// Anti-Occam subgroups of one group: two proteins are together when the same proteins of
/// the group have a peptide set that contains, or is contained in, their own.
fn anti_occam_subgroups(g: &Graph, group: &[usize]) -> Vec<Vec<usize>> {
    // Proteins with identical peptide sets always have identical containment neighbourhoods,
    // so collapse them to equivalence classes before testing pairwise containment.
    let classes = occam_subgroups(g, group);
    let mut pep_classes: HashMap<usize, Vec<usize>> = HashMap::new();
    for (ci, cls) in classes.iter().enumerate() {
        for &pep in &g.prot_peps[cls[0]] {
            pep_classes.entry(pep).or_default().push(ci);
        }
    }
    let mut by_related: BTreeMap<Vec<usize>, Vec<usize>> = BTreeMap::new();
    let mut seen_class = vec![usize::MAX; classes.len()];
    let mut candidates = Vec::new();
    for (ci, cls) in classes.iter().enumerate() {
        let mine = &g.prot_peps[cls[0]];
        candidates.clear();
        for &pep in mine {
            if let Some(cs) = pep_classes.get(&pep) {
                for &cj in cs {
                    if seen_class[cj] != ci {
                        seen_class[cj] = ci;
                        candidates.push(cj);
                    }
                }
            }
        }
        let mut related = Vec::new();
        for &cj in &candidates {
            let other = &g.prot_peps[classes[cj][0]];
            if cj == ci || is_subset(mine, other) || is_subset(other, mine) {
                related.push(cj);
            }
        }
        related.sort_unstable();
        by_related
            .entry(related)
            .or_default()
            .extend_from_slice(cls);
    }
    let mut out: Vec<Vec<usize>> = by_related
        .into_values()
        .map(|mut members| {
            members.sort_unstable();
            members
        })
        .collect();
    out.sort();
    out
}

/// Occam subgroups of one group: proteins with the same peptides.
fn occam_subgroups(g: &Graph, group: &[usize]) -> Vec<Vec<usize>> {
    by_key(group, |p| g.prot_peps[p].as_slice())
}

/// Evaluate all `k`-combinations of `covers` (`m <= 64` open peptides), appending each
/// covering combination as `k` consecutive indices into `solutions`. Returns true when
/// `attempts` exceeds `max_attempts`.
#[allow(clippy::too_many_arguments)]
fn search_u64(
    start: usize,
    rem_k: usize,
    cur_mask: u64,
    covers: &[u64],
    full: u64,
    pick: &mut Vec<usize>,
    solutions: &mut Vec<usize>,
    attempts: &mut u64,
    max_attempts: u64,
) -> bool {
    if rem_k == 1 {
        for (i, &cov) in covers.iter().enumerate().skip(start) {
            *attempts += 1;
            if *attempts > max_attempts {
                return true;
            }
            if (cur_mask | cov) == full {
                solutions.extend_from_slice(pick);
                solutions.push(i);
            }
        }
        return false;
    }
    let limit = covers.len() - rem_k;
    for i in start..=limit {
        pick.push(i);
        if search_u64(
            i + 1,
            rem_k - 1,
            cur_mask | covers[i],
            covers,
            full,
            pick,
            solutions,
            attempts,
            max_attempts,
        ) {
            pick.pop();
            return true;
        }
        pick.pop();
    }
    false
}

/// General bitset search when a group has more than 64 open peptides.
#[allow(clippy::too_many_arguments)]
fn search_bitset(
    start: usize,
    rem_k: usize,
    depth: usize,
    words: usize,
    covers: &[u64],
    full_last: u64,
    masks: &mut [u64],
    pick: &mut Vec<usize>,
    solutions: &mut Vec<usize>,
    attempts: &mut u64,
    max_attempts: u64,
) -> bool {
    let n = covers.len() / words;
    let cur_off = depth * words;
    if rem_k == 1 {
        for i in start..n {
            *attempts += 1;
            if *attempts > max_attempts {
                return true;
            }
            let cov_off = i * words;
            let mut covered = true;
            for w in 0..words - 1 {
                if (masks[cur_off + w] | covers[cov_off + w]) != u64::MAX {
                    covered = false;
                    break;
                }
            }
            if covered && (masks[cur_off + words - 1] | covers[cov_off + words - 1]) == full_last {
                solutions.extend_from_slice(pick);
                solutions.push(i);
            }
        }
        return false;
    }
    let next_off = (depth + 1) * words;
    let limit = n - rem_k;
    for i in start..=limit {
        let cov_off = i * words;
        for w in 0..words {
            masks[next_off + w] = masks[cur_off + w] | covers[cov_off + w];
        }
        pick.push(i);
        if search_bitset(
            i + 1,
            rem_k - 1,
            depth + 1,
            words,
            covers,
            full_last,
            masks,
            pick,
            solutions,
            attempts,
            max_attempts,
        ) {
            pick.pop();
            return true;
        }
        pick.pop();
    }
    false
}

/// The Occam filter on one anti-Occam group: marks in `removed` the proteins the others
/// make unnecessary. Returns true when the search stopped at `max_attempts`.
fn occam_filter(g: &Graph, group: &[usize], removed: &mut [bool], max_attempts: u64) -> bool {
    // 1 & 2. Collapse proteins with identical peptide sets, then remove any class whose
    // peptides are a strict subset of another protein's. Any strict superset of a non-empty
    // peptide set must contain its rarest peptide.
    let classes = occam_subgroups(g, group);
    let mut same: Vec<Vec<usize>> = Vec::with_capacity(classes.len());
    for cls in classes {
        let mine = &g.prot_peps[cls[0]];
        let rarest = mine
            .iter()
            .copied()
            .min_by_key(|&pep| g.pep_prots[pep].len());
        let subset = rarest.is_some_and(|pep| {
            g.pep_prots[pep]
                .iter()
                .any(|&q| mine.len() < g.prot_peps[q].len() && is_subset(mine, &g.prot_peps[q]))
        });
        if subset {
            for p in cls {
                removed[p] = true;
            }
        } else {
            same.push(cls);
        }
    }

    // 3. A class with a peptide no other surviving class has is certain, and explains its
    // peptides. 4. Collect the remaining unexplained peptides.
    let mut pep_class_count: HashMap<usize, usize> = HashMap::new();
    for cls in &same {
        for &pep in &g.prot_peps[cls[0]] {
            *pep_class_count.entry(pep).or_insert(0) += 1;
        }
    }
    let mut is_certain = vec![false; same.len()];
    let mut explained: HashSet<usize> = HashSet::new();
    for (ci, cls) in same.iter().enumerate() {
        if g.prot_peps[cls[0]]
            .iter()
            .any(|pep| pep_class_count[pep] == 1)
        {
            is_certain[ci] = true;
            explained.extend(g.prot_peps[cls[0]].iter().copied());
        }
    }
    let undecided: Vec<usize> = (0..same.len()).filter(|&ci| !is_certain[ci]).collect();
    let mut open: Vec<usize> = undecided
        .iter()
        .flat_map(|&ci| g.prot_peps[same[ci][0]].iter().copied())
        .filter(|pep| !explained.contains(pep))
        .collect();
    open.sort_unstable();
    open.dedup();

    // 5. Nothing left to explain: no undecided candidate is needed.
    if open.is_empty() {
        for &ci in &undecided {
            for &d in &same[ci] {
                removed[d] = true;
            }
        }
        return false;
    }

    // 6. The smallest number of undecided candidates that explains the open peptides, when
    // one combination of that size stands out; else one more candidate, and so on. When
    // the count reaches all of them, all stay. Undecided candidates whose own peptides are
    // already covered by `certain` (`covers[i] == 0`) remain in `undecided`, matching
    // upstream Pout2Prot where they can still enter higher-`k` tie counts.
    let open_pos: HashMap<usize, usize> = open
        .iter()
        .enumerate()
        .map(|(bit, &pep)| (pep, bit))
        .collect();
    let n = undecided.len();
    let m = open.len();
    let mut attempts = 0u64;
    let mut pick = Vec::with_capacity(n);
    let mut solutions: Vec<usize> = Vec::new();
    let mut in_solutions = vec![0u64; n];

    let covers_u64: Vec<u64>;
    let covers_wide: Vec<u64>;
    let mut masks_wide: Vec<u64>;
    let words = m.div_ceil(64);
    let full_last = if m.is_multiple_of(64) {
        u64::MAX
    } else {
        (1u64 << (m % 64)) - 1
    };
    if m <= 64 {
        covers_u64 = undecided
            .iter()
            .map(|&ci| {
                let mut mask = 0u64;
                for pep in &g.prot_peps[same[ci][0]] {
                    if let Some(&bit) = open_pos.get(pep) {
                        mask |= 1u64 << bit;
                    }
                }
                mask
            })
            .collect();
        covers_wide = Vec::new();
        masks_wide = Vec::new();
    } else {
        covers_u64 = Vec::new();
        covers_wide = {
            let mut buf = vec![0u64; n * words];
            for (idx, &ci) in undecided.iter().enumerate() {
                let base = idx * words;
                for pep in &g.prot_peps[same[ci][0]] {
                    if let Some(&bit) = open_pos.get(pep) {
                        buf[base + bit / 64] |= 1u64 << (bit % 64);
                    }
                }
            }
            buf
        };
        masks_wide = vec![0u64; n * words];
    }

    for k in 1..n {
        solutions.clear();
        pick.clear();
        let stopped = if m <= 64 {
            search_u64(
                0,
                k,
                0,
                &covers_u64,
                full_last,
                &mut pick,
                &mut solutions,
                &mut attempts,
                max_attempts,
            )
        } else {
            masks_wide[..words].fill(0);
            search_bitset(
                0,
                k,
                0,
                words,
                &covers_wide,
                full_last,
                &mut masks_wide,
                &mut pick,
                &mut solutions,
                &mut attempts,
                max_attempts,
            )
        };
        if stopped {
            return true;
        }
        if solutions.is_empty() {
            continue;
        }
        // A candidate scores the number of solutions it is in, a solution the sum of its
        // candidates' scores. One solution, or one best solution, decides.
        in_solutions.fill(0);
        for &i in &solutions {
            in_solutions[i] += 1;
        }
        let mut best = 0u64;
        let mut winner: Option<&[usize]> = None;
        let mut tied = false;
        for sol in solutions.chunks_exact(k) {
            let s: u64 = sol.iter().map(|&i| in_solutions[i]).sum();
            if s > best {
                best = s;
                winner = Some(sol);
                tied = false;
            } else if s == best {
                tied = true;
            }
        }
        if let (Some(w), false) = (winner, tied) {
            let mut keep = vec![false; n];
            for &i in w {
                keep[i] = true;
            }
            for (idx, &ci) in undecided.iter().enumerate() {
                if !keep[idx] {
                    for &d in &same[ci] {
                        removed[d] = true;
                    }
                }
            }
            return false;
        }
    }
    false
}

/// Pout2Prot's groups and subgroups, and what the Occam filter removed.
struct Pout2Prot {
    groups: Vec<Vec<usize>>,
    /// Per group, its subgroups.
    subgroups: Vec<Vec<Vec<usize>>>,
    removed: Vec<bool>,
    occam_stopped: usize,
}

fn pout2prot(g: &Graph, occam: bool, max_attempts: u64) -> Pout2Prot {
    let n = g.prot_peps.len();
    let mut removed = vec![false; n];
    let mut occam_stopped = 0;
    if occam {
        for group in components(g, &vec![true; n]) {
            occam_stopped += occam_filter(g, &group, &mut removed, max_attempts) as usize;
        }
    }
    let keep: Vec<bool> = removed.iter().map(|r| !r).collect();
    // The filter leaves a kept protein its peptides, so the subgroups below read `g` as it is.
    let groups = components(g, &keep);
    let subgroups = groups
        .iter()
        .map(|group| {
            if occam {
                occam_subgroups(g, group)
            } else {
                anti_occam_subgroups(g, group)
            }
        })
        .collect();
    Pout2Prot {
        groups,
        subgroups,
        removed,
        occam_stopped,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// `(protein, its peptides)` -> the graph, proteins and peptides numbered as given.
    fn graph(proteins: &[&[usize]]) -> Graph {
        let n_pep = proteins
            .iter()
            .flat_map(|p| p.iter())
            .max()
            .map_or(0, |m| m + 1);
        Graph::new(
            proteins.len(),
            n_pep,
            proteins
                .iter()
                .enumerate()
                .flat_map(|(prot, peps)| peps.iter().map(move |&pep| (pep, prot))),
        )
    }

    fn kept(r: &Pout2Prot) -> Vec<usize> {
        (0..r.removed.len()).filter(|&p| !r.removed[p]).collect()
    }

    #[test]
    fn anti_occam_groups_by_shared_peptides_and_subgroups_by_containment() {
        // 0 is contained in 1; 2 overlaps 1 without containment; 3 stands alone.
        let g = graph(&[&[0], &[0, 1], &[1, 2], &[3]]);
        let r = pout2prot(&g, false, OCCAM_MAX_ATTEMPTS);
        assert_eq!(r.groups, [vec![0, 1, 2], vec![3]]);
        // 0 relates to {0, 1}, 1 to {0, 1}, 2 to {2}
        assert_eq!(r.subgroups, [vec![vec![0, 1], vec![2]], vec![vec![3]]]);
        assert_eq!(kept(&r), [0, 1, 2, 3]);
        assert_eq!(r.occam_stopped, 0);
    }

    #[test]
    fn occam_removes_subsets_and_keeps_duplicates_together() {
        // 1 is a strict subset of 0; 2 and 3 have the same peptides.
        let g = graph(&[&[0, 1], &[1], &[2, 3], &[2, 3]]);
        let r = pout2prot(&g, true, OCCAM_MAX_ATTEMPTS);
        assert_eq!(kept(&r), [0, 2, 3]);
        assert_eq!(r.groups, [vec![0], vec![2, 3]]);
        assert_eq!(r.subgroups, [vec![vec![0]], vec![vec![2, 3]]]);
    }

    #[test]
    fn occam_removes_a_protein_the_certain_ones_explain_with_its_duplicates() {
        // 0 and 1 each have a peptide of their own (0 and 3) and explain 1 and 2 between
        // them; 2 and 3 hold only those two shared peptides.
        let g = graph(&[&[0, 1], &[3, 2], &[1, 2], &[1, 2]]);
        let r = pout2prot(&g, true, OCCAM_MAX_ATTEMPTS);
        assert_eq!(kept(&r), [0, 1]);
        // the removed proteins linked the two, which are now groups of their own
        assert_eq!(r.groups, [vec![0], vec![1]]);
    }

    #[test]
    fn occam_takes_the_one_smallest_combination() {
        // No protein has a peptide of its own. 0 and 1 together explain all eight peptides;
        // no other pair does.
        let g = graph(&[
            &[0, 1, 2, 3],
            &[4, 5, 6, 7],
            &[0, 4],
            &[1, 5],
            &[2, 6],
            &[3, 7],
        ]);
        let r = pout2prot(&g, true, OCCAM_MAX_ATTEMPTS);
        assert_eq!(kept(&r), [0, 1]);
        assert_eq!(r.occam_stopped, 0);
    }

    #[test]
    fn occam_keeps_every_protein_of_an_undecidable_group() {
        // A triangle: any two of the three explain everything, and none stands out.
        let g = graph(&[&[0, 1], &[1, 2], &[2, 0]]);
        let r = pout2prot(&g, true, OCCAM_MAX_ATTEMPTS);
        assert_eq!(kept(&r), [0, 1, 2]);
        assert_eq!(r.groups, [vec![0, 1, 2]]);
        assert_eq!(r.subgroups, [vec![vec![0], vec![1], vec![2]]]);
    }

    #[test]
    fn occam_stops_at_its_limit_and_keeps_the_group() {
        // A ring of 30 proteins, each sharing a peptide with the next: no subset, no
        // peptide of one protein alone, and no small combination explains the ring.
        let ring: Vec<Vec<usize>> = (0..30).map(|i| vec![i, (i + 1) % 30]).collect();
        let g = graph(&ring.iter().map(Vec::as_slice).collect::<Vec<_>>());
        let r = pout2prot(&g, true, 1000);
        assert_eq!(r.occam_stopped, 1);
        assert_eq!(kept(&r).len(), 30);
        // the search itself decides nothing for a ring: with room to finish, all stay too
        let small: Vec<Vec<usize>> = (0..6).map(|i| vec![i, (i + 1) % 6]).collect();
        let g = graph(&small.iter().map(Vec::as_slice).collect::<Vec<_>>());
        assert_eq!(pout2prot(&g, true, OCCAM_MAX_ATTEMPTS).occam_stopped, 0);
    }

    #[test]
    fn every_peptide_is_in_one_group_under_both_strategies() {
        // A has a peptide of its own and shares one with B, which has nothing else. C is apart.
        let edges = [
            ("AAK", "A"),
            ("AAK", "B"),
            ("CCK", "A"),
            ("DDK", "C"),
            ("AAK", "A"),
        ];
        let anti = infer(edges, false);
        assert_eq!(anti.occam_stopped, 0);
        assert_eq!(anti.groups.len(), 2);
        assert_eq!(anti.groups[0].proteins, ["A", "B"]);
        assert_eq!(anti.groups[0].subgroups, [vec!["A", "B"]]);
        assert!(anti.groups[0].removed.is_empty());
        assert_eq!(anti.groups[0].peptides, ["AAK", "CCK"]);
        assert_eq!(anti.groups[1].proteins, ["C"]);
        assert_eq!(anti.groups[1].peptides, ["DDK"]);

        let occam = infer(edges, true);
        assert_eq!(occam.groups[0].proteins, ["A"]);
        assert_eq!(occam.groups[0].removed, ["B"]);
        assert_eq!(occam.groups[0].peptides, ["AAK", "CCK"]);
        assert_eq!(occam.groups[1].proteins, ["C"]);
        assert!(infer([], true).groups.is_empty());
    }

    #[test]
    fn a_removed_link_is_listed_with_both_groups_it_leaves() {
        // A and B each have a peptide of their own; L holds only the two peptides it shares
        // with them, so Occam removes it and A and B part.
        let g = infer(
            [
                ("a", "A"),
                ("x", "A"),
                ("b", "B"),
                ("y", "B"),
                ("x", "L"),
                ("y", "L"),
            ],
            true,
        );
        assert_eq!(g.groups.len(), 2);
        assert_eq!(g.groups[0].proteins, ["A"]);
        assert_eq!(g.groups[0].removed, ["L"]);
        assert_eq!(g.groups[1].proteins, ["B"]);
        assert_eq!(g.groups[1].removed, ["L"]);
    }

    #[test]
    fn occam_breaks_multi_solution_tie_by_candidate_frequency_and_drops_duplicates() {
        // Open peptides 0..5, no unique peptides and no strict subsets.
        // At k = 2, three distinct pairs cover all five peptides: {0, 1}, {0, 2}, {1, 3}.
        // Participation counts are 0:2, 1:2, 2:1, 3:1, so {0, 1} uniquely scores 4 > 3.
        // Protein 4 duplicates losing candidate 2 and must be removed with it.
        let g = graph(&[&[0, 1, 2], &[2, 3, 4], &[0, 3, 4], &[0, 1, 3], &[0, 3, 4]]);
        let r = pout2prot(&g, true, OCCAM_MAX_ATTEMPTS);
        assert_eq!(kept(&r), [0, 1]);
        assert_eq!(r.groups, [vec![0, 1]]);
        assert_eq!(r.occam_stopped, 0);
    }

    #[test]
    fn occam_escalates_from_k_tie_to_unique_k_plus_1_winner() {
        // 0..4 are certain (each owns a unique peptide 0..4 and explains shared 4..8).
        // Undecided: 4={4,8,9}, 5={5,8,9}, 6={6,8}, 7={7,8}; open = {8, 9}.
        // At k = 1, {4} and {5} tie; at k = 2, all 5 covering pairs give 4:3, 5:3, 6:2, 7:2,
        // so {4, 5} uniquely wins with score 6 > 5 and drops 6 and 7.
        let g = graph(&[
            &[0, 4],
            &[1, 5],
            &[2, 6],
            &[3, 7],
            &[4, 8, 9],
            &[5, 8, 9],
            &[6, 8],
            &[7, 8],
        ]);
        let r = pout2prot(&g, true, OCCAM_MAX_ATTEMPTS);
        assert_eq!(kept(&r), [0, 1, 2, 3, 4, 5]);
        assert_eq!(r.occam_stopped, 0);
    }

    #[test]
    fn occam_wide_bitset_handles_more_than_64_open_peptides() {
        // 70 open peptides: protein 0 holds 0..35, protein 1 holds 35..70, and seven
        // straddling proteins each hold 5 peptides from each half so no peptide is unique
        // and no protein is a strict subset. {0, 1} is the unique size-2 cover.
        let mut prots: Vec<Vec<usize>> = vec![(0..35).collect(), (35..70).collect()];
        for r in 0..7 {
            let mut p: Vec<usize> = (5 * r..5 * r + 5).collect();
            p.extend(35 + 5 * r..35 + 5 * r + 5);
            prots.push(p);
        }
        let slices: Vec<&[usize]> = prots.iter().map(Vec::as_slice).collect();
        let g = graph(&slices);
        let r = pout2prot(&g, true, OCCAM_MAX_ATTEMPTS);
        assert_eq!(kept(&r), [0, 1]);
        assert_eq!(r.occam_stopped, 0);
    }

    #[test]
    fn anti_occam_subgroups_collapse_identical_and_contained_proteins() {
        // 0 and 1 have {0}, 2 and 3 have {0, 1}, 4 has {1, 2} (overlaps 2/3 without containment).
        // Related sets: {0,1,2,3} for 0,1,2,3; {4} for 4.
        let g = graph(&[&[0], &[0], &[0, 1], &[0, 1], &[1, 2]]);
        let r = pout2prot(&g, false, OCCAM_MAX_ATTEMPTS);
        assert_eq!(r.groups, [vec![0, 1, 2, 3, 4]]);
        assert_eq!(r.subgroups, [vec![vec![0, 1, 2, 3], vec![4]]]);
    }

    /// The port against the Python package on generated graphs: `bench/pout2prot/
    /// make_fixture.py` writes the cases, `MUMDIA_BENCH_POUT2PROT` names the file.
    #[test]
    #[ignore]
    fn pout2prot_matches_python() {
        let path = std::env::var("MUMDIA_BENCH_POUT2PROT").expect("MUMDIA_BENCH_POUT2PROT");
        let cases: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let sets = |v: &serde_json::Value| -> BTreeSet<Vec<usize>> {
            v.as_array()
                .unwrap()
                .iter()
                .map(|s| {
                    let mut x: Vec<usize> = s
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|i| i.as_u64().unwrap() as usize)
                        .collect();
                    x.sort_unstable();
                    x
                })
                .collect()
        };
        let (mut anti, mut occam, mut skipped) = (0, 0, 0);
        for (i, c) in cases.as_array().unwrap().iter().enumerate() {
            let edges: Vec<(usize, usize)> = c["edges"]
                .as_array()
                .unwrap()
                .iter()
                .map(|e| {
                    (
                        e[0].as_u64().unwrap() as usize,
                        e[1].as_u64().unwrap() as usize,
                    )
                })
                .collect();
            let n_pep = edges.iter().map(|e| e.0).max().unwrap() + 1;
            let n_prot = edges.iter().map(|e| e.1).max().unwrap() + 1;
            let g = Graph::new(n_prot, n_pep, edges);
            for (key, is_occam) in [("anti_occam", false), ("occam", true)] {
                // null: the Python gave different answers under different hash seeds
                if c[key].is_null() {
                    skipped += 1;
                    continue;
                }
                let r = pout2prot(&g, is_occam, OCCAM_MAX_ATTEMPTS);
                let groups: BTreeSet<Vec<usize>> = r.groups.iter().cloned().collect();
                let subgroups: BTreeSet<Vec<usize>> =
                    r.subgroups.iter().flatten().cloned().collect();
                assert_eq!(groups, sets(&c[key]["groups"]), "case {i} {key} groups");
                assert_eq!(
                    subgroups,
                    sets(&c[key]["subgroups"]),
                    "case {i} {key} subgroups"
                );
                if is_occam {
                    occam += 1;
                } else {
                    anti += 1;
                }
            }
        }
        println!("pout2prot against Python: {anti} anti-Occam and {occam} Occam cases equal, {skipped} skipped as seed-dependent");
        assert!(anti > 0 && occam > 0);
    }
}
