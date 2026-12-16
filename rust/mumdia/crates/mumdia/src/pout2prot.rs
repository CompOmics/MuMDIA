//! Pout2Prot's protein grouping: a standalone inference beside `mumdia-prozor`. No engine
//! stage calls it; `examples/pout2prot.rs` runs it on peptide and protein pairs.
//!
//! A port of the grouping of Pout2Prot (<https://github.com/compomics/pout2prot>,
//! Apache-2.0): `ProteinGrouping.py`, `ProteinSubGrouping.py` and
//! `OccamsRazorPreprocessor.py`. A group is a set of proteins connected by shared
//! peptides, so every peptide belongs to one group. Anti-Occam keeps every protein; Occam
//! first removes the proteins the others make unnecessary, which can split a group.
//!
//! The port departs from the Python in three places, all in the Occam filter:
//!
//! 1. Where the Python picks by the iteration order of a set (which of several proteins
//!    with the same peptides stands for them), the port picks the smallest identifier, so
//!    the result does not depend on a hash seed.
//! 2. When the proteins with a peptide of their own explain every peptide, the Python
//!    removes the others but leaves the proteins that duplicate a removed one. The port
//!    removes those duplicates too, as the Python does in its other branch.
//! 3. The Python tries every combination of the undecided proteins of a group. The port
//!    stops after [`OCCAM_MAX_ATTEMPTS`] combinations in one group and keeps that group's
//!    undecided proteins, which is also where the Python ends when no combination wins.

use std::collections::{BTreeMap, BTreeSet};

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
    let edges: BTreeSet<(&str, &str)> = edges.into_iter().collect();
    let peptides: Vec<&str> = edges
        .iter()
        .map(|e| e.0)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let proteins: Vec<&str> = edges
        .iter()
        .map(|e| e.1)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let at = |names: &[&str], x: &str| names.binary_search(&x).unwrap();
    let g = Graph::new(
        proteins.len(),
        peptides.len(),
        edges
            .iter()
            .map(|&(pep, prot)| (at(&peptides, pep), at(&proteins, prot))),
    );
    let r = pout2prot(&g, occam, max_attempts);
    let named = |ids: &[usize]| ids.iter().map(|&i| proteins[i]).collect::<Vec<_>>();
    let groups = r
        .groups
        .iter()
        .zip(&r.subgroups)
        .map(|(group, subgroups)| {
            let peps: BTreeSet<usize> = group
                .iter()
                .flat_map(|&p| g.prot_peps[p].iter().copied())
                .collect();
            let removed: BTreeSet<usize> = peps
                .iter()
                .flat_map(|&pep| g.pep_prots[pep].iter().copied())
                .filter(|&p| r.removed[p])
                .collect();
            Group {
                proteins: named(group),
                subgroups: subgroups.iter().map(|s| named(s)).collect(),
                removed: named(&removed.into_iter().collect::<Vec<_>>()),
                peptides: peps.into_iter().map(|i| peptides[i]).collect(),
            }
        })
        .collect();
    Groups {
        groups,
        occam_stopped: r.occam_stopped,
    }
}

/// Proteins and peptides by index. Both name lists are sorted, so index order is
/// identifier order.
struct Graph {
    prot_peps: Vec<BTreeSet<usize>>,
    pep_prots: Vec<BTreeSet<usize>>,
}

impl Graph {
    fn new(
        n_proteins: usize,
        n_peptides: usize,
        edges: impl IntoIterator<Item = (usize, usize)>,
    ) -> Self {
        let mut g = Graph {
            prot_peps: vec![BTreeSet::new(); n_proteins],
            pep_prots: vec![BTreeSet::new(); n_peptides],
        };
        for (pep, prot) in edges {
            g.prot_peps[prot].insert(pep);
            g.pep_prots[pep].insert(prot);
        }
        g
    }

    /// The proteins that share a peptide with `p`, `p` left out.
    fn neighbours(&self, p: usize) -> BTreeSet<usize> {
        let mut n: BTreeSet<usize> = self.prot_peps[p]
            .iter()
            .flat_map(|&pep| self.pep_prots[pep].iter().copied())
            .collect();
        n.remove(&p);
        n
    }
}

/// Pout2Prot's protein groups: the proteins in `keep` that share a peptide, directly or
/// through other kept proteins. Each group sorted, the groups by their first protein.
fn components(g: &Graph, keep: &[bool]) -> Vec<Vec<usize>> {
    let mut seen = vec![false; keep.len()];
    let mut out = Vec::new();
    for start in 0..keep.len() {
        if !keep[start] || seen[start] {
            continue;
        }
        seen[start] = true;
        let mut group = vec![start];
        let mut pending = vec![start];
        while let Some(p) = pending.pop() {
            for q in g.neighbours(p) {
                if keep[q] && !seen[q] {
                    seen[q] = true;
                    group.push(q);
                    pending.push(q);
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
    by_key(group, |p| {
        let mine = &g.prot_peps[p];
        let mut related: BTreeSet<usize> = g
            .neighbours(p)
            .into_iter()
            .filter(|&q| mine.is_subset(&g.prot_peps[q]) || g.prot_peps[q].is_subset(mine))
            .collect();
        related.insert(p);
        related
    })
}

/// Occam subgroups of one group: proteins with the same peptides.
fn occam_subgroups(g: &Graph, group: &[usize]) -> Vec<Vec<usize>> {
    by_key(group, |p| &g.prot_peps[p])
}

/// The Occam filter on one anti-Occam group: marks in `removed` the proteins the others
/// make unnecessary. Returns true when the search stopped at `max_attempts`.
fn occam_filter(g: &Graph, group: &[usize], removed: &mut [bool], max_attempts: u64) -> bool {
    // 1. A protein whose peptides are a strict subset of another protein's.
    let mut left: Vec<usize> = Vec::new();
    for &p in group {
        let mine = &g.prot_peps[p];
        let subset = g
            .neighbours(p)
            .into_iter()
            .any(|q| mine.len() < g.prot_peps[q].len() && mine.is_subset(&g.prot_peps[q]));
        if subset {
            removed[p] = true;
        } else {
            left.push(p);
        }
    }
    // 2. Proteins with the same peptides are one candidate, named by the smallest.
    let same = occam_subgroups(g, &left);
    let duplicates = |rep: usize| same.iter().find(|s| s[0] == rep).unwrap();
    let mut remaining: BTreeSet<usize> = same.iter().map(|s| s[0]).collect();
    // 3. A candidate with a peptide no other candidate has is certain, and explains its
    // peptides. 4. What is left to explain.
    let holders = |pep: usize| {
        g.pep_prots[pep]
            .iter()
            .filter(|q| remaining.contains(q))
            .count()
    };
    let certain: BTreeSet<usize> = remaining
        .iter()
        .copied()
        .filter(|&p| g.prot_peps[p].iter().any(|&pep| holders(pep) == 1))
        .collect();
    let explained: BTreeSet<usize> = certain
        .iter()
        .flat_map(|&p| g.prot_peps[p].iter().copied())
        .collect();
    let open: Vec<usize> = remaining
        .iter()
        .flat_map(|&p| g.prot_peps[p].iter().copied())
        .filter(|pep| !explained.contains(pep))
        .collect();
    remaining.retain(|p| !certain.contains(p));
    let undecided: Vec<usize> = remaining.into_iter().collect();
    // Removes every undecided candidate that is not in `keep`, with its duplicates.
    let drop_all_but = |removed: &mut [bool], keep: &[usize]| {
        for &p in &undecided {
            if !keep.contains(&p) {
                for &d in duplicates(p) {
                    removed[d] = true;
                }
            }
        }
    };
    // 5. Nothing left to explain: no undecided candidate is needed.
    if open.is_empty() {
        drop_all_but(removed, &[]);
        return false;
    }
    // 6. The smallest number of undecided candidates that explains the open peptides, when
    // one combination of that size stands out; else one more candidate, and so on. When
    // the count reaches all of them, all stay.
    let open: BTreeSet<usize> = open.into_iter().collect();
    let covers: Vec<BTreeSet<usize>> = undecided
        .iter()
        .map(|&p| g.prot_peps[p].intersection(&open).copied().collect())
        .collect();
    let n = undecided.len();
    let mut attempts = 0u64;
    for k in 1..n {
        let mut solutions: Vec<Vec<usize>> = Vec::new();
        let mut pick: Vec<usize> = (0..k).collect();
        loop {
            attempts += 1;
            if attempts > max_attempts {
                return true;
            }
            let got: BTreeSet<usize> = pick
                .iter()
                .flat_map(|&i| covers[i].iter().copied())
                .collect();
            if got.len() == open.len() {
                solutions.push(pick.clone());
            }
            // the next combination of k of n, in lexicographic order
            let Some(i) = (0..k).rev().find(|&i| pick[i] != i + n - k) else {
                break;
            };
            pick[i] += 1;
            for j in i + 1..k {
                pick[j] = pick[j - 1] + 1;
            }
        }
        // A candidate scores the number of solutions it is in, a solution the sum of its
        // candidates' scores. One solution, or one best solution, decides.
        let mut in_solutions = vec![0usize; n];
        for s in &solutions {
            for &i in s {
                in_solutions[i] += 1;
            }
        }
        let score = |s: &Vec<usize>| s.iter().map(|&i| in_solutions[i]).sum::<usize>();
        let Some(best) = solutions.iter().map(score).max() else {
            continue;
        };
        let mut winners = solutions.iter().filter(|s| score(s) == best);
        if let (Some(w), None) = (winners.next(), winners.next()) {
            let keep: Vec<usize> = w.iter().map(|&i| undecided[i]).collect();
            drop_all_but(removed, &keep);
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
