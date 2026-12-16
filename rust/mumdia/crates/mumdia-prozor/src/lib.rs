//! Experiment-wide protein inference using the default greedy parsimony and
//! tie rule of [Prozor 0.1.2](https://github.com/anndata-omics-bridge/prozor).
use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap};

/// One selection, including proteins subsumed when its peptides were assigned.
#[derive(Debug, PartialEq, Eq)]
pub struct ProteinGroup<'a> {
    /// Sorted winners with identical unassigned peptide sets at selection time.
    pub proteins: Vec<&'a str>,
    /// Other proteins whose last remaining evidence was consumed by this group.
    pub subsumed_proteins: Vec<&'a str>,
    /// Sorted stripped sequences assigned to this group.
    pub peptides: Vec<&'a str>,
}

/// Infer groups from (stripped peptide, protein identifier) pairs across all runs.
///
/// Identifiers are opaque. Supply one pair per match, including shared peptides.
/// Duplicate pairs have no effect. Every input peptide and protein occurs in
/// exactly one output group. Groups sort by decreasing peptide count, then
/// decreasing total member count, then by the smallest identifier across
/// both winners and subsumed proteins.
///
/// ```
/// let groups = mumdia_prozor::greedy_parsimony([("PEPTIDE", "A"), ("PEPTIDE", "B")]);
/// assert_eq!(groups[0].proteins, ["A", "B"]);
/// ```
pub fn greedy_parsimony<'a>(
    edges: impl IntoIterator<Item = (&'a str, &'a str)>,
) -> Vec<ProteinGroup<'a>> {
    let raw_edges: Vec<(&'a str, &'a str)> = edges.into_iter().collect();
    if raw_edges.is_empty() {
        return Vec::new();
    }

    let mut peptides: Vec<&'a str> = raw_edges.iter().map(|&(pep, _)| pep).collect();
    peptides.sort_unstable();
    peptides.dedup();
    let mut proteins: Vec<&'a str> = raw_edges.iter().map(|&(_, prot)| prot).collect();
    proteins.sort_unstable();
    proteins.dedup();

    let pep_index: HashMap<&'a str, usize> =
        peptides.iter().enumerate().map(|(i, &s)| (s, i)).collect();
    let prot_index: HashMap<&'a str, usize> =
        proteins.iter().enumerate().map(|(i, &s)| (s, i)).collect();

    let mut prot_peps: Vec<Vec<usize>> = vec![Vec::new(); proteins.len()];
    let mut pep_prots: Vec<Vec<usize>> = vec![Vec::new(); peptides.len()];
    for (pep, prot) in raw_edges {
        let pep_id = pep_index[pep];
        let prot_id = prot_index[prot];
        prot_peps[prot_id].push(pep_id);
        pep_prots[pep_id].push(prot_id);
    }
    for peps in &mut prot_peps {
        peps.sort_unstable();
        peps.dedup();
    }
    for prots in &mut pep_prots {
        prots.sort_unstable();
        prots.dedup();
    }

    let mut prot_count: Vec<usize> = prot_peps.iter().map(Vec::len).collect();
    let mut max_c = prot_count.iter().copied().max().unwrap_or(0);
    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); max_c + 1];
    for (p, &c) in prot_count.iter().enumerate() {
        buckets[c].push(p);
    }
    let mut pep_active = vec![true; peptides.len()];
    let mut prot_active = vec![true; proteins.len()];

    let mut groups = Vec::new();
    while max_c > 0 {
        if buckets[max_c].is_empty() {
            max_c -= 1;
            continue;
        }
        let bucket = std::mem::take(&mut buckets[max_c]);
        let mut max_prots: Vec<usize> = bucket
            .into_iter()
            .filter(|&p| prot_active[p] && prot_count[p] == max_c)
            .collect();
        if max_prots.is_empty() {
            max_c -= 1;
            continue;
        }
        max_prots.sort_unstable();
        max_prots.dedup();

        for (win_prots, win_peps) in select_winners(&max_prots, &prot_peps, &pep_active) {
            let mut subsumed = Vec::new();
            let mut touched = Vec::new();
            for &pep in &win_peps {
                // Winners have disjoint peptide sets. A protein joins the
                // group that consumes its last remaining peptide.
                pep_active[pep] = false;
                for &q in &pep_prots[pep] {
                    if !prot_active[q] {
                        continue;
                    }
                    prot_count[q] -= 1;
                    if prot_count[q] == 0 {
                        prot_active[q] = false;
                        if win_prots.binary_search(&q).is_err() {
                            subsumed.push(q);
                        }
                    } else {
                        touched.push(q);
                    }
                }
            }
            touched.sort_unstable();
            touched.dedup();
            for q in touched {
                if prot_active[q] {
                    buckets[prot_count[q]].push(q);
                }
            }
            subsumed.sort_unstable();
            groups.push(ProteinGroup {
                proteins: win_prots.into_iter().map(|p| proteins[p]).collect(),
                subsumed_proteins: subsumed.into_iter().map(|p| proteins[p]).collect(),
                peptides: win_peps.into_iter().map(|pep| peptides[pep]).collect(),
            });
        }
        // Any non-winning maximal protein that kept all of its peptides stays at `max_c`.
        for p in max_prots {
            if prot_active[p] && prot_count[p] == max_c {
                buckets[max_c].push(p);
            }
        }
    }

    groups.sort_by_key(|g| {
        (
            Reverse(g.peptides.len()),
            Reverse(g.proteins.len() + g.subsumed_proteins.len()),
            g.proteins.iter().chain(&g.subsumed_proteins).copied().min(),
        )
    });
    groups
}

// Group indistinguishable candidates, then take one winner per connected
// component of overlapping maximal peptide sets. Lower-ranked candidates
// within the component must wait for the next round, even for indirect ties.
fn select_winners(
    max_prots: &[usize],
    prot_peps: &[Vec<usize>],
    pep_active: &[bool],
) -> Vec<(Vec<usize>, Vec<usize>)> {
    let mut tied = BTreeMap::<Vec<usize>, Vec<usize>>::new();
    for &p in max_prots {
        let sig: Vec<usize> = prot_peps[p]
            .iter()
            .copied()
            .filter(|&pep| pep_active[pep])
            .collect();
        tied.entry(sig).or_default().push(p);
    }
    let mut sets: Vec<_> = tied.into_iter().collect();
    // Identifiers arrive in sorted order and candidate groups are disjoint.
    // Their first identifiers therefore decide a lexicographic tie.
    sets.sort_by_key(|(_, ids)| (Reverse(ids.len()), ids[0]));
    let mut incident = HashMap::<usize, Vec<usize>>::new();
    for (i, (peptides, _)) in sets.iter().enumerate() {
        for &peptide in peptides {
            incident.entry(peptide).or_default().push(i);
        }
    }

    let mut visited = vec![false; sets.len()];
    let mut winners = Vec::new();
    for i in 0..sets.len() {
        if visited[i] {
            continue;
        }
        winners.push((std::mem::take(&mut sets[i].1), sets[i].0.clone()));
        let mut pending = vec![i];
        while let Some(j) = pending.pop() {
            if std::mem::replace(&mut visited[j], true) {
                continue;
            }
            for &peptide in &sets[j].0 {
                if let Some(neighbours) = incident.remove(&peptide) {
                    pending.extend(neighbours);
                }
            }
        }
    }
    winners
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn duplicate_edges_and_subsets_do_not_double_count() {
        let pairs = [
            ("p", "B"),
            ("p", "A"),
            ("p", "A"),
            ("q", "A"),
            ("q", "C"),
            ("r", "C"),
        ];
        let groups = greedy_parsimony(pairs);
        assert_eq!(groups, greedy_parsimony(pairs.into_iter().rev()));
        assert_eq!(
            groups[0],
            ProteinGroup {
                proteins: vec!["A"],
                subsumed_proteins: vec!["B"],
                peptides: vec!["p", "q"]
            }
        );
        assert_eq!(
            groups[1],
            ProteinGroup {
                proteins: vec!["C"],
                subsumed_proteins: vec![],
                peptides: vec!["r"]
            }
        );
        assert!(greedy_parsimony([]).is_empty());
    }

    #[test]
    fn a_subset_becomes_a_joint_winner_only_with_identical_evidence() {
        let mut pairs = vec![
            ("NAWGNLSYADLITR", "O43524"),
            ("NAWGNLSYADLITR", "A0A2Z4LIS9"),
            ("AALQTAPESADDSPSQLSK", "O43524"),
        ];
        let subset = greedy_parsimony(pairs.iter().copied());
        assert_eq!(subset.len(), 1);
        assert_eq!(subset[0].proteins, ["O43524"]);
        assert_eq!(subset[0].subsumed_proteins, ["A0A2Z4LIS9"]);

        pairs.push(("AALQTAPESADDSPSQLSK", "A0A2Z4LIS9"));
        let joint = greedy_parsimony(pairs);
        assert_eq!(joint.len(), 1);
        assert_eq!(joint[0].proteins, ["A0A2Z4LIS9", "O43524"]);
        assert!(joint[0].subsumed_proteins.is_empty());
        assert_eq!(subset[0].peptides, joint[0].peptides);
    }

    #[test]
    fn larger_indistinguishable_set_wins_an_overlap() {
        let groups = greedy_parsimony([
            ("a", "A"),
            ("b", "A"),
            ("b", "B"),
            ("c", "B"),
            ("b", "C"),
            ("c", "C"),
        ]);
        assert_eq!(groups[0].proteins, ["B", "C"]);
        assert_eq!(groups[0].peptides, ["b", "c"]);
        assert_eq!(groups[1].peptides, ["a"]);
    }

    #[test]
    fn indirect_ties_wait_but_disconnected_winners_are_selected_together() {
        // A overlaps B, B overlaps C. D is independent among the leaders.
        // The smaller E links C and D and is subsumed by C in the next round.
        let groups = greedy_parsimony([
            ("1", "A"),
            ("2", "A"),
            ("3", "A"),
            ("3", "B"),
            ("4", "B"),
            ("5", "B"),
            ("5", "C"),
            ("6", "C"),
            ("7", "C"),
            ("8", "D"),
            ("9", "D"),
            ("x", "D"),
            ("6", "E"),
            ("8", "E"),
        ]);
        assert_eq!(
            groups,
            [
                ProteinGroup {
                    proteins: vec!["C"],
                    subsumed_proteins: vec!["E"],
                    peptides: vec!["5", "6", "7"]
                },
                ProteinGroup {
                    proteins: vec!["A"],
                    subsumed_proteins: vec![],
                    peptides: vec!["1", "2", "3"]
                },
                ProteinGroup {
                    proteins: vec!["D"],
                    subsumed_proteins: vec![],
                    peptides: vec!["8", "9", "x"]
                },
                ProteinGroup {
                    proteins: vec!["B"],
                    subsumed_proteins: vec![],
                    peptides: vec!["4"]
                },
            ]
        );
    }

    #[test]
    fn all_small_graphs_partition_proteins_and_peptides() {
        let pairs: Vec<_> = ["a", "b", "c"]
            .into_iter()
            .flat_map(|p| ["X", "Y", "Z"].map(|id| (p, id)))
            .collect();
        for mask in 0..(1 << pairs.len()) {
            let edges: Vec<_> = pairs
                .iter()
                .enumerate()
                .filter(|(i, _)| mask & (1 << i) != 0)
                .map(|(_, &pair)| pair)
                .collect();
            let groups = greedy_parsimony(edges.iter().copied());
            assert_eq!(groups, greedy_parsimony(edges.iter().rev().copied()));
            let mut peptides = BTreeSet::new();
            let mut proteins = BTreeSet::new();
            for group in groups {
                assert!(!group.proteins.is_empty());
                for &peptide in &group.peptides {
                    assert!(peptides.insert(peptide));
                    assert!(group
                        .proteins
                        .iter()
                        .all(|&id| edges.contains(&(peptide, id))));
                }
                for &id in &group.subsumed_proteins {
                    assert!(group
                        .peptides
                        .iter()
                        .any(|&pep| !edges.contains(&(pep, id))));
                }
                for protein in group.proteins.into_iter().chain(group.subsumed_proteins) {
                    assert!(proteins.insert(protein));
                }
            }
            assert_eq!(peptides, edges.iter().map(|e| e.0).collect());
            assert_eq!(proteins, edges.iter().map(|e| e.1).collect());
        }
    }
}
