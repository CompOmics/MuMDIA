//! Experiment-wide protein inference using the default greedy parsimony and
//! tie rule of [Prozor 0.1.2](https://github.com/anndata-omics-bridge/prozor).
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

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

type Evidence<'a> = BTreeMap<&'a str, BTreeSet<&'a str>>;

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
    let mut evidence = Evidence::new();
    let mut matches = Evidence::new();
    for (peptide, protein) in edges {
        evidence.entry(protein).or_default().insert(peptide);
        matches.entry(peptide).or_default().insert(protein);
    }

    let mut groups = Vec::new();
    while let Some(max_count) = evidence.values().map(BTreeSet::len).max() {
        for mut group in select_winners(&evidence, max_count) {
            for peptide in &group.peptides {
                // Winners have disjoint peptide sets. A protein joins the
                // group that consumes its last remaining peptide.
                for protein in matches.remove(peptide).unwrap() {
                    let remaining = evidence.get_mut(protein).unwrap();
                    remaining.remove(peptide);
                    if remaining.is_empty() {
                        evidence.remove(protein);
                        if group.proteins.binary_search(&protein).is_err() {
                            group.subsumed_proteins.push(protein);
                        }
                    }
                }
            }
            group.subsumed_proteins.sort_unstable();
            groups.push(group);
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
fn select_winners<'a>(evidence: &Evidence<'a>, max_count: usize) -> Vec<ProteinGroup<'a>> {
    let mut tied = BTreeMap::<_, Vec<_>>::new();
    for (&protein, peptides) in evidence {
        if peptides.len() == max_count {
            tied.entry(peptides).or_default().push(protein);
        }
    }
    let mut sets: Vec<_> = tied.into_iter().collect();
    // Identifiers arrive in sorted order and candidate groups are disjoint.
    // Their first identifiers therefore decide a lexicographic tie.
    sets.sort_by_key(|(_, ids)| (Reverse(ids.len()), ids[0]));
    let mut incident = BTreeMap::<_, Vec<usize>>::new();
    for (i, (peptides, _)) in sets.iter().enumerate() {
        for &peptide in *peptides {
            incident.entry(peptide).or_default().push(i);
        }
    }

    let mut visited = vec![false; sets.len()];
    let mut winners = Vec::new();
    for i in 0..sets.len() {
        if visited[i] {
            continue;
        }
        winners.push(ProteinGroup {
            proteins: std::mem::take(&mut sets[i].1),
            subsumed_proteins: Vec::new(),
            peptides: sets[i].0.iter().copied().collect(),
        });
        let mut pending = vec![i];
        while let Some(j) = pending.pop() {
            if std::mem::replace(&mut visited[j], true) {
                continue;
            }
            for &peptide in sets[j].0 {
                if let Some(neighbours) = incident.remove(peptide) {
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
