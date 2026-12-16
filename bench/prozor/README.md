# Protein inference on DIA-NN evidence

The standalone [Rust crate](../../rust/mumdia/crates/mumdia-prozor/src/lib.rs) implements the default greedy protein inference algorithm in [Python Prozor 0.1.2](https://github.com/anndata-omics-bridge/prozor/tree/48f6f1dbf3771ade3a84657d4b7bab9fc4e5ca6e). It accepts observed pairs of stripped peptide sequences and individual protein identifiers. The MuMDIA engine does not call this crate.

## Algorithm

Pool matches within one experiment. Repeated observations of a peptide–protein pair count once. Keep all matching proteins for shared peptides. Identifiers are compared literally, so use one consistent identifier format throughout an experiment.

1. Find the proteins with the most unassigned peptides. Combine proteins with identical remaining evidence into candidates.
2. Connect candidates that share any remaining peptide. Choose one winner per connected component, preferring more indistinguishable proteins, then the lexicographically smallest sorted identifier list.
3. Process winners in that order. Assign each winner's remaining peptides and remove those peptides from all proteins. Store the selected identifiers in `proteins`. Other proteins that lose their last remaining peptide in this step go into `subsumed_proteins`.
4. Repeat until no peptides remain. Each peptide and each protein belongs to one group. A group member can have evidence for only a subset of its group's peptides.

The example reads two tab-separated fields per line without a header. It prints three tab-separated fields per row, the peptide, the winning accessions and the subsumed accessions. Multiple accessions within a field are separated by semicolons. An empty last field means there are no subsumed proteins. From the repository root, run

```sh
(cd rust/mumdia && cargo build --release --locked -p mumdia-prozor --example infer)
binary=rust/mumdia/target/release/examples/infer
printf 'PEPTIDE\tA\nPEPTIDE\tB\nOTHER\tA\n' | "$binary"
```

A wins both peptides. B only matches PEPTIDE, so it is subsumed. If B also matched OTHER, both would be winners and the subsumed field would be empty.

## Reproduce the comparison

Download each ProteoBench archive below and extract its input report. Pass one complete target-only TSV or gzipped TSV at a time. These are three independent experiments with three A and three B acquisitions each. The logs record DIA-NN 1.9.2, QuantUMS high-accuracy, match between runs, the same FASTA name and prediction settings, and 5,116,692 predicted precursors. The searches generated libraries separately. All 99,051 stripped sequences observed in multiple reports have identical accession sets across reports.

| Submission | Data | SHA-256 of uncompressed report |
|---|---|---|
| [Astral](https://github.com/Proteobench/Results_quant_ion_DIA_Astral/blob/main/69a795ef0a26cfec254cf1acc07511d8cfb5d9f3.json) | [Archive](https://proteobench.cubimed.rub.de/datasets/69a795ef0a26cfec254cf1acc07511d8cfb5d9f3/69a795ef0a26cfec254cf1acc07511d8cfb5d9f3_data.zip) | `ed3782ac5d65a41fd84ccbffa18dd565a11bb5afad46a39fdee2babe8af8e381` |
| [diaPASEF](https://github.com/Proteobench/Results_quant_ion_DIA_diaPASEF/blob/main/f7fd0d7cd8ce19e0d8a50590d39b758809285a0e.json) | [Archive](https://proteobench.cubimed.rub.de/datasets/f7fd0d7cd8ce19e0d8a50590d39b758809285a0e/f7fd0d7cd8ce19e0d8a50590d39b758809285a0e_data.zip) | `824e929a2d53708f5f6da5146f7e155a8ee19b96eb01eb5375d57457aac17a40` |
| [Orbitrap AIF](https://github.com/Proteobench/Results_quant_ion_DIA_AIF/blob/main/fdc2fffd886fe2a36722bfa85a418b09e6bc69a9.json) | [Archive](https://proteobench.cubimed.rub.de/datasets/fdc2fffd886fe2a36722bfa85a418b09e6bc69a9/fdc2fffd886fe2a36722bfa85a418b09e6bc69a9_data.zip) | `bdf833f841d0b8dd5d01efbca9164d3c7b813238115b1e5a66c3365de19e8e93` |

```sh
python3 bench/prozor/compare.py "$binary" path/to/input_file.tsv.gz
```

The [comparison script](compare.py) uses the Python standard library. Add `--check-python` with Python 3.12 or newer and the linked Prozor revision installed to check every peptide against Python twice. Rust winners must match `subsume=False`. The union of winners and subsumed proteins must match `subsume=True`.

The primary comparison retains rows with both `Q.Value` and `Global.Q.Value` at most 0.01, including contaminants, with no intensity filter. Only `Stripped.Sequence` and the individual accessions from `Protein.Ids` enter inference. The reference is the submitted `Protein.Group` on those rows, compared as an unordered accession set. DIA-NN may have used evidence outside the filtered report.

## Results

Rust and Python Prozor agreed on every stripped peptide under both settings and all three filters. The two columns below compare different representations of the **same** Rust inference result against DIA-NN. Each percentage uses the number of DIA-NN groups in its row as the denominator. Combined counts sum independent experiments, so an accession set observed in two experiments counts twice.

| Experiment | DIA-NN groups | Prozor groups | Exact matches including subsumed proteins | Exact matches using winners only | Same winners and same assigned peptides |
|---|---:|---:|---:|---:|---:|
| Astral | 11,963 | 11,953 | 11,245 (94.00%) | 11,903 (99.50%) | 11,601 (96.97%) |
| diaPASEF | 11,686 | 11,671 | 10,992 (94.06%) | 11,633 (99.55%) | 11,375 (97.34%) |
| Orbitrap AIF | 10,030 | 10,026 | 9,415 (93.87%) | 9,992 (99.62%) | 9,767 (97.38%) |
| Combined | 33,679 | 33,650 | 31,652 (93.98%) | 33,528 (99.55%) | 32,743 (97.22%) |

In Astral, O43524 matches both `NAWGNLSYADLITR` and `AALQTAPESADDSPSQLSK`. A0A2Z4LIS9 matches only the first. Prozor assigns both peptides to O43524 and records A0A2Z4LIS9 as subsumed. DIA-NN reports O43524. Separating these roles accounts for 1,876 of the 2,027 previously unmatched DIA-NN groups across the three experiments.

An identical group identifier can still have different evidence. Of 33,528 matching accession sets, 785 differed in their assigned peptides. For example, Astral's shared peptide `FGFFDILR` went to P32642 in DIA-NN and Q03835 in Prozor. Q03835 had three additional peptides unique to it, versus two for P32642. The submitted reports do not establish how DIA-NN resolved this case.

### Peptide assignments

For each stripped peptide compare the winning accession set with its DIA-NN group, then compare the set of peptides assigned together independently of accession names. Peptides with multiple DIA-NN assignments are counted separately and excluded from these two comparisons. There were none here. A split means the peptides in a DIA-NN group span multiple Prozor groups. A merge is the reverse.

| Experiment | Stripped peptides | Same winning accessions | Same peptide set | DIA-NN groups split | Prozor groups merging DIA-NN groups |
|---|---:|---:|---:|---:|---:|
| Astral | 113,094 | 112,480 (99.46%) | 109,365 (96.70%) | 161 | 152 |
| diaPASEF | 99,454 | 98,928 (99.47%) | 96,549 (97.08%) | 136 | 130 |
| Orbitrap AIF | 80,177 | 79,726 (99.44%) | 77,513 (96.68%) | 120 | 111 |
| Combined | 292,725 | 291,134 (99.46%) | 283,427 (96.82%) | 417 | 393 |

### Sensitivity to DIA-NN group filters

Both alternatives require `Q.Value` ≤ 0.01. The `--filter global_pg` option also requires `Global.PG.Q.Value` ≤ 0.01. The `--filter strict` option further requires `Global.Q.Value` and `PG.Q.Value` ≤ 0.01. The table gives matching winner sets divided by DIA-NN groups. These filters use DIA-NN's own group scores. The comparison does not estimate Prozor group FDR or evaluate quantities.

| Experiment | Global PG | Strict |
|---|---:|---:|
| Astral | 10,960 / 10,999 | 10,922 / 10,969 |
| diaPASEF | 10,865 / 10,900 | 10,853 / 10,895 |
| Orbitrap AIF | 9,136 / 9,160 | 9,121 / 9,146 |
| Combined | 30,961 / 31,059 (99.68%) | 30,896 / 31,010 (99.63%) |
