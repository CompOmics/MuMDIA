use super::*;
use std::time::Instant;

fn tmp(name: &str) -> String {
    let dir = std::env::temp_dir().join(format!("mumdia_table_bench_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name).to_str().unwrap().to_string()
}

/// A cheap LCG, so the floats are near-unique and not compressible by accident.
fn noise(seed: u64, n: usize) -> Vec<f64> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64) / ((1u64 << 53) as f64) * 1e4
        })
        .collect()
}

/// The dictionary rules the choice was made between. `Default` is parquet-rs as
/// shipped and therefore the pre-change baseline every percentage is against. `Shipped`
/// is the c = 0.5 dictionary rule alone, with parquet's 20,000-row data pages; `Writer`
/// is what this crate's capped writers use today ([`writer_props`]), whatever that is.
#[derive(Clone, Copy)]
enum DictRule {
    Default,
    FloatOff,
    Float16K,
    Shipped,
    FloatC075,
    FloatC025,
    GlobalLimited,
    /// The unplanned [`writer_props`]: the c = 0.5 rule with pages cut by size.
    WriterUnplanned,
    /// [`writer_props`] with a plan from the first `cap / sample_div` rows at a
    /// distinct-fraction `threshold`; `rt_plain` also drops the chromatogram `rt` leaf's
    /// dictionary whatever the plan says (X6 of the 2026-09-25 survey).
    Planned {
        sample_div: usize,
        threshold: f64,
        rt_plain: bool,
    },
}

const WRITER: DictRule = DictRule::Planned {
    sample_div: PLAN_SAMPLE_FRACTION,
    threshold: PLAN_PLAIN_ABOVE_DISTINCT,
    rt_plain: false,
};

const DICT_RULES: &[(&str, DictRule)] = &[
    ("default", DictRule::Default),
    ("float-off", DictRule::FloatOff),
    ("float-16K", DictRule::Float16K),
    ("c0.5", DictRule::Shipped),
    ("c0.75", DictRule::FloatC075),
    ("c0.25", DictRule::FloatC025),
    ("global-16K", DictRule::GlobalLimited),
    ("unplanned", DictRule::WriterUnplanned),
    ("writer", WRITER),
    (
        "plan-0.9",
        DictRule::Planned {
            sample_div: PLAN_SAMPLE_FRACTION,
            threshold: 0.9,
            rt_plain: false,
        },
    ),
    (
        "plan-0.95",
        DictRule::Planned {
            sample_div: PLAN_SAMPLE_FRACTION,
            threshold: 0.95,
            rt_plain: false,
        },
    ),
    (
        "plan-group",
        DictRule::Planned {
            sample_div: 1,
            threshold: PLAN_PLAIN_ABOVE_DISTINCT,
            rt_plain: false,
        },
    ),
    (
        "writer+rt-plain",
        DictRule::Planned {
            sample_div: PLAN_SAMPLE_FRACTION,
            threshold: PLAN_PLAIN_ABOVE_DISTINCT,
            rt_plain: true,
        },
    ),
];

/// The properties `rule` writes `batches` with. A planned rule samples `batches` the way
/// a capped writer samples its first rows.
fn props_for(
    rule: DictRule,
    schema: &Schema,
    cap: Option<usize>,
    batches: &[RecordBatch],
) -> WriterProperties {
    let DictRule::Planned {
        sample_div,
        threshold,
        rt_plain,
    } = rule
    else {
        return props_under(rule, schema, cap);
    };
    let Some(rows) = cap else {
        return writer_props(schema, None, None, &[], &[], None);
    };
    let plan =
        EncodingPlan::with_threshold(schema, batches, rows.div_ceil(sample_div).max(1), threshold);
    if !rt_plain {
        return writer_props(schema, cap, Some(&plan), &[], &[], None);
    }
    writer_props(schema, cap, Some(&plan), &["rt".to_string()], &[], None)
}

fn props_under(rule: DictRule, schema: &Schema, cap: Option<usize>) -> WriterProperties {
    match rule {
        DictRule::WriterUnplanned => return writer_props(schema, cap, None, &[], &[], None),
        DictRule::Planned { .. } => panic!("a planned rule needs the batches: props_for"),
        _ => {}
    }
    let mut b = WriterProperties::builder().set_compression(codec());
    if let Some(n) = cap {
        b = b.set_max_row_group_row_count(Some(n.max(1)));
    }
    match rule {
        DictRule::Default => {}
        DictRule::FloatOff => {
            for (leaf, _) in float_leaf_paths(schema) {
                b = b.set_column_dictionary_enabled(leaf, false);
            }
        }
        DictRule::Float16K => {
            for (leaf, _) in float_leaf_paths(schema) {
                b = b.set_column_dictionary_page_size_limit(leaf, 16 * 1024);
            }
        }
        DictRule::Shipped => {
            for (leaf, width) in float_leaf_paths(schema) {
                if let Some(limit) = float_dictionary_page_size_limit(cap, width) {
                    b = b.set_column_dictionary_page_size_limit(leaf, limit);
                }
            }
        }
        DictRule::FloatC075 => {
            for (leaf, width) in float_leaf_paths(schema) {
                if let Some(rows) = cap {
                    b = b.set_column_dictionary_page_size_limit(leaf, rows * width / 4 * 3);
                }
            }
        }
        DictRule::FloatC025 => {
            for (leaf, width) in float_leaf_paths(schema) {
                if let Some(rows) = cap {
                    b = b.set_column_dictionary_page_size_limit(leaf, rows * width / 4);
                }
            }
        }
        DictRule::GlobalLimited => {
            b = b.set_dictionary_page_size_limit(16 * 1024);
        }
        DictRule::WriterUnplanned | DictRule::Planned { .. } => unreachable!("above"),
    }
    b.build()
}

/// Write `cols` under one rule and return the file size. The batch is built outside
/// any timer the caller keeps, so only the encode differs between arms.
fn write_under(path: &str, cols: Vec<Col>, rule: DictRule, cap: Option<usize>) -> u64 {
    let (schema, batch) = cols_to_batch(path, cols).unwrap();
    let props = props_for(rule, &schema, cap, std::slice::from_ref(&batch));
    let f = std::fs::File::create(path).unwrap();
    let mut w = ArrowWriter::try_new(f, schema, Some(props)).unwrap();
    w.write(&batch).unwrap();
    w.close().unwrap();
    std::fs::metadata(path).unwrap().len()
}

/// The same A/B on a REAL artifact, because a synthetic float column is pure noise and
/// therefore the most favourable case a dictionary can be given. Point it at one:
///
/// ```text
/// MUMDIA_BENCH_PARQUET=out_aif02/features.parquet \
///   cargo test -p mumdia-io --release -- --ignored --nocapture bench_rewrite
/// ```
///
/// Both arms rewrite the SAME decoded batches, so the read and the decode are outside
/// the timer and only the encode is compared.
///
/// Both arms also use the SOURCE FILE'S OWN row-group size, not parquet-rs's default,
/// because the dictionary fallback threshold is per column chunk and the two are not
/// the same measurement. An earlier version of this bench passed no cap, which put
/// 1,028,155 chromatogram rows into one row group where `stages/extract.rs` writes 16
/// (`CHROM_ROW_GROUP_ROWS = 1 << 16`); the A/B was internally fair but it was not the
/// production configuration. `MUMDIA_BENCH_ROW_GROUP` overrides, `0` means uncapped.
/// The cap is printed with every number.
#[test]
#[ignore = "benchmark; needs MUMDIA_BENCH_PARQUET"]
fn bench_rewrite_a_real_artifact() {
    let Ok(src) = std::env::var("MUMDIA_BENCH_PARQUET") else {
        println!("set MUMDIA_BENCH_PARQUET to a real artifact to run this");
        return;
    };
    let source_row_group = {
        let f = std::fs::File::open(&src).unwrap();
        let b = ParquetRecordBatchReaderBuilder::try_new(f).unwrap();
        let md = b.metadata();
        (0..md.num_row_groups())
            .map(|i| md.row_group(i).num_rows() as usize)
            .max()
            .unwrap_or(0)
    };
    let cap = match std::env::var("MUMDIA_BENCH_ROW_GROUP") {
        Ok(v) => v.parse::<usize>().ok().filter(|n| *n > 0),
        Err(_) => Some(source_row_group).filter(|n| *n > 0),
    };
    let table = Table::read(&src).unwrap();
    let floats = table
        .schema
        .fields()
        .iter()
        .filter(|f| {
            matches!(f.data_type(), DataType::Float32 | DataType::Float64)
                || matches!(f.data_type(), DataType::List(i) | DataType::LargeList(i)
                    if matches!(i.data_type(), DataType::Float32 | DataType::Float64))
        })
        .count();
    // One rewrite under `rule`: the file size, the encode time, and the writer's peak
    // `memory_size` (its in-progress row group: compressed pages plus the buffered values
    // of each column's open page), sampled after every batch.
    let rewrite = |path: &str, rule: DictRule| -> (u64, f64, usize) {
        let props = props_for(rule, &table.schema, cap, &table.batches);
        let t = Instant::now();
        let f = std::fs::File::create(path).unwrap();
        let mut w = ArrowWriter::try_new(f, table.schema.clone(), Some(props)).unwrap();
        let mut peak = 0usize;
        for b in &table.batches {
            w.write(b).unwrap();
            peak = peak.max(w.memory_size());
        }
        w.close().unwrap();
        let secs = t.elapsed().as_secs_f64();
        (std::fs::metadata(path).unwrap().len(), secs, peak)
    };
    // The data pages of a rewritten file, from its offset index, and one full read.
    let pages_and_read = |path: &str| -> (usize, f64) {
        let (_, meta) = splice_meta(path).unwrap();
        let pages = crate::table::offset_index_table(&meta)
            .map(|oi| {
                oi.iter()
                    .flat_map(|rg| rg.iter().map(|c| c.page_locations().len()))
                    .sum()
            })
            .unwrap_or(0);
        let t = Instant::now();
        let mut rows = 0usize;
        for b in TableFile::open(path)
            .unwrap()
            .batches(None, 1 << 14)
            .unwrap()
        {
            rows += b.unwrap().num_rows();
        }
        assert_eq!(rows, table.nrows);
        (pages, t.elapsed().as_secs_f64())
    };
    // `MUMDIA_BENCH_RULES=default,writer` restricts the arms (the first is the baseline
    // the percentages are against); `MUMDIA_BENCH_REPEATS` (default 3) sets how many
    // interleaved rounds the median times come from.
    let wanted: Option<Vec<String>> = std::env::var("MUMDIA_BENCH_RULES")
        .ok()
        .map(|v| v.split(',').map(|s| s.trim().to_string()).collect());
    let repeats: usize = std::env::var("MUMDIA_BENCH_REPEATS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3)
        .max(1);
    let rules: Vec<(&str, DictRule)> = DICT_RULES
        .iter()
        .copied()
        .filter(|(label, _)| wanted.as_ref().is_none_or(|w| w.iter().any(|x| x == label)))
        .collect();
    let p = tmp("real_rule.parquet");
    let median = |mut v: Vec<f64>| -> f64 {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let mut writes: Vec<Vec<f64>> = vec![Vec::new(); rules.len()];
    let mut reads: Vec<Vec<f64>> = vec![Vec::new(); rules.len()];
    let mut shape: Vec<(u64, usize, usize)> = vec![(0, 0, 0); rules.len()];
    for _ in 0..repeats {
        for (k, &(_, rule)) in rules.iter().enumerate() {
            let (n, secs, peak) = rewrite(&p, rule);
            let (pages, read) = pages_and_read(&p);
            writes[k].push(secs);
            reads[k].push(read);
            shape[k] = (n, pages, peak);
        }
    }
    std::fs::remove_file(&p).ok();
    let base = shape[0].0 as f64;
    println!(
            "{src}: {} rows x {} columns ({floats} float), row group {}; on disk {:.3} MB; median write and read of {repeats} interleaved rounds",
            table.nrows,
            table.schema.fields().len(),
            match cap {
                Some(n) => format!("{n} rows"),
                None => "uncapped".to_string(),
            },
            std::fs::metadata(&src).unwrap().len() as f64 / 1e6,
        );
    for (k, (label, _)) in rules.iter().enumerate() {
        let (n, pages, peak) = shape[k];
        println!(
                "  {label:>12} {:>10.3} MB ({:+6.1}%)  write {:.2} s  read {:.2} s  {pages} data pages  writer peak {:.1} MB",
                n as f64 / 1e6,
                100.0 * (n as f64 / base - 1.0),
                median(writes[k].clone()),
                median(reads[k].clone()),
                peak as f64 / 1e6,
            );
    }
}

/// The parallel column codec against the serial one on a REAL artifact, under the
/// shipped writer properties at the source's own row-group size:
///
/// ```text
/// MUMDIA_BENCH_PARQUET=out_aif02/features.parquet MUMDIA_BENCH_ROW_GROUP=65536 \
///   cargo test -p mumdia-io --release -- --ignored --nocapture bench_parallel_encode
/// ```
///
/// The batches are re-chunked to 65,536 rows first (the decoded ones are 1,024), which
/// is what the engine's stage writers hand the codec. Every arm must produce the serial
/// arm's bytes; the median of `MUMDIA_BENCH_REPEATS` (default 3) interleaved rounds is
/// printed per thread count.
#[test]
#[ignore = "benchmark; needs MUMDIA_BENCH_PARQUET"]
fn bench_parallel_encode_a_real_artifact() {
    let Ok(src) = std::env::var("MUMDIA_BENCH_PARQUET") else {
        println!("set MUMDIA_BENCH_PARQUET to a real artifact to run this");
        return;
    };
    let cap = std::env::var("MUMDIA_BENCH_ROW_GROUP")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|n| *n > 0);
    let repeats: usize = std::env::var("MUMDIA_BENCH_REPEATS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3)
        .max(1);
    let table = Table::read(&src).unwrap();
    let mut chunks = Vec::new();
    let mut at = 0usize;
    let whole = arrow::compute::concat_batches(&table.schema, &table.batches).unwrap();
    while at < table.nrows {
        let k = (table.nrows - at).min(1 << 16);
        chunks.push(whole.slice(at, k));
        at += k;
    }
    let plan = cap.map(|c| EncodingPlan::of(&table.schema, &chunks, plan_sample_rows(c)));
    let props = || writer_props(&table.schema, cap, plan.as_ref(), &[], &[], None);
    let write = |threads: usize| -> (Vec<u8>, f64) {
        let pool = (threads > 1).then(|| crate::codec::CodecPool::new(threads).unwrap());
        let t = Instant::now();
        let mut out = Vec::with_capacity(1 << 28);
        let mut w = ColumnEncoder::try_new(&mut out, table.schema.clone(), props(), pool).unwrap();
        for b in &chunks {
            w.write(b).unwrap();
        }
        w.into_inner().unwrap();
        (out, t.elapsed().as_secs_f64())
    };
    let arms = [1usize, 2, 4, 8];
    let mut times: Vec<Vec<f64>> = vec![Vec::new(); arms.len()];
    let mut reference: Option<Vec<u8>> = None;
    for _ in 0..repeats {
        for (k, &threads) in arms.iter().enumerate() {
            let (bytes, secs) = write(threads);
            match &reference {
                None => reference = Some(bytes),
                Some(r) => assert!(*r == bytes, "{threads} threads: bytes differ"),
            }
            times[k].push(secs);
        }
    }
    println!(
        "{src}: {} rows x {} columns, row group {cap:?}, {:.1} MB; median encode of \
             {repeats} rounds (every arm byte-identical to 1 thread):",
        table.nrows,
        table.schema.fields().len(),
        reference.as_ref().map_or(0, |r| r.len()) as f64 / 1e6
    );
    for (k, &threads) in arms.iter().enumerate() {
        let mut v = times[k].clone();
        v.sort_by(f64::total_cmp);
        println!("  {threads} threads: {:.2} s", v[v.len() / 2]);
    }
}

/// The four candidate dictionary rules against every column shape this engine writes.
/// This is the measurement [`writer_props`] rests on, and the one that rejected both
/// of the simpler rules.
///
/// * `default` -- parquet-rs as shipped: a dictionary on every column, 1 MB limit.
///   The pre-change baseline.
/// * `float-off` -- `set_column_dictionary_enabled(float_leaf, false)`. The first
///   attempt; it keys on physical type, but the discriminator is CARDINALITY, so it
///   regresses every low-cardinality float column by an order of magnitude.
/// * `float-16K` -- `set_column_dictionary_page_size_limit(float_leaf, 16 KiB)`, what
///   this module now does.
/// * `global-16K` -- the same limit set globally, on every leaf.
///
/// Run it at both a capped and an uncapped row group, because the fallback threshold
/// is per column chunk and the engine has writers of both kinds:
///
/// ```text
/// cargo test -p mumdia-io --release -- --ignored --nocapture bench_dictionary_rules
/// ```
#[test]
#[ignore = "benchmark"]
fn bench_dictionary_rules_by_column_shape() {
    let rows = 1_000_000usize;
    type Shape<'a> = (&'a str, Box<dyn Fn() -> Col>);
    let shapes: Vec<Shape> = vec![
        (
            "near-unique f64",
            Box::new(move || Col::F64("mz".into(), noise(11, rows))),
        ),
        (
            "constant f64",
            Box::new(move || Col::F64("const_feat".into(), vec![0.0; rows])),
        ),
        (
            "binary 0/1 f64",
            Box::new(move || {
                Col::F64(
                    "is_modified".into(),
                    (0..rows).map(|i| (i % 2) as f64).collect(),
                )
            }),
        ),
        (
            "small-int f64 (0..20)",
            Box::new(move || {
                Col::F64(
                    "n_fragments".into(),
                    (0..rows).map(|i| (i % 21) as f64).collect(),
                )
            }),
        ),
        (
            "quantised f32 (1,001 values)",
            Box::new(move || {
                Col::F32(
                    "corr".into(),
                    (0..rows).map(|i| (i % 1001) as f32 / 1000.0).collect(),
                )
            }),
        ),
        (
            "repeated iRT f64 (5 modforms per peptide)",
            Box::new(move || {
                let base = noise(29, rows / 5 + 1);
                Col::F64(
                    "predicted_irt".into(),
                    (0..rows).map(|i| base[i / 5]).collect(),
                )
            }),
        ),
        (
            "unique i32",
            Box::new(move || Col::I32("id".into(), (0..rows as i32).collect())),
        ),
        (
            "run-length i32 (6 rows per id)",
            Box::new(move || {
                Col::I32(
                    "candidate_id".into(),
                    (0..rows).map(|i| (i / 6) as i32).collect(),
                )
            }),
        ),
        (
            "three-valued u32",
            Box::new(move || {
                Col::U32(
                    "charge".into(),
                    (0..rows).map(|i| (i % 3) as u32 + 1).collect(),
                )
            }),
        ),
        (
            "two-valued utf8",
            Box::new(move || {
                Col::Str(
                    "label".into(),
                    (0..rows)
                        .map(|i| if i % 2 == 0 { "target" } else { "decoy" }.to_string())
                        .collect(),
                )
            }),
        ),
        (
            "20,000-accession utf8",
            Box::new(move || {
                Col::Str(
                    "protein".into(),
                    (0..rows)
                        .map(|i| format!("sp|P{:05}|PROT{:05}_HUMAN", i % 20_000, i % 20_000))
                        .collect(),
                )
            }),
        ),
    ];
    for cap in [Some(131_072usize), None] {
        println!(
            "--- row group {} ---",
            match cap {
                Some(n) => format!("{n} rows"),
                None => "uncapped (parquet-rs 1,048,576)".to_string(),
            }
        );
        for (what, make) in &shapes {
            let sizes: Vec<(&str, u64)> = DICT_RULES
                .iter()
                .map(|&(label, rule)| {
                    let p = tmp("rule_shape.parquet");
                    let n = write_under(&p, vec![make()], rule, cap);
                    std::fs::remove_file(&p).ok();
                    (label, n)
                })
                .collect();
            let base = sizes[0].1 as f64;
            let rendered = sizes
                .iter()
                .map(|(label, n)| {
                    format!(
                        "{label} {:.3} MB ({:+.0}%)",
                        *n as f64 / 1e6,
                        100.0 * (*n as f64 / base - 1.0)
                    )
                })
                .collect::<Vec<_>>()
                .join("; ");
            println!("{what:42} {rendered}");
        }
    }
}

/// How [`FLOAT_DICTIONARY_PAGE_SIZE_LIMIT`] was chosen. The limit is a cardinality
/// threshold, so sweep the cardinality against it: an f64 column of 1,000,000 rows
/// cycling through `d` distinct values, at the 131,072-row cap, for each candidate
/// limit. A column whose per-row-group cardinality sits below the limit keeps its
/// dictionary and is untouched; one above it falls back and pays a dictionary page
/// plus indices for the prefix before the fallback, which is a LOSS whenever the full
/// dictionary would still have fitted under parquet-rs's 1 MB.
///
/// The loss band is what sizes the constant, and the engine writes into it: a smoke
/// fragment library's `mz` is 7,002 distinct over 22,920 rows.
#[test]
#[ignore = "benchmark"]
fn bench_float_dictionary_limit_by_cardinality() {
    for &(rows, cap) in &[(1_000_000usize, 65_536usize), (1_000_000, 131_072)] {
        // Limits as a fraction of the row group, because the break-even is
        // cardinality against CHUNK ROWS, not an absolute byte count.
        let limits: Vec<(String, usize)> = [8usize, 4, 2]
            .iter()
            .map(|d| (format!("R/{d}"), cap / d * 8))
            .chain([
                ("6R (0.75R)".to_string(), cap * 6),
                ("16K".to_string(), 16 * 1024),
            ])
            .collect();
        println!(
            "\nf64, {rows} rows, row group {cap}. Per-column dictionary limit as a \
                 fraction of the row group (R/8 = fall back above R/8 distinct):"
        );
        print!("{:>14} {:>10} {:>9}", "distinct/R", "default", "off");
        for (name, _) in &limits {
            print!(" {name:>9}");
        }
        println!();
        for frac in [0.01f64, 0.05, 0.125, 0.25, 0.5, 0.75, 1.0] {
            let d = ((cap as f64 * frac) as usize).max(1);
            let values = noise(97, d);
            let make = || {
                Col::F64(
                    "x".into(),
                    (0..rows).map(|i| values[i % values.len()]).collect(),
                )
            };
            let one = |props: WriterProperties| -> u64 {
                let p = tmp("card.parquet");
                let (schema, batch) = cols_to_batch(&p, vec![make()]).unwrap();
                let f = std::fs::File::create(&p).unwrap();
                let mut w = ArrowWriter::try_new(f, schema, Some(props)).unwrap();
                w.write(&batch).unwrap();
                w.close().unwrap();
                let n = std::fs::metadata(&p).unwrap().len();
                std::fs::remove_file(&p).ok();
                n
            };
            let schema = cols_to_batch("card", vec![make()]).unwrap().0;
            let base = one(props_under(DictRule::Default, &schema, Some(cap))) as f64;
            let off = one(props_under(DictRule::FloatOff, &schema, Some(cap))) as f64;
            print!(
                "{:>9} {frac:>4.2} {:>9.3}M {:>8.1}%",
                d,
                base / 1e6,
                100.0 * (off / base - 1.0)
            );
            for (_, l) in &limits {
                let mut b = WriterProperties::builder()
                    .set_compression(codec())
                    .set_max_row_group_row_count(Some(cap));
                for (leaf, _) in float_leaf_paths(&schema) {
                    b = b.set_column_dictionary_page_size_limit(leaf, *l);
                }
                let n = one(b.build()) as f64;
                print!(" {:>8.1}%", 100.0 * (n / base - 1.0));
            }
            println!();
        }
    }
}

/// A features-shaped table under the same four rules: the composition CLAUDE.md
/// records for the 387 Extended features, at the cap `features.rs` actually uses.
#[test]
#[ignore = "benchmark"]
fn bench_dictionary_rules_on_a_features_shaped_table() {
    // Above parquet-rs's 131,072-distinct-f64 dictionary limit, so the uncapped arm is
    // in the regime where the DEFAULT already falls back part-way through the chunk.
    let rows = 200_000usize;
    let cols = || -> Vec<Col> {
        let mut c = vec![
            Col::U32("candidate_id".into(), (0..rows as u32).collect()),
            Col::U32(
                "charge".into(),
                (0..rows).map(|i| (i % 3) as u32 + 2).collect(),
            ),
            Col::Str(
                "label".into(),
                (0..rows)
                    .map(|i| if i % 2 == 0 { "target" } else { "decoy" }.to_string())
                    .collect(),
            ),
        ];
        // 300 near-unique f64, the bulk of the table.
        for j in 0..300 {
            c.push(Col::F64(format!("f{j}"), noise(j as u64 + 7, rows)));
        }
        // 11 constant f64: `MUMDIA_NN_DROP_CONSTANT` counts 11 of 387 on the Astral pool.
        for j in 0..11 {
            c.push(Col::F64(format!("const{j}"), vec![j as f64; rows]));
        }
        // 40 indicator f64 and 36 small-count f64.
        for j in 0..40 {
            c.push(Col::F64(
                format!("ind{j}"),
                (0..rows).map(|i| ((i + j) % 2) as f64).collect(),
            ));
        }
        for j in 0..36 {
            c.push(Col::F64(
                format!("cnt{j}"),
                (0..rows).map(|i| ((i + j) % 21) as f64).collect(),
            ));
        }
        c
    };
    // Capped is `features.parquet` and `psms_competed.parquet`; uncapped is
    // `psms_scored.parquet`, which goes through `BatchWriter::new` and inherits
    // parquet-rs's 1,048,576-row group. The two are not the same measurement, because
    // the default already falls back to PLAIN part-way through an uncapped near-unique
    // float chunk.
    for cap in [Some(65_536usize), None] {
        let mut base = 0f64;
        for &(label, rule) in DICT_RULES {
            let p = tmp("features_shaped.parquet");
            let t = Instant::now();
            let n = write_under(&p, cols(), rule, cap);
            let secs = t.elapsed().as_secs_f64();
            std::fs::remove_file(&p).ok();
            if base == 0.0 {
                base = n as f64;
            }
            println!(
                "features-shaped {rows} x 390 ({}): {label} {:.1} MB ({:+.1}%), \
                     {:.0} bytes per row, write {secs:.2} s",
                if cap.is_some() { "capped" } else { "uncapped" },
                n as f64 / 1e6,
                100.0 * (n as f64 / base - 1.0),
                n as f64 / rows as f64,
            );
        }
    }
}

/// The chromatogram read path: `ListF32` resolved once against the per-row
/// `ArrayRef`. Both arms walk the same decoded batches and copy the same values into
/// the same pre-reserved buffer; only the way the row's bounds are reached differs.
#[test]
#[ignore = "benchmark"]
fn bench_list_view_against_the_per_row_arrayref() {
    let (rows, per_row) = (200_000usize, 40usize);
    let p = tmp("traces.parquet");
    write_table(
        &p,
        vec![
            Col::U32("id".into(), (0..rows as u32).collect()),
            Col::LargeListF32(
                "rt".into(),
                (0..rows)
                    .map(|i| (0..per_row).map(|k| (i + k) as f32).collect())
                    .collect(),
            ),
        ],
    )
    .unwrap();
    let table = Table::read(&p).unwrap();
    let total = rows * per_row;

    let mut out = Vec::with_capacity(total);
    let t = Instant::now();
    for b in &table.batches {
        let col = b.column(b.schema().index_of("rt").unwrap()).clone();
        let v = ListF32::of(&col, "rt").unwrap();
        for k in 0..v.len() {
            v.append_row(k, &mut out, "rt").unwrap();
        }
    }
    let new = t.elapsed().as_secs_f64();
    assert_eq!(out.len(), total);

    // The previous implementation, verbatim: one owned `ArrayRef` per row.
    let mut old_out = Vec::with_capacity(total);
    let t = Instant::now();
    for b in &table.batches {
        let col = b.column(b.schema().index_of("rt").unwrap()).clone();
        let a = col.as_any().downcast_ref::<LargeListArray>().unwrap();
        for k in 0..a.len() {
            if a.is_null(k) {
                continue;
            }
            let v = a.value(k);
            let f = v.as_any().downcast_ref::<Float32Array>().unwrap();
            old_out.extend_from_slice(f.values());
        }
    }
    let old = t.elapsed().as_secs_f64();
    assert_eq!(old_out, out);
    println!(
        "list rows {rows} x {per_row}: resolved once {:.1} ms, ArrayRef per row {:.1} ms \
             ({:.2}x), {:.1} ns per row saved",
        new * 1e3,
        old * 1e3,
        old / new,
        (old - new) * 1e9 / rows as f64,
    );
    std::fs::remove_file(&p).ok();
}
