use super::*;
use std::path::PathBuf;

/// Base64, written out rather than pulled in as a dependency: the tests need
/// a few hundred bytes of it and `mumdia` has no base64 crate.
fn b64(bytes: &[u8]) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for c in bytes.chunks(3) {
        let b = [c[0], *c.get(1).unwrap_or(&0), *c.get(2).unwrap_or(&0)];
        let n = ((b[0] as u32) << 16) | ((b[1] as u32) << 8) | b[2] as u32;
        out.push(A[(n >> 18) as usize & 63] as char);
        out.push(A[(n >> 12) as usize & 63] as char);
        out.push(if c.len() > 1 {
            A[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if c.len() > 2 {
            A[n as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

fn f64_array(v: &[f64]) -> String {
    let mut raw = Vec::new();
    for x in v {
        raw.extend_from_slice(&x.to_le_bytes());
    }
    b64(&raw)
}

fn f32_array(v: &[f32]) -> String {
    let mut raw = Vec::new();
    for x in v {
        raw.extend_from_slice(&x.to_le_bytes());
    }
    b64(&raw)
}

/// One `<spectrum>`. `rt` is written verbatim, so a test can plant `NaN`.
fn spectrum(index: usize, ms_level: u8, rt: &str, mz: &[f64], inten: &[f32]) -> String {
    let level_cv = if ms_level == 1 {
        r#"<cvParam cvRef="MS" accession="MS:1000579" name="MS1 spectrum" value=""/>"#
    } else {
        r#"<cvParam cvRef="MS" accession="MS:1000580" name="MSn spectrum" value=""/>"#
    };
    let precursor = if ms_level == 1 {
        ""
    } else {
        concat!(
            r#"<precursorList count="1"><precursor><isolationWindow>"#,
            r#"<cvParam cvRef="MS" accession="MS:1000827" name="isolation window target m/z" value="500.0"/>"#,
            r#"<cvParam cvRef="MS" accession="MS:1000828" name="isolation window lower offset" value="5.0"/>"#,
            r#"<cvParam cvRef="MS" accession="MS:1000829" name="isolation window upper offset" value="5.0"/>"#,
            "</isolationWindow><activation>",
            r#"<cvParam cvRef="MS" accession="MS:1000133" name="collision-induced dissociation" value=""/>"#,
            "</activation></precursor></precursorList>",
        )
    };
    let mz_b64 = f64_array(mz);
    let in_b64 = f32_array(inten);
    format!(
        concat!(
            r#"<spectrum index="{index}" id="scan={scan}" defaultArrayLength="{n}">"#,
            "{level_cv}",
            r#"<cvParam cvRef="MS" accession="MS:1000511" name="ms level" value="{ms_level}"/>"#,
            r#"<cvParam cvRef="MS" accession="MS:1000127" name="centroid spectrum" value=""/>"#,
            r#"<scanList count="1">"#,
            r#"<cvParam cvRef="MS" accession="MS:1000795" name="no combination" value=""/>"#,
            "<scan>",
            r#"<cvParam cvRef="MS" accession="MS:1000016" name="scan start time" value="{rt}""#,
            r#" unitCvRef="UO" unitAccession="UO:0000031" unitName="minute"/>"#,
            "</scan></scanList>",
            "{precursor}",
            r#"<binaryDataArrayList count="2">"#,
            r#"<binaryDataArray encodedLength="{mz_len}">"#,
            r#"<cvParam cvRef="MS" accession="MS:1000523" name="64-bit float" value=""/>"#,
            r#"<cvParam cvRef="MS" accession="MS:1000576" name="no compression" value=""/>"#,
            r#"<cvParam cvRef="MS" accession="MS:1000514" name="m/z array" value=""/>"#,
            "<binary>{mz_b64}</binary></binaryDataArray>",
            r#"<binaryDataArray encodedLength="{in_len}">"#,
            r#"<cvParam cvRef="MS" accession="MS:1000521" name="32-bit float" value=""/>"#,
            r#"<cvParam cvRef="MS" accession="MS:1000576" name="no compression" value=""/>"#,
            r#"<cvParam cvRef="MS" accession="MS:1000515" name="intensity array" value=""/>"#,
            "<binary>{in_b64}</binary></binaryDataArray>",
            "</binaryDataArrayList></spectrum>",
        ),
        index = index,
        scan = index + 1,
        n = mz.len(),
        level_cv = level_cv,
        ms_level = ms_level,
        rt = rt,
        precursor = precursor,
        mz_len = mz_b64.len(),
        in_len = in_b64.len(),
        mz_b64 = mz_b64,
        in_b64 = in_b64,
    )
}

/// One MS2 `<spectrum>` whose binary arrays are ZLIB-COMPRESSED, so the inflate
/// backend is on the path of at least one test.
///
/// The two blobs are pre-computed constants rather than compressed here: DEFLATE
/// output depends on the compressor, the engine only ever inflates, and a literal
/// leaves the test with no compression dependency of its own. They hold
/// `[100.5, 200.25, 300.125, 400.0625]` as little-endian f64 and
/// `[11, 22, 33, 44]` as little-endian f32, all exactly representable in f32, so
/// the expected output is exact.
fn zlib_ms2_spectrum(index: usize, rt: &str) -> String {
    const MZ_B64: &str = "eJxjYGBgYFCIdABRDByZEPpQEYRmrHQAAC9DA5k=";
    const IN_B64: &str = "eJxjYDBwZGDY4MjAwOLEwGDgBAARKgIb";
    format!(
        concat!(
            r#"<spectrum index="{index}" id="scan={scan}" defaultArrayLength="4">"#,
            r#"<cvParam cvRef="MS" accession="MS:1000580" name="MSn spectrum" value=""/>"#,
            r#"<cvParam cvRef="MS" accession="MS:1000511" name="ms level" value="2"/>"#,
            r#"<cvParam cvRef="MS" accession="MS:1000127" name="centroid spectrum" value=""/>"#,
            r#"<scanList count="1">"#,
            r#"<cvParam cvRef="MS" accession="MS:1000795" name="no combination" value=""/>"#,
            "<scan>",
            r#"<cvParam cvRef="MS" accession="MS:1000016" name="scan start time" value="{rt}""#,
            r#" unitCvRef="UO" unitAccession="UO:0000031" unitName="minute"/>"#,
            "</scan></scanList>",
            r#"<precursorList count="1"><precursor><isolationWindow>"#,
            r#"<cvParam cvRef="MS" accession="MS:1000827" name="isolation window target m/z" value="500.0"/>"#,
            r#"<cvParam cvRef="MS" accession="MS:1000828" name="isolation window lower offset" value="5.0"/>"#,
            r#"<cvParam cvRef="MS" accession="MS:1000829" name="isolation window upper offset" value="5.0"/>"#,
            "</isolationWindow><activation>",
            r#"<cvParam cvRef="MS" accession="MS:1000133" name="collision-induced dissociation" value=""/>"#,
            "</activation></precursor></precursorList>",
            r#"<binaryDataArrayList count="2">"#,
            r#"<binaryDataArray encodedLength="{mz_len}">"#,
            r#"<cvParam cvRef="MS" accession="MS:1000523" name="64-bit float" value=""/>"#,
            r#"<cvParam cvRef="MS" accession="MS:1000574" name="zlib compression" value=""/>"#,
            r#"<cvParam cvRef="MS" accession="MS:1000514" name="m/z array" value=""/>"#,
            "<binary>{mz_b64}</binary></binaryDataArray>",
            r#"<binaryDataArray encodedLength="{in_len}">"#,
            r#"<cvParam cvRef="MS" accession="MS:1000521" name="32-bit float" value=""/>"#,
            r#"<cvParam cvRef="MS" accession="MS:1000574" name="zlib compression" value=""/>"#,
            r#"<cvParam cvRef="MS" accession="MS:1000515" name="intensity array" value=""/>"#,
            "<binary>{in_b64}</binary></binaryDataArray>",
            "</binaryDataArrayList></spectrum>",
        ),
        index = index,
        scan = index + 1,
        rt = rt,
        mz_len = MZ_B64.len(),
        in_len = IN_B64.len(),
        mz_b64 = MZ_B64,
        in_b64 = IN_B64,
    )
}

/// An mzML whose `<spectrumList count=...>` is `declared` and whose body is
/// `spectra`, so a test can make the two disagree deliberately.
fn mzml(declared: usize, spectra: &[String]) -> String {
    let mut s = String::from(concat!(
        r#"<?xml version="1.0" encoding="utf-8"?>"#,
        "\n",
        r#"<mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1.0" id="t">"#,
        r#"<cvList count="2">"#,
        r#"<cv id="MS" fullName="PSI-MS" URI="https://example.invalid/psi-ms.obo"/>"#,
        r#"<cv id="UO" fullName="UO" URI="https://example.invalid/unit.obo"/>"#,
        "</cvList>",
        "<fileDescription><fileContent>",
        r#"<cvParam cvRef="MS" accession="MS:1000579" name="MS1 spectrum" value=""/>"#,
        "</fileContent></fileDescription>",
        r#"<softwareList count="1"><software id="sw" version="1">"#,
        r#"<cvParam cvRef="MS" accession="MS:1000799" name="custom unreleased software tool" value="t"/>"#,
        "</software></softwareList>",
        r#"<instrumentConfigurationList count="1"><instrumentConfiguration id="IC1">"#,
        r#"<cvParam cvRef="MS" accession="MS:1000031" name="instrument model" value="synthetic"/>"#,
        "</instrumentConfiguration></instrumentConfigurationList>",
        r#"<dataProcessingList count="1"><dataProcessing id="DP1">"#,
        r#"<processingMethod order="1" softwareRef="sw">"#,
        r#"<cvParam cvRef="MS" accession="MS:1000544" name="Conversion to mzML" value=""/>"#,
        "</processingMethod></dataProcessing></dataProcessingList>",
        r#"<run id="r" defaultInstrumentConfigurationRef="IC1">"#,
    ));
    s.push_str(&format!(
        r#"<spectrumList count="{declared}" defaultDataProcessingRef="DP1">"#
    ));
    for sp in spectra {
        s.push_str(sp);
    }
    s.push_str("</spectrumList></run></mzML>\n");
    s
}

/// A run of `cycles` cycles, each one MS1 followed by `windows` MS2 scans in
/// distinct isolation windows, with a deterministic peak list per spectrum.
/// Big enough that `plan_chunks` produces several chunks and the parallel
/// decode really does hand work to more than one worker.
fn synthetic_run(cycles: usize, windows: usize, peaks: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut index = 0usize;
    for c in 0..cycles {
        let rt = format!("{:.6}", 0.01 * c as f64);
        let mz: Vec<f64> = (0..peaks).map(|k| 300.0 + k as f64 * 0.7).collect();
        let inten: Vec<f32> = (0..peaks).map(|k| 10.0 + (k % 37) as f32).collect();
        out.push(spectrum(index, 1, &rt, &mz, &inten));
        index += 1;
        for w in 0..windows {
            let mz: Vec<f64> = (0..peaks)
                .map(|k| 120.0 + w as f64 * 3.0 + k as f64 * 0.9)
                .collect();
            let inten: Vec<f32> = (0..peaks).map(|k| 5.0 + ((k + w) % 29) as f32).collect();
            // `spectrum` writes one fixed isolation window, so vary it here by
            // rewriting the target/offsets: distinct windows exercise the
            // first-appearance id map that the fold owns.
            let s = spectrum(index, 2, &rt, &mz, &inten)
                .replace(
                    r#"name="isolation window target m/z" value="500.0""#,
                    &format!(
                        r#"name="isolation window target m/z" value="{:.1}""#,
                        400.0 + 20.0 * w as f64
                    ),
                )
                .replace(
                    r#"name="isolation window lower offset" value="5.0""#,
                    &format!(
                        r#"name="isolation window lower offset" value="{:.1}""#,
                        5.0 + w as f64
                    ),
                );
            out.push(s);
            index += 1;
        }
    }
    out
}

/// Four spectra, alternating MS1/MS2, with `rt` supplying each scan start
/// time verbatim.
fn four_spectra(rt: [&str; 4]) -> Vec<String> {
    vec![
        spectrum(0, 1, rt[0], &[300.0, 400.0], &[10.0, 20.0]),
        spectrum(1, 2, rt[1], &[100.0, 200.0], &[30.0, 40.0]),
        spectrum(2, 1, rt[2], &[300.0, 400.0], &[11.0, 21.0]),
        spectrum(3, 2, rt[3], &[100.0, 200.0], &[31.0, 41.0]),
    ]
}

fn tmpdir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!(
        "mumdia_convert_{tag}_{}_{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn took_parallel_path() -> bool {
    LAST_DECODE_PARALLEL.with(|c| c.get())
}

fn rows_in_report(path: &str) -> u64 {
    let text = std::fs::read_to_string(format!("{path}.report.json")).unwrap();
    let v: serde_json::Value = serde_json::from_str(&text).unwrap();
    v["rows"].as_u64().unwrap()
}

/// A file the offset index cannot drive must fall back, not fail and not
/// mislabel.
///
/// The mzML schema requires `index` on every `<spectrum>`, and a seek-driven
/// decode takes the scan index from it, so a file that writes the same value
/// everywhere would silently mislabel every scan. Here every spectrum claims
/// `index="0"`. The probe must catch it, the run must go sequential, and the
/// artifacts must be exactly what the sequential decode has always produced --
/// which is asserted by diffing against the same file with correct indices.
#[test]
fn a_file_whose_index_attributes_are_wrong_falls_back_to_the_sequential_decode() {
    let base = tmpdir("bad_index_attr");
    let spectra = synthetic_run(80, 5, 400);
    let good_path = base.join("good.mzML");
    let bad_path = base.join("bad.mzML");
    std::fs::write(&good_path, mzml(spectra.len(), &spectra)).unwrap();
    let bad: Vec<String> = spectra
        .iter()
        .map(|s| {
            let at = s.find(r#" id="scan="#).unwrap();
            format!(r#"<spectrum index="0"{}"#, &s[at..])
        })
        .collect();
    std::fs::write(&bad_path, mzml(bad.len(), &bad)).unwrap();

    let mut outs = Vec::new();
    for (tag, path, want_parallel) in [("good", &good_path, true), ("bad", &bad_path, false)] {
        let d = base.join(tag);
        std::fs::create_dir_all(&d).unwrap();
        let o = run_inner(
            ConvertParams {
                mzml: path.to_str().unwrap(),
                out_dir: d.to_str().unwrap(),
                max_spectra: 0,
                top_peaks_ms2: 0,
                top_peaks_ms1: 0,
                config_hash: "test",
                tdf: TdfParams::default(),
                isolation_half_width: None,
            },
            Some(4),
        )
        .unwrap_or_else(|e| panic!("{tag}: {e:#}"));
        assert_eq!(took_parallel_path(), want_parallel, "{tag}");
        outs.push([o.ms1, o.ms2, o.isolation_windows, o.ms2_to_ms1]);
    }
    // The only difference between the two inputs is an attribute convert never
    // writes out, so the artifacts must match.
    for (a, b) in outs[0].iter().zip(outs[1].iter()) {
        assert_eq!(std::fs::read(a).unwrap(), std::fs::read(b).unwrap(), "{a}");
    }
    let _ = std::fs::remove_dir_all(&base);
}

/// The decode-path A/B, on a REAL mzML named by `MUMDIA_BENCH_MZML`.
///
/// `#[ignore]`d, and it takes no fixture. The synthetic fixture above is a few
/// megabytes, which is three chunks: at that size the measurement is process
/// setup and the parquet write, and it cannot resolve the change at all. Saying
/// so is the point of putting the harness here rather than a fixture benchmark
/// that would produce a number meaning nothing.
///
///   cargo test --release -p mumdia a_b_decode_paths -- --ignored --nocapture
///
/// Both arms pay for everything: the same binary, the same output directory
/// shape, the full parquet write and the blake3 of every artifact. The only
/// difference is the worker count. It also asserts the artifacts are
/// byte-identical, so a run that is fast and wrong fails rather than scores.
#[test]
#[ignore = "needs a real mzML in MUMDIA_BENCH_MZML"]
fn a_b_decode_paths_on_a_real_mzml() {
    let mzml = std::env::var("MUMDIA_BENCH_MZML").expect(
        "set MUMDIA_BENCH_MZML to a real mzML; the committed fixture is far too \
             small to resolve the decode paths",
    );
    let base = tmpdir("ab_decode");
    let mut hashes = Vec::new();
    for threads in [1usize, 2, 4, 8, rayon::current_num_threads()] {
        let d = base.join(format!("t{threads}"));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let t0 = Instant::now();
        let o = run_inner(
            ConvertParams {
                mzml: &mzml,
                out_dir: d.to_str().unwrap(),
                max_spectra: 0,
                top_peaks_ms2: 0,
                top_peaks_ms1: 0,
                config_hash: "bench",
                tdf: TdfParams::default(),
                isolation_half_width: None,
            },
            Some(threads),
        )
        .unwrap();
        let ms = t0.elapsed().as_millis();
        let h: Vec<u64> = [&o.ms1, &o.ms2, &o.isolation_windows, &o.ms2_to_ms1]
            .iter()
            .map(|p| {
                let b = std::fs::read(p).unwrap();
                let mut x = 1469598103934665603u64;
                for byte in b {
                    x ^= byte as u64;
                    x = x.wrapping_mul(1099511628211);
                }
                x
            })
            .collect();
        println!(
            "threads={threads:<3} {ms:>7} ms  parallel={}",
            took_parallel_path()
        );
        hashes.push(h);
    }
    for h in &hashes[1..] {
        assert_eq!(h, &hashes[0], "a decode path produced different artifacts");
    }
    let _ = std::fs::remove_dir_all(&base);
}

/// The inflate backend, end to end through the stage.
///
/// Nothing in the suite read a zlib-compressed binary array before, and every
/// real mzML this engine sees is zlib-compressed, so the workspace could have
/// selected a broken or absent codec and only a real file would have said so.
/// Values, not just row counts: `defaultArrayLength` is never checked on read,
/// so a wrong inflate produces a plausible-looking short or garbled peak list
/// rather than an error.
#[test]
fn a_zlib_compressed_binary_array_decodes_to_the_right_peaks() {
    let d = tmpdir("zlib");
    let mzml_path = d.join("zlib.mzML");
    let spectra = vec![
        spectrum(0, 1, "0.10", &[300.0, 400.0], &[10.0, 20.0]),
        zlib_ms2_spectrum(1, "0.11"),
    ];
    std::fs::write(&mzml_path, mzml(2, &spectra)).unwrap();

    let out = run(ConvertParams {
        mzml: mzml_path.to_str().unwrap(),
        out_dir: d.to_str().unwrap(),
        max_spectra: 0,
        top_peaks_ms2: 0,
        top_peaks_ms1: 0,
        config_hash: "test",
        tdf: TdfParams::default(),
        isolation_half_width: None,
    })
    .expect("a zlib-compressed mzML must convert");

    let t = mumdia_io::table::Table::read_cols(&out.ms2, &["mz", "intensity"]).unwrap();
    let mz = t.list_f32("mz").unwrap();
    let inten = t.list_f32("intensity").unwrap();
    assert_eq!(mz.len(), 1);
    assert_eq!(mz[0], vec![100.5f32, 200.25, 300.125, 400.0625]);
    assert_eq!(inten[0], vec![11.0f32, 22.0, 33.0, 44.0]);
    let _ = std::fs::remove_dir_all(&d);
}

/// Rule 1 of this change, asserted rather than argued: the parallel decode
/// must produce byte-identical artifacts.
///
/// Not "the same rows": the same FILES. Every one of the four parquet outputs
/// and all four `.report.json` content hashes are compared, so a difference in
/// row order, in the isolation-window ids (which are assigned by first
/// appearance and are the one thing a reordered fold would get wrong), in the
/// MS2-to-MS1 links, or in the row-group boundaries would fail here.
#[test]
fn the_parallel_decode_is_byte_identical_to_the_sequential_one() {
    let base = tmpdir("par_eq");
    let mzml_path = base.join("run.mzML");
    // 80 cycles x (1 + 5) scans of 400 peaks: about 3.6 MB of mzML, which is
    // several 1 MiB chunks, so more than one worker gets work.
    let spectra = synthetic_run(80, 5, 400);
    std::fs::write(&mzml_path, mzml(spectra.len(), &spectra)).unwrap();
    assert!(std::fs::metadata(&mzml_path).unwrap().len() > 2 * CHUNK_TARGET_BYTES);

    let mut out_files = Vec::new();
    for (tag, threads) in [("seq", 1usize), ("par", 4usize)] {
        let d = base.join(tag);
        std::fs::create_dir_all(&d).unwrap();
        let o = run_inner(
            ConvertParams {
                mzml: mzml_path.to_str().unwrap(),
                out_dir: d.to_str().unwrap(),
                max_spectra: 0,
                top_peaks_ms2: 0,
                top_peaks_ms1: 0,
                config_hash: "test",
                tdf: TdfParams::default(),
                isolation_half_width: None,
            },
            Some(threads),
        )
        .unwrap_or_else(|e| panic!("{tag}: {e:#}"));
        // The arms are only a comparison if they really are different code.
        assert_eq!(
            took_parallel_path(),
            threads > 1,
            "{tag}: wrong decode path"
        );
        out_files.push([o.ms1, o.ms2, o.isolation_windows, o.ms2_to_ms1]);
    }
    let [seq, par] = [&out_files[0], &out_files[1]];
    for (a, b) in seq.iter().zip(par.iter()) {
        let name = std::path::Path::new(a).file_name().unwrap().to_owned();
        assert_eq!(
            std::fs::read(a).unwrap(),
            std::fs::read(b).unwrap(),
            "{name:?} differs between the sequential and parallel decode"
        );
        // And the recorded content hash, which is what the manifest compares.
        let ha: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(format!("{a}.report.json")).unwrap())
                .unwrap();
        let hb: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(format!("{b}.report.json")).unwrap())
                .unwrap();
        assert_eq!(ha["content_hash"], hb["content_hash"], "{name:?}");
        assert_eq!(ha["rows"], hb["rows"], "{name:?}");
    }
    // And the run is not trivially empty.
    assert_eq!(rows_in_report(&seq[0]), 80);
    assert_eq!(rows_in_report(&seq[1]), 400);
    assert_eq!(rows_in_report(&seq[2]), 5);
    let _ = std::fs::remove_dir_all(&base);
}

/// The same equality under `--max-spectra`, which is the one place the two
/// drivers stop counting differently (a `break` on the iteration ordinal
/// against a bound inside a chunk).
#[test]
fn the_two_decode_paths_agree_under_max_spectra() {
    let base = tmpdir("par_eq_capped");
    let mzml_path = base.join("run.mzML");
    let spectra = synthetic_run(80, 5, 400);
    std::fs::write(&mzml_path, mzml(spectra.len(), &spectra)).unwrap();

    // 77 is deliberately not a chunk or cycle boundary.
    let mut outs = Vec::new();
    for (tag, threads) in [("seq", 1usize), ("par", 4usize)] {
        let d = base.join(tag);
        std::fs::create_dir_all(&d).unwrap();
        let o = run_inner(
            ConvertParams {
                mzml: mzml_path.to_str().unwrap(),
                out_dir: d.to_str().unwrap(),
                max_spectra: 77,
                top_peaks_ms2: 0,
                top_peaks_ms1: 0,
                config_hash: "test",
                tdf: TdfParams::default(),
                isolation_half_width: None,
            },
            Some(threads),
        )
        .unwrap_or_else(|e| panic!("{tag}: {e:#}"));
        assert_eq!(
            took_parallel_path(),
            threads > 1,
            "{tag}: wrong decode path"
        );
        outs.push([o.ms1, o.ms2, o.isolation_windows, o.ms2_to_ms1]);
    }
    for (a, b) in outs[0].iter().zip(outs[1].iter()) {
        assert_eq!(std::fs::read(a).unwrap(), std::fs::read(b).unwrap(), "{a}");
    }
    // 77 spectra = 12 full cycles (72) plus MS1 + 4 MS2.
    assert_eq!(rows_in_report(&outs[0][0]), 13);
    assert_eq!(rows_in_report(&outs[0][1]), 64);
    let _ = std::fs::remove_dir_all(&base);
}

/// A trailing non-finite retention time is the bug fixed below, and the
/// parallel driver has its own `read` accounting, so it gets the same test.
#[test]
fn the_parallel_decode_also_survives_a_trailing_bad_rt() {
    let base = tmpdir("par_tail_nan");
    let mzml_path = base.join("run.mzML");
    let mut spectra = synthetic_run(80, 5, 400);
    let last = spectra.len() - 1;
    spectra[last] = spectra[last].replace(r#"value="0.790000""#, r#"value="NaN""#);
    assert!(spectra[last].contains(r#"value="NaN""#));
    std::fs::write(&mzml_path, mzml(spectra.len(), &spectra)).unwrap();

    let d = base.join("out");
    std::fs::create_dir_all(&d).unwrap();
    let o = run_inner(
        ConvertParams {
            mzml: mzml_path.to_str().unwrap(),
            out_dir: d.to_str().unwrap(),
            max_spectra: 0,
            top_peaks_ms2: 0,
            top_peaks_ms1: 0,
            config_hash: "test",
            tdf: TdfParams::default(),
            isolation_half_width: None,
        },
        Some(4),
    )
    .expect("a whole file with one unusable retention time must convert");
    assert!(took_parallel_path());
    assert_eq!(rows_in_report(&o.ms2), 399);
    let _ = std::fs::remove_dir_all(&base);
}

/// The bug this pins: `read` was advanced by the LAST statement of the loop
/// body, and the non-finite-RT arm reaches it through `continue`. A bad
/// retention time in the final spectrum therefore left `read` one short of
/// `declared`, and the completeness check called a whole file truncated and
/// told the user to re-transfer a multi-gigabyte mzML.
///
/// The POSITION is the whole bug. A bad RT anywhere else is re-covered by the
/// next good spectrum, which assigns `read` again, so only a trailing run of
/// them bites and only this arrangement fails.
#[test]
fn a_non_finite_rt_in_the_last_spectrum_is_not_a_truncated_file() {
    let d = tmpdir("tail_nan_rt");
    let mzml_path = d.join("tail.mzML");
    std::fs::write(
        &mzml_path,
        mzml(4, &four_spectra(["0.10", "0.11", "0.20", "NaN"])),
    )
    .unwrap();

    let out = run(ConvertParams {
        mzml: mzml_path.to_str().unwrap(),
        out_dir: d.to_str().unwrap(),
        max_spectra: 0,
        top_peaks_ms2: 0,
        top_peaks_ms1: 0,
        config_hash: "test",
        tdf: TdfParams::default(),
        isolation_half_width: None,
    })
    .expect("a whole file with one unusable retention time must convert");

    // The one bad scan is dropped, as the RT guard intends; everything else
    // is kept, and nothing declares the file truncated.
    assert_eq!(rows_in_report(&out.ms1), 2);
    assert_eq!(rows_in_report(&out.ms2), 1);
    let _ = std::fs::remove_dir_all(&d);
}

/// `ConvertOutputs::hashes` is what an orchestrator records in the manifest instead of
/// hashing the four files again, so each field must be the hash of the file at the
/// path of the same name, and the hash its own report records. A swap between two
/// fields would put one artifact's hash on another's record; the four files differ,
/// so any swap fails here.
/// An mzML conversion writes exactly the v1 artifacts it always has: v1 recorded in
/// every report and in the returned schemas, no 1/K0 column, and no `reader` or
/// `tdf_*` field in the report params.
#[test]
fn an_mzml_conversion_writes_the_v1_artifacts_unchanged() {
    let d = tmpdir("v1_shape");
    let mzml_path = d.join("run.mzML");
    std::fs::write(
        &mzml_path,
        mzml(4, &four_spectra(["0.10", "0.11", "0.20", "0.21"])),
    )
    .unwrap();
    let out = run(ConvertParams {
        mzml: mzml_path.to_str().unwrap(),
        out_dir: d.to_str().unwrap(),
        max_spectra: 0,
        top_peaks_ms2: 0,
        top_peaks_ms1: 0,
        config_hash: "test",
        tdf: TdfParams::default(),
        isolation_half_width: None,
    })
    .unwrap();
    assert_eq!(out.schemas, ConvertSchemas::for_source(false));
    let cols = |p: &str| mumdia_io::table::column_names(p).unwrap();
    assert_eq!(
        cols(&out.ms1),
        ["scan_index", "rt_seconds", "mz", "intensity"]
    );
    assert_eq!(
        cols(&out.ms2),
        [
            "scan_index",
            "id",
            "rt_seconds",
            "window_id",
            "window_target",
            "window_lower",
            "window_upper",
            "precursor_mz",
            "precursor_charge",
            "mz",
            "intensity"
        ]
    );
    assert_eq!(
        cols(&out.isolation_windows),
        ["window_id", "target", "lower", "upper"]
    );
    for (path, schema) in [
        (&out.ms1, artifact::SPECTRA_MS1),
        (&out.ms2, artifact::SPECTRA_MS2),
        (&out.isolation_windows, artifact::ISOLATION_WINDOWS),
        (&out.ms2_to_ms1, artifact::MS2_TO_MS1),
    ] {
        let rep: ArtifactReport =
            mumdia_io::json::read_json(&format!("{path}.report.json")).unwrap();
        assert_eq!((rep.schema_name.as_str(), rep.schema_version), schema);
        let params = rep.params.as_object().unwrap();
        assert!(!params.contains_key("reader"), "{path}");
        assert!(!params.keys().any(|k| k.starts_with("tdf_")), "{path}");
    }
    // A later pass reads the versions back from the reports.
    let again = ConvertOutputs::existing(d.to_str().unwrap()).unwrap();
    assert_eq!(again.schemas, out.schemas);
    let p = crate::instrument::provenance(&out.ms2).unwrap();
    assert!(!p.has_im());
    assert_eq!(p.source.as_deref(), mzml_path.to_str());
    let _ = std::fs::remove_dir_all(&d);
}

/// The previous mzML cap, verbatim: the reference the shared selection must match.
fn cap_by_mz_before(mut pairs: Vec<(f64, f32)>, top_n: usize) -> Vec<(f64, f32)> {
    if top_n > 0 && pairs.len() > top_n {
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
        pairs.truncate(top_n);
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    pairs
}

/// The mzML cap through the shared selection step is bit for bit the previous cap,
/// including the order of peaks that tie in intensity, in m/z, or in both.
#[test]
fn the_capped_mzml_peaks_are_byte_identical_to_the_previous_cap() {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for _ in 0..500 {
        let n = (next() % 60) as usize;
        // Few distinct values, so ties in intensity and in m/z are common.
        let pairs: Vec<(f64, f32)> = (0..n)
            .map(|_| {
                (
                    300.0 + (next() % 12) as f64 * 0.25,
                    1.0 + (next() % 5) as f32,
                )
            })
            .collect();
        for top in [0usize, 1, 2, 5, 10, 30, 59, 60, 100] {
            let a = cap_by_mz(pairs.clone(), top);
            let b = cap_by_mz_before(pairs.clone(), top);
            let bits = |v: &[(f64, f32)]| {
                v.iter()
                    .map(|(m, i)| (m.to_bits(), i.to_bits()))
                    .collect::<Vec<_>>()
            };
            assert_eq!(bits(&a), bits(&b), "n {n} top {top}");
        }
    }
}

/// The same capped conversion, written twice, is the same bytes, and the cap keeps
/// the most intense peaks of each spectrum.
#[test]
fn a_capped_conversion_keeps_the_most_intense_peaks() {
    let d = tmpdir("capped");
    let mzml_path = d.join("run.mzML");
    std::fs::write(&mzml_path, mzml(5 * 4, &synthetic_run(5, 3, 50))).unwrap();
    let conv = |sub: &str| {
        let out = d.join(sub);
        run_inner(
            ConvertParams {
                mzml: mzml_path.to_str().unwrap(),
                out_dir: out.to_str().unwrap(),
                max_spectra: 0,
                top_peaks_ms2: 7,
                top_peaks_ms1: 3,
                config_hash: "test",
                tdf: TdfParams::default(),
                isolation_half_width: None,
            },
            Some(1),
        )
        .unwrap()
    };
    let (a, b) = (conv("a"), conv("b"));
    assert_eq!(a.hashes.ms2, b.hashes.ms2);
    assert_eq!(a.hashes.ms1, b.hashes.ms1);
    let scans = crate::spectra::load_ms2(&a.ms2).unwrap();
    assert!(scans.iter().all(|s| s.peaks.len() == 7));
    for s in &scans {
        assert!(s.peaks.windows(2).all(|w| w[0].mz <= w[1].mz));
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// diaPASEF slots with one m/z range but different 1/K0 ranges are distinct windows,
/// and per-peak mobility plus the window bounds are written in the v2 columns, which
/// the MS2 loader reads back as the window's 1/K0 bounds.
#[test]
fn mobility_slots_are_separate_windows_and_round_trip_through_the_artifact() {
    let d = tmpdir("im_slots");
    let (m1, m2) = (d.join("ms1.parquet"), d.join("ms2.parquet"));
    let (m1, m2) = (m1.to_str().unwrap(), m2.to_str().unwrap());
    let mut fold = Fold::new(m1, m2, true);
    fold.absorb(
        0,
        Decoded::Ms1 {
            rt_s: 9.0,
            mz: vec![500.0, 600.0],
            inten: vec![3.0, 4.0],
            im: Some(vec![0.9, 1.1]),
            nonfinite_peaks: 0,
        },
    )
    .unwrap();
    for (k, (lo, hi)) in [(0.6f32, 0.8f32), (0.8, 1.0)].into_iter().enumerate() {
        let row = Ms2Row {
            rt_s: 10.0,
            id: format!("frame=2 slot={k}"),
            mz: vec![300.0, 400.0],
            inten: vec![1.0, 2.0],
            nonfinite_peaks: 0,
            wt: 512.5,
            wl: 500.0,
            wu: 525.0,
            pmz: Some(512.5),
            pz: None,
            im: Some(vec![lo, hi]),
            im_lo: Some(lo),
            im_hi: Some(hi),
            target_only: None,
            widened: false,
        };
        fold.absorb(k as u32 + 1, Decoded::Ms2(Box::new(row)))
            .unwrap();
    }
    assert_eq!(
        fold.uniq.len(),
        2,
        "one m/z range at two mobilities is two windows"
    );
    let Fold {
        mut ms1_w,
        mut ms2_w,
        mut ms1,
        mut ms2,
        ..
    } = fold;
    ms1_w.write_cols(ms1.cols(true)).unwrap();
    ms2_w.write_cols(ms2.cols(true, false)).unwrap();
    ms1_w.close().unwrap();
    ms2_w.close().unwrap();
    let cols = mumdia_io::table::column_names(m2).unwrap();
    for c in ["window_im_lower", "window_im_upper", "im"] {
        assert!(cols.iter().any(|x| x == c), "{c} missing: {cols:?}");
    }
    let t = mumdia_io::table::TableFile::open(m1).unwrap();
    assert_eq!(t.list_f32("im").unwrap(), vec![vec![0.9, 1.1]]);
    let scans = crate::spectra::load_ms2(m2).unwrap();
    assert_eq!(scans.len(), 2);
    assert_eq!(scans[1].window.im_lower, Some(0.8));
    assert_eq!(scans[1].window.im_upper, Some(1.0));
    assert_ne!(scans[0].window.key(), scans[1].window.key());
    // The MS1 loader ignores the column it does not use.
    assert_eq!(
        crate::spectra::load_ms1(m1).unwrap()[0].mz,
        vec![500.0, 600.0]
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// A non-finite 1/K0 window bound cannot key a window, so it is refused.
#[test]
fn a_non_finite_window_mobility_is_refused() {
    let d = tmpdir("im_nan");
    let (m1, m2) = (d.join("ms1.parquet"), d.join("ms2.parquet"));
    let mut fold = Fold::new(m1.to_str().unwrap(), m2.to_str().unwrap(), true);
    let row = Ms2Row {
        rt_s: 10.0,
        id: "frame=2 slot=0".into(),
        mz: vec![300.0],
        inten: vec![1.0],
        nonfinite_peaks: 0,
        wt: 512.5,
        wl: 500.0,
        wu: 525.0,
        pmz: None,
        pz: None,
        im: Some(vec![0.7]),
        im_lo: Some(f32::NAN),
        im_hi: Some(1.0),
        target_only: None,
        widened: false,
    };
    let e = fold
        .absorb(0, Decoded::Ms2(Box::new(row)))
        .unwrap_err()
        .to_string();
    assert!(e.contains("non-finite 1/K0"), "{e}");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn the_returned_hashes_are_those_of_the_files_written() {
    let d = tmpdir("hashes");
    let mzml_path = d.join("run.mzML");
    std::fs::write(
        &mzml_path,
        mzml(4, &four_spectra(["0.10", "0.11", "0.20", "0.21"])),
    )
    .unwrap();
    let out = run(ConvertParams {
        mzml: mzml_path.to_str().unwrap(),
        out_dir: d.to_str().unwrap(),
        max_spectra: 0,
        top_peaks_ms2: 0,
        top_peaks_ms1: 0,
        config_hash: "test",
        tdf: TdfParams::default(),
        isolation_half_width: None,
    })
    .unwrap();
    for (path, hash) in [
        (&out.ms1, &out.hashes.ms1),
        (&out.ms2, &out.hashes.ms2),
        (&out.isolation_windows, &out.hashes.isolation_windows),
        (&out.ms2_to_ms1, &out.hashes.ms2_to_ms1),
    ] {
        assert_eq!(hash, &mumdia_io::hash::blake3_file(path).unwrap(), "{path}");
        let rep: mumdia_io::report::ArtifactReport =
            mumdia_io::json::read_json(&format!("{path}.report.json")).unwrap();
        assert_eq!(hash, &rep.content_hash, "{path}");
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// The same shape one scan earlier, which the old code survived because the
/// following good spectrum re-assigned `read`. Kept so the pair states where
/// the boundary was rather than only that it moved.
#[test]
fn a_non_finite_rt_in_the_middle_was_already_fine_and_stays_fine() {
    let d = tmpdir("mid_nan_rt");
    let mzml_path = d.join("mid.mzML");
    std::fs::write(
        &mzml_path,
        mzml(4, &four_spectra(["0.10", "NaN", "0.20", "0.21"])),
    )
    .unwrap();

    let out = run(ConvertParams {
        mzml: mzml_path.to_str().unwrap(),
        out_dir: d.to_str().unwrap(),
        max_spectra: 0,
        top_peaks_ms2: 0,
        top_peaks_ms1: 0,
        config_hash: "test",
        tdf: TdfParams::default(),
        isolation_half_width: None,
    })
    .expect("a mid-file bad retention time was never a truncation");
    assert_eq!(rows_in_report(&out.ms1), 2);
    assert_eq!(rows_in_report(&out.ms2), 1);
    let _ = std::fs::remove_dir_all(&d);
}

/// The guard the fix must not disable: a file that really does end early
/// still refuses. `count="5"` against four spectra present.
#[test]
fn a_genuinely_short_file_still_refuses() {
    let d = tmpdir("short");
    let mzml_path = d.join("short.mzML");
    std::fs::write(
        &mzml_path,
        mzml(5, &four_spectra(["0.10", "0.11", "0.20", "0.21"])),
    )
    .unwrap();

    let res = run(ConvertParams {
        mzml: mzml_path.to_str().unwrap(),
        out_dir: d.to_str().unwrap(),
        max_spectra: 0,
        top_peaks_ms2: 0,
        top_peaks_ms1: 0,
        config_hash: "test",
        tdf: TdfParams::default(),
        isolation_half_width: None,
    });
    let Err(err) = res else {
        panic!("a file shorter than its own header must be refused");
    };
    let msg = format!("{err:#}");
    assert!(msg.contains("truncated or corrupt"), "{msg}");
    let _ = std::fs::remove_dir_all(&d);
}

/// The same guard when `<spectrumList` starts past the first mebibyte, as it does in a
/// SCIEX file of a method with thousands of experiments. One 1 MiB read found no count
/// there, and the check was skipped without a word.
#[test]
fn a_short_file_with_a_long_header_still_refuses() {
    let d = tmpdir("short_long_header");
    let mzml_path = d.join("short.mzML");
    // A comment stands in for the parameter groups; the mzML reader skips it.
    let pad = format!("<!--{}-->", "x".repeat(3 << 19));
    let text = mzml(5, &four_spectra(["0.10", "0.11", "0.20", "0.21"])).replacen(
        "<run ",
        &format!("{pad}<run "),
        1,
    );
    assert!(text.find("<spectrumList").unwrap() > 1 << 20);
    std::fs::write(&mzml_path, text).unwrap();
    let msg = format!(
        "{:#}",
        convert_with(&mzml_path, &d.join("out"), None)
            .err()
            .expect("a file shorter than its own header must be refused")
    );
    assert!(msg.contains("truncated or corrupt"), "{msg}");
    let _ = std::fs::remove_dir_all(&d);
}

/// `--max-spectra` is a deliberate short read and stays excluded from the
/// completeness check, including now that `read` advances earlier in the
/// body: the `break` still precedes the assignment, so `capped` is unchanged.
#[test]
fn max_spectra_still_suppresses_the_completeness_check() {
    let d = tmpdir("capped");
    let mzml_path = d.join("capped.mzML");
    std::fs::write(
        &mzml_path,
        mzml(4, &four_spectra(["0.10", "0.11", "0.20", "0.21"])),
    )
    .unwrap();

    let out = run(ConvertParams {
        mzml: mzml_path.to_str().unwrap(),
        out_dir: d.to_str().unwrap(),
        max_spectra: 2,
        top_peaks_ms2: 0,
        top_peaks_ms1: 0,
        config_hash: "test",
        tdf: TdfParams::default(),
        isolation_half_width: None,
    })
    .expect("--max-spectra is a deliberate short read");
    assert_eq!(rows_in_report(&out.ms1), 1);
    assert_eq!(rows_in_report(&out.ms2), 1);
    let _ = std::fs::remove_dir_all(&d);
}

/// The isolation block of `spectrum`, which every MS2 spectrum it writes carries.
const FIXED_ISOLATION: &str = concat!(
    r#"<cvParam cvRef="MS" accession="MS:1000827" name="isolation window target m/z" value="500.0"/>"#,
    r#"<cvParam cvRef="MS" accession="MS:1000828" name="isolation window lower offset" value="5.0"/>"#,
    r#"<cvParam cvRef="MS" accession="MS:1000829" name="isolation window upper offset" value="5.0"/>"#,
);

/// A scanning-quadrupole run as the SCIEX MS Data Converter writes ZT Scan DIA: each
/// cycle one MS1 and `bins` MS2 spectra whose targets step 0.7614 m/z up from 394.2558,
/// written at full precision, with no offsets (`offsets = None`) or with offsets of
/// `h` m/z on both sides.
fn scanning_run(cycles: usize, bins: usize, offsets: Option<f64>) -> Vec<String> {
    let mut out = Vec::new();
    let mut index = 0usize;
    for c in 0..cycles {
        let rt = format!("{:.6}", 0.0167 * c as f64);
        out.push(spectrum(index, 1, &rt, &[400.0, 500.0], &[10.0, 20.0]));
        index += 1;
        for b in 0..bins {
            let t = 394.25579223504104 + 0.761_407_16 * b as f64;
            let mut iso = format!(
                r#"<cvParam cvRef="MS" accession="MS:1000827" name="isolation window target m/z" value="{t}"/>"#
            );
            if let Some(h) = offsets {
                iso.push_str(&format!(
                        r#"<cvParam cvRef="MS" accession="MS:1000828" name="isolation window lower offset" value="{h:.6}"/><cvParam cvRef="MS" accession="MS:1000829" name="isolation window upper offset" value="{h:.6}"/>"#
                    ));
            }
            let mz = [150.0 + b as f64, 300.0 + 0.5 * c as f64];
            let s = spectrum(index, 2, &rt, &mz, &[5.0, 6.0]).replace(FIXED_ISOLATION, &iso);
            out.push(s);
            index += 1;
        }
    }
    out
}

fn convert_with(
    path: &std::path::Path,
    out: &std::path::Path,
    hw: Option<f64>,
) -> Result<ConvertOutputs> {
    std::fs::create_dir_all(out).unwrap();
    run(ConvertParams {
        mzml: path.to_str().unwrap(),
        out_dir: out.to_str().unwrap(),
        max_spectra: 0,
        top_peaks_ms2: 0,
        top_peaks_ms1: 0,
        config_hash: "test",
        tdf: TdfParams::default(),
        isolation_half_width: hw,
    })
}

#[test]
fn baseline_zeros_are_dropped_without_being_counted_as_damage() {
    // A profile-like list: zeros and a negative baseline point between real peaks.
    let (pairs, damaged) = usable_pairs(
        vec![100.0, 100.1, 100.2, 100.3, 100.4],
        vec![0.0, 5.0, -1.0, 7.0, 0.0],
    );
    assert_eq!(pairs, vec![(100.1, 5.0), (100.3, 7.0)]);
    assert_eq!(damaged, 0, "a zero intensity is not a damaged peak");
    // Damage: NaN and infinite values, a negative m/z, and an m/z f32 cannot hold.
    let (pairs, damaged) = usable_pairs(
        vec![f64::NAN, 200.0, f64::INFINITY, -5.0, 1e300, 300.0, 400.0],
        vec![1.0, f32::NAN, 1.0, 1.0, 1.0, f32::INFINITY, 2.0],
    );
    assert_eq!(pairs, vec![(400.0, 2.0)]);
    assert_eq!(damaged, 6);
}

#[test]
fn a_half_width_above_the_target_stops_at_zero() {
    use mzdata::spectrum::{IsolationWindow as Iw, IsolationWindowState as St};
    let low = Iw::new(1.5, 0.0, 0.0, St::Complete);
    assert_eq!(
        isolation_bounds(Some(&low), Some(1.9)),
        Isolation::Widened(1.5, 0.0, (1.5f32 + 1.9f32) as f64)
    );
}

#[test]
fn isolation_bounds_reads_offsets_targets_and_their_absence() {
    use mzdata::spectrum::{IsolationWindow as Iw, IsolationWindowState as St};
    assert_eq!(isolation_bounds(None, Some(1.9)), Isolation::AllIon);
    let explicit = Iw::new(500.0, 495.0, 505.0, St::Complete);
    assert_eq!(
        isolation_bounds(Some(&explicit), Some(1.9)),
        Isolation::Window(500.0, 495.0, 505.0),
        "offsets the spectrum carries win over the half-width"
    );
    let t = 394.255_8f32;
    let target = Iw::new(t, 0.0, 0.0, St::Complete);
    assert_eq!(
        isolation_bounds(Some(&target), None),
        Isolation::TargetOnly(t as f64)
    );
    assert_eq!(
        isolation_bounds(Some(&target), Some(1.9)),
        Isolation::Widened(t as f64, (t - 1.9f32) as f64, (t + 1.9f32) as f64)
    );
    // A written window of one sweep step (msconvert's ZT Scan DIA bins) is widened like a
    // bare target; without the key it stays the window the file states.
    let bin = Iw::new(t, t - 0.38, t + 0.38, St::Complete);
    assert_eq!(
        isolation_bounds(Some(&bin), Some(1.9)),
        Isolation::Widened(t as f64, (t - 1.9f32) as f64, (t + 1.9f32) as f64)
    );
    assert!(matches!(
        isolation_bounds(Some(&bin), None),
        Isolation::Window(..)
    ));
    let none = Iw::new(0.0, 0.0, 0.0, St::Unknown);
    assert_eq!(isolation_bounds(Some(&none), Some(1.9)), Isolation::AllIon);
    let mse = Iw::new(500.0, 0.0, 0.0, St::NoIsolation);
    assert_eq!(isolation_bounds(Some(&mse), Some(1.9)), Isolation::AllIon);
}

#[test]
fn a_scanning_quadrupole_layout_is_recognised_and_fixed_windows_are_not() {
    let zt: Vec<f64> = (0..15)
        .flat_map(|_| (0..663).map(|b| 394.256 + 0.7614 * b as f64))
        .collect();
    let l = target_layout(&zt);
    assert_eq!(l.distinct, 663);
    assert!((l.median_step - 0.7614).abs() < 1e-3, "{l:?}");
    assert!((l.lo - 394.256).abs() < 1e-9, "{l:?}");
    assert!((l.hi - 898.3028).abs() < 1e-3, "{l:?}");
    assert!(l.is_scanning_quadrupole());
    // 24 fixed 25 m/z windows, many cycles: fixed-window DIA that lost its offsets.
    let fixed: Vec<f64> = (0..400)
        .flat_map(|_| (0..24).map(|w| 412.5 + 25.0 * w as f64))
        .collect();
    assert!(!target_layout(&fixed).is_scanning_quadrupole());
    // 300 narrow 2 m/z windows: steps of 2 m/z are a fixed-window method.
    let narrow: Vec<f64> = (0..30)
        .flat_map(|_| (0..300).map(|w| 381.0 + 2.0 * w as f64))
        .collect();
    assert!(!target_layout(&narrow).is_scanning_quadrupole());
    // One cycle seen: nothing repeats yet.
    let once: Vec<f64> = (0..663).map(|b| 394.256 + 0.7614 * b as f64).collect();
    assert!(!target_layout(&once).is_scanning_quadrupole());
}

/// The SCIEX MS Data Converter's ZT Scan DIA layout, targets without offsets, used to be
/// read as one all-ion window holding every spectrum. It is refused, naming the key, and
/// leaves no spectra artifact behind.
#[test]
fn target_only_spectra_are_refused_naming_the_half_width() {
    let d = tmpdir("ztscan_refused");
    let path = d.join("zt.mzML");
    let spectra = scanning_run(4, 120, None);
    std::fs::write(&path, mzml(spectra.len(), &spectra)).unwrap();
    let out = d.join("out");
    let msg = format!(
        "{:#}",
        convert_with(&path, &out, None).err().expect("refused")
    );
    assert!(msg.contains("no lower or upper offset"), "{msg}");
    assert!(msg.contains("scanning-quadrupole"), "{msg}");
    assert!(msg.contains("120 distinct targets"), "{msg}");
    assert!(msg.contains("convert.isolation_half_width"), "{msg}");
    assert!(!out.join("spectra_ms2.parquet").exists());
    assert!(!out.join("isolation_windows.parquet").exists());
    let _ = std::fs::remove_dir_all(&d);
}

/// A long target-only run is refused once its layout has been seen, not after the
/// whole file: 12,000 target-only spectra, refused at the 10,000th.
#[test]
fn a_long_target_only_run_is_refused_early() {
    let d = tmpdir("ztscan_early");
    let path = d.join("zt.mzML");
    let spectra = scanning_run(20, 600, None);
    std::fs::write(&path, mzml(spectra.len(), &spectra)).unwrap();
    let msg = format!(
        "{:#}",
        convert_with(&path, &d.join("out"), None)
            .err()
            .expect("refused")
    );
    assert!(
        msg.contains(&format!("({TARGET_ONLY_SAMPLE} such spectra")),
        "{msg}"
    );
    assert!(msg.contains("600 distinct targets"), "{msg}");
    let _ = std::fs::remove_dir_all(&d);
}

/// The Thermo decode returns an error of the fold instead of hanging. Its queue was
/// made outside the reader thread's scope, so an early return left the receiver alive,
/// the reader blocked on the full queue and the scope waited for it for ever. Fed an
/// mzML reader here, as the test build has no Thermo reader: 15,025 spectra refused at
/// the 10,000th target-only one leave more than the queue's four batches unread.
#[test]
fn the_thermo_decode_returns_an_error_of_the_fold_instead_of_hanging() {
    let d = tmpdir("thermo_queue");
    let path = d.join("zt.mzML");
    let spectra = scanning_run(25, 600, None);
    std::fs::write(&path, mzml(spectra.len(), &spectra)).unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    let dir = d.clone();
    // On its own thread, so a hang fails the test instead of blocking the suite.
    std::thread::spawn(move || {
        let src = dir.join("zt.mzML");
        let src = src.to_str().unwrap();
        let (m1, m2) = (dir.join("ms1.parquet"), dir.join("ms2.parquet"));
        let mut fold =
            Fold::new(m1.to_str().unwrap(), m2.to_str().unwrap(), false).with_source(src);
        let p = ConvertParams {
            mzml: src,
            out_dir: dir.to_str().unwrap(),
            max_spectra: 0,
            top_peaks_ms2: 0,
            top_peaks_ms1: 0,
            config_hash: "test",
            tdf: TdfParams::default(),
            isolation_half_width: None,
        };
        let reader = mzdata::MZReader::open_path(src).unwrap();
        let _ = tx.send(drive_thermo(reader, &mut fold, &p));
    });
    let res = rx
        .recv_timeout(std::time::Duration::from_secs(60))
        .expect("the Thermo decode hung after the fold failed");
    let msg = format!("{:#}", res.expect_err("refused"));
    assert!(msg.contains("no lower or upper offset"), "{msg}");
    let _ = std::fs::remove_dir_all(&d);
}

/// The census of a file read as `mumdia peak-census` reads it (`IsolationCensus`).
fn census_of(path: &std::path::Path) -> serde_json::Value {
    let reader = mzdata::MZReader::open_path(path).unwrap();
    let mut c = IsolationCensus::default();
    for spec in reader {
        c.record(&spec);
        c.sample(&spec);
    }
    c.to_json()
}

/// The isolation census says what convert would do with a file before a run does it: a
/// scanning quadrupole's target-only spectra are refused, with their layout, the cycle
/// time and a half-width of five steps; the same file with offsets needs nothing; a
/// target-only file of fixed windows is refused with no half-width suggested.
#[test]
fn the_isolation_census_recognises_a_scanning_quadrupole_and_suggests_a_half_width() {
    let d = tmpdir("ztscan_census");
    let (bare, explicit, fixed) = (
        d.join("bare.mzML"),
        d.join("explicit.mzML"),
        d.join("fixed.mzML"),
    );
    let a = scanning_run(4, 120, None);
    let b = scanning_run(4, 120, Some(1.9));
    std::fs::write(&bare, mzml(a.len(), &a)).unwrap();
    std::fs::write(&explicit, mzml(b.len(), &b)).unwrap();
    let c = census_of(&bare);
    assert_eq!(c["ms2_spectra"], 480);
    assert_eq!(c["target_only"], 480);
    assert_eq!(c["with_offsets"], 0);
    assert_eq!(c["convert_refuses"], true);
    assert_eq!(c["scanning_quadrupole"], true);
    assert_eq!(c["layout"]["distinct_targets"], 120);
    let step = c["layout"]["median_step"].as_f64().unwrap();
    assert!((step - 0.7614).abs() < 1e-3, "{c}");
    let cycle = c["layout"]["cycle_s"].as_f64().unwrap();
    assert!((cycle - 1.002).abs() < 1e-3, "{c}");
    assert_eq!(c["suggested_half_width"].as_f64(), Some(1.9));
    assert_eq!(c["suggested_half_width_steps"].as_f64(), Some(2.5));

    let c = census_of(&explicit);
    assert_eq!(c["with_offsets"], 480);
    assert_eq!(c["target_only"], 0);
    assert_eq!(c["convert_refuses"], false);
    assert_eq!(c["scanning_quadrupole"], false);
    assert!(
        c["layout"].is_null() && c["suggested_half_width"].is_null(),
        "{c}"
    );

    // The same sweep written as bins of one step (offsets of half the step, as msconvert
    // writes a ZT Scan DIA run): read by convert, and a scanning quadrupole to a search,
    // with the half-width of the bare file. The head census reads past the first 64 MS2
    // spectra for it and decides the same.
    let bins = d.join("bins.mzML");
    let e = scanning_run(4, 120, Some(0.380_704));
    std::fs::write(&bins, mzml(e.len(), &e)).unwrap();
    let c = census_of(&bins);
    assert_eq!(c["with_offsets"], 480);
    assert_eq!(c["target_only"], 0);
    assert_eq!(c["convert_refuses"], false);
    assert_eq!(c["offset_bins"], true);
    assert_eq!(c["scanning_quadrupole"], true);
    assert_eq!(c["layout"]["distinct_targets"], 120);
    assert_eq!(c["suggested_half_width"].as_f64(), Some(1.9));
    let head = census_of_head(bins.to_str().unwrap(), 10_000, 64);
    assert_eq!(head.to_json(), c);
    assert!(head.decision().offset_bins && !head.decision().convert_refuses);

    // 24 fixed windows 25 m/z apart that lost their offsets: refused, nothing suggested.
    let mut f = Vec::new();
    let mut index = 0usize;
    for cyc in 0..6 {
        let rt = format!("{:.6}", 0.05 * cyc as f64);
        for w in 0..24 {
            let t = 412.5 + 25.0 * w as f64;
            let iso = format!(
                r#"<cvParam cvRef="MS" accession="MS:1000827" name="isolation window target m/z" value="{t}"/>"#
            );
            f.push(
                spectrum(index, 2, &rt, &[150.0, 300.0], &[5.0, 6.0])
                    .replace(FIXED_ISOLATION, &iso),
            );
            index += 1;
        }
    }
    std::fs::write(&fixed, mzml(f.len(), &f)).unwrap();
    let c = census_of(&fixed);
    assert_eq!(c["convert_refuses"], true);
    assert_eq!(c["scanning_quadrupole"], false);
    assert_eq!(c["layout"]["distinct_targets"], 24);
    assert!(c["suggested_half_width"].is_null(), "{c}");

    // The head census a search detects ZT Scan input with (metadata only, streamed, no
    // index) decides exactly as the full reader's census does.
    for (path, ms2) in [(&bare, 480), (&explicit, 64), (&fixed, 144)] {
        let head = census_of_head(path.to_str().unwrap(), 10_000, 64);
        let mut full = census_of(path);
        let mut fast = head.to_json();
        assert_eq!(fast["ms2_spectra"], ms2, "{fast}");
        // A file that states its windows is settled after 64 MS2 spectra.
        for c in [&mut full, &mut fast] {
            for k in ["ms2_spectra", "with_offsets"] {
                c.as_object_mut().unwrap().remove(k);
            }
        }
        assert_eq!(fast, full, "{}", path.display());
    }
    let zt = census_of_head(bare.to_str().unwrap(), 10_000, 64).decision();
    assert!(zt.convert_refuses && zt.scanning_quadrupole);
    assert_eq!(zt.suggested_half_width, Some(1.9));
    assert_eq!(zt.positions, 120);
    assert!(
        (zt.lowest_target.unwrap() - 394.2558).abs() < 1e-3,
        "{zt:?}"
    );
    let refusal = census_of_head(fixed.to_str().unwrap(), 10_000, 64).refusal("fixed.mzML");
    assert!(format!("{refusal}").contains("no lower or upper offset"));
    // A file that cannot be read gives an empty census, which refuses nothing.
    let none = census_of_head(d.join("absent.mzML").to_str().unwrap(), 10_000, 64);
    assert!(!none.decision().convert_refuses && none.decision().ms2_spectra == 0);
    let _ = std::fs::remove_dir_all(&d);
}

/// The gate of the ZT Scan analysis (`ztscan::detect`): a scanning quadrupole that names
/// its targets only is a ZT Scan run, the same file with offsets and a fixed-window file
/// are not; a search is all, none or some of them, the half-width is the census's, and a
/// target-only file of fixed windows or two ZT Scan methods in one search are refused
/// unless the configuration sets the half-width.
#[test]
fn the_ztscan_gate_is_the_isolation_census() {
    use crate::ztscan::{detect, probe, InputKind};
    use mumdia_core::config::ZtScanInputs;
    let d = tmpdir("ztscan_gate");
    let write = |name: &str, spectra: Vec<String>| {
        let p = d.join(name);
        std::fs::write(&p, mzml(spectra.len(), &spectra)).unwrap();
        p.to_str().unwrap().to_string()
    };
    let zt = write("zt.mzML", scanning_run(4, 120, None));
    let zt2 = write("zt2.mzML", scanning_run(3, 120, None));
    let windows = write("windows.mzML", scanning_run(4, 120, Some(1.9)));
    let mut f = Vec::new();
    for cyc in 0..6 {
        let rt = format!("{:.6}", 0.05 * cyc as f64);
        for w in 0..24 {
            let t = 412.5 + 25.0 * w as f64;
            let iso = format!(
                r#"<cvParam cvRef="MS" accession="MS:1000827" name="isolation window target m/z" value="{t}"/>"#
            );
            f.push(
                spectrum(f.len(), 2, &rt, &[150.0, 300.0], &[5.0, 6.0])
                    .replace(FIXED_ISOLATION, &iso),
            );
        }
    }
    let fixed = write("fixed.mzML", f);
    match probe(&zt).kind {
        InputKind::ZtScan(l) => {
            assert_eq!((l.half_width, l.positions), (1.9, 120));
        }
        k => panic!("{k:?}"),
    }
    assert_eq!(probe(&windows).kind, InputKind::Other);
    assert_eq!(probe(&fixed).kind, InputKind::TargetOnly);
    let inputs = |paths: &[&String], set: bool| {
        let v: Vec<String> = paths.iter().map(|p| p.to_string()).collect();
        detect(&v, set).map(|d| d.inputs)
    };
    let all = ZtScanInputs::All { half_width: 1.9 };
    assert_eq!(inputs(&[&zt, &zt2], false).unwrap(), all);
    assert_eq!(inputs(&[&windows], false).unwrap(), ZtScanInputs::None);
    assert_eq!(
        inputs(&[&zt, &windows], false).unwrap(),
        ZtScanInputs::Mixed {
            half_width: 1.9,
            zt: 1,
            total: 2
        }
    );
    let e = inputs(&[&fixed], false).unwrap_err().to_string();
    assert!(e.contains("no lower or upper offset"), "{e}");
    assert_eq!(inputs(&[&fixed], true).unwrap(), ZtScanInputs::None);
    // A second method (a coarser sweep) in the same search.
    let mut wide = Vec::new();
    for c in 0..4 {
        let rt = format!("{:.6}", 0.0167 * c as f64);
        for b in 0..120 {
            let t = 400.0 + 1.2 * b as f64;
            let iso = format!(
                r#"<cvParam cvRef="MS" accession="MS:1000827" name="isolation window target m/z" value="{t}"/>"#
            );
            wide.push(
                spectrum(wide.len(), 2, &rt, &[150.0, 300.0], &[5.0, 6.0])
                    .replace(FIXED_ISOLATION, &iso),
            );
        }
    }
    let wide = write("wide.mzML", wide);
    let e = inputs(&[&zt, &wide], false).unwrap_err().to_string();
    assert!(e.contains("different Q1"), "{e}");
    assert!(inputs(&[&zt, &wide], true).is_ok());
    let _ = std::fs::remove_dir_all(&d);
}

/// `convert.isolation_half_width = h` on a target-only file writes exactly what the same
/// file with explicit offsets of `h` writes: the MS1 spectra, the isolation windows and
/// the scan map byte for byte, and the same MS2 columns, to which it adds the Q1 sweep
/// (spectra_ms2 v3). Offsets a file carries win over the key, and such a file is written
/// byte for byte as without it.
#[test]
fn the_half_width_reproduces_explicit_offsets() {
    let d = tmpdir("ztscan_hw");
    let (bare, explicit) = (d.join("bare.mzML"), d.join("explicit.mzML"));
    let a = scanning_run(3, 50, None);
    let b = scanning_run(3, 50, Some(1.9));
    std::fs::write(&bare, mzml(a.len(), &a)).unwrap();
    std::fs::write(&explicit, mzml(b.len(), &b)).unwrap();
    let o_bare = convert_with(&bare, &d.join("bare"), Some(1.9)).unwrap();
    // Sweep bins of one step (msconvert's layout) read with the key are the bare file.
    let bins = d.join("bins.mzML");
    let e = scanning_run(3, 50, Some(0.380_704));
    std::fs::write(&bins, mzml(e.len(), &e)).unwrap();
    let o_bins = convert_with(&bins, &d.join("bins"), Some(1.9)).unwrap();
    for (x, y) in [
        (&o_bare.ms1, &o_bins.ms1),
        (&o_bare.ms2, &o_bins.ms2),
        (&o_bare.isolation_windows, &o_bins.isolation_windows),
        (&o_bare.ms2_to_ms1, &o_bins.ms2_to_ms1),
    ] {
        assert_eq!(std::fs::read(x).unwrap(), std::fs::read(y).unwrap(), "{y}");
    }
    let o_explicit = convert_with(&explicit, &d.join("explicit"), None).unwrap();
    let o_both = convert_with(&explicit, &d.join("both"), Some(5.0)).unwrap();
    for (x, y, z) in [
        (&o_bare.ms1, &o_explicit.ms1, &o_both.ms1),
        (
            &o_bare.isolation_windows,
            &o_explicit.isolation_windows,
            &o_both.isolation_windows,
        ),
        (
            &o_bare.ms2_to_ms1,
            &o_explicit.ms2_to_ms1,
            &o_both.ms2_to_ms1,
        ),
    ] {
        let bx = std::fs::read(x).unwrap();
        assert_eq!(bx, std::fs::read(y).unwrap(), "{x}");
        assert_eq!(bx, std::fs::read(z).unwrap(), "{z}");
    }
    // MS2: the file with offsets is v1 whatever the key; the widened one is v3, the same
    // v1 columns plus the sweep.
    assert_eq!(
        std::fs::read(&o_explicit.ms2).unwrap(),
        std::fs::read(&o_both.ms2).unwrap()
    );
    assert_eq!(o_explicit.schemas.ms2, ("spectra_ms2", 1));
    assert_eq!(o_both.schemas.ms2, ("spectra_ms2", 1));
    assert_eq!(o_bare.schemas.ms2, ("spectra_ms2", 3));
    let (tb, te) = (
        mumdia_io::table::TableFile::open(&o_bare.ms2).unwrap(),
        mumdia_io::table::TableFile::open(&o_explicit.ms2).unwrap(),
    );
    for c in [
        "window_target",
        "window_lower",
        "window_upper",
        "rt_seconds",
    ] {
        assert_eq!(tb.f64(c).unwrap(), te.f64(c).unwrap(), "{c}");
    }
    assert_eq!(tb.u32("scan_index").unwrap(), te.u32("scan_index").unwrap());
    assert_eq!(tb.list_f32("mz").unwrap(), te.list_f32("mz").unwrap());
    assert_eq!(
        mumdia_io::table::column_names(&o_explicit.ms2)
            .unwrap()
            .len()
            + 2,
        mumdia_io::table::column_names(&o_bare.ms2).unwrap().len()
    );
    assert_eq!(
        crate::spectra::load_ms2(&o_bare.ms2).unwrap().len(),
        crate::spectra::load_ms2(&o_explicit.ms2).unwrap().len()
    );
    let t = mumdia_io::table::TableFile::open(&o_bare.isolation_windows).unwrap();
    let (lo, hi) = (t.f64("lower").unwrap(), t.f64("upper").unwrap());
    assert_eq!(lo.len(), 50);
    for (l, h) in lo.iter().zip(&hi) {
        assert!((h - l - 3.8).abs() < 1e-3, "{l} {h}");
    }
    // The key is in the report of the conversion that used it, and only there.
    let params = |o: &ConvertOutputs| -> serde_json::Value {
        let text = std::fs::read_to_string(format!("{}.report.json", o.ms2)).unwrap();
        serde_json::from_str::<serde_json::Value>(&text).unwrap()["params"].clone()
    };
    assert_eq!(
        params(&o_bare)["isolation_half_width"],
        serde_json::json!(1.9)
    );
    assert!(params(&o_explicit).get("isolation_half_width").is_none());
    assert_eq!(
        params(&o_bare)["q1_sweep"],
        serde_json::json!({"cycles": 3, "max_steps": 50})
    );
    assert!(params(&o_both).get("q1_sweep").is_none());
    let _ = std::fs::remove_dir_all(&d);
}

/// The sweep spectra_ms2 v3 records: a cycle per sweep and the step in acquisition
/// order, read back by `spectra::load_q1_sweep`; a v1 table has none. A cycle cut short
/// (the end of a run) keeps its steps.
#[test]
fn the_q1_sweep_is_recorded_per_spectrum() {
    let d = tmpdir("ztscan_sweep");
    let path = d.join("zt.mzML");
    let mut spectra = scanning_run(3, 60, None);
    // The last cycle ends after 20 bins.
    spectra.truncate(2 * 61 + 1 + 20);
    std::fs::write(&path, mzml(spectra.len(), &spectra)).unwrap();
    let o = convert_with(&path, &d.join("out"), Some(1.9)).unwrap();
    let sw = crate::spectra::load_q1_sweep(&o.ms2)
        .unwrap()
        .expect("v3 records the sweep");
    assert_eq!(sw.cycle.len(), 2 * 60 + 20);
    for (i, (&c, &k)) in sw.cycle.iter().zip(&sw.step).enumerate() {
        assert_eq!((c as usize, k as usize), (i / 60, i % 60), "row {i}");
    }
    // scan_index counts the MS1 spectra too: cycle c, step k is spectrum 61 c + 1 + k.
    for (i, &si) in sw.scan_index.iter().enumerate() {
        assert_eq!(si as usize, 61 * (i / 60) + 1 + i % 60);
    }
    let scans = crate::spectra::load_ms2(&o.ms2).unwrap();
    assert_eq!(scans.len(), sw.cycle.len());
    // The window as read: the target and +-1.9 around it.
    let t: f32 = "394.25579223504104".parse().unwrap();
    assert_eq!(scans[0].window.target_mz, t as f64);
    assert_eq!(scans[0].window.lower_mz, (t - 1.9f32) as f64);
    let v1 = convert_with(
        &{
            let p = d.join("explicit.mzML");
            let b = scanning_run(2, 60, Some(1.9));
            std::fs::write(&p, mzml(b.len(), &b)).unwrap();
            p
        },
        &d.join("v1"),
        None,
    )
    .unwrap();
    assert!(crate::spectra::load_q1_sweep(&v1.ms2).unwrap().is_none());
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn the_sweep_starts_a_cycle_where_the_target_falls_back() {
    let mut q = Q1Sweep::default();
    assert!(q.decide(true));
    assert!(q.decide(false), "decided on the first spectrum");
    let got: Vec<(u32, u32)> = [400.0, 401.0, 402.0, 400.0, 401.0, 401.0, 402.0]
        .into_iter()
        .map(|t| q.next(t))
        .collect();
    assert_eq!(
        got,
        vec![(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (2, 0), (2, 1)]
    );
    assert_eq!((q.cycles(), q.max_steps), (3, 3));
    let mut off = Q1Sweep::default();
    assert!(!off.decide(false));
    assert!(!off.decide(true));
    assert!(!off.on());
}

/// Every MS2 spectrum naming the SAME target and no offsets is what an all-ion
/// acquisition that records a nominal target looks like: read as before, one all-ion
/// window.
#[test]
fn a_single_target_without_offsets_stays_all_ion() {
    let d = tmpdir("ztscan_single");
    let path = d.join("aif.mzML");
    let target_only = r#"<cvParam cvRef="MS" accession="MS:1000827" name="isolation window target m/z" value="500.0"/>"#;
    let spectra: Vec<String> = four_spectra(["0.10", "0.11", "0.20", "0.21"])
        .into_iter()
        .map(|s| s.replace(FIXED_ISOLATION, target_only))
        .collect();
    std::fs::write(&path, mzml(spectra.len(), &spectra)).unwrap();
    let o = convert_with(&path, &d.join("out"), None).unwrap();
    let t = mumdia_io::table::TableFile::open(&o.isolation_windows).unwrap();
    assert_eq!(t.f64("lower").unwrap(), vec![ALL_ION_WINDOW.1]);
    assert_eq!(t.f64("upper").unwrap(), vec![ALL_ION_WINDOW.2]);
    let _ = std::fs::remove_dir_all(&d);
}

/// A run of `cycles` sweeps over `bins` targets `step` m/z apart, with one MS1 a cycle: each
/// MS2 spectrum holds the fragments of the precursors a window `width` targets wide transmits
/// at its target (`width = 1`: stepped windows, each precursor in one spectrum; 5: the window
/// of a scanning quadrupole), 60 weak peaks of its own and one ion that is in every spectrum.
/// `offsets`: the offset written on both sides, or none for targets alone; `peaks = false`
/// leaves the fragments out (a blank).
fn sweep_run(
    cycles: usize,
    bins: usize,
    step: f64,
    offsets: Option<f64>,
    width: usize,
    peaks: bool,
) -> Vec<String> {
    let mut out = Vec::new();
    let mut index = 0usize;
    for c in 0..cycles {
        let rt = format!("{:.6}", 0.02 * c as f64);
        out.push(spectrum(index, 1, &rt, &[400.0, 500.0], &[10.0, 20.0]));
        index += 1;
        for b in 0..bins {
            let t = 357.840_671_224 + step * b as f64;
            let mut iso = format!(
                r#"<cvParam cvRef="MS" accession="MS:1000827" name="isolation window target m/z" value="{t}"/>"#
            );
            if let Some(h) = offsets {
                iso.push_str(&format!(
                    r#"<cvParam cvRef="MS" accession="MS:1000828" name="isolation window lower offset" value="{h:.6}"/><cvParam cvRef="MS" accession="MS:1000829" name="isolation window upper offset" value="{h:.6}"/>"#
                ));
            }
            let mut pk: Vec<(f64, f32)> = vec![(120.0, 5_000.0)];
            if peaks {
                for p in (b + 1).saturating_sub(width)..=b {
                    for f in 0..45 {
                        pk.push((200.0 + 1.7 * p as f64 + 0.03 * f as f64, 1_000.0 + f as f32));
                    }
                }
                for k in 0..60 {
                    let m = 900.0 + 0.37 * ((b * 61 + k * 17 + c * 5) % 2_000) as f64;
                    pk.push((m, 1.0));
                }
            }
            pk.sort_by(|x, y| x.0.total_cmp(&y.0));
            let mz: Vec<f64> = pk.iter().map(|x| x.0).collect();
            let inten: Vec<f32> = pk.iter().map(|x| x.1).collect();
            out.push(spectrum(index, 2, &rt, &mz, &inten).replace(FIXED_ISOLATION, &iso));
            index += 1;
        }
    }
    out
}

fn write_sweep(path: &std::path::Path, spectra: &[String]) {
    std::fs::write(path, mzml(spectra.len(), spectra)).unwrap();
}

/// A sweep in steps of 1.5 m/z or more has the layout of a method of stepped windows, so its
/// spectra decide: a fragment seen at five neighbouring targets is a scanning quadrupole's,
/// whatever offsets the file states, and one seen at a single target is a stepped window's.
/// The head census a search reads decides as the full reader's does.
#[test]
fn a_coarse_sweep_is_a_scanning_quadrupole_when_its_fragments_span_neighbouring_targets() {
    let d = tmpdir("ztscan_coarse");
    let step = 1.9638;

    // A 9.8 m/z method written as bins of one step (offsets of half the step).
    let sliding = d.join("sliding.mzML");
    write_sweep(&sliding, &sweep_run(4, 120, step, Some(0.982), 5, true));
    let c = census_of(&sliding);
    assert_eq!(c["offset_bins"], true, "{c}");
    assert_eq!(c["scanning_quadrupole"], true);
    assert_eq!(c["convert_refuses"], false);
    assert_eq!(c["suggested_half_width"].as_f64(), Some(4.9));
    let w = c["q1_profile"]["equivalent_width_steps"].as_f64().unwrap();
    assert!((w - 5.0).abs() < 0.05, "{c}");
    assert_eq!(c["unmeasured_sweep"], false);
    let head = census_of_head(sliding.to_str().unwrap(), 10_000, 64);
    assert_eq!(head.to_json(), c);

    // The same layout with stepped windows (300 abutting windows of 2 m/z look like this).
    let stepped = d.join("stepped.mzML");
    write_sweep(&stepped, &sweep_run(4, 120, step, Some(0.982), 1, true));
    let c = census_of(&stepped);
    assert_eq!(c["offset_bins"], false, "{c}");
    assert_eq!(c["scanning_quadrupole"], false);
    assert!(c["suggested_half_width"].is_null() && c["layout"].is_null());
    let w = c["q1_profile"]["equivalent_width_steps"].as_f64().unwrap();
    assert!((w - 1.0).abs() < 0.05, "{c}");
    let head = census_of_head(stepped.to_str().unwrap(), 10_000, 64);
    assert_eq!(head.to_json(), c);

    // Targets alone: refused by convert, and a scanning quadrupole with a half-width when
    // the spectra show the sliding window; stepped windows that lost their offsets get none.
    let bare = d.join("bare.mzML");
    write_sweep(&bare, &sweep_run(4, 120, step, None, 5, true));
    let z = census_of_head(bare.to_str().unwrap(), 10_000, 64).decision();
    assert!(z.convert_refuses && z.scanning_quadrupole, "{z:?}");
    assert_eq!(z.suggested_half_width, Some(4.9));
    let lost = d.join("lost.mzML");
    write_sweep(&lost, &sweep_run(4, 120, step, None, 1, true));
    let z = census_of_head(lost.to_str().unwrap(), 10_000, 64).decision();
    assert!(z.convert_refuses && !z.scanning_quadrupole, "{z:?}");
    assert_eq!(z.suggested_half_width, None);

    // A sliding window that is not five steps wide is recognised, and no half-width is
    // guessed for it: the file is read as it states.
    let wide = d.join("wide.mzML");
    write_sweep(&wide, &sweep_run(4, 120, step, Some(0.982), 12, true));
    let z = census_of_head(wide.to_str().unwrap(), 10_000, 64).decision();
    assert!(!z.offset_bins && z.suggested_half_width.is_none(), "{z:?}");
    assert!(
        (z.q1_profile.unwrap().equivalent_width - 12.0).abs() < 0.1,
        "{z:?}"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// The measured profile overrules a fine layout only when it shows stepped windows: at
/// least 50 abutting windows under 1.5 m/z are no scanning quadrupole.
#[test]
fn stepped_windows_finer_than_the_layout_rule_are_not_a_scanning_quadrupole() {
    let d = tmpdir("ztscan_fine_stepped");
    let path = d.join("fine.mzML");
    write_sweep(&path, &sweep_run(4, 120, 1.0005, Some(0.5), 1, true));
    let c = census_of(&path);
    assert_eq!(c["offset_bins"], false, "{c}");
    assert_eq!(c["scanning_quadrupole"], false);
    assert_eq!(
        census_of_head(path.to_str().unwrap(), 10_000, 64).to_json(),
        c
    );
    // The same sweep with a sliding window, and with nothing to measure: as before.
    for (name, width, peaks) in [("sliding.mzML", 5, true), ("blank.mzML", 5, false)] {
        let p = d.join(name);
        write_sweep(&p, &sweep_run(4, 120, 1.0005, Some(0.5), width, peaks));
        let z = census_of_head(p.to_str().unwrap(), 10_000, 64).decision();
        assert!(
            z.offset_bins && z.suggested_half_width == Some(2.5),
            "{name}: {z:?}"
        );
        assert_eq!(z.q1_profile.is_some(), peaks, "{name}");
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// The head census stops once it has seen the layout: after 64 MS2 spectra for a file of a
/// few wide windows, after eight cycles for a sweep whose spectra state offsets.
#[test]
fn the_head_census_reads_eight_cycles_of_a_sweep_with_offsets() {
    let d = tmpdir("ztscan_head_stop");
    let path = d.join("long.mzML");
    write_sweep(&path, &sweep_run(12, 120, 2.0009, Some(1.0), 1, true));
    let head = census_of_head(path.to_str().unwrap(), 10_000, 64);
    let j = head.to_json();
    assert_eq!(j["ms2_spectra"], 8 * 120 + 1, "{j}");
    assert_eq!(j["q1_profile"]["cycles"], 5, "{j}");
    assert_eq!(j["scanning_quadrupole"], false);
    let _ = std::fs::remove_dir_all(&d);
}

/// A coarse sweep whose first cycles hold nothing to measure is read as the file states,
/// unless an input of the same search has the same sweep and was measured: a blank of a
/// ZT Scan method must not switch the analysis off for the runs beside it.
#[test]
fn an_unmeasured_sweep_is_read_as_the_measured_input_with_the_same_sweep() {
    use crate::ztscan::{detect, InputKind};
    use mumdia_core::config::ZtScanInputs;
    let d = tmpdir("ztscan_adopt");
    let (run, blank, other) = (
        d.join("run.mzML"),
        d.join("blank.mzML"),
        d.join("other.mzML"),
    );
    write_sweep(&run, &sweep_run(4, 120, 1.9638, Some(0.982), 5, true));
    write_sweep(&blank, &sweep_run(4, 120, 1.9638, Some(0.982), 5, false));
    // Another sweep (other step): nothing to adopt from.
    write_sweep(&other, &sweep_run(4, 120, 2.5, Some(1.25), 5, false));
    let s = |p: &std::path::Path| p.to_str().unwrap().to_string();

    let z = census_of_head(&s(&blank), 10_000, 64).decision();
    assert!(!z.offset_bins && z.unmeasured_sweep.is_some() && z.q1_profile.is_none());
    let alone = detect(&[s(&blank)], false).unwrap();
    assert_eq!(alone.inputs, ZtScanInputs::None);

    let both = detect(&[s(&blank), s(&run)], false).unwrap();
    assert_eq!(both.inputs, ZtScanInputs::All { half_width: 4.9 });
    match &both.probes[0].kind {
        InputKind::ZtScan(l) => {
            assert_eq!((l.half_width, l.positions), (4.9, 120));
            assert_eq!(l.measured_width_steps, None);
        }
        k => panic!("{k:?}"),
    }
    let mixed = detect(&[s(&other), s(&run)], false).unwrap();
    assert!(matches!(
        mixed.inputs,
        ZtScanInputs::Mixed {
            zt: 1,
            total: 2,
            ..
        }
    ));
    let _ = std::fs::remove_dir_all(&d);
}
