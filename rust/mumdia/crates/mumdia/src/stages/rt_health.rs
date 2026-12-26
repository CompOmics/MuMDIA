//! Making a search without a retention-time calibration impossible to miss.
//!
//! A run whose seed ends with fewer than two confident target anchors has no iRT -> RT
//! mapping, so `rt-im-train` gives it unbounded windows and every candidate of the
//! library is extracted over the whole gradient (`rt_im_train::window_plan`). The search
//! still finishes, which is the problem: it is many times slower than a calibrated one,
//! hands the classifier tens of millions of candidates, and reports a small fraction of
//! what the data hold, with nothing in the result that says so. The usual cause in a
//! FASTA search is the native fragment model, whose intensities rarely give the seed a
//! confident target (the HCDch2 entry of CLAUDE.md describes the same mechanism for
//! heuristic charge-2 fragments); an instrument m/z offset beyond the seed tolerance and
//! a library that does not fit the sample are the others.
//!
//! One check stops a search, and it runs before the search starts:
//! [`refuse_native_predictors`] refuses a FASTA library built on the native fallback
//! models unless `predict_frag.allow_native_predictors` says to build it anyway. The rest
//! of this module only reads and reports: the native-predictor warning at the start of a
//! FASTA search that was allowed to use them, a prominent warning after `rt-im-train`
//! names the consequence and the likely causes, and the end of `run` and `run-experiment`
//! records each such run in the manifest ([`RtCalibrationGap`]) and logs one summary
//! line. Nothing is written for a calibrated run, so its artifacts, reports and manifest
//! keep their bytes.
//!
//! It does not stop a search whose run ends uncalibrated. That stop would change the
//! default behaviour of every search with an uncalibrated run, and some of those are
//! legitimate: a blank well in a single-cell plate has no anchors by construction, and the
//! second pass of an experiment searches such runs again on the consensus retention times
//! of the others. Grouped searches are the exception and stop already
//! (`run_groups::refuse_unbounded_rt`), because there unbounded windows multiply the memory
//! by the number of bands.

use anyhow::Result;
use mumdia_core::config::{Config, FragPredictorKind, RtPredictorKind};
use mumdia_core::manifest::RtCalibrationGap;
use tracing::warn;

use crate::stages::rt_im_train::{
    FALLBACK_FIXED_STATUS, FALLBACK_LIBRARY_STATUS, INSUFFICIENT_ANCHORS_STATUS,
};

/// Which predictions of a library are the native fallback models.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NativePredictions {
    /// Fragment intensities from the native heuristic (`predict_frag.predictor = native`).
    pub fragments: bool,
    /// Retention times from the native additive model (`predict_frag.rt_predictor = native`).
    pub retention_time: bool,
    /// The spectra carry 1/K0 and the library has no predicted 1/K0
    /// (`predict_frag.im_predictor` unset).
    pub ion_mobility_missing: bool,
}

impl NativePredictions {
    /// What a search builds its library with: nothing native in library-input mode, where
    /// the imported library supplies every prediction and `predict_frag` is not read.
    pub fn of_config(cfg: &Config, fasta_mode: bool, spectra_have_im: bool) -> Self {
        if !fasta_mode {
            return Self::default();
        }
        let pf = &cfg.predict_frag;
        Self {
            fragments: pf.predictor == FragPredictorKind::Native,
            retention_time: pf.rt_predictor == RtPredictorKind::Native,
            ion_mobility_missing: spectra_have_im && pf.im_predictor.is_none(),
        }
    }

    /// What the library a run searched was built with, from the report `predict-frag`
    /// writes beside its fragment table. An imported library, an empirical one and an
    /// unreadable report say nothing native.
    pub fn of_library(lib_fragments: &str) -> Self {
        let Ok(text) = std::fs::read_to_string(format!("{lib_fragments}.report.json")) else {
            return Self::default();
        };
        let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else {
            return Self::default();
        };
        if v.get("stage").and_then(|s| s.as_str()) != Some("predict-frag") {
            return Self::default();
        }
        let param = |k: &str| {
            v.get("params")
                .and_then(|p| p.get(k))
                .and_then(|x| x.as_str())
                .map(str::to_string)
        };
        Self {
            fragments: param("fragment_predictor").as_deref() == Some("Native"),
            retention_time: param("rt_predictor").as_deref() == Some("Native"),
            ion_mobility_missing: false,
        }
    }
}

/// Whether something after the library build replaces a native library retention time
/// with DeepLC's: a fine-tune (`rt_im_train.finetune_deeplc`) or an explicit multi-head
/// calibration (`rt_im_train.multihead_calibration` > 0). The automatic multi-head default
/// is scoped to libraries whose retention times are DeepLC's already, so it never runs on
/// a native one (`RtImTrainConfig::multihead_heads`).
pub fn native_rt_is_replaced(cfg: &Config) -> bool {
    cfg.rt_im_train.finetune_deeplc || cfg.rt_im_train.multihead_calibration.is_some_and(|n| n > 0)
}

/// Refuse a FASTA library build on the native fallback models, before anything runs.
///
/// `fasta_mode` is whether the command predicts a library from a FASTA (`run` and
/// `run-experiment` with `--fasta`, `build-library`, `predict-frag`); an imported library
/// reads no `predict_frag` setting and passes. Refused: native fragment intensities, and
/// native retention times that nothing replaces ([`native_rt_is_replaced`]).
/// `predict_frag.allow_native_predictors` lets the build run on them anyway. The
/// engine's default configuration names the native models, so a FASTA search without
/// `--config` is refused with the same message.
pub fn refuse_native_predictors(cfg: &Config, fasta_mode: bool, command: &str) -> Result<()> {
    if !fasta_mode || cfg.predict_frag.allow_native_predictors {
        return Ok(());
    }
    let pf = &cfg.predict_frag;
    let mut what: Vec<&str> = Vec::new();
    if pf.predictor == FragPredictorKind::Native {
        what.push("native fragment intensities (predict_frag.predictor = native)");
    }
    if pf.rt_predictor == RtPredictorKind::Native && !native_rt_is_replaced(cfg) {
        what.push("native retention times (predict_frag.rt_predictor = native)");
    }
    if what.is_empty() {
        return Ok(());
    }
    let defaults = if pf.predictor == FragPredictorKind::Native
        && pf.rt_predictor == RtPredictorKind::Native
    {
        " These are the engine defaults, so a FASTA search without --config, or with a \
         configuration that names no predictor, is refused too."
    } else {
        ""
    };
    anyhow::bail!(
        "{command}: refusing to build the library of this FASTA search with {}. The native \
         models are a fallback for a machine without the predictor environments: they \
         usually leave the seed search without confident anchors, so the retention-time \
         window is unbounded and the search is slow and finds far fewer peptides.{defaults} \
         To fix it, either predict the library with MS2PIP or AlphaPeptDeep for the \
         fragments and DeepLC for the retention times (predict_frag.predictor = ms2pip or \
         peptdeep, predict_frag.rt_predictor = deeplc; configs/examples/fasta-sidecars.json, \
         configs/examples/fasta-peptdeep.json, and configs/examples/diapasef.json for \
         diaPASEF; `mumdia doctor --config <file>` checks the interpreters), or search a \
         library predicted by DIA-NN and imported with scripts/import_diann_lib.py \
         (--lib-precursors / --lib-fragments). To run the native models anyway, set \
         predict_frag.allow_native_predictors = true.",
        what.join(" and ")
    )
}

/// The warning logged at the start of a FASTA search on native fragment intensities, or
/// `None`. One line, before any stage runs: the library build alone can take an hour.
pub fn native_predictor_warning(n: &NativePredictions) -> Option<String> {
    if !n.fragments {
        return None;
    }
    let mut also = String::new();
    if n.retention_time {
        also.push_str(", native retention times (predict_frag.rt_predictor = native)");
    }
    if n.ion_mobility_missing {
        also.push_str(
            ", and no predicted 1/K0 for spectra that carry ion mobility \
             (predict_frag.im_predictor unset)",
        );
    }
    Some(format!(
        "predict-frag: this FASTA search predicts its library with native fragment \
         intensities (predict_frag.predictor = native){also}. The native models are a \
         fallback for a machine without the predictor environments: they often leave the \
         seed search without confident anchors, and then the retention-time window is \
         unbounded and the search is slow and finds far fewer peptides. Configure MS2PIP or \
         AlphaPeptDeep and DeepLC (with IM2Deep for diaPASEF; configs/examples/\
         fasta-sidecars.json, configs/examples/diapasef.json), or search an imported library."
    ))
}

/// The run's calibration gap, read from its `cal.json`, or `None` when the run was
/// calibrated or wrote no `cal.json`.
pub fn gap_of(cal_json: &str, run: &str, pass: &str) -> Option<RtCalibrationGap> {
    let text = std::fs::read_to_string(cal_json).ok()?;
    let v: serde_json::Value = serde_json::from_str(&text).ok()?;
    let status = v.get("calibration_status")?.as_str()?;
    if ![
        INSUFFICIENT_ANCHORS_STATUS,
        FALLBACK_FIXED_STATUS,
        FALLBACK_LIBRARY_STATUS,
    ]
    .contains(&status)
    {
        return None;
    }
    Some(RtCalibrationGap {
        run: run.to_string(),
        pass: pass.to_string(),
        calibration_status: status.to_string(),
        n_train: v.get("n_train").and_then(|n| n.as_u64()).unwrap_or(0),
        cal_json: cal_json.to_string(),
    })
}

/// The likely causes of a seed without anchors, the native models first when the library
/// used them.
pub fn likely_causes(n: &NativePredictions) -> String {
    let mut causes: Vec<&str> = Vec::new();
    if n.fragments {
        causes.push(
            "native fragment intensities (predict_frag.predictor = native): configure MS2PIP \
             or AlphaPeptDeep, or search an imported library",
        );
    }
    if n.retention_time {
        causes
            .push("native retention times (predict_frag.rt_predictor = native): configure DeepLC");
    }
    causes.push(
        "a fragment m/z offset beyond search_seed.fragment_tol_ppm, which the seed's tolerance \
         retry did not reach (see the seed's .masscal.json)",
    );
    causes.push(
        "a library or search settings that do not fit the acquisition or the sample \
         (instrument, enzyme, modifications, species)",
    );
    causes.push("a run with almost no peptide signal, such as a blank");
    causes.join("; ")
}

fn status_phrase(gap: &RtCalibrationGap) -> &'static str {
    if gap.calibration_status == INSUFFICIENT_ANCHORS_STATUS {
        "no retention-time calibration: every candidate is extracted over the whole gradient"
    } else if gap.calibration_status == FALLBACK_LIBRARY_STATUS {
        "no retention-time calibration: candidates are extracted in the library-range fallback \
         window (rt_im_train.fallback_windows = library, which auto resolves to on both 3D and 4D runs)"
    } else {
        "too few anchors for a calibrated window: candidates are extracted in the broad \
         fallback window (rt_im_train.fallback_rt_window_s)"
    }
}

/// The prominent warning for one uncalibrated run, logged right after `rt-im-train`.
pub fn gap_warning(gap: &RtCalibrationGap, n: &NativePredictions) -> String {
    format!(
        "RETENTION-TIME CALIBRATION FAILED for {run} ({anchors} target anchors, status {status}): \
         {phrase}. The search continues, but it is much slower and identifies far fewer \
         peptides than a calibrated one. Likely causes: {causes}. docs/17_troubleshooting.md, \
         \"Seed: no confident targets\".",
        run = gap.run,
        anchors = gap.n_train,
        status = gap.calibration_status,
        phrase = status_phrase(gap),
        causes = likely_causes(n),
    )
}

/// After `rt-im-train`: read the run's `cal.json` and, when the run has no calibration,
/// log [`gap_warning`] with the causes the library it searched points to.
pub fn warn_after_fit(cal_json: &str, run: &str, lib_fragments: &str) {
    if let Some(gap) = gap_of(cal_json, run, "") {
        warn!(
            "{}",
            gap_warning(&gap, &NativePredictions::of_library(lib_fragments))
        );
    }
}

/// The end-of-search summary, or `None` when every run was calibrated. `n_runs` counts
/// the runs of one pass; the gaps of a second pass are counted on their own.
pub fn summary(gaps: &[RtCalibrationGap], n_runs: usize, n: &NativePredictions) -> Option<String> {
    if gaps.is_empty() {
        return None;
    }
    let count = |pass: &str, status: &str| {
        gaps.iter()
            .filter(|g| g.pass == pass && g.calibration_status == status)
            .count()
    };
    let mut parts: Vec<String> = Vec::new();
    for (pass, label) in [
        ("run", "this search"),
        ("first_pass", "the first pass"),
        ("second_pass", "the second pass"),
    ] {
        let kinds = [
            (
                count(pass, INSUFFICIENT_ANCHORS_STATUS),
                "unbounded windows",
                "with",
            ),
            (
                count(pass, FALLBACK_FIXED_STATUS),
                "the fixed fallback window",
                "on",
            ),
            (
                count(pass, FALLBACK_LIBRARY_STATUS),
                "the library fallback window",
                "on",
            ),
        ];
        let total: usize = kinds.iter().map(|k| k.0).sum();
        if total == 0 {
            continue;
        }
        let mut s =
            format!("{total} of {n_runs} run(s) in {label} had no retention-time calibration");
        let present: Vec<_> = kinds.iter().filter(|k| k.0 > 0).collect();
        if let [(_, what, _)] = present[..] {
            s.push_str(&format!(" ({what})"));
        } else {
            let each: Vec<String> = present
                .iter()
                .map(|(n, what, prep)| format!("{n} {prep} {what}"))
                .collect();
            s.push_str(&format!(" ({})", each.join(", ")));
        }
        parts.push(s);
    }
    // Each run once, in the order the gaps were recorded.
    let mut runs: Vec<&str> = Vec::new();
    for g in gaps {
        if !runs.contains(&g.run.as_str()) {
            runs.push(&g.run);
        }
    }
    Some(format!(
        "SEARCH DEGRADED: {}. Their identifications are far fewer than the data hold; \
         read the result as incomplete. Runs: {}. Likely causes: {}. The manifest lists \
         them under rt_calibration_missing; docs/17_troubleshooting.md, \"Seed: no confident \
         targets\".",
        parts.join("; "),
        runs.join(", "),
        likely_causes(n),
    ))
}

/// Log [`summary`] when there is one.
pub fn warn_summary(gaps: &[RtCalibrationGap], n_runs: usize, n: &NativePredictions) {
    if let Some(s) = summary(gaps, n_runs, n) {
        warn!("{s}");
    }
}

/// Fewest stripped peptides with several modforms for [`warn_collapsed_modform_irt`] to
/// judge a library by.
const MIN_MODFORM_GROUPS: u64 = 20;

/// FNV-1a 64-bit followed by a SplitMix64 avalanche finalizer so single-residue
/// modification-site isomers (e.g. `PEPS[Phospho]TK` vs `PEPST[Phospho]K`) disperse evenly
/// across all 61 kept hash bits.
#[inline]
fn hash_pform(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in s.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

#[derive(Default)]
struct U32FxHasher(u64);

impl std::hash::Hasher for U32FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(i)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

type FxMap<V> = std::collections::HashMap<u32, V, std::hash::BuildHasherDefault<U32FxHasher>>;

trait GroupState: Copy + Default {
    type Bits: Copy;
    fn update(&mut self, form_hash: u64, irt_bits: Self::Bits);
    fn is_multi(self) -> bool;
    fn is_collapsed(self) -> bool;
}

const FLAG32_SEEN: u32 = 1;
const FLAG32_MULTI_FORM: u32 = 2;
const FLAG32_DIFF_IRT: u32 = 4;

/// Packed 12-byte per-base-peptide state for `Float32` `predicted_irt` (align 4, zero padding).
/// All-zero `default()` represents an unseen base peptide.
#[derive(Clone, Copy, Default)]
struct GroupState32 {
    form_lo: u32,
    /// Bits 0..3: SEEN (1), MULTI_FORM (2), DIFF_IRT (4); bits 3..32: upper 29 bits of hash.
    form_hi_flags: u32,
    irt_bits: u32,
}

impl GroupState for GroupState32 {
    type Bits = u32;

    #[inline]
    fn update(&mut self, form_hash: u64, irt_bits: u32) {
        let lo = form_hash as u32;
        let hi = ((form_hash >> 32) as u32) & !0x7;
        if self.form_hi_flags & FLAG32_SEEN == 0 {
            self.form_lo = lo;
            self.form_hi_flags = hi | FLAG32_SEEN;
            self.irt_bits = irt_bits;
        } else {
            let mut flags = self.form_hi_flags & 0x7;
            if self.form_lo != lo || (self.form_hi_flags & !0x7) != hi {
                flags |= FLAG32_MULTI_FORM;
            }
            if self.irt_bits != irt_bits {
                flags |= FLAG32_DIFF_IRT;
            }
            self.form_hi_flags = (self.form_hi_flags & !0x7) | flags;
        }
    }

    #[inline]
    fn is_multi(self) -> bool {
        self.form_hi_flags & FLAG32_MULTI_FORM != 0
    }

    #[inline]
    fn is_collapsed(self) -> bool {
        (self.form_hi_flags & (FLAG32_MULTI_FORM | FLAG32_DIFF_IRT)) == FLAG32_MULTI_FORM
    }
}

const FLAG64_SEEN: u64 = 1;
const FLAG64_MULTI_FORM: u64 = 2;
const FLAG64_DIFF_IRT: u64 = 4;

/// Packed 16-byte per-base-peptide state for `Float64` (or other numeric) `predicted_irt`.
#[derive(Clone, Copy, Default)]
struct GroupState64 {
    /// Bits 0..3: SEEN (1), MULTI_FORM (2), DIFF_IRT (4); bits 3..64: upper 61 bits of hash.
    form_and_flags: u64,
    irt_bits: u64,
}

impl GroupState for GroupState64 {
    type Bits = u64;

    #[inline]
    fn update(&mut self, form_hash: u64, irt_bits: u64) {
        let kept = form_hash & !0x7;
        if self.form_and_flags & FLAG64_SEEN == 0 {
            self.form_and_flags = kept | FLAG64_SEEN;
            self.irt_bits = irt_bits;
        } else {
            let mut flags = self.form_and_flags & 0x7;
            if (self.form_and_flags & !0x7) != kept {
                flags |= FLAG64_MULTI_FORM;
            }
            if self.irt_bits != irt_bits {
                flags |= FLAG64_DIFF_IRT;
            }
            self.form_and_flags = (self.form_and_flags & !0x7) | flags;
        }
    }

    #[inline]
    fn is_multi(self) -> bool {
        self.form_and_flags & FLAG64_MULTI_FORM != 0
    }

    #[inline]
    fn is_collapsed(self) -> bool {
        (self.form_and_flags & (FLAG64_MULTI_FORM | FLAG64_DIFF_IRT)) == FLAG64_MULTI_FORM
    }
}

trait IrtFeed<S: GroupState> {
    fn feed(
        b: &arrow::record_batch::RecordBatch,
        lib_precursors: &str,
        on_row: impl FnMut(u32, u64, S::Bits),
    ) -> Result<()>;
}

struct F32Feed;

impl IrtFeed<GroupState32> for F32Feed {
    fn feed(
        b: &arrow::record_batch::RecordBatch,
        lib_precursors: &str,
        mut on_row: impl FnMut(u32, u64, u32),
    ) -> Result<()> {
        use crate::stages::second_pass::{str_col, u32_col};
        use arrow::array::{Array, Float32Array, StringArray, UInt32Array};
        use mumdia_io::table::StrBatch;

        let schema = b.schema();
        let i_base = schema.index_of("base_peptide_id")?;
        let i_pform = schema.index_of("peptidoform")?;
        let i_irt = schema.index_of("predicted_irt")?;
        let i_label = schema.index_of("label")?;

        let base_fallback;
        let base = match b.column(i_base).as_any().downcast_ref::<UInt32Array>() {
            Some(a) => a,
            None => {
                base_fallback = u32_col(b, "base_peptide_id", lib_precursors)?;
                &base_fallback
            }
        };
        let pform_fallback;
        let pform = match b.column(i_pform).as_any().downcast_ref::<StringArray>() {
            Some(a) => a,
            None => {
                pform_fallback = str_col(b, "peptidoform", lib_precursors)?;
                &pform_fallback
            }
        };
        let irt = b
            .column(i_irt)
            .as_any()
            .downcast_ref::<Float32Array>()
            .ok_or_else(|| {
                anyhow::anyhow!("column 'predicted_irt' in {lib_precursors} is not f32")
            })?;
        let irt_nulls = irt.null_count() > 0;
        let irt_vals = irt.values();
        let base_vals = base.values();
        let n = b.num_rows();

        match StrBatch::of(b.column(i_label)) {
            Some(StrBatch::Dict {
                keys,
                key_nulls,
                values,
            }) => {
                let decoy_key: Option<i32> = (0..values.len())
                    .find(|&k| !values.is_null(k) && values.value(k) == "decoy")
                    .map(|k| k as i32);
                for (i, &bid) in base_vals.iter().enumerate().take(n) {
                    if let Some(dk) = decoy_key {
                        if key_nulls.is_none_or(|nl| !nl.is_null(i)) && keys[i] == dk {
                            continue;
                        }
                    }
                    let bits = if irt_nulls && irt.is_null(i) {
                        f32::NAN.to_bits()
                    } else {
                        irt_vals[i].to_bits()
                    };
                    on_row(bid, hash_pform(pform.value(i)), bits);
                }
            }
            Some(StrBatch::Plain(a)) => {
                let label_nulls = a.null_count() > 0;
                for (i, &bid) in base_vals.iter().enumerate().take(n) {
                    if (!label_nulls || !a.is_null(i)) && a.value(i) == "decoy" {
                        continue;
                    }
                    let bits = if irt_nulls && irt.is_null(i) {
                        f32::NAN.to_bits()
                    } else {
                        irt_vals[i].to_bits()
                    };
                    on_row(bid, hash_pform(pform.value(i)), bits);
                }
            }
            None => {
                let label = str_col(b, "label", lib_precursors)?;
                let label_nulls = label.null_count() > 0;
                for (i, &bid) in base_vals.iter().enumerate().take(n) {
                    if (!label_nulls || !label.is_null(i)) && label.value(i) == "decoy" {
                        continue;
                    }
                    let bits = if irt_nulls && irt.is_null(i) {
                        f32::NAN.to_bits()
                    } else {
                        irt_vals[i].to_bits()
                    };
                    on_row(bid, hash_pform(pform.value(i)), bits);
                }
            }
        }
        Ok(())
    }
}

struct F64Feed;

impl IrtFeed<GroupState64> for F64Feed {
    fn feed(
        b: &arrow::record_batch::RecordBatch,
        lib_precursors: &str,
        mut on_row: impl FnMut(u32, u64, u64),
    ) -> Result<()> {
        use crate::stages::second_pass::{f64_col, str_col, u32_col};
        use arrow::array::{Array, Float64Array, StringArray, UInt32Array};
        use mumdia_io::table::StrBatch;

        let schema = b.schema();
        let i_base = schema.index_of("base_peptide_id")?;
        let i_pform = schema.index_of("peptidoform")?;
        let i_irt = schema.index_of("predicted_irt")?;
        let i_label = schema.index_of("label")?;

        let base_fallback;
        let base = match b.column(i_base).as_any().downcast_ref::<UInt32Array>() {
            Some(a) => a,
            None => {
                base_fallback = u32_col(b, "base_peptide_id", lib_precursors)?;
                &base_fallback
            }
        };
        let pform_fallback;
        let pform = match b.column(i_pform).as_any().downcast_ref::<StringArray>() {
            Some(a) => a,
            None => {
                pform_fallback = str_col(b, "peptidoform", lib_precursors)?;
                &pform_fallback
            }
        };
        let irt_fallback;
        let irt = match b.column(i_irt).as_any().downcast_ref::<Float64Array>() {
            Some(a) => a,
            None => {
                irt_fallback = f64_col(b, "predicted_irt", lib_precursors)?;
                &irt_fallback
            }
        };
        let irt_nulls = irt.null_count() > 0;
        let irt_vals = irt.values();
        let base_vals = base.values();
        let n = b.num_rows();

        match StrBatch::of(b.column(i_label)) {
            Some(StrBatch::Dict {
                keys,
                key_nulls,
                values,
            }) => {
                let decoy_key: Option<i32> = (0..values.len())
                    .find(|&k| !values.is_null(k) && values.value(k) == "decoy")
                    .map(|k| k as i32);
                for (i, &bid) in base_vals.iter().enumerate().take(n) {
                    if let Some(dk) = decoy_key {
                        if key_nulls.is_none_or(|nl| !nl.is_null(i)) && keys[i] == dk {
                            continue;
                        }
                    }
                    let bits = if irt_nulls && irt.is_null(i) {
                        f64::NAN.to_bits()
                    } else {
                        irt_vals[i].to_bits()
                    };
                    on_row(bid, hash_pform(pform.value(i)), bits);
                }
            }
            Some(StrBatch::Plain(a)) => {
                let label_nulls = a.null_count() > 0;
                for (i, &bid) in base_vals.iter().enumerate().take(n) {
                    if (!label_nulls || !a.is_null(i)) && a.value(i) == "decoy" {
                        continue;
                    }
                    let bits = if irt_nulls && irt.is_null(i) {
                        f64::NAN.to_bits()
                    } else {
                        irt_vals[i].to_bits()
                    };
                    on_row(bid, hash_pform(pform.value(i)), bits);
                }
            }
            None => {
                let label = str_col(b, "label", lib_precursors)?;
                let label_nulls = label.null_count() > 0;
                for (i, &bid) in base_vals.iter().enumerate().take(n) {
                    if (!label_nulls || !label.is_null(i)) && label.value(i) == "decoy" {
                        continue;
                    }
                    let bits = if irt_nulls && irt.is_null(i) {
                        f64::NAN.to_bits()
                    } else {
                        irt_vals[i].to_bits()
                    };
                    on_row(bid, hash_pform(pform.value(i)), bits);
                }
            }
        }
        Ok(())
    }
}

fn scan_modform_groups<S: GroupState, F: IrtFeed<S>>(
    t: &mumdia_io::table::TableFile,
    lib_precursors: &str,
    rg_sorted: bool,
    all_have_stats: bool,
    max_base: u64,
    suffix_min: &[u32],
) -> Result<(u64, u64)> {
    let cols = ["base_peptide_id", "peptidoform", "predicted_irt", "label"];
    if rg_sorted {
        // Tier 1 (O(1) memory): row groups are ordered by base_peptide_id, so entries below
        // suffix_min[g + 1] can never appear again and are flushed after each row group.
        let mut active: FxMap<S> = FxMap::default();
        let mut several = 0u64;
        let mut collapsed = 0u64;
        let parts = t.row_group_parts()?;
        for (g, part) in parts.iter().enumerate() {
            for b in part.batches_dict(Some(&cols), 1 << 16, &["label"])? {
                let b = b?;
                F::feed(&b, lib_precursors, |id, h, bits| {
                    active.entry(id).or_default().update(h, bits);
                })?;
            }
            if g + 1 < suffix_min.len() {
                let next_min = suffix_min[g + 1];
                active.retain(|&id, st| {
                    if id < next_min {
                        if st.is_multi() {
                            several += 1;
                            if st.is_collapsed() {
                                collapsed += 1;
                            }
                        }
                        false
                    } else {
                        true
                    }
                });
            }
        }
        for st in active.values() {
            if st.is_multi() {
                several += 1;
                if st.is_collapsed() {
                    collapsed += 1;
                }
            }
        }
        Ok((several, collapsed))
    } else if all_have_stats && max_base <= t.nrows as u64 {
        // Tier 2 (dense Vec, zero hashing on base_peptide_id).
        let mut dense = vec![S::default(); (max_base as usize) + 1];
        let mut overflow: FxMap<S> = FxMap::default();
        for b in t.batches_dict(Some(&cols), 1 << 16, &["label"])? {
            let b = b?;
            F::feed(&b, lib_precursors, |id, h, bits| {
                if let Some(slot) = dense.get_mut(id as usize) {
                    slot.update(h, bits);
                } else {
                    overflow.entry(id).or_default().update(h, bits);
                }
            })?;
        }
        let mut several = 0u64;
        let mut collapsed = 0u64;
        for st in dense.iter().chain(overflow.values()) {
            if st.is_multi() {
                several += 1;
                if st.is_collapsed() {
                    collapsed += 1;
                }
            }
        }
        Ok((several, collapsed))
    } else {
        // Tier 3 (pre-sized FxMap fallback for missing stats or sparse ids).
        let mut groups: FxMap<S> =
            FxMap::with_capacity_and_hasher(t.nrows.min(1 << 18), Default::default());
        for b in t.batches_dict(Some(&cols), 1 << 16, &["label"])? {
            let b = b?;
            F::feed(&b, lib_precursors, |id, h, bits| {
                groups.entry(id).or_default().update(h, bits);
            })?;
        }
        let mut several = 0u64;
        let mut collapsed = 0u64;
        for st in groups.values() {
            if st.is_multi() {
                several += 1;
                if st.is_collapsed() {
                    collapsed += 1;
                }
            }
        }
        Ok((several, collapsed))
    }
}

/// Of the target stripped peptides (`base_peptide_id`) of a library that carry two or more
/// modforms (distinct peptidoforms), how many there are and how many carry one
/// `predicted_irt` on every one of them. Decoys are left out: an imported library's decoy
/// shares its target's base peptide and copies its retention time.
pub(crate) fn modform_irt_groups(lib_precursors: &str) -> Result<(u64, u64)> {
    let t = mumdia_io::table::TableFile::open(lib_precursors)?;
    if t.nrows == 0 {
        return Ok((0, 0));
    }
    let non_empty_stats: Vec<mumdia_io::table::RowGroupStats> = t
        .row_group_stats("base_peptide_id")?
        .into_iter()
        .filter(|s| s.rows > 0)
        .collect();
    let mut all_have_stats = !non_empty_stats.is_empty();
    let mut max_base: u64 = 0;
    for s in &non_empty_stats {
        match (s.min, s.max) {
            (Some(lo), Some(hi))
                if lo.is_finite()
                    && hi.is_finite()
                    && lo >= 0.0
                    && hi <= u32::MAX as f64
                    && lo <= hi =>
            {
                max_base = max_base.max(hi.ceil() as u64);
            }
            _ => {
                all_have_stats = false;
                break;
            }
        }
    }
    let mut suffix_min: Vec<u32> = Vec::new();
    let mut rg_sorted = false;
    if all_have_stats && non_empty_stats.len() > 1 {
        suffix_min = vec![u32::MAX; non_empty_stats.len()];
        let mut cur = u32::MAX;
        for g in (0..non_empty_stats.len()).rev() {
            let mn = non_empty_stats[g].min.unwrap().floor() as u32;
            cur = cur.min(mn);
            suffix_min[g] = cur;
        }
        rg_sorted = (0..non_empty_stats.len() - 1).all(|g| {
            let mx = non_empty_stats[g].max.unwrap().ceil() as u32;
            mx <= suffix_min[g + 1]
        });
    }
    let is_f32 = t.schema.field_with_name("predicted_irt")?.data_type()
        == &arrow::datatypes::DataType::Float32;
    if is_f32 {
        scan_modform_groups::<GroupState32, F32Feed>(
            &t,
            lib_precursors,
            rg_sorted,
            all_have_stats,
            max_base,
            &suffix_min,
        )
    } else {
        scan_modform_groups::<GroupState64, F64Feed>(
            &t,
            lib_precursors,
            rg_sorted,
            all_have_stats,
            max_base,
            &suffix_min,
        )
    }
}

/// Warn when the modforms of most peptides of an imported library share one retention time:
/// the modified forms inherited the unmodified peptide's iRT and the modification was never
/// modelled, so a modified peptide's RT window is centred where its unmodified form elutes
/// (docs/08_rt_im_train.md). Called where a run reads the imported iRT as it is; each library
/// is read once per process. A library that cannot be read is left to the stage that fails
/// on it.
pub fn warn_collapsed_modform_irt(lib_precursors: &str) {
    static SEEN: std::sync::Mutex<std::collections::BTreeSet<String>> =
        std::sync::Mutex::new(std::collections::BTreeSet::new());
    if !SEEN
        .lock()
        .map(|mut s| s.insert(lib_precursors.to_string()))
        .unwrap_or(false)
    {
        return;
    }
    let Ok((several, collapsed)) = modform_irt_groups(lib_precursors) else {
        return;
    };
    if several >= MIN_MODFORM_GROUPS && 2 * collapsed > several {
        warn!(
            library = lib_precursors,
            peptides_with_several_modforms = several,
            with_one_irt = collapsed,
            "the modified forms of {collapsed} of {several} peptides carry the retention time \
             of their other forms: the library's predicted_irt does not model the \
             modifications, and this search reads it as it is. Retention-time windows of \
             modified peptides are centred on the wrong time. Re-predict the retention times \
             per peptidoform (rt_im_train.library_irt = \"deeplc\" with a DeepLC interpreter, \
             or the multi-head calibration) before a modification search"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> std::path::PathBuf {
        let d =
            std::env::temp_dir().join(format!("mumdia-rt-health-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn write(path: &std::path::Path, v: serde_json::Value) -> String {
        std::fs::write(path, serde_json::to_string(&v).unwrap()).unwrap();
        path.to_string_lossy().into_owned()
    }

    /// The modform check counts stripped peptides with several target modforms and those
    /// whose modforms all carry one iRT. Charge states of one modform are one modform, a
    /// peptide with a single modform is not counted, and a decoy (which shares its target's
    /// base peptide and retention time) neither makes a peptide multi-form nor hides a
    /// difference.
    #[test]
    fn modforms_that_share_one_irt_are_counted() {
        use mumdia_io::table::{write_table, Col};
        let d = scratch("modform-irt");
        let lib = d.join("lib.parquet").to_string_lossy().into_owned();
        // (base peptide, peptidoform, iRT, label)
        let rows: Vec<(u32, &str, f32, &str)> = vec![
            // 1: two modforms, one iRT: collapsed
            (1, "PEPS[Phospho]TK", 30.0, "target"),
            (1, "PEPST[Phospho]K", 30.0, "target"),
            (1, "PEPSTK", 30.0, "target"),
            // 2: two modforms with their own iRT
            (2, "MAGICK", 40.0, "target"),
            (2, "M[Oxidation]AGICK", 35.5, "target"),
            // 3: one modform at two charges
            (3, "LATEK", 20.0, "target"),
            (3, "LATEK", 20.0, "target"),
            // 4: one target modform and its decoy
            (4, "SILENTK", 50.0, "target"),
            (4, "DECOY_TNELISK", 50.0, "decoy"),
        ];
        write_table(
            &lib,
            vec![
                Col::U32("base_peptide_id".into(), rows.iter().map(|r| r.0).collect()),
                Col::Str(
                    "peptidoform".into(),
                    rows.iter().map(|r| r.1.to_string()).collect(),
                ),
                Col::F32("predicted_irt".into(), rows.iter().map(|r| r.2).collect()),
                Col::Str(
                    "label".into(),
                    rows.iter().map(|r| r.3.to_string()).collect(),
                ),
            ],
        )
        .unwrap();
        assert_eq!(modform_irt_groups(&lib).unwrap(), (2, 1));
        // a library that is not there is no error for the caller, and no warning
        warn_collapsed_modform_irt(&d.join("absent.parquet").to_string_lossy());
        assert!(modform_irt_groups(&d.join("absent.parquet").to_string_lossy()).is_err());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn modform_irt_groups_matches_across_sorted_dense_sparse_and_f64_paths() {
        use mumdia_io::table::{Col, TableWriter};
        assert_eq!(std::mem::size_of::<GroupState32>(), 12);
        assert_eq!(std::mem::align_of::<GroupState32>(), 4);

        let d = scratch("modform-irt-tiers");
        let write_rgs = |path: &str, rg_rows: usize, cols: Vec<Col>| {
            let nrows = cols.first().map_or(0, Col::len);
            let mut w = TableWriter::new(path).with_row_group_rows(rg_rows);
            let slice_col = |c: &Col, s: usize, e: usize| -> Col {
                match c {
                    Col::U32(n, v) => Col::U32(n.clone(), v[s..e].to_vec()),
                    Col::F32(n, v) => Col::F32(n.clone(), v[s..e].to_vec()),
                    Col::F64(n, v) => Col::F64(n.clone(), v[s..e].to_vec()),
                    Col::Str(n, v) => Col::Str(n.clone(), v[s..e].to_vec()),
                    _ => panic!("unexpected col variant"),
                }
            };
            let mut s = 0usize;
            while s < nrows {
                let e = (s + rg_rows).min(nrows);
                w.write_cols(cols.iter().map(|c| slice_col(c, s, e)).collect())
                    .unwrap();
                s = e;
            }
            w.close().unwrap();
        };

        // 4 logical base peptides:
        //  b0: two phospho site isomers + unmodified, all iRT 30.0 -> collapsed
        //  b1: two modforms, distinct iRT (40.0 vs 35.5) -> not collapsed
        //  b2: one modform at two charges -> not multi-form
        //  b3: one target modform + decoy with same base_peptide_id & iRT -> not multi-form
        //  b4: spans RG boundary (b4 modform A in RG 0, b4 modform B in RG 1) -> collapsed
        let sorted_rows: Vec<(u32, &str, f32, &str)> = vec![
            (0, "PEPS[Phospho]TK", 30.0, "target"),
            (0, "PEPST[Phospho]K", 30.0, "target"),
            (0, "PEPSTK", 30.0, "target"),
            (1, "MAGICK", 40.0, "target"),
            (1, "M[Oxidation]AGICK", 35.5, "target"),
            (2, "LATEK", 20.0, "target"),
            (2, "LATEK", 20.0, "target"),
            (3, "SILENTK", 50.0, "target"),
            (3, "DECOY_TNELISK", 50.0, "decoy"),
            (4, "ALPHA[Phospho]K", 12.0, "target"),
            // RG boundary between row 9 and row 10: id 4 touches both RGs!
            (4, "ALPH[Phospho]AK", 12.0, "target"),
            (5, "BETA[Oxidation]K", 15.0, "target"),
            (5, "BETAK", 18.0, "target"),
        ];
        let want = (4, 2); // multi: 0, 1, 4, 5; collapsed: 0, 4

        // (a) Tier 1: multi-RG sorted with boundary-spanning base_peptide_id = 4.
        let p_sorted = d.join("sorted.parquet").to_string_lossy().into_owned();
        write_rgs(
            &p_sorted,
            10,
            vec![
                Col::U32(
                    "base_peptide_id".into(),
                    sorted_rows.iter().map(|r| r.0).collect(),
                ),
                Col::Str(
                    "peptidoform".into(),
                    sorted_rows.iter().map(|r| r.1.to_string()).collect(),
                ),
                Col::F32(
                    "predicted_irt".into(),
                    sorted_rows.iter().map(|r| r.2).collect(),
                ),
                Col::Str(
                    "label".into(),
                    sorted_rows.iter().map(|r| r.3.to_string()).collect(),
                ),
            ],
        );
        assert_eq!(modform_irt_groups(&p_sorted).unwrap(), want);

        // (b) Tier 2: unsorted multi-RG with dense IDs max_base <= nrows.
        let mut unsorted = sorted_rows.clone();
        unsorted.reverse();
        let p_dense = d.join("dense.parquet").to_string_lossy().into_owned();
        write_rgs(
            &p_dense,
            5,
            vec![
                Col::U32(
                    "base_peptide_id".into(),
                    unsorted.iter().map(|r| r.0).collect(),
                ),
                Col::Str(
                    "peptidoform".into(),
                    unsorted.iter().map(|r| r.1.to_string()).collect(),
                ),
                Col::F32(
                    "predicted_irt".into(),
                    unsorted.iter().map(|r| r.2).collect(),
                ),
                Col::Str(
                    "label".into(),
                    unsorted.iter().map(|r| r.3.to_string()).collect(),
                ),
            ],
        );
        assert_eq!(modform_irt_groups(&p_dense).unwrap(), want);

        // (c) Tier 3: sparse IDs (> 1_000_000) forcing FxMap fallback (unsorted).
        let sparse: Vec<(u32, &str, f32, &str)> = unsorted
            .iter()
            .map(|&(id, pf, irt, lb)| (id + 1_000_000, pf, irt, lb))
            .collect();
        let p_sparse = d.join("sparse.parquet").to_string_lossy().into_owned();
        write_rgs(
            &p_sparse,
            5,
            vec![
                Col::U32(
                    "base_peptide_id".into(),
                    sparse.iter().map(|r| r.0).collect(),
                ),
                Col::Str(
                    "peptidoform".into(),
                    sparse.iter().map(|r| r.1.to_string()).collect(),
                ),
                Col::F32("predicted_irt".into(), sparse.iter().map(|r| r.2).collect()),
                Col::Str(
                    "label".into(),
                    sparse.iter().map(|r| r.3.to_string()).collect(),
                ),
            ],
        );
        assert_eq!(modform_irt_groups(&p_sparse).unwrap(), want);

        // (d) Float64 predicted_irt + plain UTF-8 label via ArrowWriter (no dict encoding).
        let p_f64 = d.join("f64.parquet").to_string_lossy().into_owned();
        {
            use arrow::array::{Float64Array, StringArray, UInt32Array};
            use arrow::datatypes::{DataType, Field, Schema};
            use arrow::record_batch::RecordBatch;
            use std::sync::Arc;
            let schema = Arc::new(Schema::new(vec![
                Field::new("base_peptide_id", DataType::UInt32, false),
                Field::new("peptidoform", DataType::Utf8, false),
                Field::new("predicted_irt", DataType::Float64, false),
                Field::new("label", DataType::Utf8, false),
            ]));
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(UInt32Array::from(
                        unsorted.iter().map(|r| r.0).collect::<Vec<_>>(),
                    )),
                    Arc::new(StringArray::from(
                        unsorted.iter().map(|r| r.1).collect::<Vec<_>>(),
                    )),
                    Arc::new(Float64Array::from(
                        unsorted.iter().map(|r| r.2 as f64).collect::<Vec<_>>(),
                    )),
                    Arc::new(StringArray::from(
                        unsorted.iter().map(|r| r.3).collect::<Vec<_>>(),
                    )),
                ],
            )
            .unwrap();
            let file = std::fs::File::create(&p_f64).unwrap();
            let props = parquet::file::properties::WriterProperties::builder()
                .set_dictionary_enabled(false)
                .build();
            let mut w = parquet::arrow::ArrowWriter::try_new(file, schema, Some(props)).unwrap();
            w.write(&batch).unwrap();
            w.close().unwrap();
        }
        assert_eq!(modform_irt_groups(&p_f64).unwrap(), want);

        let _ = std::fs::remove_dir_all(&d);
    }

    /// The start-of-search warning fires on native fragment intensities in a FASTA search
    /// only; an imported library and a sidecar predictor stay silent.
    #[test]
    fn the_native_warning_is_for_a_fasta_search_on_native_fragments() {
        let cfg = Config::default();
        assert_eq!(cfg.predict_frag.predictor, FragPredictorKind::Native);
        let fasta = NativePredictions::of_config(&cfg, true, false);
        assert!(fasta.fragments && fasta.retention_time && !fasta.ion_mobility_missing);
        let w = native_predictor_warning(&fasta).expect("native fragments warn");
        assert!(w.contains("predict_frag.predictor = native"), "{w}");
        assert!(w.contains("rt_predictor = native"), "{w}");
        assert!(w.contains("unbounded"), "{w}");
        assert!(
            !w.contains("1/K0"),
            "no ion-mobility clause on 3D input: {w}"
        );

        // diaPASEF spectra without an IM predictor name the missing 1/K0 as well.
        let tims = NativePredictions::of_config(&cfg, true, true);
        assert!(tims.ion_mobility_missing);
        assert!(native_predictor_warning(&tims).unwrap().contains("1/K0"));

        // Library-input mode reads no predict_frag setting.
        let lib = NativePredictions::of_config(&cfg, false, true);
        assert_eq!(lib, NativePredictions::default());
        assert!(native_predictor_warning(&lib).is_none());

        // A sidecar fragment predictor does not warn, even with native retention times.
        let mut ms2pip = cfg.clone();
        ms2pip.predict_frag.predictor = FragPredictorKind::Ms2pip;
        let n = NativePredictions::of_config(&ms2pip, true, false);
        assert!(!n.fragments && n.retention_time);
        assert!(native_predictor_warning(&n).is_none());
    }

    /// A FASTA library on native fragments, or on native retention times that nothing
    /// replaces, is refused with the reason and the fixes; the engine defaults are such a
    /// library. An imported library, the opt-in, and a fine-tune or an explicit multi-head
    /// calibration over native retention times pass.
    #[test]
    fn a_fasta_library_on_the_native_models_is_refused() {
        let cfg = Config::default();
        let e = refuse_native_predictors(&cfg, true, "run")
            .unwrap_err()
            .to_string();
        for needle in [
            "run: refusing",
            "predict_frag.predictor = native",
            "predict_frag.rt_predictor = native",
            "engine defaults",
            "without --config",
            "configs/examples/fasta-sidecars.json",
            "configs/examples/diapasef.json",
            "mumdia doctor",
            "import_diann_lib.py",
            "predict_frag.allow_native_predictors = true",
        ] {
            assert!(e.contains(needle), "missing {needle:?}: {e}");
        }
        // Library-input mode reads no predict_frag setting.
        refuse_native_predictors(&cfg, false, "run").unwrap();
        // The explicit opt-in.
        let mut allowed = cfg.clone();
        allowed.predict_frag.allow_native_predictors = true;
        refuse_native_predictors(&allowed, true, "run").unwrap();

        // Native fragments alone are refused, without the defaults clause.
        let mut frag = cfg.clone();
        frag.predict_frag.rt_predictor = RtPredictorKind::Deeplc;
        let e = refuse_native_predictors(&frag, true, "build-library")
            .unwrap_err()
            .to_string();
        assert!(e.starts_with("build-library: refusing"), "{e}");
        assert!(e.contains("fragment intensities"), "{e}");
        assert!(!e.contains("rt_predictor = native"), "{e}");
        assert!(!e.contains("engine defaults"), "{e}");

        // Native retention times under a sidecar fragment predictor are refused, unless a
        // fine-tune or an explicit multi-head calibration replaces them.
        let mut rt = cfg.clone();
        rt.predict_frag.predictor = FragPredictorKind::Ms2pip;
        let e = refuse_native_predictors(&rt, true, "predict-frag")
            .unwrap_err()
            .to_string();
        assert!(e.contains("rt_predictor = native"), "{e}");
        assert!(!e.contains("fragment intensities"), "{e}");
        assert!(!native_rt_is_replaced(&rt));
        let mut ft = rt.clone();
        ft.rt_im_train.finetune_deeplc = true;
        assert!(native_rt_is_replaced(&ft));
        refuse_native_predictors(&ft, true, "run").unwrap();
        let mut mh = rt.clone();
        mh.rt_im_train.multihead_calibration = Some(80);
        refuse_native_predictors(&mh, true, "run").unwrap();
        // `0` turns the calibration off and the automatic default does not run on a native
        // retention time, so neither replaces it.
        for heads in [Some(0), None] {
            let mut off = rt.clone();
            off.rt_im_train.multihead_calibration = heads;
            assert!(
                refuse_native_predictors(&off, true, "run").is_err(),
                "{heads:?}"
            );
        }
        // A replaced retention time does not excuse native fragments.
        let mut both = cfg.clone();
        both.rt_im_train.finetune_deeplc = true;
        let e = refuse_native_predictors(&both, true, "run")
            .unwrap_err()
            .to_string();
        assert!(e.contains("fragment intensities"), "{e}");
        assert!(!e.contains("rt_predictor = native"), "{e}");
    }

    /// The opt-in never reaches the canonical configuration, so a search allowed to use
    /// the native models keeps the configuration hash and the artifacts it had before the
    /// refusal existed.
    #[test]
    fn the_opt_in_is_not_part_of_the_canonical_configuration() {
        let cfg = Config::default();
        let allowed =
            Config::from_json(r#"{"predict_frag":{"allow_native_predictors":true}}"#).unwrap();
        assert!(allowed.predict_frag.allow_native_predictors);
        assert_eq!(allowed.canonical_json(), cfg.canonical_json());
        assert!(!cfg.canonical_json().contains("allow_native_predictors"));
    }

    /// The library's own report says how it was predicted; an imported or unreadable one
    /// says nothing native.
    #[test]
    fn the_library_report_names_the_native_models() {
        let d = scratch("lib");
        let f = d.join("frags.parquet");
        write(
            &d.join("frags.parquet.report.json"),
            serde_json::json!({"stage": "predict-frag",
                "params": {"fragment_predictor": "Native", "rt_predictor": "Deeplc"}}),
        );
        let n = NativePredictions::of_library(&f.to_string_lossy());
        assert!(n.fragments && !n.retention_time);
        assert!(likely_causes(&n).starts_with("native fragment intensities"));

        write(
            &d.join("frags.parquet.report.json"),
            serde_json::json!({"stage": "import", "params": {"fragment_predictor": "Native"}}),
        );
        assert_eq!(
            NativePredictions::of_library(&f.to_string_lossy()),
            NativePredictions::default()
        );
        assert_eq!(
            NativePredictions::of_library(&d.join("absent.parquet").to_string_lossy()),
            NativePredictions::default()
        );
        assert!(!likely_causes(&NativePredictions::default()).contains("native"));
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A gap is read for the two uncalibrated statuses only; a calibrated or missing
    /// `cal.json` gives none.
    #[test]
    fn a_gap_is_read_for_the_uncalibrated_statuses_only() {
        let d = scratch("gap");
        for (status, n_train, gap) in [
            (INSUFFICIENT_ANCHORS_STATUS, 0, true),
            (FALLBACK_FIXED_STATUS, 12, true),
            (FALLBACK_LIBRARY_STATUS, 0, true),
            ("loess", 3000, false),
            ("linear", 80, false),
        ] {
            let cal = write(
                &d.join(format!("{status}.json")),
                serde_json::json!({"calibration_status": status, "n_train": n_train}),
            );
            let g = gap_of(&cal, "r1", "run");
            assert_eq!(g.is_some(), gap, "{status}");
            if let Some(g) = g {
                assert_eq!(g.calibration_status, status);
                assert_eq!(g.n_train, n_train);
                assert_eq!(g.run, "r1");
                assert_eq!(g.pass, "run");
                assert!(gap_warning(&g, &NativePredictions::default()).contains("r1"));
            }
        }
        assert!(gap_of(&d.join("absent.json").to_string_lossy(), "r", "run").is_none());
        let _ = std::fs::remove_dir_all(&d);
    }

    fn gap(run: &str, pass: &str, status: &str) -> RtCalibrationGap {
        RtCalibrationGap {
            run: run.into(),
            pass: pass.into(),
            calibration_status: status.into(),
            n_train: 0,
            cal_json: format!("{run}/cal.json"),
        }
    }

    /// The summary counts each pass on its own and is absent when every run calibrated.
    #[test]
    fn the_summary_counts_the_uncalibrated_runs_per_pass() {
        let n = NativePredictions {
            fragments: true,
            ..Default::default()
        };
        assert!(summary(&[], 12, &n).is_none());

        let mut gaps: Vec<RtCalibrationGap> = (0..12)
            .map(|i| {
                gap(
                    &format!("run{i}"),
                    "first_pass",
                    INSUFFICIENT_ANCHORS_STATUS,
                )
            })
            .collect();
        let s = summary(&gaps, 12, &n).unwrap();
        assert!(
            s.contains("12 of 12 run(s) in the first pass had no retention-time calibration (unbounded windows)"),
            "{s}"
        );
        assert!(s.contains("native fragment intensities"), "{s}");
        assert!(!s.contains("second pass"), "{s}");

        gaps.push(gap("run3", "second_pass", FALLBACK_FIXED_STATUS));
        let s = summary(&gaps, 12, &n).unwrap();
        assert!(
            s.contains("1 of 12 run(s) in the second pass had no retention-time calibration (the fixed fallback window)"),
            "{s}"
        );
        assert_eq!(s.matches("run3").count(), 1, "each run is named once: {s}");

        let single = [gap("a", "run", INSUFFICIENT_ANCHORS_STATUS)];
        let s = summary(&single, 1, &NativePredictions::default()).unwrap();
        assert!(s.contains("1 of 1 run(s) in this search"), "{s}");
        assert!(s.contains("Runs: a."), "{s}");

        // Every kind in one pass, each counted; the two-kind wording is the old one.
        let mixed = [
            gap("a", "run", INSUFFICIENT_ANCHORS_STATUS),
            gap("b", "run", FALLBACK_FIXED_STATUS),
            gap("c", "run", FALLBACK_LIBRARY_STATUS),
        ];
        let s = summary(&mixed, 3, &n).unwrap();
        assert!(
            s.contains("3 of 3 run(s) in this search had no retention-time calibration (1 with unbounded windows, 1 on the fixed fallback window, 1 on the library fallback window)"),
            "{s}"
        );
        let s = summary(&mixed[..2], 3, &n).unwrap();
        assert!(
            s.contains("(1 with unbounded windows, 1 on the fixed fallback window)"),
            "{s}"
        );
        let s = summary(&mixed[2..], 3, &n).unwrap();
        assert!(s.contains("(the library fallback window)"), "{s}");
    }
}
