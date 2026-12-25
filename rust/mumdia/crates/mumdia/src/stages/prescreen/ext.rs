//! Tag retrieval for the tag prefilter, run window group by window group so only one group's
//! tags are in memory at a time.

use std::sync::atomic::{AtomicU64, Ordering};

use mumdia_core::config::Config;
use mumdia_core::constants::strip_decoy_prefix;
use mumdia_core::mass::ParsedPeptidoform;
use rayon::prelude::*;

use super::retrieval::ObservedIndex;
use super::tags::{self, Alphabet, DiscoverScratch, SpectrumTags};
use super::{CandidateStore, Spectra};

/// Key-space cap for the L1-resident per-window bitset fast path (`<= 2 MB` per worker thread).
const BITSET_KEY_LIMIT: usize = 16_000_000;

/// Maximum candidates scored per chunk so `got` stays capped at `~3 MB`.
const RETRIEVE_CHUNK: usize = 1 << 20;

/// What tag retrieval produced.
pub struct Retrieved {
    /// Retrieval outcome per candidate.
    pub retrieved: Vec<bool>,
    pub stats: serde_json::Map<String, serde_json::Value>,
}

/// The tag view of the candidates. Residue states and tag keys are derived from the flat
/// peptidoform arena when a candidate is examined, avoiding both per-candidate key vectors and
/// a `Vec<&str>` slice table (3.2 GB at 200M candidates).
pub struct TagView<'a> {
    pform_off: &'a [usize],
    pform_data: &'a str,
    charge: &'a [i32],
    zcap: i32,
}

impl<'a> TagView<'a> {
    pub fn new(
        pform_off: &'a [usize],
        pform_data: &'a str,
        charge: &'a [i32],
        cfg: &Config,
    ) -> TagView<'a> {
        let p = &cfg.prescreen;
        TagView {
            pform_off,
            pform_data,
            charge,
            zcap: p.tags.max_charge.min(p.max_frag_charge),
        }
    }

    #[inline]
    fn pform(&self, i: usize) -> &str {
        strip_decoy_prefix(&self.pform_data[self.pform_off[i]..self.pform_off[i + 1]])
    }

    #[inline]
    fn zmax(&self, i: usize) -> i32 {
        self.zcap.min(self.charge[i]).max(1)
    }
}

/// Retrieve the candidates one of whose trimers, in its own residue states, was observed in an
/// eligible spectrum of its isolation window. A candidate without an expressible trimer is
/// retrieved, because tags cannot judge it.
pub fn run(
    sp: &Spectra,
    cands: &CandidateStore,
    members: &[Vec<u32>],
    view: &TagView<'_>,
    alpha: &Alphabet,
    cfg: &Config,
) -> Retrieved {
    let p = &cfg.prescreen;
    let mut retrieved = vec![false; cands.len()];
    let paths = AtomicU64::new(0);
    let tag_records = AtomicU64::new(0);
    let mut examined = 0u64;
    let mut index_keys = 0u64;
    let mut unsupported = 0u64;

    let na = alpha.n() as usize;
    let n3 = na.checked_mul(na).and_then(|x| x.checked_mul(na));
    let total_keys = if p.tags.max_charge >= 1 {
        n3.and_then(|x| x.checked_mul(p.tags.max_charge as usize))
    } else {
        None
    };
    let bitset_keys = if !cands.has_any_rt() {
        total_keys.filter(|&tk| tk > 0 && tk <= BITSET_KEY_LIMIT)
    } else {
        None
    };

    for (gi, g) in sp.groups.iter().enumerate() {
        if members[gi].is_empty() {
            continue;
        }
        let range = g.first..g.first + g.count;
        if let Some(tk) = bitset_keys {
            let n3 = n3.expect("bitset_keys implies n3 fits");
            let nwords = tk.div_ceil(64);
            let group_bits: Vec<u64> = range
                .into_par_iter()
                .fold(
                    || (DiscoverScratch::default(), Vec::new(), vec![0u64; nwords]),
                    |(mut dscratch, mut mz, mut bits), s| {
                        let (a, b) = (sp.offsets[s], sp.offsets[s + 1]);
                        mz.clear();
                        for k in a..b {
                            if sp.positive[k] {
                                mz.push(sp.mz[k] as f64);
                            }
                        }
                        let (p_cnt, r_cnt) = tags::discover_into_bitset(
                            &mz,
                            alpha,
                            p.tags.edge_tol_da,
                            p.tags.max_charge,
                            &mut dscratch,
                            &mut bits,
                        );
                        paths.fetch_add(p_cnt, Ordering::Relaxed);
                        tag_records.fetch_add(r_cnt, Ordering::Relaxed);
                        (dscratch, mz, bits)
                    },
                )
                .map(|(_, _, bits)| bits)
                .reduce(
                    || vec![0u64; nwords],
                    |mut a, b| {
                        for (x, &y) in a.iter_mut().zip(&b) {
                            *x |= y;
                        }
                        a
                    },
                );
            index_keys += group_bits
                .iter()
                .map(|w| w.count_ones() as u64)
                .sum::<u64>();
            for chunk in members[gi].chunks(RETRIEVE_CHUNK) {
                // Per member: (retrieved, examined, not expressible).
                let got: Vec<(bool, bool, bool)> = chunk
                    .par_iter()
                    .map_init(
                        || (ParsedPeptidoform::default(), Vec::<Option<u16>>::new()),
                        |(parsed, states), &i| {
                            let i = i as usize;
                            if !cands.is_parsed(i) {
                                return (false, false, false);
                            }
                            if !alpha.tokenise_into(view.pform(i), parsed, states) {
                                return (true, false, true);
                            }
                            let zmax = view.zmax(i);
                            let mut has_trimer = false;
                            let mut hit = false;
                            for w in states.windows(3) {
                                let (Some(a), Some(b), Some(c)) = (w[0], w[1], w[2]) else {
                                    continue;
                                };
                                has_trimer = true;
                                let code = alpha.canonical(a, b, c) as usize;
                                for z in 1..=zmax {
                                    let key = code + n3 * (z as usize - 1);
                                    if (group_bits[key >> 6] >> (key & 63)) & 1 != 0 {
                                        hit = true;
                                        break;
                                    }
                                }
                                if hit {
                                    break;
                                }
                            }
                            if !has_trimer {
                                (true, false, true)
                            } else {
                                (hit, true, false)
                            }
                        },
                    )
                    .collect();
                for (&i, (r, e, un)) in chunk.iter().zip(got) {
                    retrieved[i as usize] |= r;
                    examined += e as u64;
                    unsupported += un as u64;
                }
            }
        } else {
            let rts = &sp.rt[range.clone()];
            let spec_tags: Vec<SpectrumTags> = range
                .into_par_iter()
                .map_init(
                    || (DiscoverScratch::default(), Vec::new()),
                    |(dscratch, mz), s| {
                        let (a, b) = (sp.offsets[s], sp.offsets[s + 1]);
                        mz.clear();
                        for k in a..b {
                            if sp.positive[k] {
                                mz.push(sp.mz[k] as f64);
                            }
                        }
                        let t = tags::discover_with_scratch(
                            mz,
                            alpha,
                            p.tags.edge_tol_da,
                            p.tags.max_charge,
                            dscratch,
                        );
                        paths.fetch_add(t.paths, Ordering::Relaxed);
                        tag_records.fetch_add(t.keys.len() as u64, Ordering::Relaxed);
                        t
                    },
                )
                .collect();
            let obs = ObservedIndex::build(&spec_tags, rts);
            drop(spec_tags);
            index_keys += obs.len() as u64;
            for chunk in members[gi].chunks(RETRIEVE_CHUNK) {
                // Per member: (retrieved, examined, not expressible).
                let got: Vec<(bool, bool, bool)> = chunk
                    .par_iter()
                    .map_init(
                        || (ParsedPeptidoform::default(), Vec::<Option<u16>>::new()),
                        |(parsed, states), &i| {
                            let i = i as usize;
                            if !cands.is_parsed(i) {
                                return (false, false, false);
                            }
                            if !alpha.tokenise_into(view.pform(i), parsed, states) {
                                return (true, false, true);
                            }
                            match obs.any_states(states, view.zmax(i), alpha, cands.rt(i)) {
                                None => (true, false, true),
                                Some(hit) => (hit, true, false),
                            }
                        },
                    )
                    .collect();
                for (&i, (r, e, un)) in chunk.iter().zip(got) {
                    retrieved[i as usize] |= r;
                    examined += e as u64;
                    unsupported += un as u64;
                }
            }
        }
    }

    let mut stats = serde_json::Map::new();
    stats.insert("tag_paths".into(), paths.load(Ordering::Relaxed).into());
    stats.insert(
        "tag_records".into(),
        tag_records.load(Ordering::Relaxed).into(),
    );
    stats.insert("tag_alphabet".into(), serde_json::json!(alpha.names));
    stats.insert("tag_unsupported_candidates".into(), unsupported.into());
    stats.insert("retrieval_index_keys".into(), index_keys.into());
    stats.insert("retrieval_forms_examined".into(), examined.into());
    Retrieved { retrieved, stats }
}
