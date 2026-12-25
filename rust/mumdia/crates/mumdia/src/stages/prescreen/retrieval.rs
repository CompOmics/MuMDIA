//! Candidate retrieval from database-free tags, used by the tag prefilter.
//!
//! Library sequences enter here for the first time: tags were discovered from spectra alone
//! (`tags::discover`). A candidate is retrieved when one of its own trimers, in its own
//! residue states, at a fragment charge it can carry, was observed in an eligible spectrum of
//! its isolation window inside its RT bounds.
//!
//! Two implementations answer the same question and are tested for complete set agreement:
//! `eager` walks each candidate's eligible spectra; `ObservedIndex` inverts the window's tags
//! into key -> retention times once and answers each candidate by lookup.

use super::tags::{Alphabet, SpectrumTags};

/// Dense CSR offset table ceiling (`max_key < DENSE_KEY_LIMIT` -> `<= 64 MB` `dense_off`).
const DENSE_KEY_LIMIT: usize = 16_000_000;

/// A candidate's distinct tag keys at fragment charges `1..=zmax`. Trimers covering a position
/// the alphabet cannot express are skipped.
pub fn candidate_keys(states: &[Option<u16>], zmax: i32, alpha: &Alphabet) -> Vec<u32> {
    let mut v = Vec::new();
    for w in states.windows(3) {
        let (Some(a), Some(b), Some(c)) = (w[0], w[1], w[2]) else {
            continue;
        };
        let code = alpha.canonical(a, b, c);
        for z in 1..=zmax {
            v.push(alpha.key(code, z));
        }
    }
    v.sort_unstable();
    v.dedup();
    v
}

/// Eager retrieval: any key in any spectrum of `tags` (already the eligible range). The
/// reference the indexed retrieval is tested against.
#[cfg(test)]
pub fn eager(keys: &[u32], tags: &[SpectrumTags]) -> bool {
    tags.iter()
        .any(|t| keys.iter().any(|k| t.keys.binary_search(k).is_ok()))
}

/// One window's observed keys inverted into key -> ascending retention times in a flat CSR
/// layout (dense offset array below `DENSE_KEY_LIMIT`, sorted sparse keys above).
pub struct ObservedIndex {
    dense_off: Vec<u32>,
    keys: Vec<u32>,
    off: Vec<u32>,
    rts: Vec<f64>,
    n_keys: usize,
}

impl ObservedIndex {
    /// `tags[i]` belongs to the spectrum at `rt[i]`, `rt` ascending.
    pub fn build(tags: &[SpectrumTags], rt: &[f64]) -> ObservedIndex {
        let mut total = 0usize;
        let mut max_key = 0u32;
        let mut has_any = false;
        for (t, _) in tags.iter().zip(rt) {
            if let Some(&last) = t.keys.last() {
                has_any = true;
                max_key = max_key.max(last);
                total += t.keys.len();
            }
        }
        if !has_any {
            return ObservedIndex {
                dense_off: Vec::new(),
                keys: Vec::new(),
                off: Vec::new(),
                rts: Vec::new(),
                n_keys: 0,
            };
        }
        let _ = u32::try_from(total).expect("ObservedIndex postings fit in u32");
        if (max_key as usize) < DENSE_KEY_LIMIT {
            let len = max_key as usize + 1;
            let mut dense_off = vec![0u32; len + 1];
            for (t, _) in tags.iter().zip(rt) {
                // `t.keys` is ascending without repeats.
                for &k in &t.keys {
                    dense_off[k as usize + 1] += 1;
                }
            }
            let mut n_keys = 0usize;
            for i in 0..len {
                if dense_off[i + 1] > 0 {
                    n_keys += 1;
                }
                dense_off[i + 1] += dense_off[i];
            }
            let mut fill = dense_off[..len].to_vec();
            let mut rts = vec![0.0f64; total];
            for (t, &r) in tags.iter().zip(rt) {
                for &k in &t.keys {
                    let pos = fill[k as usize] as usize;
                    rts[pos] = r;
                    fill[k as usize] += 1;
                }
            }
            ObservedIndex {
                dense_off,
                keys: Vec::new(),
                off: Vec::new(),
                rts,
                n_keys,
            }
        } else {
            let mut pairs: Vec<(u32, f64)> = Vec::with_capacity(total);
            for (t, &r) in tags.iter().zip(rt) {
                for &k in &t.keys {
                    pairs.push((k, r));
                }
            }
            // Stable sort preserves ascending retention time order within each key.
            pairs.sort_by_key(|a| a.0);
            let mut keys: Vec<u32> = Vec::new();
            let mut off: Vec<u32> = vec![0];
            let mut rts: Vec<f64> = Vec::with_capacity(total);
            for (k, r) in pairs {
                if keys.last() != Some(&k) {
                    if !keys.is_empty() {
                        off.push(rts.len() as u32);
                    }
                    keys.push(k);
                }
                rts.push(r);
            }
            off.push(rts.len() as u32);
            let n_keys = keys.len();
            ObservedIndex {
                dense_off: Vec::new(),
                keys,
                off,
                rts,
                n_keys,
            }
        }
    }

    #[inline]
    fn key_rts(&self, k: u32) -> &[f64] {
        if !self.dense_off.is_empty() {
            let ku = k as usize;
            if ku + 1 >= self.dense_off.len() {
                return &[];
            }
            &self.rts[self.dense_off[ku] as usize..self.dense_off[ku + 1] as usize]
        } else {
            match self.keys.binary_search(&k) {
                Ok(i) => &self.rts[self.off[i] as usize..self.off[i + 1] as usize],
                Err(_) => &[],
            }
        }
    }

    /// Any key observed at a retention time inside `rt` (inclusive; `None` = anywhere).
    pub fn any(&self, keys: &[u32], rt: Option<(f64, f64)>) -> bool {
        keys.iter().any(|&k| {
            let r = self.key_rts(k);
            match rt {
                None => !r.is_empty(),
                Some((lo, hi)) => {
                    let i = r.partition_point(|&x| x < lo);
                    i < r.len() && r[i] <= hi
                }
            }
        })
    }

    /// Probe a candidate's tokenised residue states directly on the fly with short-circuiting.
    /// Returns `None` when the candidate has no expressible trimer (or `zmax < 1`), `Some(hit)`
    /// otherwise.
    pub fn any_states(
        &self,
        states: &[Option<u16>],
        zmax: i32,
        alpha: &Alphabet,
        rt: Option<(f64, f64)>,
    ) -> Option<bool> {
        if zmax < 1 {
            return None;
        }
        let mut has_trimer = false;
        for w in states.windows(3) {
            let (Some(a), Some(b), Some(c)) = (w[0], w[1], w[2]) else {
                continue;
            };
            has_trimer = true;
            let code = alpha.canonical(a, b, c);
            for z in 1..=zmax {
                let r = self.key_rts(alpha.key(code, z));
                let hit = match rt {
                    None => !r.is_empty(),
                    Some((lo, hi)) => {
                        let i = r.partition_point(|&x| x < lo);
                        i < r.len() && r[i] <= hi
                    }
                };
                if hit {
                    return Some(true);
                }
            }
        }
        has_trimer.then_some(false)
    }

    pub fn len(&self) -> usize {
        self.n_keys
    }

    pub fn is_empty(&self) -> bool {
        self.n_keys == 0
    }
}

#[cfg(test)]
mod tests {
    use super::super::tags::{discover, Alphabet};
    use super::*;

    fn alpha() -> Alphabet {
        Alphabet::build(
            &[(b'C', "Carbamidomethyl".into())],
            &[(b'M', "Oxidation".into())],
        )
        .unwrap()
    }

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self, m: u64) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) % m
        }
    }

    /// Random peptides, some oxidised, and random spectra with some planted b ladders.
    fn fixture(a: &Alphabet) -> (Vec<String>, Vec<SpectrumTags>, Vec<f64>) {
        let mut r = Lcg(42);
        let aa = b"ACDEFGHLMNPQSTVWYKR";
        let mut peps = Vec::new();
        for _ in 0..300 {
            let len = 7 + r.next(8) as usize;
            let mut s = String::new();
            for _ in 0..len {
                let c = aa[r.next(aa.len() as u64) as usize] as char;
                s.push(c);
                if c == 'C' {
                    s.push_str("[Carbamidomethyl]");
                }
                if c == 'M' && r.next(2) == 0 {
                    s.push_str("[Oxidation]");
                }
            }
            peps.push(s);
        }
        let mut tags = Vec::new();
        let mut rts = Vec::new();
        for k in 0..60 {
            let mut mz: Vec<f64> = (0..150)
                .map(|_| 150.0 + r.next(1_500_000) as f64 / 1000.0)
                .collect();
            let pf = &peps[(k * 5) % peps.len()];
            let st = a.tokenise(pf).unwrap();
            let mut m = 1.007_276;
            for s in st.iter().flatten() {
                m += a.masses[*s as usize];
                mz.push(m);
            }
            mz.sort_by(f64::total_cmp);
            tags.push(discover(&mz, a, 0.005, 2));
            rts.push(k as f64 * 10.0);
        }
        (peps, tags, rts)
    }

    /// Indexed retrieval returns exactly the eager candidate set.
    #[test]
    fn indexed_and_eager_retrieval_agree_completely() {
        let a = alpha();
        let (peps, tags, rts) = fixture(&a);
        let idx = ObservedIndex::build(&tags, &rts);
        let mut eager_set = Vec::new();
        let mut index_set = Vec::new();
        let windows: Vec<(f64, f64)> = (0..peps.len())
            .map(|i| ((i % 60) as f64 * 10.0 - 25.0, (i % 60) as f64 * 10.0 + 25.0))
            .collect();
        let states: Vec<Vec<Option<u16>>> = peps.iter().map(|p| a.tokenise(p).unwrap()).collect();
        for (i, s) in states.iter().enumerate() {
            let keys = candidate_keys(s, 2, &a);
            let (lo, hi) = windows[i];
            let a0 = rts.partition_point(|&r| r < lo);
            let b0 = rts.partition_point(|&r| r <= hi);
            if eager(&keys, &tags[a0..b0]) {
                eager_set.push(i);
            }
            if idx.any(&keys, Some((lo, hi))) {
                index_set.push(i);
            }
        }
        assert!(!eager_set.is_empty() && eager_set.len() < peps.len());
        assert_eq!(index_set, eager_set);
    }

    /// A modification outside the observed tag does not block retrieval: the backbone trimer
    /// in front of an oxidised M retrieves the oxidised form.
    #[test]
    fn modifications_outside_the_tag_are_allowed() {
        let a = alpha();
        let plain = a.tokenise("GASTEM[Oxidation]K").unwrap();
        let mut mz = vec![200.0];
        for s in plain[..3].iter().flatten() {
            let last = *mz.last().unwrap();
            mz.push(last + a.masses[*s as usize]);
        }
        let t = discover(&mz, &a, 0.005, 1);
        let keys = candidate_keys(&plain, 1, &a);
        assert!(eager(&keys, std::slice::from_ref(&t)));
    }

    #[test]
    fn observed_index_csr_and_bitset_agree_with_eager() {
        use super::super::tags::{discover_into_bitset, DiscoverScratch};

        let a = alpha();
        let (peps, tags, rts) = fixture(&a);
        let idx = ObservedIndex::build(&tags, &rts);
        assert!(!idx.is_empty());

        // Verify dense CSR `any_states` (bounded + unbounded) and unexpressible trimers.
        for (i, pf) in peps.iter().enumerate() {
            let st = a.tokenise(pf).unwrap();
            let keys = candidate_keys(&st, 2, &a);
            let lo = (i % 60) as f64 * 10.0 - 25.0;
            let hi = (i % 60) as f64 * 10.0 + 25.0;
            let a0 = rts.partition_point(|&r| r < lo);
            let b0 = rts.partition_point(|&r| r <= hi);
            assert_eq!(idx.any_states(&st, 2, &a, None), Some(eager(&keys, &tags)));
            assert_eq!(
                idx.any_states(&st, 2, &a, Some((lo, hi))),
                Some(eager(&keys, &tags[a0..b0]))
            );
            assert_eq!(idx.any_states(&st, 0, &a, None), None);
        }
        let no_trimer = a.tokenise("PES[Phospho]PK").unwrap();
        assert_eq!(idx.any_states(&no_trimer, 2, &a, None), None);

        // Verify sparse CSR fallback (`max_key >= DENSE_KEY_LIMIT`).
        let high = DENSE_KEY_LIMIT as u32 + 5;
        let sparse_tags = vec![
            SpectrumTags {
                keys: vec![3, high],
                paths: 2,
            },
            SpectrumTags {
                keys: vec![3, high + 10],
                paths: 2,
            },
        ];
        let sparse_rts = vec![10.0, 50.0];
        let sparse = ObservedIndex::build(&sparse_tags, &sparse_rts);
        assert_eq!(sparse.len(), 3);
        assert!(sparse.any(&[high], Some((5.0, 15.0))));
        assert!(!sparse.any(&[high], Some((20.0, 60.0))));
        assert!(sparse.any(&[high + 10], Some((45.0, 55.0))));
        assert!(!sparse.any(&[high + 1], None));

        // Verify bitset popcount matches `ObservedIndex::len()` and membership agrees with `eager`.
        let mut r = Lcg(99);
        let na = a.n() as usize;
        let n3 = na * na * na;
        let total_keys = n3 * 2;
        let mut bits = vec![0u64; total_keys.div_ceil(64)];
        let mut dscratch = DiscoverScratch::default();
        let mut stags = Vec::new();
        for k in 0..25 {
            let mut mz: Vec<f64> = (0..80)
                .map(|_| 150.0 + r.next(1_500_000) as f64 / 1000.0)
                .collect();
            let pf = &peps[(k * 7) % peps.len()];
            let st = a.tokenise(pf).unwrap();
            let mut m = 1.007_276;
            for s in st.iter().flatten() {
                m += a.masses[*s as usize];
                mz.push(m);
            }
            mz.sort_by(f64::total_cmp);
            let t = discover(&mz, &a, 0.005, 2);
            let (bp, br) = discover_into_bitset(&mz, &a, 0.005, 2, &mut dscratch, &mut bits);
            assert_eq!((bp, br), (t.paths, t.keys.len() as u64));
            stags.push(t);
        }
        let srts: Vec<f64> = (0..stags.len()).map(|i| i as f64 * 10.0).collect();
        let obs = ObservedIndex::build(&stags, &srts);
        let pop: usize = bits.iter().map(|w| w.count_ones() as usize).sum();
        assert_eq!(pop, obs.len());
        for pf in &peps {
            let st = a.tokenise(pf).unwrap();
            let keys = candidate_keys(&st, 2, &a);
            let bit_hit = keys
                .iter()
                .any(|&k| (bits[k as usize >> 6] >> (k & 63)) & 1 != 0);
            assert_eq!(bit_hit, eager(&keys, &stags));
        }

        // Empty window.
        let empty = ObservedIndex::build(&[], &[]);
        assert!(empty.is_empty());
        assert!(!empty.any(&[0], None));
    }
}
