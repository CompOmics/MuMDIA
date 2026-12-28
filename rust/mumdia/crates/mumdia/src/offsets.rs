//! Row offsets of a CSR layout, 32-bit per entry, with the few high words kept apart when the
//! rows do not fit 32 bits.
//!
//! The library's per-candidate fragment offsets ([`crate::index::Library::frag_offsets`])
//! and the fragment index's per-bin posting offsets were `u32`, which capped a library at
//! 2^32 - 1 fragment rows. An imported library for an unspecific (HLA class I) digest of
//! the human proteome passes that: 4.7 billion rows on one immunopeptidomics library. A
//! library that fits keeps the plain 4-byte layout; a larger one keeps the low 32 bits of each
//! offset and the indices at which the high word steps up, of which there is one per 2^32
//! rows. The variant is fixed when the offsets are built, so the branch in [`get`] goes
//! the same way on every access. It is not free in the tightest loop, the windowed fragment
//! probe, which therefore matches the width once per peak instead
//! (`FragIndex::probe_peak_win_binned`). End to end on a library that fits, every stage
//! output was byte-identical to 32-bit offsets at an unchanged wall time and peak memory.
//!
//! [`get`]: Offsets::get

/// CSR row offsets: `offsets[i]..offsets[i + 1]` are the rows of entry `i`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Offsets {
    /// Every offset fits `u32`.
    Narrow(Vec<u32>),
    /// At least one offset does not: its low 32 bits are here, its high word is the number
    /// of `wraps` at or before its index.
    Split { lo: Vec<u32>, wraps: Vec<usize> },
}

/// [`Offsets`] appended one by one, for a caller that does not know the last one yet.
pub struct Builder {
    lo: Vec<u32>,
    wraps: Vec<usize>,
}

impl Builder {
    pub fn with_capacity(n: usize) -> Builder {
        Builder {
            lo: Vec::with_capacity(n),
            wraps: Vec::new(),
        }
    }

    /// Append `v`, which must not be below the last offset.
    #[inline]
    pub fn push(&mut self, v: u64) {
        while v >> 32 > self.wraps.len() as u64 {
            self.wraps.push(self.lo.len());
        }
        self.lo.push(v as u32);
    }

    /// Narrow when the last offset fits `u32`.
    pub fn finish(self) -> Offsets {
        let Builder { lo, wraps } = self;
        if wraps.is_empty() && narrow_allowed() {
            Offsets::Narrow(lo)
        } else {
            Offsets::Split { lo, wraps }
        }
    }
}

#[inline]
fn get_split(lo: &[u32], wraps: &[usize], i: usize) -> usize {
    let high = wraps.partition_point(|&w| w <= i) as u64;
    (high << 32 | lo[i] as u64) as usize
}

impl Default for Offsets {
    fn default() -> Self {
        Offsets::Narrow(Vec::new())
    }
}

/// Whether offsets that fit `u32` stay [`Offsets::Narrow`]: always, except inside
/// [`force_wide`] (tests only), so the split paths are exercised on fixtures far below 2^32
/// rows.
fn narrow_allowed() -> bool {
    #[cfg(test)]
    if FORCE_WIDE.with(|f| f.get()) {
        return false;
    }
    true
}

#[cfg(test)]
thread_local! {
    static FORCE_WIDE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Run `f` with every [`Offsets`] built on this thread held split, whatever its size.
#[cfg(test)]
pub fn force_wide<T>(f: impl FnOnce() -> T) -> T {
    FORCE_WIDE.with(|w| w.set(true));
    let out = f();
    FORCE_WIDE.with(|w| w.set(false));
    out
}

impl Offsets {
    /// The prefix sums of `counts` with a leading zero (`counts[0]` is ignored and must be
    /// 0, as in the loader's `counts[c + 1] += 1` layout). The sums are formed in place, so
    /// nothing is allocated beyond the counts the caller already holds and the wraps.
    pub fn from_counts(mut counts: Vec<u32>) -> Offsets {
        let mut wraps = Vec::new();
        let mut acc = 0u64;
        for (i, c) in counts.iter_mut().enumerate() {
            acc += *c as u64;
            if acc >> 32 > wraps.len() as u64 {
                wraps.push(i);
            }
            *c = acc as u32;
        }
        Builder { lo: counts, wraps }.finish()
    }

    /// Offsets given directly. They must not decrease.
    pub fn from_values(values: impl IntoIterator<Item = u64>) -> Offsets {
        let values = values.into_iter();
        let mut b = Builder::with_capacity(values.size_hint().0);
        values.for_each(|v| b.push(v));
        b.finish()
    }

    /// Offset `i`.
    #[inline]
    pub fn get(&self, i: usize) -> usize {
        match self {
            Offsets::Narrow(v) => v[i] as usize,
            Offsets::Split { lo, wraps } => get_split(lo, wraps, i),
        }
    }

    /// The rows of entry `i`.
    #[inline]
    pub fn range(&self, i: usize) -> std::ops::Range<usize> {
        self.get(i)..self.get(i + 1)
    }

    /// Number of offsets (entries + 1 for a built CSR array).
    pub fn len(&self) -> usize {
        match self {
            Offsets::Narrow(v) => v.len(),
            Offsets::Split { lo, .. } => lo.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The last offset (the row total), 0 when empty.
    pub fn last(&self) -> usize {
        if self.is_empty() {
            0
        } else {
            self.get(self.len() - 1)
        }
    }

    /// The first index whose offset is not below `target` (`partition_point(|o| o < target)`).
    pub fn partition_point(&self, target: usize) -> usize {
        match self {
            Offsets::Narrow(v) => v.partition_point(|&o| (o as usize) < target),
            Offsets::Split { lo, wraps } => {
                // The entries of `target`'s high word are one ascending run of `lo`.
                let high = (target as u64 >> 32) as usize;
                let from = match high {
                    0 => 0,
                    h => wraps.get(h - 1).copied().unwrap_or(lo.len()),
                };
                let to = wraps.get(high).copied().unwrap_or(lo.len());
                from + lo[from..to].partition_point(|&o| o < target as u32)
            }
        }
    }

    /// Every offset, in order.
    pub fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.len()).map(|i| self.get(i))
    }

    /// Whether the offsets are held split.
    pub fn is_wide(&self) -> bool {
        matches!(self, Offsets::Split { .. })
    }

    /// Heap bytes, for the memory log.
    pub fn bytes(&self) -> usize {
        match self {
            Offsets::Narrow(v) => v.capacity() * 4,
            Offsets::Split { lo, wraps } => lo.capacity() * 4 + wraps.capacity() * 8,
        }
    }

    /// A cursor per entry, starting at each entry's first row, for a scatter that fills the
    /// rows in order ([`Cursors::next`]).
    pub fn cursors(&self) -> Cursors {
        match self {
            Offsets::Narrow(v) => Cursors::Narrow(v.clone()),
            Offsets::Split { .. } => Cursors::Wide(self.iter().map(|o| o as u64).collect()),
        }
    }
}

impl PartialEq<Vec<u32>> for Offsets {
    fn eq(&self, other: &Vec<u32>) -> bool {
        self.len() == other.len()
            && other
                .iter()
                .enumerate()
                .all(|(i, &o)| self.get(i) == o as usize)
    }
}

/// Per-entry write positions of a scatter: `u64` where the [`Offsets`] are split, because an
/// entry's rows can cross a multiple of 2^32.
pub enum Cursors {
    Narrow(Vec<u32>),
    Wide(Vec<u64>),
}

impl Cursors {
    /// The next free row of entry `i`, advancing it.
    #[inline]
    pub fn next(&mut self, i: usize) -> usize {
        match self {
            Cursors::Narrow(v) => {
                let p = v[i];
                v[i] += 1;
                p as usize
            }
            Cursors::Wide(v) => {
                let p = v[i];
                v[i] += 1;
                p as usize
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_that_fit_stay_narrow_and_larger_ones_go_wide() {
        let o = Offsets::from_counts(vec![0, 1, 3, 0, 2]);
        assert!(!o.is_wide());
        assert_eq!(o, vec![0u32, 1, 4, 4, 6]);
        assert_eq!(o.range(1), 1..4);
        assert_eq!(o.last(), 6);
        assert_eq!(o.partition_point(4), 2);

        // Two entries of 3e9 rows: 6e9 does not fit u32.
        let w = Offsets::from_counts(vec![0, 3_000_000_000, 3_000_000_000]);
        assert!(w.is_wide());
        assert_eq!(w.get(2), 6_000_000_000);
        assert_eq!(w.range(1), 3_000_000_000..6_000_000_000);
        assert_eq!(w.partition_point(3_000_000_001), 2);
    }

    /// The split form reads as the `u64` offsets it was built from: empty entries at a wrap, an
    /// entry that crosses a high word, one that starts exactly on it, and a jump over a whole
    /// high word (only [`Offsets::from_values`] can see one).
    #[test]
    fn split_offsets_are_the_u64_offsets() {
        const G: u64 = 1 << 32;
        let counts = [0, u32::MAX, 0, 1, 0, 7, u32::MAX, u32::MAX, 0, 3];
        let sums: Vec<u64> = counts
            .iter()
            .scan(0u64, |acc, &c| {
                *acc += c as u64;
                Some(*acc)
            })
            .collect();
        let built = Offsets::from_counts(counts.to_vec());
        assert_eq!(built, Offsets::from_values(sums.clone()));
        let jump = vec![0, 0, G - 1, G, G, G + 5, 3 * G - 1, 3 * G, 3 * G + 9];
        let small = vec![0, 0, 4, 4, 9];
        let cases = [
            (built, sums),
            (Offsets::from_values(jump.clone()), jump),
            (
                force_wide(|| Offsets::from_values(small.clone())),
                small.clone(),
            ),
            (
                force_wide(|| Offsets::from_counts(vec![0, 0, 4, 0, 5])),
                small,
            ),
            (force_wide(|| Offsets::from_values([])), vec![]),
        ];
        for (o, want) in cases {
            assert!(o.is_wide());
            assert_eq!(o.len(), want.len());
            assert!(o.iter().map(|v| v as u64).eq(want.iter().copied()));
            assert_eq!(o.last() as u64, want.last().copied().unwrap_or(0));
            for t in want
                .iter()
                .flat_map(|&v| [v.saturating_sub(1), v, v + 1])
                .chain([0, 1, 2 * G, 9 * G])
            {
                assert_eq!(
                    o.partition_point(t as usize),
                    want.partition_point(|&v| v < t),
                    "{want:?} at {t}"
                );
            }
        }
    }

    #[test]
    fn values_and_cursors_keep_the_width() {
        assert!(!Offsets::from_values(vec![0, 5, u32::MAX as u64]).is_wide());
        let w = Offsets::from_values(vec![0, 5, u32::MAX as u64 + 1]);
        assert!(w.is_wide());
        let mut c = w.cursors();
        assert_eq!(c.next(1), 5);
        assert_eq!(c.next(1), 6);
        let mut n = Offsets::from_counts(vec![0, 2, 2]).cursors();
        assert_eq!((n.next(0), n.next(0), n.next(1)), (0, 1, 2));
    }
}
