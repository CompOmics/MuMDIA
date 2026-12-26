//! blake3 content hashing (docs/03_io_layer.md): every artifact records a
//! content hash; config is hashed to invalidate downstream artifacts.

use std::io::{Read, Write};
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result};

/// Chunk size read per iteration when hashing a file: 4 MiB, a power of two so
/// `blake3::Hasher::update_rayon` stays aligned on full Merkle subtrees and has ample
/// 1 KiB chunks to fan out across worker threads without allocating a huge buffer.
const HASH_CHUNK_BYTES: usize = 4 << 20;

/// Minimum contiguous slice length where Rayon-parallel BLAKE3 beats single-threaded SIMD
/// (blake3's documented x86_64 rule of thumb is 128 KiB).
const RAYON_HASH_THRESHOLD: usize = 128 << 10;

/// Fill `buf` completely, returning fewer than `buf.len()` bytes only on EOF.
/// Retries `Interrupted` and coalesces short OS reads so `update_rayon` receives full
/// power-of-2 chunks until the final tail.
fn read_full(reader: &mut impl Read, buf: &mut [u8]) -> std::io::Result<usize> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match reader.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(filled)
}

/// Feed `chunk` into `hasher`, using `update_rayon` above [`RAYON_HASH_THRESHOLD`].
///
/// Plain OS threads (such as `prestage`'s `mumdia-input-hash`) dispatch onto the crate's
/// dedicated `CodecPool` via `codec::claim`, NEVER onto the global rayon pool: global rayon
/// workers may simultaneously wait on that OS thread via `HashProgress::wait_for`, which
/// would deadlock if `rayon_core::join` blocked waiting on the global pool (notably at
/// `--threads 1`). Threads already inside a rayon pool call `update_rayon` directly on their
/// own pool via work-stealing. When the codec pool is absent (`--threads 1` /
/// `MUMDIA_PARQUET_THREADS=1`) or saturated, this falls back to single-threaded SIMD
/// `update`.
fn update_chunk(hasher: &mut blake3::Hasher, chunk: &[u8]) {
    if chunk.len() < RAYON_HASH_THRESHOLD {
        hasher.update(chunk);
        return;
    }
    if rayon::current_thread_index().is_some() {
        hasher.update_rayon(chunk);
        return;
    }
    let pool = crate::codec::codec_pool();
    match crate::codec::claim(&pool) {
        Some(turn) => turn.install(|| {
            hasher.update_rayon(chunk);
        }),
        None => {
            hasher.update(chunk);
        }
    };
}

fn blake3_file_inner(path: &str, cancel: Option<&AtomicBool>) -> Result<Option<String>> {
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Ok(None);
    }
    let mut f = std::fs::File::open(path).with_context(|| format!("hashing {path}"))?;
    let buf_len = match f.metadata() {
        Ok(m) if m.is_file() => usize::try_from(m.len())
            .unwrap_or(HASH_CHUNK_BYTES)
            .clamp(4096, HASH_CHUNK_BYTES),
        _ => HASH_CHUNK_BYTES,
    };
    let mut buf = vec![0u8; buf_len];
    let mut hasher = blake3::Hasher::new();
    loop {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Ok(None);
        }
        let n = read_full(&mut f, &mut buf).with_context(|| format!("hashing {path}"))?;
        if n == 0 {
            break;
        }
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Ok(None);
        }
        update_chunk(&mut hasher, &buf[..n]);
    }
    Ok(Some(hasher.finalize().to_hex().to_string()))
}

/// blake3 hash of a file's bytes, hex-encoded.
///
/// Reads in power-of-2 chunks up to 4 MiB and hashes chunks >= 128 KiB in parallel via
/// `blake3::Hasher::update_rayon` (on the dedicated codec pool from plain OS threads, or
/// on the current rayon pool from rayon workers), with zero `unsafe` and no memory mapping.
///
/// This always reads the file. It is deliberately not memoised: `features` uses it in its
/// tests as an independent integrity check of a published artifact, and a cache keyed on
/// the path would answer that check from the writer's own claim. A writer that hashes its
/// bytes as it writes them ([`HashingWrite`], `TableWriter::with_content_hash` and the
/// other `*_hashed` writers in `table.rs`) removes the read-back instead.
pub fn blake3_file(path: &str) -> Result<String> {
    Ok(blake3_file_inner(path, None)?.expect("uncancellable hash never cancels"))
}

/// Like [`blake3_file`], checking `cancel` before open and around every read/hash chunk;
/// returns `Ok(None)` if `cancel` is observed true before completion.
pub fn blake3_file_cancellable(path: &str, cancel: &AtomicBool) -> Result<Option<String>> {
    blake3_file_inner(path, Some(cancel))
}

/// blake3 hash of a string (used for config hashing).
pub fn blake3_str(s: &str) -> String {
    blake3::hash(s.as_bytes()).to_hex().to_string()
}

/// A writer that forwards every byte to `inner` and, when asked to, feeds the same bytes to
/// a blake3 hasher on the way.
///
/// Every artifact used to be hashed by reading it back after it was published
/// ([`blake3_file`]), so each byte crossed the disk or the page cache twice. The parquet
/// writers in this crate only ever append to their sink (they never seek), so the bytes a
/// sink sees, in order, are exactly the bytes of the finished file, and the digest of the
/// stream is the digest of the file. [`HashingWrite::finish`] returns it.
///
/// Only the bytes `inner` accepted are hashed (`write` may be partial), so a short write
/// cannot desynchronise the digest from the file. With hashing off this is a plain
/// pass-through that costs one branch per call.
///
/// [`HashingWrite::write`] intentionally uses single-threaded SIMD `blake3::Hasher::update`
/// rather than dispatching onto `CodecPool`, so 1 MiB `Sink` flushes never contend with
/// in-flight Parquet column encoding on `CodecPool`.
pub struct HashingWrite<W: Write> {
    inner: W,
    hasher: Option<blake3::Hasher>,
}

impl<W: Write> HashingWrite<W> {
    /// Wrap `inner`; `hash` turns the digest on.
    pub fn new(inner: W, hash: bool) -> HashingWrite<W> {
        HashingWrite {
            inner,
            hasher: hash.then(blake3::Hasher::new),
        }
    }

    /// The inner writer and the hex digest of every byte it accepted, or `None` when the
    /// digest was not asked for. The caller flushes any buffer in front of this first.
    pub fn finish(self) -> (W, Option<String>) {
        let digest = self.hasher.map(|h| h.finalize().to_hex().to_string());
        (self.inner, digest)
    }
}

impl<W: Write> Write for HashingWrite<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        if let Some(h) = self.hasher.as_mut() {
            h.update(&buf[..n]);
        }
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sink that accepts at most `cap` bytes per call, to exercise partial writes.
    struct Trickle {
        out: Vec<u8>,
        cap: usize,
    }

    impl Write for Trickle {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            let n = buf.len().min(self.cap);
            self.out.extend_from_slice(&buf[..n]);
            Ok(n)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn the_streamed_digest_is_the_digest_of_the_bytes_accepted() {
        let data: Vec<u8> = (0..300_000u32).map(|i| (i * 31 % 251) as u8).collect();
        let mut w = HashingWrite::new(
            Trickle {
                out: Vec::new(),
                cap: 7_777,
            },
            true,
        );
        // write_all loops over the partial writes; every accepted byte is hashed once.
        w.write_all(&data[..123]).unwrap();
        w.write_all(&data[123..]).unwrap();
        let (sink, digest) = w.finish();
        assert_eq!(sink.out, data);
        assert_eq!(digest.unwrap(), blake3::hash(&data).to_hex().to_string());

        // A single contiguous write >= RAYON_HASH_THRESHOLD exercises inline SIMD
        // `Hasher::update` in `HashingWrite::write`.
        let mut par = HashingWrite::new(Vec::new(), true);
        par.write_all(&data).unwrap();
        let (par_bytes, par_digest) = par.finish();
        assert_eq!(par_bytes, data);
        assert_eq!(
            par_digest.unwrap(),
            blake3::hash(&data).to_hex().to_string()
        );

        let mut off = HashingWrite::new(Vec::new(), false);
        off.write_all(&data).unwrap();
        let (bytes, none) = off.finish();
        assert_eq!(bytes, data);
        assert!(none.is_none());

        let empty = HashingWrite::new(Vec::new(), true);
        assert_eq!(
            empty.finish().1.unwrap(),
            blake3::hash(b"").to_hex().to_string()
        );
    }

    #[test]
    fn blake3_file_matches_reference_across_chunk_and_threshold_boundaries() {
        let dir = std::env::temp_dir().join(format!("mumdia_hash_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let max_len = 2 * HASH_CHUNK_BYTES + 7;
        let full: Vec<u8> = (0..max_len)
            .map(|i| ((i.wrapping_mul(131)) % 251) as u8)
            .collect();
        let sizes = [
            0usize,
            17,
            RAYON_HASH_THRESHOLD - 1,
            RAYON_HASH_THRESHOLD,
            RAYON_HASH_THRESHOLD + 1,
            HASH_CHUNK_BYTES - 1,
            HASH_CHUNK_BYTES,
            HASH_CHUNK_BYTES + 12_345,
            max_len,
        ];
        let p = dir.join("chunk_test.bin");
        let ps = p.to_str().unwrap();
        for n in sizes {
            let data = &full[..n];
            std::fs::write(&p, data).unwrap();
            let expected = blake3::hash(data).to_hex().to_string();
            assert_eq!(blake3_file(ps).unwrap(), expected, "size={n}");
            if n == HASH_CHUNK_BYTES + 12_345 {
                // Exercise the `rayon::current_thread_index().is_some()` branch of `update_chunk`.
                let (a, b) = rayon::join(|| blake3_file(ps), || blake3_file(ps));
                assert_eq!(a.unwrap(), expected);
                assert_eq!(b.unwrap(), expected);
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn blake3_file_cancellable_respects_cancel_flag() {
        let dir = std::env::temp_dir().join(format!("mumdia_hash_cancel_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let missing = dir.join("does_not_exist.bin");
        let existing = dir.join("exists.bin");
        let data = vec![42u8; RAYON_HASH_THRESHOLD + 123];
        std::fs::write(&existing, &data).unwrap();
        let expected = blake3::hash(&data).to_hex().to_string();

        let cancelled = AtomicBool::new(true);
        assert!(
            blake3_file_cancellable(missing.to_str().unwrap(), &cancelled)
                .unwrap()
                .is_none()
        );
        assert!(
            blake3_file_cancellable(existing.to_str().unwrap(), &cancelled)
                .unwrap()
                .is_none()
        );

        let active = AtomicBool::new(false);
        assert_eq!(
            blake3_file_cancellable(existing.to_str().unwrap(), &active)
                .unwrap()
                .as_deref(),
            Some(expected.as_str())
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn hashing_write_hashes_large_writes_inline_without_touching_codec_pool() {
        let dir = std::env::temp_dir().join(format!("mumdia_hash_inline_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let one_mib = 1usize << 20;
        let five_mib = 5usize << 20;
        let data: Vec<u8> = (0..five_mib)
            .map(|i| (i.wrapping_mul(73) % 251) as u8)
            .collect();
        let expected_1 = blake3::hash(&data[..one_mib]).to_hex().to_string();
        let expected_5 = blake3::hash(&data).to_hex().to_string();

        let pool = Some(crate::codec::CodecPool::new(2).unwrap());
        // Hold every codec-pool slot on the plain thread while hashing 1 MiB and 5 MiB.
        let c1 = crate::codec::claim(&pool).expect("slot 1");
        let c2 = crate::codec::claim(&pool).expect("slot 2");
        assert!(crate::codec::claim(&pool).is_none());

        for (slice, expected) in [(&data[..one_mib], &expected_1), (&data[..], &expected_5)] {
            let mut w = HashingWrite::new(Vec::new(), true);
            w.write_all(slice).unwrap();
            let (bytes, digest) = w.finish();
            assert_eq!(bytes.len(), slice.len());
            assert_eq!(digest.as_deref(), Some(expected.as_str()));
        }
        drop((c1, c2));

        // Hashing inside a CodecPool worker also succeeds inline without re-entering the pool.
        let p = pool.as_ref().unwrap();
        let (d1, d5) = p.pool.install(|| {
            assert!(crate::codec::in_codec_pool());
            assert!(crate::codec::claim(&pool).is_none());
            let mut w1 = HashingWrite::new(Vec::new(), true);
            w1.write_all(&data[..one_mib]).unwrap();
            let mut w5 = HashingWrite::new(Vec::new(), true);
            w5.write_all(&data).unwrap();
            (w1.finish().1.unwrap(), w5.finish().1.unwrap())
        });
        assert_eq!(d1, expected_1);
        assert_eq!(d5, expected_5);

        let file_path = dir.join("five_mib.bin");
        let mut fw = HashingWrite::new(std::fs::File::create(&file_path).unwrap(), true);
        fw.write_all(&data).unwrap();
        let (file, file_digest) = fw.finish();
        drop(file);
        assert_eq!(file_digest.as_deref(), Some(expected_5.as_str()));
        assert_eq!(
            blake3_file(file_path.to_str().unwrap()).unwrap(),
            expected_5
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
