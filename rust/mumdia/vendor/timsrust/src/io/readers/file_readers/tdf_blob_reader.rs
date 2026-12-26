// MODIFIED BY MUMDIA (Apache-2.0 section 4(b)): replaced whole-file unsafe
// `memmap2::Mmap::map(&file)` in `TdfBinFileReader` with safe positional
// `std::fs::File` reads (`read_exact_at` on Unix, `seek_read` loop on Windows)
// reading only the exact compressed blob range for each `get(offset)` call.
// Additional MuMDIA modification (Apache-2.0 section 4(b)): added reusable
// `TdfBlobScratch` with single-syscall probe reads for <=64 KiB frames and a
// single `zstd::zstd_safe::DCtx<'static>` serving both single-shot and
// streaming decompression without per-frame allocations.
// See `vendor/timsrust/Cargo.toml` for the full list of MuMDIA modifications.

mod tdf_blobs;

use std::fmt;
use std::fs::File;
use std::io;
pub use tdf_blobs::*;
use zstd::zstd_safe::{
    find_frame_compressed_size, get_frame_content_size, DCtx, InBuffer,
    OutBuffer, ResetDirective,
};

use crate::readers::{TimsTofFileType, TimsTofPathError, TimsTofPathLike};

const U32_SIZE: usize = std::mem::size_of::<u32>();
const HEADER_SIZE: usize = 2;
const HEADER_BYTES: usize = HEADER_SIZE * U32_SIZE;
const PROBE_BYTES: usize = 64 * 1024;
const MAX_SINGLE_SHOT_DECOMPRESS: usize = 64 * 1024 * 1024;

pub(crate) struct TdfBlobScratch {
    dctx: DCtx<'static>,
    compressed: Vec<u8>,
    decompressed: Vec<u8>,
}

impl TdfBlobScratch {
    pub(crate) fn new() -> Self {
        Self {
            dctx: DCtx::create(),
            compressed: Vec::new(),
            decompressed: Vec::new(),
        }
    }
}

impl Default for TdfBlobScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for TdfBlobScratch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TdfBlobScratch")
            .field("compressed_cap", &self.compressed.capacity())
            .field("decompressed_cap", &self.decompressed.capacity())
            .finish()
    }
}

fn total_decompressed_size(mut data: &[u8]) -> Option<u64> {
    let mut total = 0u64;
    while !data.is_empty() {
        let frame_len = find_frame_compressed_size(data).ok()?;
        let content = get_frame_content_size(data).ok()??;
        total = total.checked_add(content)?;
        data = data.get(frame_len..)?;
    }
    Some(total)
}

fn decompress_stream_into(
    dctx: &mut DCtx<'static>,
    compressed: &[u8],
    decompressed: &mut Vec<u8>,
) -> Result<(), TdfBlobReaderError> {
    dctx.reset(ResetDirective::SessionOnly)
        .map_err(|_| TdfBlobReaderError::Decompression)?;
    decompressed.clear();
    let out_chunk = DCtx::<'static>::out_size().max(128 * 1024);
    let mut input = InBuffer::around(compressed);
    loop {
        let cur_len = decompressed.len();
        if decompressed.capacity() == cur_len {
            let grow = cur_len.max(out_chunk);
            if decompressed.try_reserve(grow).is_err() {
                let _ = dctx.reset(ResetDirective::SessionOnly);
                return Err(TdfBlobReaderError::Decompression);
            }
        }
        let in_before = input.pos();
        let mut output = OutBuffer::around_pos(decompressed, cur_len);
        let hint = match dctx.decompress_stream(&mut output, &mut input) {
            Ok(hint) => hint,
            Err(_) => {
                let _ = dctx.reset(ResetDirective::SessionOnly);
                return Err(TdfBlobReaderError::Decompression);
            },
        };
        let in_after = input.pos();
        let out_after = output.pos();
        drop(output);
        if hint == 0 {
            if in_after == compressed.len() {
                return Ok(());
            }
            if dctx.reset(ResetDirective::SessionOnly).is_err() {
                return Err(TdfBlobReaderError::Decompression);
            }
        } else if in_after == in_before && out_after == cur_len {
            let _ = dctx.reset(ResetDirective::SessionOnly);
            return Err(TdfBlobReaderError::Decompression);
        }
    }
}

#[derive(Debug)]
pub struct TdfBlobReader {
    bin_file_reader: TdfBinFileReader,
}

impl TdfBlobReader {
    pub fn new(path: impl TimsTofPathLike) -> Result<Self, TdfBlobReaderError> {
        let bin_file_reader = TdfBinFileReader::new(path)?;
        let reader = Self { bin_file_reader };
        Ok(reader)
    }

    pub fn get(&self, offset: usize) -> Result<TdfBlob, TdfBlobReaderError> {
        let mut scratch = TdfBlobScratch::new();
        self.read_bytes_into_scratch(offset, &mut scratch)?;
        let blob = TdfBlob::new(scratch.decompressed)?;
        Ok(blob)
    }

    pub(crate) fn read_bytes_into_scratch<'a>(
        &self,
        offset: usize,
        scratch: &'a mut TdfBlobScratch,
    ) -> Result<&'a [u8], TdfBlobReaderError> {
        let byte_count = self
            .bin_file_reader
            .read_compressed_into(offset, &mut scratch.compressed)?;
        let compressed = &scratch.compressed[HEADER_BYTES..byte_count];
        if compressed.is_empty() {
            return Err(TdfBlobReaderError::Decompression);
        }
        let single_shot_len = total_decompressed_size(compressed)
            .filter(|&n| n <= MAX_SINGLE_SHOT_DECOMPRESS as u64);
        if let Some(exact) = single_shot_len {
            let exact = usize::try_from(exact)
                .map_err(|_| TdfBlobReaderError::Decompression)?;
            scratch.decompressed.clear();
            scratch
                .decompressed
                .try_reserve(exact)
                .map_err(|_| TdfBlobReaderError::Decompression)?;
            scratch
                .dctx
                .decompress(&mut scratch.decompressed, compressed)
                .map_err(|_| TdfBlobReaderError::Decompression)?;
        } else {
            decompress_stream_into(
                &mut scratch.dctx,
                compressed,
                &mut scratch.decompressed,
            )?;
        }
        TdfBlob::validate_len(scratch.decompressed.len())?;
        Ok(&scratch.decompressed)
    }
}

#[derive(Debug)]
struct TdfBinFileReader {
    file: File,
    file_len: u64,
    global_file_offset: usize,
}

impl TdfBinFileReader {
    // TODO parse compression1
    fn new(path: impl TimsTofPathLike) -> Result<Self, TdfBlobReaderError> {
        let path = path.to_timstof_path()?;
        let bin_path = match path.file_type() {
            #[cfg(feature = "tdf")]
            TimsTofFileType::TDF => path.tdf_bin()?,
            #[cfg(feature = "minitdf")]
            TimsTofFileType::MiniTDF => path.ms2_bin()?,
        };
        let file = File::open(bin_path)?;
        let file_len = file.metadata()?.len();
        let reader = Self {
            file,
            file_len,
            global_file_offset: 0,
        };
        Ok(reader)
    }

    fn read_compressed_into(
        &self,
        offset: usize,
        buf: &mut Vec<u8>,
    ) -> Result<usize, TdfBlobReaderError> {
        let offset = self
            .global_file_offset
            .checked_add(offset)
            .ok_or(TdfBlobReaderError::InvalidOffset(offset))?;
        let start = u64::try_from(offset)
            .map_err(|_| TdfBlobReaderError::InvalidOffset(offset))?;
        let Some(avail) = self.file_len.checked_sub(start) else {
            return Err(TdfBlobReaderError::InvalidOffset(offset));
        };
        if avail < U32_SIZE as u64 {
            return Err(TdfBlobReaderError::InvalidOffset(offset));
        }
        let probe_len = avail.min(PROBE_BYTES as u64) as usize;
        if buf.len() < probe_len {
            buf.resize(probe_len, 0);
        }
        match read_exact_at(&self.file, &mut buf[..probe_len], start) {
            Ok(()) => {},
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => {
                return Err(TdfBlobReaderError::CorruptData);
            },
            Err(e) => return Err(TdfBlobReaderError::IO(e)),
        }
        let byte_count =
            u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
        if byte_count.checked_sub(HEADER_BYTES).is_none() {
            return Err(TdfBlobReaderError::CorruptData);
        }
        let Ok(byte_count_u64) = u64::try_from(byte_count) else {
            return Err(TdfBlobReaderError::CorruptData);
        };
        if byte_count_u64 > avail {
            return Err(TdfBlobReaderError::CorruptData);
        }
        if byte_count > probe_len {
            if buf.len() < byte_count {
                buf.resize(byte_count, 0);
            }
            let tail_start = start
                .checked_add(probe_len as u64)
                .ok_or(TdfBlobReaderError::CorruptData)?;
            match read_exact_at(
                &self.file,
                &mut buf[probe_len..byte_count],
                tail_start,
            ) {
                Ok(()) => {},
                Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => {
                    return Err(TdfBlobReaderError::CorruptData);
                },
                Err(e) => return Err(TdfBlobReaderError::IO(e)),
            }
        }
        Ok(byte_count)
    }
}

#[cfg(unix)]
fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(buf, offset)
}

#[cfg(windows)]
fn read_exact_at(
    file: &File,
    buf: &mut [u8],
    mut offset: u64,
) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    let mut read = 0usize;
    while read < buf.len() {
        match file.seek_read(&mut buf[read..], offset) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "failed to fill whole buffer",
                ));
            },
            Ok(n) => {
                read += n;
                offset = offset.checked_add(n as u64).ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "read offset overflow",
                    )
                })?;
            },
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => {},
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(not(any(unix, windows)))]
fn read_exact_at(
    _file: &File,
    _buf: &mut [u8],
    _offset: u64,
) -> io::Result<()> {
    compile_error!(
        "TdfBinFileReader requires unix or windows positional file I/O"
    );
}

#[cfg(feature = "minitdf")]
#[derive(Debug)]
pub struct IndexedTdfBlobReader {
    blob_reader: TdfBlobReader,
    binary_offsets: Vec<usize>,
}

#[cfg(feature = "minitdf")]
impl IndexedTdfBlobReader {
    pub fn new(
        path: impl TimsTofPathLike,
        binary_offsets: Vec<usize>,
    ) -> Result<Self, IndexedTdfBlobReaderError> {
        let blob_reader = TdfBlobReader::new(path)?;
        let reader = Self {
            binary_offsets,
            blob_reader: blob_reader,
        };
        Ok(reader)
    }

    pub fn get(
        &self,
        index: usize,
    ) -> Result<TdfBlob, IndexedTdfBlobReaderError> {
        let offset = *self
            .binary_offsets
            .get(index)
            .ok_or(IndexedTdfBlobReaderError::InvalidIndex(index))?;
        let blob = self.blob_reader.get(offset)?;
        Ok(blob)
    }
}

#[derive(Debug, thiserror::Error)]
pub enum TdfBlobReaderError {
    #[error("{0}")]
    IO(#[from] io::Error),
    #[error("{0}")]
    TdfBlob(#[from] TdfBlobError),
    #[error("Data is corrupt")]
    CorruptData,
    #[error("Decompression fails")]
    Decompression,
    #[error("Invalid offset {0}")]
    InvalidOffset(usize),
    #[error("{0}")]
    TimsTofPathError(#[from] TimsTofPathError),
    #[error("No binary file found")]
    NoBinary,
}

#[derive(Debug, thiserror::Error)]
pub enum IndexedTdfBlobReaderError {
    #[error("{0}")]
    TdfBlobReaderError(#[from] TdfBlobReaderError),
    #[cfg(feature = "minitdf")]
    #[error("Invalid index {0}")]
    InvalidIndex(usize),
}
