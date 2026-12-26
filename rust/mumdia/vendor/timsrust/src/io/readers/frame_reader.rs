// MODIFIED BY MUMDIA (Apache-2.0 section 4(b)): added reusable `FrameScratch`,
// `DecodedFrame`, single-pass planar unpacking with `as_chunks`, direct
// scan-range and event visitors, upfront planar header and overflow validation,
// native empty-frame handling (`NumPeaks == 0`), and read-only frame metadata
// accessors on `FrameReader`.

use std::fmt;
use std::ops::Range;
use std::sync::Arc;

use rayon::iter::{IntoParallelIterator, ParallelIterator};
#[cfg(feature = "timscompress")]
use timscompress::reader::CompressedTdfBlobReader;

use crate::ms_data::{AcquisitionType, Frame, MSLevel, QuadrupoleSettings};

use super::{
    file_readers::{
        sql_reader::{
            frame_groups::SqlWindowGroup, frames::SqlFrame, ReadableSqlTable,
            SqlReader, SqlReaderError,
        },
        tdf_blob_reader::{TdfBlobReader, TdfBlobReaderError, TdfBlobScratch},
    },
    MetadataReader, MetadataReaderError, QuadrupoleSettingsReader,
    QuadrupoleSettingsReaderError, TimsTofPathLike,
};

const BLOCK_PEAKS: usize = 16;
const BLOCK_WORDS: usize = BLOCK_PEAKS * 2;

type PlanarSlices<'a> = (&'a [u8], &'a [u8], &'a [u8], &'a [u8]);

pub struct FrameScratch {
    blob: TdfBlobScratch,
    scan_offsets: Vec<usize>,
}

impl FrameScratch {
    pub fn new() -> Self {
        Self {
            blob: TdfBlobScratch::new(),
            scan_offsets: Vec::new(),
        }
    }
}

impl Default for FrameScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for FrameScratch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FrameScratch")
            .field("blob", &self.blob)
            .field("scan_offsets_cap", &self.scan_offsets.capacity())
            .finish()
    }
}

pub struct DecodedFrame<'a> {
    header: &'a Frame,
    scan_count: usize,
    peak_count: usize,
    scan_offsets: &'a [usize],
    planes: Option<PlanarSlices<'a>>,
}

impl<'a> DecodedFrame<'a> {
    pub fn header(&self) -> &'a Frame {
        self.header
    }

    pub fn scan_count(&self) -> usize {
        self.scan_count
    }

    pub fn peak_count(&self) -> usize {
        self.peak_count
    }

    pub fn scan_offsets(&self) -> &'a [usize] {
        self.scan_offsets
    }

    pub fn peak_count_in_scans(&self, scans: Range<usize>) -> usize {
        let start = scans.start.min(self.scan_count);
        let end = scans.end.min(self.scan_count);
        if start >= end {
            0
        } else {
            self.scan_offsets[end] - self.scan_offsets[start]
        }
    }

    pub fn visit_scan_range<F>(
        &self,
        scans: Range<usize>,
        mut on_block: F,
    ) -> Result<(), FrameReaderError>
    where
        F: FnMut(u32, &[u32], &[u32]),
    {
        let start = scans.start.min(self.scan_count);
        let end = scans.end.min(self.scan_count);
        if start >= end {
            return Ok(());
        }
        let Some((d0, d1, d2, d3)) = self.planes else {
            return Ok(());
        };
        let mut deltas = [0u32; BLOCK_PEAKS];
        let mut tofs = [0u32; BLOCK_PEAKS];
        let mut intens = [0u32; BLOCK_PEAKS];
        for s in start..end {
            let p_start = self.scan_offsets[s];
            let p_end = self.scan_offsets[s + 1];
            if p_start >= p_end {
                continue;
            }
            let w_start = 2 * p_start;
            let w_end = 2 * p_end;
            let s0 = &d0[w_start..w_end];
            let s1 = &d1[w_start..w_end];
            let s2 = &d2[w_start..w_end];
            let s3 = &d3[w_start..w_end];
            if u32::from_le_bytes([s0[0], s1[0], s2[0], s3[0]]) == 0 {
                return Err(FrameReaderError::CorruptFrame);
            }
            let mut current_sum: u64 = 0;
            let (b0, r0) = s0.as_chunks::<BLOCK_WORDS>();
            let (b1, r1) = s1.as_chunks::<BLOCK_WORDS>();
            let (b2, r2) = s2.as_chunks::<BLOCK_WORDS>();
            let (b3, r3) = s3.as_chunks::<BLOCK_WORDS>();
            for (((c0, c1), c2), c3) in b0.iter().zip(b1).zip(b2).zip(b3) {
                for k in 0..BLOCK_PEAKS {
                    let e = 2 * k;
                    let o = e + 1;
                    deltas[k] = u32::from_le_bytes([c0[e], c1[e], c2[e], c3[e]]);
                    intens[k] = u32::from_le_bytes([c0[o], c1[o], c2[o], c3[o]]);
                }
                for k in 0..BLOCK_PEAKS {
                    current_sum += deltas[k] as u64;
                    tofs[k] = (current_sum - 1) as u32;
                }
                if current_sum > u32::MAX as u64 {
                    return Err(FrameReaderError::CorruptFrame);
                }
                on_block(s as u32, &tofs, &intens);
            }
            let (t0, _) = r0.as_chunks::<2>();
            let (t1, _) = r1.as_chunks::<2>();
            let (t2, _) = r2.as_chunks::<2>();
            let (t3, _) = r3.as_chunks::<2>();
            let rem_peaks = t0.len();
            if rem_peaks > 0 {
                for (k, (((c0, c1), c2), c3)) in
                    t0.iter().zip(t1).zip(t2).zip(t3).enumerate()
                {
                    deltas[k] = u32::from_le_bytes([c0[0], c1[0], c2[0], c3[0]]);
                    intens[k] = u32::from_le_bytes([c0[1], c1[1], c2[1], c3[1]]);
                }
                for k in 0..rem_peaks {
                    current_sum += deltas[k] as u64;
                    tofs[k] = (current_sum - 1) as u32;
                }
                if current_sum > u32::MAX as u64 {
                    return Err(FrameReaderError::CorruptFrame);
                }
                on_block(s as u32, &tofs[..rem_peaks], &intens[..rem_peaks]);
            }
        }
        Ok(())
    }

    pub fn visit_events<F>(
        &self,
        mut on_event: F,
    ) -> Result<(), FrameReaderError>
    where
        F: FnMut(u32, u32, u32),
    {
        self.visit_scan_range(0..self.scan_count, |s, tofs, intens| {
            for (&t, &x) in tofs.iter().zip(intens) {
                on_event(s, t, x);
            }
        })
    }

    pub fn to_frame(&self) -> Result<Frame, FrameReaderError> {
        let mut frame = self.header.clone();
        frame.scan_offsets = self.scan_offsets.to_vec();
        frame.tof_indices = Vec::with_capacity(self.peak_count);
        frame.intensities = Vec::with_capacity(self.peak_count);
        self.visit_scan_range(0..self.scan_count, |_, tofs, intens| {
            frame.tof_indices.extend_from_slice(tofs);
            frame.intensities.extend_from_slice(intens);
        })?;
        Ok(frame)
    }
}

#[derive(Debug)]
pub struct FrameReader {
    tdf_bin_reader: TdfBlobReader,
    #[cfg(feature = "timscompress")]
    compressed_reader: CompressedTdfBlobReader,
    frames: Vec<Frame>,
    acquisition: AcquisitionType,
    offsets: Vec<usize>,
    scan_counts: Vec<usize>,
    peak_counts: Vec<u64>,
    dia_windows: Option<Vec<Arc<QuadrupoleSettings>>>,
    compression_type: u8,
    #[cfg(feature = "timscompress")]
    scan_count: usize,
}

impl FrameReader {
    pub fn new(path: impl TimsTofPathLike) -> Result<Self, FrameReaderError> {
        let compression_type =
            match MetadataReader::new(&path)?.compression_type {
                2 => 2,
                #[cfg(feature = "timscompress")]
                3 => 3,
                compression_type => {
                    return Err(FrameReaderError::CompressionTypeError(
                        compression_type,
                    ))
                },
            };

        let tdf_sql_reader = SqlReader::open(&path)?;
        let sql_frames = SqlFrame::from_sql_reader(&tdf_sql_reader)?;
        let tdf_bin_reader = TdfBlobReader::new(&path)?;
        #[cfg(feature = "timscompress")]
        let compressed_reader = CompressedTdfBlobReader::new(&path)
            .ok_or_else(|| FrameReaderError::TimscompressError)?;
        let acquisition = if sql_frames.iter().any(|x| x.msms_type == 8) {
            AcquisitionType::DDAPASEF
        } else if sql_frames.iter().any(|x| x.msms_type == 9) {
            AcquisitionType::DIAPASEF
        } else {
            AcquisitionType::Unknown
        };
        // TODO should be refactored out to quadrupole reader
        let mut window_groups = vec![0; sql_frames.len()];
        let quadrupole_settings;
        if acquisition == AcquisitionType::DIAPASEF {
            for window_group in
                SqlWindowGroup::from_sql_reader(&tdf_sql_reader)?
            {
                window_groups[window_group.frame - 1] =
                    window_group.window_group;
            }
            quadrupole_settings = QuadrupoleSettingsReader::new(&path)?;
        } else {
            quadrupole_settings = vec![];
        }
        // TODO move Arc to quad settings reader?
        let quadrupole_settings = quadrupole_settings
            .into_iter()
            .map(|x| Arc::new(x))
            .collect();
        let frames = (0..sql_frames.len())
            .into_par_iter()
            .map(|index| {
                get_frame_without_data(
                    index,
                    &sql_frames,
                    acquisition,
                    &window_groups,
                    &quadrupole_settings,
                )
            })
            .collect();
        #[cfg(feature = "timscompress")]
        let scan_count = sql_frames
            .iter()
            .map(|frame| frame.scan_count)
            .max()
            .expect("Frame table cannot be empty")
            as usize;
        let offsets = sql_frames.iter().map(|x| x.binary_offset).collect();
        let scan_counts = sql_frames
            .iter()
            .map(|x| x.scan_count as usize)
            .collect();
        let peak_counts = sql_frames.iter().map(|x| x.peak_count).collect();
        let reader = Self {
            tdf_bin_reader,
            frames,
            acquisition,
            offsets,
            scan_counts,
            peak_counts,
            dia_windows: match acquisition {
                AcquisitionType::DIAPASEF => Some(quadrupole_settings),
                _ => None,
            },
            compression_type,
            #[cfg(feature = "timscompress")]
            compressed_reader,
            #[cfg(feature = "timscompress")]
            scan_count,
        };
        Ok(reader)
    }

    // TODO make option result
    pub fn get_binary_offset(&self, index: usize) -> usize {
        self.offsets[index]
    }

    pub fn frame_header(&self, index: usize) -> Result<&Frame, FrameReaderError> {
        self.frames
            .get(index)
            .ok_or(FrameReaderError::IndexOutOfBounds)
    }

    pub fn max_scan_count(&self) -> usize {
        self.scan_counts.iter().copied().max().unwrap_or(0)
    }

    pub fn empty_frame_count(&self) -> usize {
        self.peak_counts.iter().filter(|&&n| n == 0).count()
    }

    pub fn parallel_filter<'a, F: Fn(&Frame) -> bool + Sync + Send + 'a>(
        &'a self,
        predicate: F,
    ) -> impl ParallelIterator<Item = Result<Frame, FrameReaderError>> + 'a
    {
        (0..self.len())
            .into_par_iter()
            .filter(move |x| predicate(&self.frames[*x]))
            .map(move |x| self.get(x))
    }

    pub fn filter<'a, F: Fn(&Frame) -> bool + Sync + Send + 'a>(
        &'a self,
        predicate: F,
    ) -> impl Iterator<Item = Result<Frame, FrameReaderError>> + 'a {
        (0..self.len())
            .filter(move |x| predicate(&self.frames[*x]))
            .map(move |x| self.get(x))
    }

    pub fn get_dia_windows(&self) -> Option<Vec<Arc<QuadrupoleSettings>>> {
        self.dia_windows.clone()
    }

    pub fn decode_into<'a>(
        &'a self,
        index: usize,
        scratch: &'a mut FrameScratch,
    ) -> Result<DecodedFrame<'a>, FrameReaderError> {
        if self.compression_type != 2 {
            return Err(FrameReaderError::CompressionTypeError(
                self.compression_type,
            ));
        }
        // NOTE: index is 0-based into the frames table, not Frame Id.
        let header = self
            .frames
            .get(index)
            .ok_or(FrameReaderError::IndexOutOfBounds)?;
        if self.peak_counts[index] == 0 {
            let scan_count = self.scan_counts[index];
            scratch.scan_offsets.clear();
            scratch.scan_offsets.resize(scan_count + 1, 0);
            return Ok(DecodedFrame {
                header,
                scan_count,
                peak_count: 0,
                scan_offsets: &scratch.scan_offsets,
                planes: None,
            });
        }
        let offset = self.get_binary_offset(index);
        let bytes = self
            .tdf_bin_reader
            .read_bytes_into_scratch(offset, &mut scratch.blob)?;
        let n_words = bytes.len() / 4;
        if n_words == 0 {
            return Err(FrameReaderError::CorruptFrame);
        }
        let (p0, rest) = bytes.split_at(n_words);
        let (p1, rest) = rest.split_at(n_words);
        let (p2, p3) = rest.split_at(n_words);
        let scan_count = u32::from_le_bytes([p0[0], p1[0], p2[0], p3[0]]) as usize;
        if scan_count == 0 || scan_count > n_words {
            return Err(FrameReaderError::CorruptFrame);
        }
        let rem = n_words - scan_count;
        if rem % 2 != 0 {
            return Err(FrameReaderError::CorruptFrame);
        }
        let peak_count = rem / 2;
        scratch.scan_offsets.clear();
        scratch.scan_offsets.reserve(scan_count + 1);
        let mut acc = 0usize;
        scratch.scan_offsets.push(0);
        for (((&b0, &b1), &b2), &b3) in p0[1..scan_count]
            .iter()
            .zip(&p1[1..scan_count])
            .zip(&p2[1..scan_count])
            .zip(&p3[1..scan_count])
        {
            let word = u32::from_le_bytes([b0, b1, b2, b3]);
            acc = acc
                .checked_add((word / 2) as usize)
                .ok_or(FrameReaderError::CorruptFrame)?;
            if acc > peak_count {
                return Err(FrameReaderError::CorruptFrame);
            }
            scratch.scan_offsets.push(acc);
        }
        scratch.scan_offsets.push(peak_count);
        let data_end = scan_count + 2 * peak_count;
        let d0 = &p0[scan_count..data_end];
        let d1 = &p1[scan_count..data_end];
        let d2 = &p2[scan_count..data_end];
        let d3 = &p3[scan_count..data_end];
        Ok(DecodedFrame {
            header,
            scan_count,
            peak_count,
            scan_offsets: &scratch.scan_offsets,
            planes: (peak_count > 0).then_some((d0, d1, d2, d3)),
        })
    }

    pub fn get_with_scratch(
        &self,
        index: usize,
        scratch: &mut FrameScratch,
    ) -> Result<Frame, FrameReaderError> {
        match self.compression_type {
            2 => self.decode_into(index, scratch)?.to_frame(),
            #[cfg(feature = "timscompress")]
            3 => self.get_from_compression_type_3(index),
            _ => Err(FrameReaderError::CompressionTypeError(
                self.compression_type,
            )),
        }
    }

    pub fn visit_frame_events<'a, F>(
        &'a self,
        index: usize,
        scratch: &mut FrameScratch,
        on_event: F,
    ) -> Result<&'a Frame, FrameReaderError>
    where
        F: FnMut(u32, u32, u32),
    {
        let decoded = self.decode_into(index, scratch)?;
        decoded.visit_events(on_event)?;
        self.frame_header(index)
    }

    pub fn visit_scan_range<'a, F>(
        &'a self,
        index: usize,
        scans: Range<usize>,
        scratch: &mut FrameScratch,
        on_block: F,
    ) -> Result<&'a Frame, FrameReaderError>
    where
        F: FnMut(u32, &[u32], &[u32]),
    {
        let decoded = self.decode_into(index, scratch)?;
        decoded.visit_scan_range(scans, on_block)?;
        self.frame_header(index)
    }

    pub fn get(&self, index: usize) -> Result<Frame, FrameReaderError> {
        self.get_with_scratch(index, &mut FrameScratch::new())
    }

    #[cfg(feature = "timscompress")]
    fn get_from_compression_type_3(
        &self,
        index: usize,
    ) -> Result<Frame, FrameReaderError> {
        // NOTE: get does it by 0-offsetting the vec, not by Frame index!!!
        // TODO
        let mut frame = self.get_frame_without_coordinates(index)?;
        let offset = self.get_binary_offset(index);
        let raw_frame = self
            .compressed_reader
            .get_raw_frame_data(offset, self.scan_count);
        frame.tof_indices = raw_frame.tof_indices;
        frame.intensities = raw_frame.intensities;
        frame.scan_offsets = raw_frame.scan_offsets;
        Ok(frame)
    }

    pub fn get_frame_without_coordinates(
        &self,
        index: usize,
    ) -> Result<Frame, FrameReaderError> {
        let frame = self
            .frames
            .get(index)
            .ok_or(FrameReaderError::IndexOutOfBounds)?
            .clone();
        Ok(frame)
    }

    pub fn get_all(&self) -> Vec<Result<Frame, FrameReaderError>> {
        self.parallel_filter(|_| true).collect()
    }

    pub fn get_all_ms1(&self) -> Vec<Result<Frame, FrameReaderError>> {
        self.parallel_filter(|x| x.ms_level == MSLevel::MS1)
            .collect()
    }

    pub fn get_all_ms2(&self) -> Vec<Result<Frame, FrameReaderError>> {
        self.parallel_filter(|x| x.ms_level == MSLevel::MS2)
            .collect()
    }

    pub fn get_acquisition(&self) -> AcquisitionType {
        self.acquisition
    }

    pub fn len(&self) -> usize {
        self.frames.len()
    }
}

fn get_frame_without_data(
    index: usize,
    sql_frames: &Vec<SqlFrame>,
    acquisition: AcquisitionType,
    window_groups: &Vec<u8>,
    quadrupole_settings: &Vec<Arc<QuadrupoleSettings>>,
) -> Frame {
    let mut frame: Frame = Frame::default();
    let sql_frame = &sql_frames[index];
    frame.index = sql_frame.id;
    frame.ms_level = MSLevel::read_from_msms_type(sql_frame.msms_type);
    frame.rt_in_seconds = sql_frame.rt;
    frame.acquisition_type = acquisition;
    frame.intensity_correction_factor = 1.0 / sql_frame.accumulation_time;
    if (acquisition == AcquisitionType::DIAPASEF)
        & (frame.ms_level == MSLevel::MS2)
    {
        // TODO should be refactored out to quadrupole reader
        let window_group = window_groups[index];
        frame.window_group = window_group;
        frame.quadrupole_settings =
            quadrupole_settings[window_group as usize - 1].clone();
    }
    frame
}

#[derive(Debug, thiserror::Error)]
pub enum FrameReaderError {
    #[cfg(feature = "timscompress")]
    #[error("Timscompress error")]
    TimscompressError,
    #[error("{0}")]
    TdfBlobReaderError(#[from] TdfBlobReaderError),
    #[error("{0}")]
    MetadataReaderError(#[from] MetadataReaderError),
    #[error("{0}")]
    FileNotFound(String),
    #[error("{0}")]
    SqlReaderError(#[from] SqlReaderError),
    #[error("Corrupt Frame")]
    CorruptFrame,
    #[error("{0}")]
    QuadrupoleSettingsReaderError(#[from] QuadrupoleSettingsReaderError),
    #[error("Index out of bounds")]
    IndexOutOfBounds,
    #[error("Compression type {0} not understood")]
    CompressionTypeError(u8),
}
