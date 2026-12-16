use std::fs::{self, File};
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrdering};

use image::ImageReader;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::{AnomaError, Result};
use crate::fs_atomic::save_png_atomic;
use crate::image_engine::{DecodedImage, GridRect};

/// Compact 8-bit grayscale mask (`1 byte/pixel`, zero row-alignment padding) supporting arbitrary image dimensions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrayMask {
    pub width: u64,
    pub height: u64,
    pub data: Vec<u8>,
}

impl GrayMask {
    pub fn new_zeroed(width: u64, height: u64) -> Result<Self> {
        let total = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| AnomaError::Image("掩膜尺寸超出寻址上限".to_string()))?;
        Ok(Self {
            width,
            height,
            data: vec![0u8; total],
        })
    }

    pub fn decode_from_path(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        let mut reader = ImageReader::new(BufReader::new(file))
            .with_guessed_format()
            .map_err(|e| AnomaError::Image(e.to_string()))?;
        reader.no_limits();
        let dyn_img = reader
            .decode()
            .map_err(|e| AnomaError::Image(format!("无法解码工程掩膜：{} ({e})", path.display())))?;
        let width = dyn_img.width() as u64;
        let height = dyn_img.height() as u64;
        let luma = dyn_img.into_luma8().into_raw();
        Ok(Self {
            width,
            height,
            data: luma,
        })
    }

    pub fn save_png(&self, path: &Path, embed_export_marker: bool) -> Result<()> {
        let w32 = u32::try_from(self.width)
            .map_err(|_| AnomaError::Image("掩膜宽度超出 PNG 规范上限".to_string()))?;
        let h32 = u32::try_from(self.height)
            .map_err(|_| AnomaError::Image("掩膜高度超出 PNG 规范上限".to_string()))?;
        save_png_atomic(
            path,
            w32,
            h32,
            png::ColorType::Grayscale,
            &self.data,
            embed_export_marker,
        )
    }

    pub fn clear(&mut self) {
        self.data.fill(0);
    }

    /// Fill a review grid cell using AnomaSlice's inclusive endpoint convention
    /// (`QRect(x, y, width + 1, height + 1)` clipped to mask bounds, matching `SliceCanvas::fill_rect`).
    pub fn fill_rect_inclusive(&mut self, rect: GridRect, value: u8) {
        if rect.x >= self.width || rect.y >= self.height {
            return;
        }
        let end_x = rect.x.saturating_add(rect.width).saturating_add(1).min(self.width);
        let end_y = rect.y.saturating_add(rect.height).saturating_add(1).min(self.height);
        let stride = self.width as usize;
        let sx = rect.x as usize;
        let ex = end_x as usize;
        for row in (rect.y as usize)..(end_y as usize) {
            let off = row * stride;
            self.data[off + sx..off + ex].fill(value);
        }
    }

    /// Count nonzero pixels in `rect` (or the entire mask when `None`) using 64-bit counters.
    pub fn count_marked_pixels(&self, rect: Option<GridRect>) -> u64 {
        let r = rect.unwrap_or(GridRect {
            x: 0,
            y: 0,
            width: self.width,
            height: self.height,
        });
        if r.x >= self.width || r.y >= self.height || r.width == 0 || r.height == 0 {
            return 0;
        }
        let w = r.width.min(self.width - r.x) as usize;
        let h = r.height.min(self.height - r.y) as usize;
        let stride = self.width as usize;
        let sx = r.x as usize;
        let mut total = 0u64;
        for row in (r.y as usize)..((r.y as usize) + h) {
            let slice = &self.data[row * stride + sx..row * stride + sx + w];
            total += slice.iter().filter(|&&b| b != 0).count() as u64;
        }
        total
    }

    pub fn crop_gray(&self, x: u64, y: u64, w: u64, h: u64) -> Result<(u32, u32, Vec<u8>)> {
        if x >= self.width || y >= self.height || w == 0 || h == 0 {
            return Err(AnomaError::validation("掩膜裁剪范围超出边界。"));
        }
        let cw = w.min(self.width - x);
        let ch = h.min(self.height - y);
        let w32 = u32::try_from(cw).map_err(|_| AnomaError::Image("裁剪宽度过大".to_string()))?;
        let h32 = u32::try_from(ch).map_err(|_| AnomaError::Image("裁剪高度过大".to_string()))?;
        let mut out = vec![0u8; (cw as usize) * (ch as usize)];
        let stride = self.width as usize;
        for row in 0..(ch as usize) {
            let src = ((y as usize) + row) * stride + (x as usize);
            let dst = row * (cw as usize);
            out[dst..dst + (cw as usize)].copy_from_slice(&self.data[src..src + (cw as usize)]);
        }
        Ok((w32, h32, out))
    }

    /// Build a 64-bit 2D Summed-Area Table (Integral Image) so overlapping sliding-window patch
    /// queries run in `O(1)` time regardless of patch size (even for 2048x2048 patches on 16K images).
    pub fn build_integral(&self) -> IntegralMask {
        let cols = (self.width as usize) + 1;
        let rows = (self.height as usize) + 1;
        let mut sat = vec![0u64; cols * rows];
        let src_stride = self.width as usize;

        for y in 0..(self.height as usize) {
            let mut row_sum = 0u64;
            let src_off = y * src_stride;
            let prev_sat_off = y * cols;
            let cur_sat_off = (y + 1) * cols;
            for x in 0..(self.width as usize) {
                if self.data[src_off + x] != 0 {
                    row_sum += 1;
                }
                sat[cur_sat_off + x + 1] = sat[prev_sat_off + x + 1] + row_sum;
            }
        }

        IntegralMask {
            width: self.width,
            height: self.height,
            cols,
            sat,
        }
    }
}

pub struct IntegralMask {
    width: u64,
    height: u64,
    cols: usize,
    sat: Vec<u64>,
}

impl IntegralMask {
    #[inline]
    pub fn count_rect(&self, x: u64, y: u64, w: u64, h: u64) -> u64 {
        if x >= self.width || y >= self.height || w == 0 || h == 0 {
            return 0;
        }
        let x0 = x as usize;
        let y0 = y as usize;
        let x1 = (x + w).min(self.width) as usize;
        let y1 = (y + h).min(self.height) as usize;
        let a = self.sat[y0 * self.cols + x0];
        let b = self.sat[y0 * self.cols + x1];
        let c = self.sat[y1 * self.cols + x0];
        let d = self.sat[y1 * self.cols + x1];
        (d + a) - (b + c)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SliceParams {
    pub patch_w: u64,
    pub patch_h: u64,
    pub stride: u64,
    pub threshold: f64,
    pub normal_dir: PathBuf,
    pub abnormal_dir: PathBuf,
    pub save_mask: bool,
    pub mask_dir: Option<PathBuf>,
    pub base_name: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SliceResult {
    pub normal_paths: Vec<PathBuf>,
    pub abnormal_paths: Vec<PathBuf>,
}

/// Multi-core parallel patch slicer using an `O(1)` 2D integral mask + Rayon parallel PNG compression.
/// Scales seamlessly from 1K to 32K+ resolution images and tens of thousands of patches.
pub fn slice_image_parallel<F>(
    image: &DecodedImage,
    mask: Option<&GrayMask>,
    params: &SliceParams,
    cancel: Option<&AtomicBool>,
    on_progress: F,
) -> Result<SliceResult>
where
    F: Fn(u32) + Sync,
{
    if image.width == 0 || image.height == 0 {
        return Err(AnomaError::validation("切图失败：没有可读取的原始图片。"));
    }
    if params.patch_w < 1 || params.patch_h < 1 || params.stride < 1 {
        return Err(AnomaError::validation(
            "切图尺寸和步长必须是大于零的整数。",
        ));
    }
    if !params.threshold.is_finite() || !(0.0..=1.0).contains(&params.threshold) {
        return Err(AnomaError::validation("切图阈值必须在 0 至 1 之间。"));
    }
    if let Some(m) = mask {
        if m.width != image.width || m.height != image.height {
            return Err(AnomaError::validation(
                "切图失败：标注掩膜的尺寸与原图不一致。",
            ));
        }
    }

    fs::create_dir_all(&params.normal_dir)?;
    fs::create_dir_all(&params.abnormal_dir)?;
    if params.save_mask {
        if let Some(mdir) = &params.mask_dir {
            fs::create_dir_all(mdir)?;
        }
    }

    if image.width < params.patch_w || image.height < params.patch_h {
        on_progress(100);
        return Ok(SliceResult::default());
    }

    let mut coords = Vec::new();
    let mut y = 0u64;
    while y + params.patch_h <= image.height {
        let mut x = 0u64;
        while x + params.patch_w <= image.width {
            coords.push((x, y));
            x += params.stride;
        }
        y += params.stride;
    }

    if coords.is_empty() {
        on_progress(100);
        return Ok(SliceResult::default());
    }

    let integral = mask.map(GrayMask::build_integral);
    let patch_area = (params.patch_w as f64) * (params.patch_h as f64);
    let total = coords.len();
    let completed = AtomicUsize::new(0);

    let outcomes: Result<Vec<(bool, PathBuf)>> = coords
        .into_par_iter()
        .map(|(x, y)| {
            if cancel.is_some_and(|c| c.load(AtomicOrdering::Relaxed)) {
                return Err(AnomaError::Cancelled);
            }
            let marked = integral
                .as_ref()
                .map(|sat| sat.count_rect(x, y, params.patch_w, params.patch_h))
                .unwrap_or(0);
            let is_abnormal = (marked as f64) / patch_area > params.threshold;
            let filename = format!("{}_{x}_{y}.png", params.base_name);
            let dir = if is_abnormal {
                &params.abnormal_dir
            } else {
                &params.normal_dir
            };
            let dest = dir.join(&filename);
            let (w32, h32, rgba) = image.crop_to_rgba8(x, y, params.patch_w, params.patch_h)?;
            save_png_atomic(&dest, w32, h32, png::ColorType::Rgba, &rgba, true)?;

            if is_abnormal && params.save_mask {
                if let (Some(mdir), Some(m)) = (&params.mask_dir, mask) {
                    let (mw, mh, gray) = m.crop_gray(x, y, params.patch_w, params.patch_h)?;
                    save_png_atomic(
                        &mdir.join(&filename),
                        mw,
                        mh,
                        png::ColorType::Grayscale,
                        &gray,
                        true,
                    )?;
                }
            }

            let done = completed.fetch_add(1, AtomicOrdering::Relaxed) + 1;
            let pct = ((done * 100) / total).min(100) as u32;
            on_progress(pct);
            Ok((is_abnormal, dest))
        })
        .collect();

    let items = outcomes?;
    let mut normal_paths = Vec::new();
    let mut abnormal_paths = Vec::new();
    for (is_abnormal, path) in items {
        if is_abnormal {
            abnormal_paths.push(path);
        } else {
            normal_paths.push(path);
        }
    }

    Ok(SliceResult {
        normal_paths,
        abnormal_paths,
    })
}

/// Parse `(x, y)` coordinates from a patch filename `{image_stem}_{x}_{y}.{ext}` (`patch_coordinates` parity).
pub fn patch_coordinates(path: &Path, image_stem: &str) -> Option<(u64, u64)> {
    let ext = path.extension().and_then(|s| s.to_str())?;
    if !["png", "jpg", "jpeg", "bmp"]
        .iter()
        .any(|&e| ext.eq_ignore_ascii_case(e))
    {
        return None;
    }
    let stem = path.file_stem().and_then(|s| s.to_str())?;
    let (rest, y_str) = stem.rsplit_once('_')?;
    let (prefix, x_str) = rest.rsplit_once('_')?;
    if prefix != image_stem {
        return None;
    }
    let x = x_str.parse::<u64>().ok()?;
    let y = y_str.parse::<u64>().ok()?;
    Some((x, y))
}
