use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use image::ImageReader;
use serde::{Deserialize, Serialize};

use crate::error::{AnomaError, Result};

/// Probe `(width, height)` in 64-bit unsigned pixels by reading only file header bytes whenever possible.
/// Works instantaneously on 5120x5120, 16384x16384, or 65536x65536 industrial line-scan images,
/// including top-down industrial camera BMPs whose DIB header stores a negative `biHeight`.
pub fn probe_image_dimensions(path: &Path) -> Result<(u64, u64)> {
    if let Ok(sz) = imagesize::size(path) {
        // Guard against `imagesize` interpreting top-down BMP negative i32 `biHeight` as huge u32 (> i32::MAX).
        if sz.width > 0
            && sz.height > 0
            && sz.width <= i32::MAX as usize
            && sz.height <= i32::MAX as usize
        {
            return Ok((sz.width as u64, sz.height as u64));
        }
    }
    let file = File::open(path)?;
    let reader = ImageReader::new(BufReader::new(file))
        .with_guessed_format()
        .map_err(|e| AnomaError::Image(e.to_string()))?;
    let (w, h) = reader.into_dimensions().map_err(|e| {
        let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or_default();
        AnomaError::validation(format!("无法读取图片尺寸：{fname} ({e})"))
    })?;
    if w == 0 || h == 0 {
        return Err(AnomaError::validation("图片宽高必须大于 0。"));
    }
    Ok((w as u64, h as u64))
}

/// Fast magic-header and dimension check without decoding pixel buffers.
/// Handles arbitrary extensions (including extensionless image files, matching `QImageReader::imageFormat`).
pub fn is_decodable_image_header(path: &Path) -> bool {
    if imagesize::size(path).is_ok_and(|sz| sz.width > 0 && sz.height > 0) {
        return true;
    }
    let Ok(file) = File::open(path) else {
        return false;
    };
    let Ok(reader) = ImageReader::new(BufReader::new(file)).with_guessed_format() else {
        return false;
    };
    if reader.format().is_none() {
        return false;
    }
    reader.into_dimensions().is_ok_and(|(w, h)| w > 0 && h > 0)
}

/// Unbounded-resolution decoded image stored in 8-bit BGRA (`B, G, R, A`) native GPU texture byte order.
/// BGRA8 is zero-copy compatible with both Windows Direct2D/Win2D (`B8G8R8A8UIntNormalized`)
/// and macOS CoreGraphics/Metal (`MTLPixelFormatBGRA8Unorm` / `kCGImageByteOrder32Little | kCGImageAlphaPremultipliedFirst`).
#[derive(Debug, Clone)]
pub struct DecodedImage {
    pub width: u64,
    pub height: u64,
    pub bgra: Vec<u8>,
}

impl DecodedImage {
    pub fn decode_from_path(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        let mut reader = ImageReader::new(BufReader::new(file))
            .with_guessed_format()
            .map_err(|e| AnomaError::Image(e.to_string()))?;
        // Remove default 512MB allocation cap so arbitrary >5120x5120 / 16K+ industrial camera frames decode cleanly!
        reader.no_limits();
        let dyn_img = reader
            .decode()
            .map_err(|e| AnomaError::Image(format!("无法解码图片 {}：{e}", path.display())))?;
        let width = dyn_img.width() as u64;
        let height = dyn_img.height() as u64;
        let mut buf = dyn_img.into_rgba8().into_raw();
        // Swizzle RGBA -> BGRA in-place across large buffers (auto-vectorized by LLVM SIMD).
        for px in buf.chunks_exact_mut(4) {
            px.swap(0, 2);
        }
        Ok(Self {
            width,
            height,
            bgra: buf,
        })
    }

    pub fn from_rgba(width: u64, height: u64, mut rgba: Vec<u8>) -> Result<Self> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| AnomaError::Image("图像尺寸超出当前系统寻址上限".to_string()))?;
        if rgba.len() != expected {
            return Err(AnomaError::Image("像素缓冲区长度与图像宽高不匹配".to_string()));
        }
        for px in rgba.chunks_exact_mut(4) {
            px.swap(0, 2);
        }
        Ok(Self {
            width,
            height,
            bgra: rgba,
        })
    }

    pub fn solid_bgra(width: u64, height: u64, b: u8, g: u8, r: u8, a: u8) -> Result<Self> {
        let px_count = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| AnomaError::Image("图像尺寸过大".to_string()))?;
        let mut bgra = Vec::with_capacity(px_count.checked_mul(4).ok_or_else(|| {
            AnomaError::Image("图像尺寸过大".to_string())
        })?);
        for _ in 0..px_count {
            bgra.extend_from_slice(&[b, g, r, a]);
        }
        Ok(Self {
            width,
            height,
            bgra,
        })
    }

    #[inline]
    pub fn row_stride_bytes(&self) -> usize {
        (self.width as usize) * 4
    }

    /// Crop a sub-rectangle `(x, y, crop_w, crop_h)` into RGBA8 bytes ready for PNG encoding,
    /// using 64-bit coordinate math so arbitrary image dimensions never overflow.
    pub fn crop_to_rgba8(&self, x: u64, y: u64, crop_w: u64, crop_h: u64) -> Result<(u32, u32, Vec<u8>)> {
        if x >= self.width || y >= self.height || crop_w == 0 || crop_h == 0 {
            return Err(AnomaError::validation("裁剪区域为空或超出原图范围。"));
        }
        let w = crop_w.min(self.width - x);
        let h = crop_h.min(self.height - y);
        let w32 = u32::try_from(w).map_err(|_| AnomaError::Image("裁剪宽度超出 PNG 规范上限".to_string()))?;
        let h32 = u32::try_from(h).map_err(|_| AnomaError::Image("裁剪高度超出 PNG 规范上限".to_string()))?;

        let total_bytes = (w as usize)
            .checked_mul(h as usize)
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| AnomaError::Image("裁剪图像超出内存上限".to_string()))?;
        let mut out = vec![0u8; total_bytes];
        let src_stride = self.row_stride_bytes();
        let dst_stride = (w as usize) * 4;

        for row in 0..(h as usize) {
            let src_start = ((y as usize) + row) * src_stride + (x as usize) * 4;
            let dst_start = row * dst_stride;
            let src_slice = &self.bgra[src_start..src_start + dst_stride];
            let dst_slice = &mut out[dst_start..dst_start + dst_stride];
            dst_slice.copy_from_slice(src_slice);
            for px in dst_slice.chunks_exact_mut(4) {
                px.swap(0, 2); // BGRA -> RGBA
            }
        }
        Ok((w32, h32, out))
    }

    /// Extract a BGRA8 viewport tile `(x, y, w, h)` directly for native GPU texture upload when zoomed into >8K images.
    pub fn crop_to_bgra8(&self, x: u64, y: u64, crop_w: u64, crop_h: u64) -> Result<(u64, u64, Vec<u8>)> {
        if x >= self.width || y >= self.height || crop_w == 0 || crop_h == 0 {
            return Err(AnomaError::validation("视口区域超出原图范围。"));
        }
        let w = crop_w.min(self.width - x);
        let h = crop_h.min(self.height - y);
        let dst_stride = (w as usize) * 4;
        let src_stride = self.row_stride_bytes();
        let mut out = vec![0u8; dst_stride * (h as usize)];

        for row in 0..(h as usize) {
            let src_start = ((y as usize) + row) * src_stride + (x as usize) * 4;
            let dst_start = row * dst_stride;
            out[dst_start..dst_start + dst_stride]
                .copy_from_slice(&self.bgra[src_start..src_start + dst_stride]);
        }
        Ok((w, h, out))
    }

    /// Generate a box-filtered mipmap overview capped at `max_dim` (e.g., 4096) so native Metal / Direct2D canvases
    /// can render zoomed-out 16384x16384+ frames at locked 120Hz without exceeding GPU texture limits.
    pub fn downsample_overview(&self, max_dim: u64) -> Result<Self> {
        let max_dim = max_dim.max(64);
        if self.width <= max_dim && self.height <= max_dim {
            return Ok(self.clone());
        }
        let scale = (self.width as f64 / max_dim as f64).max(self.height as f64 / max_dim as f64);
        let dst_w = ((self.width as f64 / scale).round() as u64).max(1);
        let dst_h = ((self.height as f64 / scale).round() as u64).max(1);
        let mut out = vec![0u8; (dst_w as usize) * (dst_h as usize) * 4];
        let src_stride = self.row_stride_bytes();

        for dy in 0..dst_h {
            let sy0 = ((dy as f64 * scale) as u64).min(self.height - 1);
            let sy1 = ((((dy + 1) as f64) * scale).ceil() as u64)
                .clamp(sy0 + 1, self.height);
            for dx in 0..dst_w {
                let sx0 = ((dx as f64 * scale) as u64).min(self.width - 1);
                let sx1 = ((((dx + 1) as f64) * scale).ceil() as u64)
                    .clamp(sx0 + 1, self.width);
                let mut sum = [0u64; 4];
                let count = (sy1 - sy0) * (sx1 - sx0);
                for sy in sy0..sy1 {
                    let row_off = (sy as usize) * src_stride;
                    for sx in sx0..sx1 {
                        let off = row_off + (sx as usize) * 4;
                        sum[0] += self.bgra[off] as u64;
                        sum[1] += self.bgra[off + 1] as u64;
                        sum[2] += self.bgra[off + 2] as u64;
                        sum[3] += self.bgra[off + 3] as u64;
                    }
                }
                let dst_off = ((dy * dst_w + dx) as usize) * 4;
                out[dst_off] = (sum[0] / count) as u8;
                out[dst_off + 1] = (sum[1] / count) as u8;
                out[dst_off + 2] = (sum[2] / count) as u8;
                out[dst_off + 3] = (sum[3] / count) as u8;
            }
        }

        Ok(Self {
            width: dst_w,
            height: dst_h,
            bgra: out,
        })
    }
}

/// 64-bit stride-sized review grid in row-major order, including partial edge cells (`ReviewGrid` parity).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReviewGrid {
    pub width: u64,
    pub height: u64,
    pub stride: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GridRect {
    pub x: u64,
    pub y: u64,
    pub width: u64,
    pub height: u64,
}

impl ReviewGrid {
    pub fn new(width: u64, height: u64, stride: u64) -> Self {
        Self {
            width,
            height,
            stride: stride.max(1),
        }
    }

    pub fn columns(&self) -> u64 {
        if self.width == 0 {
            0
        } else {
            self.width.div_ceil(self.stride)
        }
    }

    pub fn rows(&self) -> u64 {
        if self.height == 0 {
            0
        } else {
            self.height.div_ceil(self.stride)
        }
    }

    pub fn len(&self) -> u64 {
        self.rows().saturating_mul(self.columns())
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn cell(&self, index: u64) -> Option<GridRect> {
        let cols = self.columns();
        if cols == 0 || index >= self.len() {
            return None;
        }
        let row = index / cols;
        let col = index % cols;
        let x = col * self.stride;
        let y = row * self.stride;
        Some(GridRect {
            x,
            y,
            width: self.stride.min(self.width - x),
            height: self.stride.min(self.height - y),
        })
    }

    pub fn index_at(&self, x: f64, y: f64) -> Option<u64> {
        if x >= 0.0 && y >= 0.0 && x < self.width as f64 && y < self.height as f64 {
            let ix = x as u64;
            let iy = y as u64;
            Some((iy / self.stride) * self.columns() + (ix / self.stride))
        } else {
            None
        }
    }
}
