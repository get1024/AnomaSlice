use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrdering};
use std::sync::Mutex;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::catalog::{label_color, AnnotationBox, LabelCatalog};
use crate::comparison::{CachedDirectoryLookup, ComparisonSources};
use crate::dataset::ImageEntry;
use crate::error::{AnomaError, Result};
use crate::fs_atomic::save_png_noclobber_numbered;
use crate::image_engine::DecodedImage;
use crate::xml_annotations::AnnotationDocument;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExportLayer {
    Gt,
    Prediction,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExportMode {
    CurrentImage,
    AllImages,
    SelectedBoxes,
    ClassCrops,
    AllCrops,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportRequest {
    pub mode: ExportMode,
    pub layers: Vec<ExportLayer>,
    pub directory: PathBuf,
    #[serde(default)]
    pub selected: Vec<(ExportLayer, usize)>,
    #[serde(default)]
    pub label: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ExportSummary {
    pub written: usize,
    pub skipped: usize,
    pub errors: Vec<String>,
    pub cancelled: bool,
    pub directory: Option<PathBuf>,
}

pub fn parse_hex_rgb(hex: &str, fallback: [u8; 3]) -> [u8; 3] {
    let s = hex.trim().strip_prefix('#').unwrap_or(hex.trim());
    if s.len() == 6 {
        if let (Ok(r), Ok(g), Ok(b)) = (
            u8::from_str_radix(&s[0..2], 16),
            u8::from_str_radix(&s[2..4], 16),
            u8::from_str_radix(&s[4..6], 16),
        ) {
            return [r, g, b];
        }
    }
    fallback
}

fn sanitize_filename_part(text: &str) -> String {
    let mut cleaned: String = text
        .chars()
        .map(|c| {
            if matches!(c, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*') || (c as u32) < 0x20
            {
                '_'
            } else {
                c
            }
        })
        .collect();
    // Truncate cleanly at UTF-8 character boundary near 90 bytes.
    if cleaned.len() > 90 {
        let mut end = 90;
        while !cleaned.is_char_boundary(end) {
            end -= 1;
        }
        cleaned.truncate(end);
    }
    cleaned.trim_end_matches(['.', ' ']).to_string()
}

#[derive(Clone)]
struct OverlayItem {
    layer: ExportLayer,
    index: usize,
    rect: [f64; 4], // clipped [x, y, w, h]
    color: [u8; 3],
}

/// Built-in 5x7 crisp bitmap font for digits and prefix markers (`#`, `G`, `P`, `-`) so badges
/// render deterministically across Windows/macOS/CI without external font file dependencies.
fn glyph_5x7(ch: char) -> Option<[u8; 7]> {
    Some(match ch {
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b01000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        '#' => [0b01010, 0b01010, 0b11111, 0b01010, 0b11111, 0b01010, 0b01010],
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        ' ' => [0, 0, 0, 0, 0, 0, 0],
        _ => return None,
    })
}

fn blend_rgba(dst: &mut [u8], src_rgb: [u8; 3], alpha: u8) {
    let a = alpha as u32;
    let inv = 255 - a;
    dst[0] = ((src_rgb[0] as u32 * a + dst[0] as u32 * inv) / 255) as u8;
    dst[1] = ((src_rgb[1] as u32 * a + dst[1] as u32 * inv) / 255) as u8;
    dst[2] = ((src_rgb[2] as u32 * a + dst[2] as u32 * inv) / 255) as u8;
    dst[3] = 255;
}

fn render_region_rgba(
    image: &DecodedImage,
    region: [u64; 4], // [rx, ry, rw, rh]
    overlays: &[OverlayItem],
) -> Result<(u32, u32, Vec<u8>)> {
    let [rx, ry, rw, rh] = region;
    let (w32, h32, mut rgba) = image.crop_to_rgba8(rx, ry, rw, rh)?;
    let out_w = w32 as i64;
    let out_h = h32 as i64;
    let short_side = out_w.min(out_h).max(1);
    let stroke = ((short_side as f64 / 220.0).round() as i64).clamp(2, 8);

    for item in overlays {
        let bx0 = (item.rect[0] - rx as f64).floor() as i64;
        let by0 = (item.rect[1] - ry as f64).floor() as i64;
        let bx1 = ((item.rect[0] + item.rect[2]) - rx as f64).ceil() as i64;
        let by1 = ((item.rect[1] + item.rect[3]) - ry as f64).ceil() as i64;

        if bx1 <= 0 || by1 <= 0 || bx0 >= out_w || by0 >= out_h {
            continue;
        }
        let x0 = bx0.clamp(0, out_w - 1);
        let y0 = by0.clamp(0, out_h - 1);
        let x1 = bx1.clamp(x0 + 1, out_w);
        let y1 = by1.clamp(y0 + 1, out_h);

        let dashed = item.layer == ExportLayer::Prediction;
        let dash_period = (stroke * 4).max(8);

        // Top & bottom edges
        for x in x0..x1 {
            if dashed && ((x - x0) % dash_period) >= (dash_period * 3 / 5) {
                continue;
            }
            for t in 0..stroke {
                let yt = y0 + t;
                if yt < y1 {
                    let off = ((yt * out_w + x) as usize) * 4;
                    rgba[off..off + 4].copy_from_slice(&[
                        item.color[0],
                        item.color[1],
                        item.color[2],
                        255,
                    ]);
                }
                let yb = y1 - 1 - t;
                if yb >= y0 {
                    let off = ((yb * out_w + x) as usize) * 4;
                    rgba[off..off + 4].copy_from_slice(&[
                        item.color[0],
                        item.color[1],
                        item.color[2],
                        255,
                    ]);
                }
            }
        }
        // Left & right edges
        for y in y0..y1 {
            if dashed && ((y - y0) % dash_period) >= (dash_period * 3 / 5) {
                continue;
            }
            for t in 0..stroke {
                let xl = x0 + t;
                if xl < x1 {
                    let off = ((y * out_w + xl) as usize) * 4;
                    rgba[off..off + 4].copy_from_slice(&[
                        item.color[0],
                        item.color[1],
                        item.color[2],
                        255,
                    ]);
                }
                let xr = x1 - 1 - t;
                if xr >= x0 {
                    let off = ((y * out_w + xr) as usize) * 4;
                    rgba[off..off + 4].copy_from_slice(&[
                        item.color[0],
                        item.color[1],
                        item.color[2],
                        255,
                    ]);
                }
            }
        }

        // Draw compact high-contrast caption badge (`GT#1` or `PR#1`) with white text
        let tag = if item.layer == ExportLayer::Prediction {
            format!("PR#{}", item.index + 1)
        } else {
            format!("GT#{}", item.index + 1)
        };
        let scale = ((short_side as f64 / 320.0).round() as i64).clamp(1, 3);
        let pad = 2 * scale;
        let glyph_w = 5 * scale;
        let glyph_h = 7 * scale;
        let badge_w = ((tag.len() as i64) * (glyph_w + scale) + pad * 2 + 2 * scale).min(out_w);
        let badge_h = (glyph_h + pad * 2).min(out_h);

        if badge_w >= 8 && badge_h >= 7 {
            let bx = x0.min((out_w - badge_w).max(0));
            let by = if item.layer == ExportLayer::Prediction {
                if y1 + badge_h <= out_h {
                    y1
                } else {
                    (y1 - badge_h).max(0)
                }
            } else if y0 >= badge_h {
                y0 - badge_h
            } else {
                y0.min((out_h - badge_h).max(0))
            };

            for py in by..(by + badge_h).min(out_h) {
                for px in bx..(bx + badge_w).min(out_w) {
                    let off = ((py * out_w + px) as usize) * 4;
                    if px < bx + 2 * scale {
                        rgba[off..off + 4].copy_from_slice(&[
                            item.color[0],
                            item.color[1],
                            item.color[2],
                            255,
                        ]);
                    } else {
                        blend_rgba(&mut rgba[off..off + 4], [24, 28, 35], 225);
                    }
                }
            }

            let mut cx = bx + 2 * scale + pad;
            let cy = by + pad;
            for ch in tag.chars() {
                if let Some(rows) = glyph_5x7(ch) {
                    for (gr, &bits) in rows.iter().enumerate() {
                        for gc in 0..5 {
                            if (bits & (1 << (4 - gc))) != 0 {
                                for sy in 0..scale {
                                    for sx in 0..scale {
                                        let px = cx + (gc as i64) * scale + sx;
                                        let py = cy + (gr as i64) * scale + sy;
                                        if px >= 0 && px < out_w && py >= 0 && py < out_h {
                                            let off = ((py * out_w + px) as usize) * 4;
                                            rgba[off..off + 4]
                                                .copy_from_slice(&[255, 255, 255, 255]);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                cx += glyph_w + scale;
            }
        }
    }

    Ok((w32, h32, rgba))
}

/// Produce rendered RGBA buffers for one source image (`(Some((layer, idx)), w, h, rgba)` for crops, `(None, w, h, rgba)` for full image).
pub fn render_visual_exports(
    image: &DecodedImage,
    gt_boxes: &[AnnotationBox],
    prediction_boxes: &[AnnotationBox],
    crops: bool,
    layers: &[ExportLayer],
    selected: Option<&HashSet<(ExportLayer, usize)>>,
) -> Result<Vec<(Option<(ExportLayer, usize)>, u32, u32, Vec<u8>)>> {
    if image.width == 0 || image.height == 0 {
        return Err(AnomaError::validation("无法导出空图像。"));
    }
    if layers.is_empty() {
        return Err(AnomaError::validation("请选择要导出的标注图层。"));
    }

    let img_w = image.width as f64;
    let img_h = image.height as f64;
    let mut overlays = Vec::new();
    let mut regions: Vec<(ExportLayer, usize, [u64; 4])> = Vec::new();

    for (layer, list) in [
        (ExportLayer::Gt, gt_boxes),
        (ExportLayer::Prediction, prediction_boxes),
    ] {
        let draw_layer = layers.contains(&layer);
        if !draw_layer && (!crops || selected.is_none()) {
            continue;
        }
        for (index, ann) in list.iter().enumerate() {
            let crop_here = crops
                && match selected {
                    None => draw_layer,
                    Some(sel) => sel.contains(&(layer, index)),
                };
            if !draw_layer && !crop_here {
                continue;
            }
            let [bx, by, bw, bh] = ann.bbox;
            let x0 = bx.max(0.0);
            let y0 = by.max(0.0);
            let x1 = (bx + bw).min(img_w);
            let y1 = (by + bh).min(img_h);
            if x1 <= x0 || y1 <= y0 {
                continue;
            }
            if draw_layer {
                let color = if layer == ExportLayer::Prediction {
                    [0x00, 0xd5, 0xe8]
                } else if !ann.color.is_empty() {
                    parse_hex_rgb(&ann.color, parse_hex_rgb(&label_color(&ann.label), [255, 0, 0]))
                } else {
                    parse_hex_rgb(&label_color(&ann.label), [255, 0, 0])
                };
                overlays.push(OverlayItem {
                    layer,
                    index,
                    rect: [x0, y0, x1 - x0, y1 - y0],
                    color,
                });
            }
            if crop_here {
                let rx0 = (x0.floor() as u64).min(image.width - 1);
                let ry0 = (y0.floor() as u64).min(image.height - 1);
                let rx1 = (x1.ceil() as u64).clamp(rx0 + 1, image.width);
                let ry1 = (y1.ceil() as u64).clamp(ry0 + 1, image.height);
                regions.push((layer, index, [rx0, ry0, rx1 - rx0, ry1 - ry0]));
            }
        }
    }

    let mut outputs = Vec::new();
    if !crops {
        let (w, h, rgba) =
            render_region_rgba(image, [0, 0, image.width, image.height], &overlays)?;
        outputs.push((None, w, h, rgba));
    } else {
        for (layer, index, region) in regions {
            let (w, h, rgba) = render_region_rgba(image, region, &overlays)?;
            outputs.push((Some((layer, index)), w, h, rgba));
        }
    }
    Ok(outputs)
}

/// Multi-core parallel dataset visual/crop exporter across arbitrary dataset sizes.
pub fn export_dataset_parallel<F>(
    request: &ExportRequest,
    image_paths: &[PathBuf],
    current_index: usize,
    current_gt_override: Option<&[AnnotationBox]>,
    current_pred_override: Option<&[AnnotationBox]>,
    comparison: Option<&ComparisonSources>,
    entries: &std::collections::HashMap<PathBuf, ImageEntry>,
    catalog: Option<&LabelCatalog>,
    cancel: Option<&AtomicBool>,
    on_progress: F,
) -> Result<ExportSummary>
where
    F: Fn(usize, usize) + Sync,
{
    if !request.directory.is_dir() {
        return Err(AnomaError::validation("请选择已有的输出目录。"));
    }
    if image_paths.is_empty() || current_index >= image_paths.len() {
        return Err(AnomaError::validation("当前没有可导出的图片。"));
    }

    let current_path = &image_paths[current_index];
    let work_items: Vec<(usize, PathBuf)> = match request.mode {
        ExportMode::CurrentImage | ExportMode::SelectedBoxes => {
            vec![(current_index + 1, current_path.clone())]
        }
        ExportMode::AllImages | ExportMode::ClassCrops | ExportMode::AllCrops => image_paths
            .iter()
            .enumerate()
            .map(|(i, p)| (i + 1, p.clone()))
            .collect(),
    };

    let initial_occupied: HashSet<String> = fs::read_dir(&request.directory)?
        .flatten()
        .filter_map(|e| e.file_name().to_str().map(str::to_lowercase))
        .collect();
    let occupied = Mutex::new(initial_occupied);

    let mut read_layers: HashSet<ExportLayer> = request.layers.iter().copied().collect();
    if request.mode == ExportMode::SelectedBoxes {
        for &(layer, _) in &request.selected {
            read_layers.insert(layer);
        }
    }

    let lookup = CachedDirectoryLookup::new();
    let total = work_items.len();
    let done_counter = AtomicUsize::new(0);
    let written_counter = AtomicUsize::new(0);
    let skipped_counter = AtomicUsize::new(0);
    let errors_mutex: Mutex<Vec<String>> = Mutex::new(Vec::new());

    work_items.par_iter().for_each(|(number, path)| {
        if cancel.is_some_and(|c| c.load(AtomicOrdering::Relaxed)) {
            return;
        }
        let step_result = (|| -> Result<usize> {
            let decoded = DecodedImage::decode_from_path(path)?;
            let size = (decoded.width, decoded.height);
            let is_current = path == current_path;

            let mut gt_boxes: Vec<AnnotationBox> = Vec::new();
            let mut pred_boxes: Vec<AnnotationBox> = Vec::new();

            let canon = fs::canonicalize(path).unwrap_or_else(|_| path.clone());
            let pair = if let Some(comp) = comparison {
                Some(comp.resolve_with_cache(&canon, &lookup)?)
            } else {
                None
            };

            if read_layers.contains(&ExportLayer::Gt) {
                if is_current && current_gt_override.is_some() {
                    gt_boxes = current_gt_override.unwrap().to_vec();
                } else if let Some(p) = &pair {
                    gt_boxes = AnnotationDocument::open_path(
                        &p.gt,
                        false,
                        Some(size),
                        Some(&canon),
                        catalog,
                    )?
                    .boxes()
                    .to_vec();
                } else {
                    let entry = entries
                        .get(&canon)
                        .cloned()
                        .unwrap_or_else(|| ImageEntry::new(canon.clone()));
                    gt_boxes =
                        AnnotationDocument::for_image(&entry, size.0, size.1, &[], catalog)?
                            .boxes()
                            .to_vec();
                }
            }

            if read_layers.contains(&ExportLayer::Prediction) {
                if is_current && current_pred_override.is_some() {
                    pred_boxes = current_pred_override.unwrap().to_vec();
                } else if let Some(p) = &pair {
                    pred_boxes = AnnotationDocument::open_path(
                        &p.prediction,
                        false,
                        Some(size),
                        Some(&canon),
                        catalog,
                    )?
                    .boxes()
                    .to_vec();
                }
            }

            let selected_set: Option<HashSet<(ExportLayer, usize)>> = match request.mode {
                ExportMode::SelectedBoxes => Some(request.selected.iter().copied().collect()),
                ExportMode::ClassCrops => {
                    let mut set = HashSet::new();
                    for (i, b) in gt_boxes.iter().enumerate() {
                        if b.label == request.label {
                            set.insert((ExportLayer::Gt, i));
                        }
                    }
                    for (i, b) in pred_boxes.iter().enumerate() {
                        if b.label == request.label {
                            set.insert((ExportLayer::Prediction, i));
                        }
                    }
                    Some(set)
                }
                _ => None,
            };

            let crops = !matches!(request.mode, ExportMode::CurrentImage | ExportMode::AllImages);
            let rendered_list = render_visual_exports(
                &decoded,
                &gt_boxes,
                &pred_boxes,
                crops,
                &request.layers,
                selected_set.as_ref(),
            )?;

            let stem_clean = sanitize_filename_part(
                path.file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("image"),
            );
            let base = format!("{number:06}_{stem_clean}");
            let mut count_written = 0usize;

            for (crop_meta, w, h, rgba) in rendered_list {
                if cancel.is_some_and(|c| c.load(AtomicOrdering::Relaxed)) {
                    break;
                }
                let suffix = match crop_meta {
                    None => String::new(),
                    Some((layer, idx)) => {
                        let (src_name, raw_lbl) = match layer {
                            ExportLayer::Gt => ("GT", &gt_boxes[idx].label),
                            ExportLayer::Prediction => ("Pred", &pred_boxes[idx].label),
                        };
                        format!("_{src_name}-{}_{}", idx + 1, sanitize_filename_part(raw_lbl))
                    }
                };
                let desired = request.directory.join(format!("{base}{suffix}.png"));
                save_png_noclobber_numbered(
                    &desired,
                    w,
                    h,
                    png::ColorType::Rgba,
                    &rgba,
                    &occupied,
                )?;
                count_written += 1;
            }
            Ok(count_written)
        })();

        match step_result {
            Ok(w) => {
                written_counter.fetch_add(w, AtomicOrdering::Relaxed);
            }
            Err(err) => {
                skipped_counter.fetch_add(1, AtomicOrdering::Relaxed);
                let mut errs = errors_mutex.lock().unwrap_or_else(|e| e.into_inner());
                if errs.len() < 6 {
                    errs.push(format!("{}：{err}", path.display()));
                }
            }
        }

        let completed = done_counter.fetch_add(1, AtomicOrdering::Relaxed) + 1;
        on_progress(completed, total);
    });

    let written = written_counter.load(AtomicOrdering::Relaxed);
    let skipped = skipped_counter.load(AtomicOrdering::Relaxed);
    let errors = errors_mutex.into_inner().unwrap_or_default();
    let cancelled = cancel.is_some_and(|c| c.load(AtomicOrdering::Relaxed));

    Ok(ExportSummary {
        written,
        skipped,
        errors,
        cancelled,
        directory: if written > 0 {
            Some(request.directory.clone())
        } else {
            None
        },
    })
}
