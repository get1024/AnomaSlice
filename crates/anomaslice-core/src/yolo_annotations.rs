use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use crate::catalog::{AnnotationBox, LabelCatalog};
use crate::error::{AnomaError, Result};
use crate::fs_atomic::{delete_annotation_file, write_annotation_bytes, XML_IO_LOCK};
use crate::image_engine::probe_image_dimensions;

const YAML_METADATA_NAMES: [&str; 4] = ["dataset.yaml", "data.yaml", "dataset.yml", "data.yml"];
const NORM_TOLERANCE: f64 = 1e-3;

fn is_ascii_uint(token: &str) -> bool {
    !token.is_empty() && token.bytes().all(|b| b.is_ascii_digit())
}

fn strip_yaml_comment(text: &str) -> &str {
    let mut quote: Option<char> = None;
    let mut escaped = false;
    let mut prev_char: Option<char> = None;

    for (byte_idx, ch) in text.char_indices() {
        match quote {
            Some('"') => {
                if escaped {
                    escaped = false;
                } else if ch == '\\' {
                    escaped = true;
                } else if ch == '"' {
                    quote = None;
                }
            }
            Some('\'') => {
                if ch == '\'' {
                    quote = None;
                }
            }
            Some(_) => {}
            None => {
                if ch == '"' || ch == '\'' {
                    quote = Some(ch);
                } else if ch == '#' && (byte_idx == 0 || prev_char.is_some_and(|p| p.is_whitespace())) {
                    return text[..byte_idx].trim_end();
                }
            }
        }
        prev_char = Some(ch);
    }
    text.trim_end()
}

fn unquote_yaml_scalar(text: &str) -> String {
    let val = text.trim();
    let chars: Vec<char> = val.chars().collect();
    if chars.len() >= 2 && chars[0] == chars[chars.len() - 1] && (chars[0] == '\'' || chars[0] == '"') {
        let inner = &val[1..val.len() - 1];
        if chars[0] == '\'' {
            return inner.replace("''", "'").trim().to_string();
        }
        let mut unescaped = String::with_capacity(inner.len());
        let mut iter = inner.chars().peekable();
        while let Some(c) = iter.next() {
            if c == '\\' {
                if let Some(&next) = iter.peek() {
                    if next == '"' || next == '\\' {
                        unescaped.push(next);
                        iter.next();
                        continue;
                    }
                }
            }
            unescaped.push(c);
        }
        return unescaped.trim().to_string();
    }
    val.to_string()
}

fn split_yaml_flow(text: &str) -> Vec<String> {
    let mut items = Vec::new();
    let mut current = String::new();
    let mut quote: Option<char> = None;
    let mut escaped = false;

    for ch in text.chars() {
        match quote {
            Some('"') => {
                current.push(ch);
                if escaped {
                    escaped = false;
                } else if ch == '\\' {
                    escaped = true;
                } else if ch == '"' {
                    quote = None;
                }
            }
            Some('\'') => {
                current.push(ch);
                if ch == '\'' {
                    quote = None;
                }
            }
            Some(_) => {}
            None => {
                if ch == '"' || ch == '\'' {
                    quote = Some(ch);
                    current.push(ch);
                } else if ch == ',' {
                    items.push(current.trim().to_string());
                    current.clear();
                } else {
                    current.push(ch);
                }
            }
        }
    }
    let tail = current.trim();
    if !tail.is_empty() {
        items.push(tail.to_string());
    }
    items
}

fn expand_tabs_indent(s: &str) -> usize {
    let mut col = 0usize;
    for ch in s.chars() {
        if ch == ' ' {
            col += 1;
        } else if ch == '\t' {
            col += 2 - (col % 2);
        } else {
            break;
        }
    }
    col
}

pub fn parse_yaml_names(text: &str) -> BTreeMap<usize, String> {
    let lines: Vec<&str> = text.lines().collect();
    for (index, &raw) in lines.iter().enumerate() {
        let trimmed_start = raw.trim_start();
        let Some(after_names) = trimmed_start.strip_prefix("names") else {
            continue;
        };
        let after_ws = after_names.trim_start();
        let Some(rest) = after_ws.strip_prefix(':') else {
            continue;
        };
        let base_indent = expand_tabs_indent(raw);
        let inline = strip_yaml_comment(rest).trim();

        if !inline.is_empty() {
            if inline.starts_with('[') && inline.ends_with(']') {
                let mut result = BTreeMap::new();
                for (cid, token) in split_yaml_flow(&inline[1..inline.len() - 1]).into_iter().enumerate() {
                    let name = unquote_yaml_scalar(&token);
                    if !name.is_empty() {
                        result.insert(cid, name);
                    }
                }
                return result;
            }
            if inline.starts_with('{') && inline.ends_with('}') {
                let mut result = BTreeMap::new();
                for item in split_yaml_flow(&inline[1..inline.len() - 1]) {
                    let Some((k, v)) = item.split_once(':') else {
                        return BTreeMap::new();
                    };
                    let key = unquote_yaml_scalar(k);
                    let val = unquote_yaml_scalar(v);
                    let Ok(cid) = key.parse::<usize>() else {
                        return BTreeMap::new();
                    };
                    if !is_ascii_uint(&key) || val.is_empty() {
                        return BTreeMap::new();
                    }
                    result.insert(cid, val);
                }
                return result;
            }
            return BTreeMap::new();
        }

        let mut result = BTreeMap::new();
        let mut seq_index = 0usize;
        for &follow in &lines[index + 1..] {
            let cleaned = strip_yaml_comment(follow);
            if cleaned.trim().is_empty() {
                continue;
            }
            let indent = expand_tabs_indent(cleaned);
            if indent <= base_indent {
                break;
            }
            let stripped = cleaned.trim();
            if let Some(seq_val) = stripped.strip_prefix("- ") {
                let name = unquote_yaml_scalar(seq_val);
                if !name.is_empty() {
                    result.insert(seq_index, name);
                }
                seq_index += 1;
            } else if let Some((k_part, v_part)) = stripped.split_once(':') {
                let key = unquote_yaml_scalar(k_part);
                if !is_ascii_uint(&key) {
                    break;
                }
                if let Ok(cid) = key.parse::<usize>() {
                    let name = unquote_yaml_scalar(v_part);
                    if !name.is_empty() {
                        result.insert(cid, name);
                    }
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        if !result.is_empty() {
            return result;
        }
    }
    BTreeMap::new()
}

fn metadata_directories(label_path: &Path) -> Vec<PathBuf> {
    let Some(start) = label_path.parent() else {
        return Vec::new();
    };
    let mut dirs = vec![start.to_path_buf()];
    let mut current = start;
    for _ in 0..4 {
        let Some(parent) = current.parent() else {
            break;
        };
        if parent == current {
            break;
        }
        let dir_name = current
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default();
        if dir_name.eq_ignore_ascii_case("labels") || dir_name.eq_ignore_ascii_case("txt") {
            let cur_buf = current.to_path_buf();
            if !dirs.contains(&cur_buf) {
                dirs.push(cur_buf);
            }
            let par_buf = parent.to_path_buf();
            if !dirs.contains(&par_buf) {
                dirs.push(par_buf);
            }
            break;
        }
        current = parent;
    }
    dirs
}

pub fn load_yolo_class_names(label_path: &Path) -> BTreeMap<usize, String> {
    for dir in metadata_directories(label_path) {
        let classes_file = dir.join("classes.txt");
        if classes_file.is_file() {
            if let Ok(raw) = fs::read_to_string(&classes_file) {
                let text = raw.strip_prefix('\u{feff}').unwrap_or(&raw);
                let mut lines: Vec<&str> = text.lines().collect();
                while lines.last().is_some_and(|l| l.trim().is_empty()) {
                    lines.pop();
                }
                let names: BTreeMap<usize, String> = lines
                    .into_iter()
                    .enumerate()
                    .filter_map(|(i, line)| {
                        let t = line.trim();
                        if t.is_empty() {
                            None
                        } else {
                            Some((i, t.to_string()))
                        }
                    })
                    .collect();
                if !names.is_empty() {
                    return names;
                }
            }
        }
        for filename in YAML_METADATA_NAMES {
            let yaml_file = dir.join(filename);
            if yaml_file.is_file() {
                if let Ok(raw) = fs::read_to_string(&yaml_file) {
                    let text = raw.strip_prefix('\u{feff}').unwrap_or(&raw);
                    let names = parse_yaml_names(text);
                    if !names.is_empty() {
                        return names;
                    }
                }
            }
        }
    }
    BTreeMap::new()
}

fn resolve_read_label(
    class_id: usize,
    class_names: &BTreeMap<usize, String>,
    catalog: Option<&LabelCatalog>,
) -> String {
    if let Some(raw) = class_names.get(&class_id) {
        if let Some(cat) = catalog {
            if let Ok(resolved) = cat.resolve(raw) {
                let collisions = class_names
                    .values()
                    .filter(|name| cat.resolve(name).ok().as_ref() == Some(&resolved))
                    .count();
                if collisions == 1 {
                    return resolved;
                }
            }
        }
        return raw.clone();
    }
    if let Some(cat) = catalog {
        if let Some(rec) = cat.records().get(class_id) {
            return rec.name.clone();
        }
    }
    class_id.to_string()
}

fn resolve_write_class_id(
    label: &str,
    class_names: &BTreeMap<usize, String>,
    catalog: Option<&LabelCatalog>,
) -> Result<usize> {
    let text = label.trim();
    if text.is_empty() {
        return Err(AnomaError::validation("标签不能为空"));
    }

    let exact: Vec<usize> = class_names
        .iter()
        .filter_map(|(&cid, name)| if name == text { Some(cid) } else { None })
        .collect();
    if exact.len() == 1 {
        return Ok(exact[0]);
    }

    if let Some(cat) = catalog {
        if !class_names.is_empty() {
            let mapped: Vec<usize> = class_names
                .iter()
                .filter_map(|(&cid, name)| {
                    if cat.resolve(name).ok().as_deref() == Some(text) {
                        Some(cid)
                    } else {
                        None
                    }
                })
                .collect();
            if mapped.len() == 1 {
                return Ok(mapped[0]);
            }
        }
        for (index, record) in cat.records().iter().enumerate() {
            if record.name == text {
                return Ok(index);
            }
        }
    }

    if is_ascii_uint(text) {
        if let Ok(cid) = text.parse::<usize>() {
            return Ok(cid);
        }
    }

    if let Some(cat) = catalog {
        if let Ok(resolved) = cat.resolve(text) {
            if resolved != text {
                let exact: Vec<usize> = class_names
                    .iter()
                    .filter_map(|(&cid, name)| if name == &resolved { Some(cid) } else { None })
                    .collect();
                if exact.len() == 1 {
                    return Ok(exact[0]);
                }
                if !class_names.is_empty() {
                    let mapped: Vec<usize> = class_names
                        .iter()
                        .filter_map(|(&cid, name)| {
                            if cat.resolve(name).ok().as_ref() == Some(&resolved) {
                                Some(cid)
                            } else {
                                None
                            }
                        })
                        .collect();
                    if mapped.len() == 1 {
                        return Ok(mapped[0]);
                    }
                }
                for (index, record) in cat.records().iter().enumerate() {
                    if record.name == resolved {
                        return Ok(index);
                    }
                }
            }
        }
    }

    Err(AnomaError::validation(format!(
        "YOLO TXT 标签仅支持整数类别编号，无法将“{text}”映射为编号。请在“缺陷种类与别名”中添加该类别，或输入非负整数编号。"
    )))
}

fn round6(v: f64) -> f64 {
    (v * 1_000_000.0).round() / 1_000_000.0
}

#[derive(Debug, Clone)]
struct OriginalYoloLine {
    raw_line: String,
    class_id: usize,
    coord_tokens: [String; 4],
    conf_token: Option<String>,
}

#[derive(Debug, Clone)]
pub struct AnnotationTxt {
    pub path: PathBuf,
    source: Option<Vec<u8>>,
    newline: &'static str,
    bom: bool,
    image_size: Option<(u64, u64)>,
    image_path: Option<PathBuf>,
    catalog: Option<LabelCatalog>,
    class_names: BTreeMap<usize, String>,
    original_lines: Vec<OriginalYoloLine>,
    original: Vec<AnnotationBox>,
    pub boxes: Vec<AnnotationBox>,
}

impl AnnotationTxt {
    pub fn open_path(
        path: &Path,
        must_exist: bool,
        image_size: Option<(u64, u64)>,
        image_path: Option<&Path>,
        catalog: Option<&LabelCatalog>,
        class_names: Option<BTreeMap<usize, String>>,
    ) -> Result<Self> {
        let source = {
            let _guard = XML_IO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            match fs::read(path) {
                Ok(bytes) => Some(bytes),
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                    if must_exist {
                        return Err(AnomaError::NotFound(path.to_path_buf()));
                    }
                    None
                }
                Err(err) => return Err(AnomaError::Io(err)),
            }
        };
        Self::from_bytes(
            path.to_path_buf(),
            source,
            image_size,
            image_path.map(Path::to_path_buf),
            catalog.cloned(),
            class_names,
        )
    }

    pub fn from_bytes(
        path: PathBuf,
        source: Option<Vec<u8>>,
        mut image_size: Option<(u64, u64)>,
        image_path: Option<PathBuf>,
        catalog: Option<LabelCatalog>,
        class_names: Option<BTreeMap<usize, String>>,
    ) -> Result<Self> {
        let raw = source.as_deref();
        let newline = if raw.is_some_and(|b| b.windows(2).any(|w| w == b"\r\n")) {
            "\r\n"
        } else {
            "\n"
        };
        let bom = raw.is_some_and(|b| b.starts_with(b"\xef\xbb\xbf"));
        let class_names = class_names.unwrap_or_else(|| load_yolo_class_names(&path));

        let mut original_lines = Vec::new();
        let mut original = Vec::new();

        if let Some(bytes) = raw {
            let without_bom = bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(bytes);
            let text = std::str::from_utf8(without_bom).map_err(|e| {
                AnomaError::validation(format!("TXT 标签编码无效，需要 UTF-8 文本：{e}"))
            })?;

            let entries: Vec<(usize, &str)> = text
                .lines()
                .enumerate()
                .filter_map(|(i, line)| {
                    let s = line.trim();
                    if s.is_empty() {
                        None
                    } else {
                        Some((i + 1, s))
                    }
                })
                .collect();

            if !entries.is_empty() {
                let (img_w, img_h) = require_image_size(&mut image_size, image_path.as_deref())?;
                let fw = img_w as f64;
                let fh = img_h as f64;

                for (index, (line_no, stripped)) in entries.into_iter().enumerate() {
                    let parts: Vec<&str> = stripped.split_whitespace().collect();
                    if parts.len() != 5 && parts.len() != 6 {
                        return Err(AnomaError::validation(format!(
                            "TXT 第 {line_no} 行格式无效，需要 5 列（类别 cx cy w h）或 6 列（含置信度）"
                        )));
                    }
                    if !is_ascii_uint(parts[0]) {
                        return Err(AnomaError::validation(format!(
                            "TXT 第 {line_no} 行的类别编号无效：{}",
                            parts[0]
                        )));
                    }
                    let class_id: usize = parts[0].parse().map_err(|_| {
                        AnomaError::validation(format!(
                            "TXT 第 {line_no} 行的类别编号无效：{}",
                            parts[0]
                        ))
                    })?;

                    let parse_f64 = |tok: &str| -> Result<f64> {
                        tok.parse::<f64>().map_err(|_| {
                            AnomaError::validation(format!("TXT 第 {line_no} 行的坐标或尺寸无效"))
                        })
                    };
                    let cx = parse_f64(parts[1])?;
                    let cy = parse_f64(parts[2])?;
                    let bw = parse_f64(parts[3])?;
                    let bh = parse_f64(parts[4])?;

                    if !cx.is_finite()
                        || !cy.is_finite()
                        || !bw.is_finite()
                        || !bh.is_finite()
                        || bw <= 0.0
                        || bh <= 0.0
                        || !(-NORM_TOLERANCE..=1.0 + NORM_TOLERANCE).contains(&cx)
                        || !(-NORM_TOLERANCE..=1.0 + NORM_TOLERANCE).contains(&cy)
                        || bw > 1.0 + NORM_TOLERANCE
                        || bh > 1.0 + NORM_TOLERANCE
                    {
                        return Err(AnomaError::validation(format!(
                            "TXT 第 {line_no} 行的归一化坐标或尺寸无效"
                        )));
                    }

                    let (conf, conf_token) = if parts.len() == 6 {
                        let cv: f64 = parts[5].parse().map_err(|_| {
                            AnomaError::validation(format!(
                                "TXT 第 {line_no} 行的置信度无效：{}",
                                parts[5]
                            ))
                        })?;
                        if !cv.is_finite() {
                            return Err(AnomaError::validation(format!(
                                "TXT 第 {line_no} 行的置信度无效：{}",
                                parts[5]
                            )));
                        }
                        (parts[5].to_string(), Some(parts[5].to_string()))
                    } else {
                        (String::new(), None)
                    };

                    let pw = round6(bw * fw);
                    let ph = round6(bh * fh);
                    let px = round6((cx - bw / 2.0) * fw);
                    let py = round6((cy - bh / 2.0) * fh);
                    if pw <= 0.0 || ph <= 0.0 {
                        return Err(AnomaError::validation(format!(
                            "TXT 第 {line_no} 行的框尺寸过小"
                        )));
                    }

                    let label = resolve_read_label(class_id, &class_names, catalog.as_ref());
                    original_lines.push(OriginalYoloLine {
                        raw_line: stripped.to_string(),
                        class_id,
                        coord_tokens: [
                            parts[1].to_string(),
                            parts[2].to_string(),
                            parts[3].to_string(),
                            parts[4].to_string(),
                        ],
                        conf_token,
                    });
                    original.push(AnnotationBox {
                        source_id: Some(index),
                        label,
                        bbox: [px, py, pw, ph],
                        color: String::new(),
                        confidence: conf,
                    });
                }
            }
        }

        let boxes = original.clone();
        Ok(Self {
            path,
            source,
            newline,
            bom,
            image_size,
            image_path,
            catalog,
            class_names,
            original_lines,
            original,
            boxes,
        })
    }

    pub fn exists(&self) -> bool {
        self.source.is_some()
    }

    pub fn is_empty_for_auto_cleanup(&self) -> bool {
        if !self.exists() || !self.boxes.is_empty() || !self.original.is_empty() {
            return false;
        }
        let Some(bytes) = self.source.as_deref() else {
            return false;
        };
        let without_bom = bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(bytes);
        matches!(std::str::from_utf8(without_bom), Ok(text) if text.trim().is_empty())
    }

    pub fn image_size(&self) -> Option<(u64, u64)> {
        self.image_size
    }

    pub fn class_names(&self) -> &BTreeMap<usize, String> {
        &self.class_names
    }

    fn format_yolo_bbox(&mut self, bbox: [f64; 4]) -> Result<[String; 4]> {
        let (img_w, img_h) = require_image_size(&mut self.image_size, self.image_path.as_deref())?;
        let [x, y, w, h] = bbox;
        if !x.is_finite() || !y.is_finite() || !w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0 {
            return Err(AnomaError::validation("标注框坐标或尺寸无效"));
        }
        let fw = img_w as f64;
        let fh = img_h as f64;
        let cx = (x + w / 2.0) / fw;
        let cy = (y + h / 2.0) / fh;
        let bw = w / fw;
        let bh = h / fh;
        Ok([
            format!("{cx:.6}"),
            format!("{cy:.6}"),
            format!("{bw:.6}"),
            format!("{bh:.6}"),
        ])
    }

    pub fn save(&mut self, boxes: &[AnnotationBox], catalog: Option<&LabelCatalog>) -> Result<()> {
        if boxes.is_empty() {
            delete_annotation_file(&self.path, self.source.as_deref(), "TXT 标签")?;
            self.source = None;
            self.boxes.clear();
            return Ok(());
        }
        if self.exists() && boxes == self.boxes.as_slice() {
            return Ok(());
        }

        let active_catalog = catalog.cloned().or_else(|| self.catalog.clone());

        let mut seen_ids = HashSet::new();
        let mut prev_id: Option<usize> = None;
        for b in boxes {
            if let Some(sid) = b.source_id {
                if sid >= self.original.len()
                    || !seen_ids.insert(sid)
                    || prev_id.is_some_and(|p| sid < p)
                {
                    return Err(AnomaError::validation("待保存的框与打开的 TXT 标注行不对应"));
                }
                prev_id = Some(sid);
            }
        }

        let mut lines = Vec::with_capacity(boxes.len());
        for b in boxes {
            if let Some(index) = b.source_id {
                let orig = &self.original[index];
                let orig_line = self.original_lines[index].clone();
                let same_label = b.label == orig.label;
                let same_bbox = b.bbox == orig.bbox;
                if same_label && same_bbox {
                    lines.push(orig_line.raw_line);
                    continue;
                }
                let class_id = if same_label {
                    orig_line.class_id
                } else {
                    resolve_write_class_id(&b.label, &self.class_names, active_catalog.as_ref())?
                };
                let coords = if same_bbox {
                    orig_line.coord_tokens
                } else {
                    self.format_yolo_bbox(b.bbox)?
                };
                let mut row = format!(
                    "{class_id} {} {} {} {}",
                    coords[0], coords[1], coords[2], coords[3]
                );
                if let Some(conf) = orig_line.conf_token {
                    row.push(' ');
                    row.push_str(&conf);
                }
                lines.push(row);
            } else {
                let class_id =
                    resolve_write_class_id(&b.label, &self.class_names, active_catalog.as_ref())?;
                let coords = self.format_yolo_bbox(b.bbox)?;
                lines.push(format!(
                    "{class_id} {} {} {} {}",
                    coords[0], coords[1], coords[2], coords[3]
                ));
            }
        }

        let mut encoded = Vec::new();
        if self.bom {
            encoded.extend_from_slice(b"\xef\xbb\xbf");
        }
        if !lines.is_empty() {
            let joined = format!("{}{}", lines.join(self.newline), self.newline);
            encoded.extend_from_slice(joined.as_bytes());
        }

        write_annotation_bytes(&self.path, &encoded, self.source.as_deref(), "TXT 标签")?;
        self.source = Some(encoded);
        self.boxes = boxes.to_vec();
        Ok(())
    }
}

fn require_image_size(
    cached: &mut Option<(u64, u64)>,
    image_path: Option<&Path>,
) -> Result<(u64, u64)> {
    if cached.is_none() {
        if let Some(p) = image_path {
            *cached = Some(probe_image_dimensions(p)?);
        }
    }
    match *cached {
        Some((w, h)) if w > 0 && h > 0 => Ok((w, h)),
        _ => Err(AnomaError::validation(
            "读取或保存 YOLO TXT 标签需要有效的图片尺寸。",
        )),
    }
}
