use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{AnomaError, Result};
use crate::fs_atomic::write_json_atomic;

pub const DEFAULT_LABELS: [(&str, &str, &str); 4] = [
    ("掉漆", "1", "drop_paint"),
    ("划痕", "2", "scratch"),
    ("污渍", "3", "stain"),
    ("其他", "4", "other"),
];

pub fn label_color(label: &str) -> String {
    match label {
        "掉漆" => "#FFFF00".to_string(),
        "划痕" => "#FF0000".to_string(),
        "污渍" => "#0000FF".to_string(),
        "其他" => "#00FF00".to_string(),
        _ => {
            let sum: u64 = label.chars().map(|c| (c as u64).wrapping_mul(37)).sum();
            let h = (sum % 360) as f64;
            let s = 180.0 / 255.0;
            let v = 1.0_f64;
            let c = v * s;
            let x = c * (1.0 - ((h / 60.0) % 2.0 - 1.0).abs());
            let m = v - c;
            let (r1, g1, b1) = match h as u32 {
                0..=59 => (c, x, 0.0),
                60..=119 => (x, c, 0.0),
                120..=179 => (0.0, c, x),
                180..=239 => (0.0, x, c),
                240..=299 => (x, 0.0, c),
                _ => (c, 0.0, x),
            };
            let r = ((r1 + m) * 255.0).round().clamp(0.0, 255.0) as u8;
            let g = ((g1 + m) * 255.0).round().clamp(0.0, 255.0) as u8;
            let b = ((b1 + m) * 255.0).round().clamp(0.0, 255.0) as u8;
            format!("#{r:02x}{g:02x}{b:02x}")
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LabelRecord {
    pub name: String,
    #[serde(default)]
    pub aliases: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LabelCatalog {
    records: Vec<LabelRecord>,
    names: HashSet<String>,
    aliases: HashMap<String, String>,
}

impl Default for LabelCatalog {
    fn default() -> Self {
        Self::defaults()
    }
}

impl LabelCatalog {
    pub const VERSION: u32 = 2;

    pub fn defaults() -> Self {
        let records = DEFAULT_LABELS
            .iter()
            .map(|(name, id, en)| LabelRecord {
                name: (*name).to_string(),
                aliases: vec![(*id).to_string(), (*en).to_string()],
            })
            .collect();
        Self::new(records).expect("built-in defaults must be valid")
    }

    pub fn empty() -> Self {
        Self {
            records: Vec::new(),
            names: HashSet::new(),
            aliases: HashMap::new(),
        }
    }

    pub fn new(raw_records: Vec<LabelRecord>) -> Result<Self> {
        let mut records = Vec::with_capacity(raw_records.len());
        let mut names = HashSet::with_capacity(raw_records.len());
        let mut aliases = HashMap::new();

        for (index, record) in raw_records.into_iter().enumerate() {
            let name = non_empty_trimmed(&record.name, &format!("第 {} 个类别名称", index + 1))?;
            if !names.insert(name.clone()) {
                return Err(AnomaError::validation(format!("类别名称重复：{name}")));
            }
            let mut clean_aliases = Vec::with_capacity(record.aliases.len());
            for alias in record.aliases {
                clean_aliases.push(non_empty_trimmed(&alias, "别名")?);
            }
            records.push(LabelRecord {
                name,
                aliases: clean_aliases,
            });
        }

        // Collect all canonical names first so aliases cannot shadow any canonical name.
        for record in &records {
            for alias in &record.aliases {
                if names.contains(alias) {
                    return Err(AnomaError::validation(format!(
                        "别名“{alias}”与类别名称重复。"
                    )));
                }
                if aliases.contains_key(alias) {
                    return Err(AnomaError::validation(format!("别名重复：{alias}")));
                }
                aliases.insert(alias.clone(), record.name.clone());
            }
        }

        Ok(Self {
            records,
            names,
            aliases,
        })
    }

    pub fn from_config(config: &serde_json::Map<String, Value>, fallback: &LabelCatalog) -> Result<Self> {
        let version = match config.get("label_catalog_version") {
            Some(Value::Number(num)) => {
                let Some(v) = num.as_u64() else {
                    return Err(AnomaError::validation(format!(
                        "不支持的类别表版本：{num}"
                    )));
                };
                if !(1..=Self::VERSION as u64).contains(&v) {
                    return Err(AnomaError::validation(format!(
                        "不支持的类别表版本：{v}"
                    )));
                }
                Some(v as u32)
            }
            Some(other) => {
                return Err(AnomaError::validation(format!(
                    "不支持的类别表版本：{other}"
                )));
            }
            None => None,
        };

        let Some(raw_catalog) = config.get("label_catalog") else {
            return Ok(fallback.clone());
        };

        let parsed_records: Vec<LabelRecord> = serde_json::from_value(raw_catalog.clone())
            .map_err(|_| AnomaError::validation("缺陷类别格式无效。"))?;
        let catalog = Self::new(parsed_records)?;

        if version == Some(Self::VERSION) {
            return Ok(catalog);
        }

        let old_defaults: Vec<LabelRecord> = DEFAULT_LABELS
            .iter()
            .enumerate()
            .map(|(i, (name, _, en))| LabelRecord {
                name: (*name).to_string(),
                aliases: vec![i.to_string(), (*en).to_string()],
            })
            .collect();
        if catalog.records == old_defaults {
            return Ok(Self::defaults());
        }
        if version.is_some() {
            return Ok(catalog);
        }

        // Pre-versioned catalogs inherited any unoccupied built-in shortcuts.
        let mut ordered = catalog.records.clone();
        let mut index_by_name: HashMap<String, usize> = ordered
            .iter()
            .enumerate()
            .map(|(idx, r)| (r.name.clone(), idx))
            .collect();
        let mut occupied: HashSet<String> = catalog.names.union(&catalog.aliases.keys().cloned().collect()).cloned().collect();

        for (name, class_id, model_label) in DEFAULT_LABELS {
            if catalog.aliases.contains_key(name) {
                continue;
            }
            let idx = if let Some(&existing) = index_by_name.get(name) {
                existing
            } else {
                let next = ordered.len();
                ordered.push(LabelRecord {
                    name: name.to_string(),
                    aliases: Vec::new(),
                });
                index_by_name.insert(name.to_string(), next);
                occupied.insert(name.to_string());
                next
            };
            for candidate in [class_id, model_label] {
                if !occupied.contains(candidate) {
                    ordered[idx].aliases.push(candidate.to_string());
                    occupied.insert(candidate.to_string());
                }
            }
        }
        Self::new(ordered)
    }

    pub fn resolve(&self, text: &str) -> Result<String> {
        let token = non_empty_trimmed(text, "标签")?;
        Ok(self
            .aliases
            .get(&token)
            .cloned()
            .unwrap_or(token))
    }

    pub fn has_longer_token(&self, prefix: &str) -> bool {
        self.names
            .iter()
            .chain(self.aliases.keys())
            .any(|token| token != prefix && token.starts_with(prefix))
    }

    pub fn records(&self) -> &[LabelRecord] {
        &self.records
    }

    pub fn to_vec(&self) -> Vec<LabelRecord> {
        self.records.clone()
    }
}

fn non_empty_trimmed(value: &str, description: &str) -> Result<String> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Err(AnomaError::validation(format!(
            "{description}不能为空，且必须是文字。"
        )));
    }
    Ok(trimmed.to_string())
}

/// Canonical bounding box representation across XML, YOLO TXT, and legacy JSON sidecars.
/// Coordinates are `[x, y, width, height]` in original image pixel coordinates (`f64` for lossless YOLO/XML support).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnnotationBox {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_id: Option<usize>,
    pub label: String,
    pub bbox: [f64; 4],
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub color: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub confidence: String,
}

impl AnnotationBox {
    pub fn new(label: impl Into<String>, bbox: [f64; 4]) -> Self {
        Self {
            source_id: None,
            label: label.into(),
            bbox,
            color: String::new(),
            confidence: String::new(),
        }
    }
}

/// Legacy adjacent `.annotations.json` sidecar reader/writer (`AnnotationStore` parity).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LegacySidecarDocument {
    pub version: u32,
    pub image: String,
    pub width: u64,
    pub height: u64,
    pub boxes: Vec<LegacyIntBox>,
    #[serde(default)]
    pub label_catalog: Vec<LabelRecord>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LegacyIntBox {
    pub label: String,
    pub bbox: [i64; 4],
}

pub struct AnnotationStore;

impl AnnotationStore {
    pub const VERSION: u32 = 1;

    pub fn sidecar_path(image_path: &Path) -> PathBuf {
        let mut os = image_path.as_os_str().to_os_string();
        os.push(".annotations.json");
        PathBuf::from(os)
    }

    pub fn validate_boxes(boxes: &[LegacyIntBox], width: u64, height: u64) -> Result<Vec<AnnotationBox>> {
        if width == 0 || height == 0 {
            return Err(AnomaError::validation("原图宽高必须大于 0。"));
        }
        let mut out = Vec::with_capacity(boxes.len());
        for (idx, b) in boxes.iter().enumerate() {
            let label = non_empty_trimmed(&b.label, &format!("第 {} 个框的标签", idx + 1))?;
            let [x, y, w, h] = b.bbox;
            if x < 0 || y < 0 || w < 1 || h < 1 {
                return Err(AnomaError::validation(format!(
                    "第 {} 个框的坐标无效。",
                    idx + 1
                )));
            }
            if (x as u64).saturating_add(w as u64) > width
                || (y as u64).saturating_add(h as u64) > height
            {
                return Err(AnomaError::validation(format!(
                    "第 {} 个标注框超出原图范围（{width} × {height}）。",
                    idx + 1
                )));
            }
            out.push(AnnotationBox::new(
                label,
                [x as f64, y as f64, w as f64, h as f64],
            ));
        }
        Ok(out)
    }

    pub fn load_boxes_if_exists(image_path: &Path, width: u64, height: u64) -> Result<Option<Vec<AnnotationBox>>> {
        let sidecar = Self::sidecar_path(image_path);
        let raw = match fs::read_to_string(&sidecar) {
            Ok(text) => text,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(err) => return Err(AnomaError::Io(err)),
        };
        let stripped = raw.strip_prefix('\u{feff}').unwrap_or(&raw);
        let doc: LegacySidecarDocument = serde_json::from_str(stripped).map_err(|e| {
            AnomaError::validation(format!("标注文件损坏：{}\n{e}", sidecar.display()))
        })?;
        if doc.version != Self::VERSION {
            return Err(AnomaError::validation(format!(
                "不支持的标注文件版本：{}",
                doc.version
            )));
        }
        let expected_name = image_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default();
        if doc.image != expected_name {
            return Err(AnomaError::validation(
                "标注文件中的图片名称与当前图片不一致。",
            ));
        }
        if (doc.width, doc.height) != (width, height) {
            return Err(AnomaError::validation(
                "标注文件中的图片尺寸与当前图片不一致；请确认图片未被缩放或替换。",
            ));
        }
        Self::validate_boxes(&doc.boxes, width, height).map(Some)
    }

    pub fn save_sidecar(
        image_path: &Path,
        width: u64,
        height: u64,
        boxes: &[LegacyIntBox],
        catalog: &LabelCatalog,
    ) -> Result<PathBuf> {
        let _ = Self::validate_boxes(boxes, width, height)?;
        let sidecar = Self::sidecar_path(image_path);
        let doc = LegacySidecarDocument {
            version: Self::VERSION,
            image: image_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or_default()
                .to_string(),
            width,
            height,
            boxes: boxes.to_vec(),
            label_catalog: catalog.to_vec(),
        };
        write_json_atomic(&sidecar, &doc)?;
        Ok(sidecar)
    }
}
