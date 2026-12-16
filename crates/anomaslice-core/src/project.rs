use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::path::{Path, PathBuf};

use md5::{Digest as _, Md5};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::Sha256;

use crate::catalog::{LabelCatalog, LegacyIntBox};
use crate::error::{AnomaError, Result};
use crate::fs_atomic::{write_json_atomic, FileLockGuard, EXPORT_MARKER};
use crate::slicer::GrayMask;

fn normalize_path_identity(path: &str) -> String {
    let p = Path::new(path);
    let abs = if p.is_absolute() {
        p.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|c| c.join(p))
            .unwrap_or_else(|_| p.to_path_buf())
    };
    let s = abs.to_string_lossy();
    if cfg!(windows) {
        s.replace('/', "\\").to_lowercase()
    } else {
        s.into_owned()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RawProjectFile {
    version: String,
    images: Vec<String>,
    #[serde(default = "default_current_index")]
    current_index: i64,
    config: Map<String, Value>,
    #[serde(default)]
    annotations: HashMap<String, Vec<LegacyIntBox>>,
    #[serde(default)]
    normal_files: Vec<String>,
    #[serde(default)]
    abnormal_files: Vec<String>,
    #[serde(default)]
    masks: HashMap<String, String>,
}

fn default_current_index() -> i64 {
    -1
}

fn read_project_json(path: &Path) -> Result<RawProjectFile> {
    let text = fs::read_to_string(path)?;
    let val: Value = serde_json::from_str(&text)
        .map_err(|e| AnomaError::validation(format!("工程文件 JSON 解析失败：{e}")))?;
    let Some(obj) = val.as_object() else {
        return Err(AnomaError::validation(
            "这不是 AnomaSlice 工程文件；图片标注 JSON 请通过打开对应图片载入。",
        ));
    };
    if !obj.contains_key("images") || !obj.contains_key("config") {
        return Err(AnomaError::validation(
            "这不是 AnomaSlice 工程文件；图片标注 JSON 请通过打开对应图片载入。",
        ));
    }
    let version = obj
        .get("version")
        .and_then(Value::as_str)
        .unwrap_or_default();
    if version != "1.0" && version != "1.1" {
        return Err(AnomaError::validation("不支持的 AnomaSlice 工程版本。"));
    }
    if !obj["config"].is_object() {
        return Err(AnomaError::validation("工程参数 config 必须是 JSON 对象。"));
    }
    let parsed: RawProjectFile = serde_json::from_value(val)
        .map_err(|e| AnomaError::validation(format!("工程文件结构无效：{e}")))?;
    Ok(parsed)
}

/// Backwards-compatible v1.0/v1.1 project store with lazy on-demand mask decoding
/// so 10,000+ image projects stay lightweight in RAM.
#[derive(Debug, Clone, Default)]
pub struct ProjectManager {
    pub project_path: Option<PathBuf>,
    pub images: Vec<String>,
    patch_stems: HashMap<String, String>,
    /// Disk-backed relative mask paths (`image_path -> relative_png_path`), decoded lazily on demand!
    disk_mask_rel_paths: HashMap<String, String>,
    /// Dirty or active in-memory masks (`image_path -> GrayMask`).
    loaded_masks: HashMap<String, GrayMask>,
    saved_masks: HashMap<String, GrayMask>,
    pub annotations: HashMap<String, Vec<LegacyIntBox>>,
    pub current_index: i64,
    pub config: Map<String, Value>,
    saved_catalog_snapshot: Map<String, Value>,
    pub normal_dir: Option<String>,
    pub abnormal_dir: Option<String>,
}

impl ProjectManager {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_images(&mut self, images: Vec<String>) {
        self.images = images;
        let mut stems: HashMap<String, String> = HashMap::with_capacity(self.images.len());
        let mut counts: HashMap<String, usize> = HashMap::new();

        for img in &self.images {
            let stem = Path::new(img)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("image")
                .to_string();
            *counts.entry(stem.to_lowercase()).or_insert(0) += 1;
            stems.insert(img.clone(), stem);
        }

        let mut reserved: std::collections::HashSet<String> = counts.keys().cloned().collect();
        self.patch_stems.clear();

        let mut duplicates: Vec<String> = self
            .images
            .iter()
            .filter(|img| {
                let s = stems[*img].to_lowercase();
                counts.get(&s).copied().unwrap_or(0) > 1
            })
            .cloned()
            .collect();
        duplicates.sort();

        for img in duplicates {
            let identity = normalize_path_identity(&img);
            let mut hasher = Sha256::new();
            hasher.update(identity.as_bytes());
            let digest = format!("{:x}", hasher.finalize());
            let prefix: String = stems[&img].chars().take(32).collect();
            let mut candidate = format!("{prefix}~{}", &digest[..20]);
            while reserved.contains(&candidate.to_lowercase()) {
                candidate.push('~');
            }
            reserved.insert(candidate.to_lowercase());
            self.patch_stems.insert(img, candidate);
        }
    }

    pub fn patch_stem(&self, image: &str) -> String {
        if let Some(s) = self.patch_stems.get(image) {
            return s.clone();
        }
        Path::new(image)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("image")
            .to_string()
    }

    pub fn set_mask(&mut self, image_path: impl Into<String>, mask: GrayMask) {
        self.loaded_masks.insert(image_path.into(), mask);
    }

    /// Lazily load and cache the mask for `image_path` on demand rather than decoding all project masks at startup.
    pub fn get_mask(&mut self, image_path: &str) -> Result<Option<GrayMask>> {
        if let Some(m) = self.loaded_masks.get(image_path) {
            return Ok(Some(m.clone()));
        }
        let Some(rel_path) = self.disk_mask_rel_paths.get(image_path).cloned() else {
            return Ok(None);
        };
        let Some(proj_path) = &self.project_path else {
            return Ok(None);
        };
        let base_dir = proj_path.parent().unwrap_or_else(|| Path::new("."));
        let full_path = base_dir.join(rel_path);
        if !full_path.exists() {
            return Ok(None);
        }
        let mask = GrayMask::decode_from_path(&full_path)?;
        self.saved_masks
            .entry(image_path.to_string())
            .or_insert_with(|| mask.clone());
        self.loaded_masks.insert(image_path.to_string(), mask.clone());
        Ok(Some(mask))
    }

    pub fn load_project(
        &mut self,
        json_path: &Path,
    ) -> Result<(i64, Map<String, Value>, Vec<String>, Vec<String>)> {
        let data = read_project_json(json_path)?;

        for p in &data.images {
            if p.trim().is_empty() {
                return Err(AnomaError::validation("工程中的图片必须是有效路径列表。"));
            }
        }
        if (!data.images.is_empty()
            && (data.current_index < 0 || (data.current_index as usize) >= data.images.len()))
            || (data.images.is_empty() && data.current_index != -1)
        {
            return Err(AnomaError::validation(
                "工程中的当前图片编号超出图片列表范围。",
            ));
        }

        let mut config = data.config.clone();
        for (key, min, max) in [
            ("patch_width", 1i64, 65536i64),
            ("patch_height", 1, 65536),
            ("stride", 1, 65536),
            ("threshold", 0, 100),
            ("mask_opacity", 0, 100),
            ("mode", 0, 1),
            ("label_catalog_version", 1, LabelCatalog::VERSION as i64),
        ] {
            if let Some(v) = config.get(key) {
                let Some(num) = v.as_i64() else {
                    return Err(AnomaError::validation(format!(
                        "工程参数 {key} 必须是 {min} 至 {max} 的整数。"
                    )));
                };
                if !(min..=max).contains(&num) {
                    return Err(AnomaError::validation(format!(
                        "工程参数 {key} 必须是 {min} 至 {max} 的整数。"
                    )));
                }
            }
        }

        if let Some(raw_cat) = config.get("label_catalog") {
            let parsed = serde_json::from_value(raw_cat.clone())
                .map_err(|_| AnomaError::validation("工程中的类别表格式无效。"))?;
            let cat = LabelCatalog::new(parsed)?;
            config.insert("label_catalog".to_string(), serde_json::to_value(cat.to_vec())?);
        }

        for (img_path, boxes) in &data.annotations {
            if img_path.trim().is_empty() {
                return Err(AnomaError::validation(
                    "工程中的标注必须使用图片路径对应标注框列表。",
                ));
            }
            for b in boxes {
                if b.label.trim().is_empty()
                    || b.bbox[0] < 0
                    || b.bbox[1] < 0
                    || b.bbox[2] <= 0
                    || b.bbox[3] <= 0
                {
                    return Err(AnomaError::validation(
                        "工程中的标注框起点不能为负，宽高必须大于零。",
                    ));
                }
            }
        }

        let abs_proj = if json_path.is_absolute() {
            json_path.to_path_buf()
        } else {
            std::env::current_dir()?.join(json_path)
        };

        self.project_path = Some(abs_proj);
        self.set_images(data.images);
        self.current_index = data.current_index;
        self.saved_catalog_snapshot = catalog_fields(&data.config);
        self.config = config.clone();
        self.annotations = data.annotations;
        self.disk_mask_rel_paths = data.masks;
        self.loaded_masks.clear();
        self.saved_masks.clear();
        self.normal_dir = config
            .get("normal_dir")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        self.abnormal_dir = config
            .get("abnormal_dir")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string);

        Ok((
            self.current_index,
            config,
            data.normal_files,
            data.abnormal_files,
        ))
    }

    pub fn save_project(
        &mut self,
        json_path: &Path,
        current_index: i64,
        config: &Map<String, Value>,
        normal_files: &[String],
        abnormal_files: &[String],
        current_mask: Option<&GrayMask>,
    ) -> Result<()> {
        let abs_json = if json_path.is_absolute() {
            json_path.to_path_buf()
        } else {
            std::env::current_dir()?.join(json_path)
        };

        let mut masks_to_write = self.loaded_masks.clone();
        if let Some(cm) = current_mask {
            if current_index >= 0 && (current_index as usize) < self.images.len() {
                masks_to_write.insert(self.images[current_index as usize].clone(), cm.clone());
            }
        }

        let lock_path = PathBuf::from(format!("{}.lock", abs_json.display()));
        let _lock = FileLockGuard::acquire(&lock_path, "工程文件")?;

        let same_project = self
            .project_path
            .as_ref()
            .is_some_and(|prev| normalize_path_identity(&prev.to_string_lossy()) == normalize_path_identity(&abs_json.to_string_lossy()));

        let previous = if same_project || abs_json.is_file() {
            match read_project_json(&abs_json) {
                Ok(p) => Some(p),
                Err(e) if same_project => return Err(e),
                Err(_) => None,
            }
        } else {
            None
        };

        let existing_paths = previous
            .as_ref()
            .map(|p| p.masks.clone())
            .unwrap_or_default();

        let final_mask_map = if same_project {
            if let Some(prev) = &previous {
                if catalog_fields(&prev.config) != self.saved_catalog_snapshot {
                    return Err(AnomaError::concurrent(
                        "工程的缺陷种类与别名已被其他操作修改，请重新打开工程后再保存。",
                    ));
                }
            }
            let changed: HashMap<String, GrayMask> = masks_to_write
                .iter()
                .filter(|(img, m)| self.saved_masks.get(*img) != Some(*m))
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            let mut merged = existing_paths.clone();
            merged.extend(stage_masks(&abs_json, &changed, &existing_paths)?);
            merged
        } else {
            // When saving to a new location, carry over any unloaded masks from previous disk paths too.
            for img in self.disk_mask_rel_paths.keys().cloned().collect::<Vec<_>>() {
                if !masks_to_write.contains_key(&img) {
                    if let Some(m) = self.get_mask(&img)? {
                        masks_to_write.insert(img, m);
                    }
                }
            }
            stage_masks(&abs_json, &masks_to_write, &existing_paths)?
        };

        let doc = RawProjectFile {
            version: "1.1".to_string(),
            images: self.images.clone(),
            current_index,
            config: config.clone(),
            annotations: self.annotations.clone(),
            normal_files: normal_files.to_vec(),
            abnormal_files: abnormal_files.to_vec(),
            masks: final_mask_map.clone(),
        };
        write_json_atomic(&abs_json, &doc)?;

        self.project_path = Some(abs_json);
        self.current_index = current_index;
        self.config = config.clone();
        self.saved_catalog_snapshot = catalog_fields(config);
        self.disk_mask_rel_paths = final_mask_map;
        for (k, v) in masks_to_write {
            self.saved_masks.insert(k.clone(), v.clone());
            self.loaded_masks.insert(k, v);
        }
        Ok(())
    }
}

fn catalog_fields(config: &Map<String, Value>) -> Map<String, Value> {
    let mut out = Map::new();
    for key in ["label_catalog", "label_catalog_version"] {
        if let Some(v) = config.get(key) {
            out.insert(key.to_string(), v.clone());
        }
    }
    out
}

fn stage_masks(
    json_path: &Path,
    masks: &HashMap<String, GrayMask>,
    existing_paths: &HashMap<String, String>,
) -> Result<HashMap<String, String>> {
    if masks.is_empty() {
        return Ok(HashMap::new());
    }
    let base_dir = json_path.parent().unwrap_or_else(|| Path::new("."));
    let project_name = json_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("project");
    let mask_dir_name = format!("{project_name}_masks");
    let mask_dir = base_dir.join(&mask_dir_name);

    if !mask_dir.exists() {
        fs::create_dir_all(&mask_dir)?;
        let _ = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(mask_dir.join(EXPORT_MARKER));
    }

    let live_identities: std::collections::HashSet<String> = existing_paths
        .values()
        .map(|rel| normalize_path_identity(&base_dir.join(rel).to_string_lossy()))
        .collect();

    let mut out_map = HashMap::with_capacity(masks.len());
    for (img_path, mask) in masks {
        let mut md5 = Md5::new();
        md5.update(img_path.as_bytes());
        let name_hash = format!("{:x}", md5.finalize());
        let base_name = Path::new(img_path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("image");

        let slot1 = format!("{base_name}_{name_hash}.png");
        let slot2 = format!("{base_name}_{name_hash}_next.png");
        let mut chosen_file = None;

        for fname in [slot1, slot2] {
            let candidate = mask_dir.join(&fname);
            let id = normalize_path_identity(&candidate.to_string_lossy());
            if !live_identities.contains(&id) {
                mask.save_png(&candidate, false)?;
                chosen_file = Some(format!("{mask_dir_name}/{fname}"));
                break;
            }
        }

        let rel = chosen_file.ok_or_else(|| {
            AnomaError::validation(format!(
                "工程中的多个掩膜引用了同一图片的保存位置：{img_path}"
            ))
        })?;
        out_map.insert(img_path.clone(), rel);
    }
    Ok(out_map)
}

/// Release selection & SHA-256 verification helper (`update_service.py` parity).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReleaseAssetInfo {
    pub tag: String,
    pub asset_name: String,
    pub size: u64,
    pub sha256: String,
    pub url: String,
}

pub fn parse_semver_triple(version: &str) -> Result<(u32, u32, u32)> {
    let clean = version.trim().strip_prefix('v').unwrap_or(version.trim());
    let parts: Vec<&str> = clean.split('.').collect();
    if parts.len() != 3 || parts.iter().any(|p| p.is_empty() || !p.bytes().all(|b| b.is_ascii_digit())) {
        return Err(AnomaError::validation(format!("无法识别版本号：{version}")));
    }
    let a = parts[0].parse::<u32>().map_err(|_| AnomaError::validation("版本号无效"))?;
    let b = parts[1].parse::<u32>().map_err(|_| AnomaError::validation("版本号无效"))?;
    let c = parts[2].parse::<u32>().map_err(|_| AnomaError::validation("版本号无效"))?;
    Ok((a, b, c))
}

pub fn select_github_release(
    release_json: &Value,
    current_version: &str,
    os_name: &str,
    arch_name: &str,
) -> Result<Option<ReleaseAssetInfo>> {
    let Some(obj) = release_json.as_object() else {
        return Err(AnomaError::validation("GitHub 未返回正式发行版。"));
    };
    if obj.get("draft").and_then(Value::as_bool) != Some(false)
        || obj.get("prerelease").and_then(Value::as_bool) != Some(false)
    {
        return Err(AnomaError::validation("GitHub 未返回正式发行版。"));
    }
    let tag = obj
        .get("tag_name")
        .and_then(Value::as_str)
        .ok_or_else(|| AnomaError::validation("缺少版本标签"))?;
    if parse_semver_triple(tag)? <= parse_semver_triple(current_version)? {
        return Ok(None);
    }

    let arch = arch_name.to_lowercase();
    let expected_name = match (os_name, arch.as_str()) {
        ("windows" | "win32", "amd64" | "x86_64" | "x64") => "AnomaSlice-Windows-x64-Setup.exe".to_string(),
        ("macos" | "darwin", "arm64" | "aarch64") => "AnomaSlice-macOS-arm64.pkg".to_string(),
        ("macos" | "darwin", "x86_64") => "AnomaSlice-macOS-x86_64.pkg".to_string(),
        _ => {
            return Err(AnomaError::validation(format!(
                "当前系统尚无对应的更新包（{os_name}, {arch_name}）。"
            )));
        }
    };

    let assets = obj
        .get("assets")
        .and_then(Value::as_array)
        .ok_or_else(|| AnomaError::validation("缺少构建产物列表"))?;
    let matched: Vec<&Map<String, Value>> = assets
        .iter()
        .filter_map(Value::as_object)
        .filter(|a| a.get("name").and_then(Value::as_str) == Some(expected_name.as_str()))
        .collect();
    if matched.len() != 1 || matched[0].get("state").and_then(Value::as_str) != Some("uploaded") {
        return Err(AnomaError::validation(format!(
            "{tag} 缺少可下载的 {expected_name}。"
        )));
    }
    let asset = matched[0];
    let digest = asset
        .get("digest")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let Some(hex_sha) = digest.strip_prefix("sha256:") else {
        return Err(AnomaError::validation(
            "GitHub 未提供有效的 SHA-256 校验值，无法安装此版本。",
        ));
    };
    if hex_sha.len() != 64 || !hex_sha.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(AnomaError::validation(
            "GitHub 未提供有效的 SHA-256 校验值，无法安装此版本。",
        ));
    }
    let size = asset
        .get("size")
        .and_then(Value::as_u64)
        .filter(|&s| s > 0)
        .ok_or_else(|| AnomaError::validation("更新包的大小无效。"))?;
    let expected_url = format!(
        "https://github.com/get1024/AnomaSlice/releases/download/{tag}/{expected_name}"
    );
    if asset.get("browser_download_url").and_then(Value::as_str) != Some(expected_url.as_str()) {
        return Err(AnomaError::validation("更新包地址与官方发布地址不符。"));
    }

    Ok(Some(ReleaseAssetInfo {
        tag: tag.to_string(),
        asset_name: expected_name,
        size,
        sha256: hex_sha.to_lowercase(),
        url: expected_url,
    }))
}

#[cfg(test)]
mod release_tests {
    use super::*;

    #[test]
    fn selects_native_installers_only_for_newer_stable_versions() {
        for (os, arch, name) in [
            ("windows", "x64", "AnomaSlice-Windows-x64-Setup.exe"),
            ("darwin", "arm64", "AnomaSlice-macOS-arm64.pkg"),
            ("macos", "x86_64", "AnomaSlice-macOS-x86_64.pkg"),
        ] {
            let release = serde_json::json!({
                "tag_name": "v2.0.1", "draft": false, "prerelease": false,
                "assets": [{
                    "name": name, "state": "uploaded", "size": 123,
                    "digest": format!("sha256:{}", "a".repeat(64)),
                    "browser_download_url": format!("https://github.com/get1024/AnomaSlice/releases/download/v2.0.1/{name}")
                }]
            });
            let asset = select_github_release(&release, "2.0.0", os, arch).unwrap().unwrap();
            assert_eq!(asset.asset_name, name);
            assert!(select_github_release(&release, "2.0.1", os, arch).unwrap().is_none());
        }
    }
}
