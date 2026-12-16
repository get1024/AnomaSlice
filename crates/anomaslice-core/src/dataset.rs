use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

use rayon::prelude::*;
use same_file::is_same_file;
use serde::{Deserialize, Serialize};
use walkdir::WalkDir;

use crate::error::{AnomaError, Result};
use crate::fs_atomic::{png_has_export_marker, EXPORT_MARKER};
use crate::image_engine::is_decodable_image_header;

pub const LABEL_EXTENSIONS: [&str; 2] = ["xml", "txt"];
pub const TXT_SUBDIRS: [&str; 2] = ["labels", "txt"];
pub const LABEL_SUBDIRS: [&str; 3] = ["xml", "labels", "txt"];

pub fn is_label_file(path: &Path) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| {
            LABEL_EXTENSIONS
                .iter()
                .any(|&e| ext.eq_ignore_ascii_case(e))
        })
}

pub fn is_ignored_label_file(path: &Path) -> bool {
    path.file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|name| name.eq_ignore_ascii_case("classes.txt"))
}

pub fn yolo_mirror_parts(relative_parent: &Path) -> Option<Vec<String>> {
    let parts: Vec<String> = relative_parent
        .components()
        .filter_map(|c| c.as_os_str().to_str().map(str::to_string))
        .collect();
    for index in (0..parts.len()).rev() {
        if parts[index].eq_ignore_ascii_case("images") {
            let mut mirrored: Vec<String> = parts.iter().map(|p| p.to_lowercase()).collect();
            mirrored[index] = "labels".to_string();
            return Some(mirrored);
        }
    }
    None
}

pub fn yolo_images_parts(relative_parent: &Path) -> Option<Vec<String>> {
    let parts: Vec<String> = relative_parent
        .components()
        .filter_map(|c| c.as_os_str().to_str().map(str::to_string))
        .collect();
    for index in (0..parts.len()).rev() {
        if parts[index].eq_ignore_ascii_case("labels") {
            let mut mirrored = parts;
            mirrored[index] = "images".to_string();
            return Some(mirrored);
        }
    }
    None
}

pub fn label_dataset_root(label_path: &Path) -> PathBuf {
    let Some(parent) = label_path.parent() else {
        return label_path.to_path_buf();
    };
    let ext = label_path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or_default();
    let parent_name = parent
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or_default();

    if ext.eq_ignore_ascii_case("xml") && parent_name.eq_ignore_ascii_case("xml") {
        return parent.parent().unwrap_or(parent).to_path_buf();
    }
    if ext.eq_ignore_ascii_case("txt") {
        if TXT_SUBDIRS.iter().any(|&d| parent_name.eq_ignore_ascii_case(d)) {
            return parent.parent().unwrap_or(parent).to_path_buf();
        }
        let mut current = parent;
        for _ in 0..3 {
            let Some(upper) = current.parent() else {
                break;
            };
            if upper == current {
                break;
            }
            let cur_name = current
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or_default();
            if cur_name.eq_ignore_ascii_case("labels") {
                if let Ok(entries) = fs::read_dir(upper) {
                    let has_images = entries.flatten().any(|child| {
                        child.path().is_dir()
                            && child
                                .file_name()
                                .to_str()
                                .is_some_and(|n| n.eq_ignore_ascii_case("images"))
                    });
                    if has_images {
                        return upper.to_path_buf();
                    }
                }
                break;
            }
            current = upper;
        }
    }
    parent.to_path_buf()
}

pub fn same_path_or_file(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    if let (Ok(ca), Ok(cb)) = (fs::canonicalize(a), fs::canonicalize(b)) {
        if ca == cb {
            return true;
        }
    }
    is_same_file(a, b).unwrap_or(false)
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum NaturalPart {
    Text(String),
    Number(Vec<u8>), // stripped leading zeros decimal digits for unbounded-length integer ordering
}

impl Ord for NaturalPart {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::Text(a), Self::Text(b)) => a.cmp(b),
            (Self::Number(a), Self::Number(b)) => a.len().cmp(&b.len()).then_with(|| a.cmp(b)),
            (Self::Number(_), Self::Text(_)) => Ordering::Less,
            (Self::Text(_), Self::Number(_)) => Ordering::Greater,
        }
    }
}

impl PartialOrd for NaturalPart {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn natural_key(text: &str) -> Vec<NaturalPart> {
    let mut parts = Vec::new();
    let mut cur_text = String::new();
    let mut cur_num: Vec<u8> = Vec::new();
    let mut in_num = false;

    for ch in text.chars() {
        if ch.is_ascii_digit() {
            if !in_num {
                parts.push(NaturalPart::Text(std::mem::take(&mut cur_text)));
                in_num = true;
            }
            cur_num.push(ch as u8);
        } else {
            if in_num {
                let trimmed = trim_leading_zeros(&cur_num);
                parts.push(NaturalPart::Number(trimmed));
                cur_num.clear();
                in_num = false;
            }
            for lower in ch.to_lowercase() {
                cur_text.push(lower);
            }
        }
    }
    if in_num {
        parts.push(NaturalPart::Number(trim_leading_zeros(&cur_num)));
    } else {
        parts.push(NaturalPart::Text(cur_text));
    }
    parts
}

fn trim_leading_zeros(digits: &[u8]) -> Vec<u8> {
    let first_nonzero = digits.iter().position(|&b| b != b'0');
    match first_nonzero {
        Some(idx) => digits[idx..].to_vec(),
        None => vec![b'0'],
    }
}

fn looks_like_generated_export_stem(stem: &str) -> bool {
    // Matches `^\d{6,}_` or `_\d+_\d+$`
    let leading_digits = stem.bytes().take_while(|b| b.is_ascii_digit()).count();
    if leading_digits >= 6 && stem.as_bytes().get(leading_digits) == Some(&b'_') {
        return true;
    }
    let mut rsplit = stem.rsplitn(3, '_');
    if let (Some(y), Some(x), Some(_prefix)) = (rsplit.next(), rsplit.next(), rsplit.next()) {
        if !x.is_empty()
            && !y.is_empty()
            && x.bytes().all(|b| b.is_ascii_digit())
            && y.bytes().all(|b| b.is_ascii_digit())
        {
            return true;
        }
    }
    false
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageEntry {
    pub image: PathBuf,
    pub xml: Option<PathBuf>,
    #[serde(default)]
    pub issue: String,
    pub default_target: Option<PathBuf>,
}

impl ImageEntry {
    pub fn new(image: PathBuf) -> Self {
        Self {
            image,
            xml: None,
            issue: String::new(),
            default_target: None,
        }
    }

    pub fn target(&self) -> Result<PathBuf> {
        if !self.issue.is_empty() {
            return Err(AnomaError::AmbiguousMatch(self.issue.clone()));
        }
        let stem = self
            .image
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("label");
        let parent = self.image.parent().unwrap_or_else(|| Path::new("."));

        let adjacent_xml = self.image.with_extension("xml");
        let nested_xml = parent.join("xml").join(format!("{stem}.xml"));
        let adjacent_txt = self.image.with_extension("txt");
        let nested_labels = parent.join("labels").join(format!("{stem}.txt"));
        let nested_txt = parent.join("txt").join(format!("{stem}.txt"));

        let mut probes = vec![
            adjacent_xml,
            nested_xml.clone(),
            adjacent_txt,
            nested_labels,
            nested_txt,
        ];
        if let Some(def) = &self.default_target {
            probes.push(def.clone());
        }

        let mut matches: Vec<PathBuf> = Vec::new();
        for candidate in probes {
            if candidate.is_file() && !is_ignored_label_file(&candidate) {
                if !matches.iter().any(|existing| same_path_or_file(existing, &candidate)) {
                    matches.push(candidate);
                }
            }
        }

        if let Some(xml) = &self.xml {
            if xml.is_file() {
                matches.retain(|p| !same_path_or_file(p, xml));
            }
            matches.push(xml.clone());
        }

        if matches.len() > 1 {
            return Err(AnomaError::AmbiguousMatch(
                "存在多份同名标签文件，请确认对应文件后重新打开。".to_string(),
            ));
        }

        Ok(matches
            .into_iter()
            .next()
            .or_else(|| self.default_target.clone())
            .unwrap_or(nested_xml))
    }
}

/// Parallel, arbitrary-scale folder scanner supporting 10,000+ / 100,000+ image repositories.
/// Never decodes full image buffers — inspects magic headers & PNG `tEXt` markers across all CPU cores.
pub fn scan_folder(
    root: &Path,
    recursive: bool,
    selected: Option<&Path>,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<ImageEntry>> {
    let root = fs::canonicalize(root)?;
    let selected_canon = match selected {
        Some(p) => Some(fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf())),
        None => None,
    };

    let mut candidate_files: Vec<PathBuf> = Vec::new();
    let mut labels: HashMap<String, Vec<PathBuf>> = HashMap::new();
    let mut dir_by_rel_key: HashMap<Vec<String>, PathBuf> = HashMap::new();

    let mut walker = WalkDir::new(&root).follow_links(false).into_iter();
    while let Some(entry_res) = walker.next() {
        if cancel.is_some_and(|c| c.load(AtomicOrdering::Relaxed)) {
            return Err(AnomaError::Cancelled);
        }
        let entry = entry_res.map_err(|e| {
            AnomaError::Io(
                e.into_io_error()
                    .unwrap_or_else(|| std::io::Error::other("遍历目录失败")),
            )
        })?;
        let path = entry.path();
        if entry.file_type().is_dir() {
            if path != root && path.join(EXPORT_MARKER).exists() {
                walker.skip_current_dir();
                continue;
            }
            if !recursive && path != root {
                let parent_is_root = path.parent() == Some(root.as_path());
                let is_label_subdir = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| LABEL_SUBDIRS.iter().any(|&d| n.eq_ignore_ascii_case(d)));
                if !(parent_is_root && is_label_subdir) {
                    walker.skip_current_dir();
                    continue;
                }
            }
            if let Ok(rel) = path.strip_prefix(&root) {
                let rel_key: Vec<String> = rel
                    .components()
                    .filter_map(|c| c.as_os_str().to_str().map(str::to_lowercase))
                    .collect();
                dir_by_rel_key
                    .entry(rel_key)
                    .or_insert_with(|| path.to_path_buf());
            }
            continue;
        }

        if !entry.file_type().is_file() {
            continue;
        }
        let Some(name_str) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if name_str.starts_with(".anomaslice-write-") && name_str.ends_with(".tmp") {
            continue;
        }

        let ext_lower = path
            .extension()
            .and_then(|s| s.to_str())
            .map(str::to_lowercase)
            .unwrap_or_default();

        if ext_lower == "xml" || (ext_lower == "txt" && !is_ignored_label_file(path)) {
            let stem_key = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or_default()
                .to_lowercase();
            labels.entry(stem_key).or_default().push(path.to_path_buf());
        } else if recursive || path.parent() == Some(root.as_path()) {
            candidate_files.push(path.to_path_buf());
        }
    }

    // Multi-core parallel header probing and export-marker classification!
    let classified: Vec<Option<(bool, String, PathBuf)>> = candidate_files
        .into_par_iter()
        .map(|path| {
            if cancel.is_some_and(|c| c.load(AtomicOrdering::Relaxed)) {
                return None;
            }
            if !is_decodable_image_header(&path) {
                return None;
            }
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or_default();
            let ext_is_png = path
                .extension()
                .and_then(|s| s.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("png"));
            let generated = ext_is_png
                && looks_like_generated_export_stem(stem)
                && png_has_export_marker(&path);
            Some((generated, stem.to_lowercase(), path))
        })
        .collect();

    if cancel.is_some_and(|c| c.load(AtomicOrdering::Relaxed)) {
        return Err(AnomaError::Cancelled);
    }

    let mut images: HashMap<String, Vec<PathBuf>> = HashMap::new();
    let mut exports: HashMap<String, Vec<PathBuf>> = HashMap::new();
    for item in classified.into_iter().flatten() {
        let (generated, stem_key, path) = item;
        if generated {
            exports.entry(stem_key).or_default().push(path);
        } else {
            images.entry(stem_key).or_default().push(path);
        }
    }

    if images.is_empty() {
        images = exports;
    } else if let Some(sel) = &selected_canon {
        let sel_stem = sel
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_lowercase();
        if let Some(matching_exports) = exports.get(&sel_stem) {
            let sel_in_exports = matching_exports.iter().any(|p| same_path_or_file(p, sel));
            if sel_in_exports
                || (is_label_file(sel) && !matching_exports.is_empty() && !images.contains_key(&sel_stem))
            {
                images = exports;
            }
        }
    }

    let mut matched_formats: HashMap<PathBuf, HashSet<String>> = HashMap::new();
    let mut matched_txt_dirs: HashMap<PathBuf, HashSet<PathBuf>> = HashMap::new();
    let mut pending_unmatched: Vec<PathBuf> = Vec::new();
    let mut entries: Vec<ImageEntry> = Vec::new();

    for (stem, group) in &images {
        let candidates = labels.get(stem).cloned().unwrap_or_default();
        let mut nearby: HashMap<&PathBuf, Vec<PathBuf>> = HashMap::new();

        for image in group {
            let img_parent = image.parent().unwrap_or(&root);
            let rel_parent = img_parent.strip_prefix(&root).unwrap_or(Path::new(""));
            let mirror_key = yolo_mirror_parts(rel_parent);

            let matches_for_img: Vec<PathBuf> = candidates
                .iter()
                .filter(|label| {
                    let Some(lbl_parent) = label.parent() else {
                        return false;
                    };
                    let lbl_ext = label
                        .extension()
                        .and_then(|s| s.to_str())
                        .unwrap_or_default();
                    let lbl_parent_name = lbl_parent
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or_default();
                    if lbl_parent == img_parent {
                        return true;
                    }
                    if lbl_ext.eq_ignore_ascii_case("xml")
                        && lbl_parent_name.eq_ignore_ascii_case("xml")
                        && lbl_parent.parent() == Some(img_parent)
                    {
                        return true;
                    }
                    if lbl_ext.eq_ignore_ascii_case("txt")
                        && TXT_SUBDIRS
                            .iter()
                            .any(|&d| lbl_parent_name.eq_ignore_ascii_case(d))
                        && lbl_parent.parent() == Some(img_parent)
                    {
                        return true;
                    }
                    if let Some(mk) = &mirror_key {
                        if lbl_ext.eq_ignore_ascii_case("txt") {
                            if let Ok(lbl_rel) = lbl_parent.strip_prefix(&root) {
                                let lbl_parts: Vec<String> = lbl_rel
                                    .components()
                                    .filter_map(|c| c.as_os_str().to_str().map(str::to_lowercase))
                                    .collect();
                                if &lbl_parts == mk {
                                    return true;
                                }
                            }
                        }
                    }
                    false
                })
                .cloned()
                .collect();

            nearby.insert(image, matches_for_img);
        }

        let mut owners: HashMap<PathBuf, usize> = HashMap::new();
        for matches in nearby.values() {
            for lbl in matches {
                *owners.entry(lbl.clone()).or_insert(0) += 1;
            }
        }

        let mut per_directory: HashMap<PathBuf, usize> = HashMap::new();
        for image in group {
            if let Some(p) = image.parent() {
                *per_directory.entry(p.to_path_buf()).or_insert(0) += 1;
            }
        }

        for image in group {
            let matches = &nearby[image];
            let img_parent = image.parent().unwrap_or(&root).to_path_buf();
            if matches.len() == 1 && owners.get(&matches[0]) == Some(&1) {
                let chosen = matches[0].clone();
                record_matched_format(&img_parent, &chosen, &mut matched_formats, &mut matched_txt_dirs);
                entries.push(ImageEntry {
                    image: image.clone(),
                    xml: Some(chosen),
                    issue: String::new(),
                    default_target: None,
                });
            } else if group.len() == 1 && candidates.len() == 1 {
                let chosen = candidates[0].clone();
                record_matched_format(&img_parent, &chosen, &mut matched_formats, &mut matched_txt_dirs);
                entries.push(ImageEntry {
                    image: image.clone(),
                    xml: Some(chosen),
                    issue: String::new(),
                    default_target: None,
                });
            } else if !matches.is_empty()
                || per_directory.get(&img_parent).copied().unwrap_or(0) > 1
                || candidates.iter().any(|lbl| !owners.contains_key(lbl))
            {
                entries.push(ImageEntry {
                    image: image.clone(),
                    xml: None,
                    issue: "同名图片或标签有多份，无法确定对应关系。".to_string(),
                    default_target: None,
                });
            } else {
                pending_unmatched.push(image.clone());
            }
        }
    }

    for image in pending_unmatched {
        let img_parent = image.parent().unwrap_or(&root);
        let rel_parent = img_parent.strip_prefix(&root).unwrap_or(Path::new(""));
        let mirror_key = yolo_mirror_parts(rel_parent);
        let mut xml_subdir_key: Vec<String> = rel_parent
            .components()
            .filter_map(|c| c.as_os_str().to_str().map(str::to_lowercase))
            .collect();
        xml_subdir_key.push("xml".to_string());

        let img_stem = image
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("label");

        let mut default_target = None;
        if let Some(mk) = mirror_key {
            if let Some(mirror_dir) = dir_by_rel_key.get(&mk) {
                if !dir_by_rel_key.contains_key(&xml_subdir_key) {
                    default_target = Some(mirror_dir.join(format!("{img_stem}.txt")));
                }
            }
        }
        if default_target.is_none()
            && matched_formats
                .get(img_parent)
                .is_some_and(|s| s.len() == 1 && s.contains(".txt"))
            && !dir_by_rel_key.contains_key(&xml_subdir_key)
        {
            if let Some(txt_dirs) = matched_txt_dirs.get(img_parent) {
                if txt_dirs.len() == 1 {
                    if let Some(dir) = txt_dirs.iter().next() {
                        default_target = Some(dir.join(format!("{img_stem}.txt")));
                    }
                }
            }
        }

        entries.push(ImageEntry {
            image,
            xml: None,
            issue: String::new(),
            default_target,
        });
    }

    entries.sort_by_cached_key(|entry| {
        let rel = entry.image.strip_prefix(&root).unwrap_or(&entry.image);
        natural_key(&rel.to_string_lossy())
    });

    Ok(entries)
}

fn record_matched_format(
    img_parent: &Path,
    chosen: &Path,
    matched_formats: &mut HashMap<PathBuf, HashSet<String>>,
    matched_txt_dirs: &mut HashMap<PathBuf, HashSet<PathBuf>>,
) {
    let ext = format!(
        ".{}",
        chosen
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_lowercase()
    );
    matched_formats
        .entry(img_parent.to_path_buf())
        .or_default()
        .insert(ext.clone());
    if ext == ".txt" {
        if let Some(p) = chosen.parent() {
            matched_txt_dirs
                .entry(img_parent.to_path_buf())
                .or_default()
                .insert(p.to_path_buf());
        }
    }
}
