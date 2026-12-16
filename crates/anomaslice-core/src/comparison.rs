use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::sync::RwLock;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::catalog::LabelCatalog;
use crate::dataset::{
    is_ignored_label_file, is_label_file, same_path_or_file, yolo_images_parts, LABEL_SUBDIRS,
    TXT_SUBDIRS,
};
use crate::error::{AnomaError, Result};
use crate::metrics::match_counts;
use crate::xml_annotations::AnnotationDocument;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct XmlPair {
    pub gt: PathBuf,
    pub prediction: PathBuf,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum SourceConfig {
    File { file: String },
    Directory { directory: String },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComparisonConfig {
    pub selected_image: String,
    pub gt: Option<SourceConfig>,
    pub prediction: Option<SourceConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image_root: Option<String>,
}

#[derive(Debug, Clone)]
struct SourceSpec {
    directory: PathBuf,
    bound_file: Option<PathBuf>,
}

impl SourceSpec {
    fn from_path(path: Option<&Path>) -> Result<Option<Self>> {
        let Some(p) = path else {
            return Ok(None);
        };
        let abs = if p.is_absolute() {
            p.to_path_buf()
        } else {
            std::env::current_dir()?.join(p)
        };
        if abs.is_dir() {
            return Ok(Some(Self {
                directory: fs::canonicalize(&abs).unwrap_or(abs),
                bound_file: None,
            }));
        }
        if is_label_file(&abs) && abs.is_file() {
            let canon = fs::canonicalize(&abs).unwrap_or(abs);
            let dir = canon.parent().unwrap_or_else(|| Path::new(".")).to_path_buf();
            return Ok(Some(Self {
                directory: dir,
                bound_file: Some(canon),
            }));
        }
        Err(AnomaError::validation(format!(
            "请选择已有的 XML 或 TXT 标签文件或目录：{}",
            p.display()
        )))
    }

    fn to_config(&self) -> SourceConfig {
        if let Some(f) = &self.bound_file {
            SourceConfig::File {
                file: f.to_string_lossy().into_owned(),
            }
        } else {
            SourceConfig::Directory {
                directory: self.directory.to_string_lossy().into_owned(),
            }
        }
    }
}

#[derive(Debug, Clone, Default)]
struct DirectoryContents {
    by_stem: HashMap<String, Vec<PathBuf>>,
    subdirs: HashMap<String, Vec<PathBuf>>,
    has_xml: bool,
    has_txt: bool,
}

fn read_directory(dir: &Path) -> Result<DirectoryContents> {
    let entries = fs::read_dir(dir).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            AnomaError::NotFound(dir.to_path_buf())
        } else {
            AnomaError::Io(e)
        }
    })?;
    let mut by_stem: HashMap<String, Vec<PathBuf>> = HashMap::new();
    let mut subdirs: HashMap<String, Vec<PathBuf>> = HashMap::new();
    let mut has_xml = false;
    let mut has_txt = false;

    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name_str) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let name_lower = name_str.to_lowercase();
        if path.is_dir() {
            if LABEL_SUBDIRS.contains(&name_lower.as_str()) {
                subdirs.entry(name_lower).or_default().push(path);
            }
        } else if name_lower.ends_with(".xml") {
            has_xml = true;
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or_default()
                .to_lowercase();
            by_stem.entry(stem).or_default().push(path);
        } else if name_lower.ends_with(".txt") && !is_ignored_label_file(&path) {
            has_txt = true;
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or_default()
                .to_lowercase();
            by_stem.entry(stem).or_default().push(path);
        }
    }

    Ok(DirectoryContents {
        by_stem,
        subdirs,
        has_xml,
        has_txt,
    })
}

/// Thread-safe cached directory reader for multi-core dataset scans.
pub struct CachedDirectoryLookup {
    cache: RwLock<HashMap<PathBuf, Option<DirectoryContents>>>,
}

impl Default for CachedDirectoryLookup {
    fn default() -> Self {
        Self::new()
    }
}

impl CachedDirectoryLookup {
    pub fn new() -> Self {
        Self {
            cache: RwLock::new(HashMap::new()),
        }
    }

    fn get(&self, dir: &Path) -> Option<DirectoryContents> {
        if let Some(cached) = self
            .cache
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(dir)
            .cloned()
        {
            return cached;
        }
        let loaded = read_directory(dir).ok();
        self.cache
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(dir.to_path_buf(), loaded.clone());
        loaded
    }
}

fn one_match(matches: Vec<PathBuf>) -> Result<PathBuf> {
    if matches.len() > 1 {
        let stem = matches[0]
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or_default();
        return Err(AnomaError::AmbiguousMatch(format!(
            "{stem} 有多份同名标签文件，请明确选择对应文件。"
        )));
    }
    matches
        .into_iter()
        .next()
        .ok_or_else(|| AnomaError::validation("未找到匹配的标签路径。"))
}

fn yolo_mirror_directory(image: &Path, image_root: Option<&Path>) -> Option<PathBuf> {
    let root = image_root?;
    let parent = image.parent()?;
    let rel = parent.strip_prefix(root).ok()?;
    let parts: Vec<String> = rel
        .components()
        .filter_map(|c| c.as_os_str().to_str().map(str::to_string))
        .collect();
    let mut mirror: Option<Vec<String>> = None;
    for idx in (0..parts.len()).rev() {
        if parts[idx].eq_ignore_ascii_case("images") {
            let mut m = parts.clone();
            m[idx] = "labels".to_string();
            mirror = Some(m);
            break;
        }
    }
    let mirror = mirror?;
    let mut direct = root.to_path_buf();
    for part in &mirror {
        direct.push(part);
    }
    if direct.is_dir() {
        return Some(direct);
    }
    let mut current = root.to_path_buf();
    for part in &mirror {
        let cand = current.join(part);
        if cand.is_dir() {
            current = cand;
            continue;
        }
        let entries = fs::read_dir(&current).ok()?;
        let matches: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_dir()
                    && p.file_name()
                        .and_then(|s| s.to_str())
                        .is_some_and(|n| n.eq_ignore_ascii_case(part))
            })
            .collect();
        if matches.len() != 1 {
            return None;
        }
        current = matches.into_iter().next()?;
    }
    Some(current)
}

#[derive(Debug, Clone)]
pub struct ComparisonSources {
    pub selected_image: PathBuf,
    gt: Option<SourceSpec>,
    prediction: Option<SourceSpec>,
    images: HashSet<PathBuf>,
    pub image_root: Option<PathBuf>,
    by_stem: HashMap<String, Vec<PathBuf>>,
    by_location: HashMap<(PathBuf, String), Vec<PathBuf>>,
    stems_in_dir: HashMap<PathBuf, HashSet<String>>,
    deleted_bound_gt: bool,
}

impl ComparisonSources {
    pub fn new(
        selected_image: &Path,
        gt_source: Option<&Path>,
        prediction_source: Option<&Path>,
        images: &[PathBuf],
        image_root: Option<&Path>,
    ) -> Result<Self> {
        let selected_image =
            fs::canonicalize(selected_image).unwrap_or_else(|_| selected_image.to_path_buf());
        let gt = SourceSpec::from_path(gt_source)?;
        let prediction = SourceSpec::from_path(prediction_source)?;
        if gt.is_none() && prediction.is_none() {
            return Err(AnomaError::validation(
                "请至少指定一个标签文件或目录，以区分可编辑标签和只读对照标签。",
            ));
        }

        let canon_images: HashSet<PathBuf> = images
            .iter()
            .map(|p| fs::canonicalize(p).unwrap_or_else(|_| p.clone()))
            .collect();
        if !canon_images.contains(&selected_image) {
            return Err(AnomaError::validation("最初绑定标签的图片不在当前图片列表中。"));
        }

        let image_root = match image_root {
            Some(r) => {
                let cr = fs::canonicalize(r)?;
                if !cr.is_dir() || canon_images.iter().any(|img| !img.starts_with(&cr)) {
                    return Err(AnomaError::validation("对照图片必须位于所选图片目录中。"));
                }
                Some(cr)
            }
            None => None,
        };

        let mut by_stem: HashMap<String, Vec<PathBuf>> = HashMap::new();
        let mut by_location: HashMap<(PathBuf, String), Vec<PathBuf>> = HashMap::new();
        let mut stems_in_dir: HashMap<PathBuf, HashSet<String>> = HashMap::new();

        for img in &canon_images {
            let stem = img
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or_default()
                .to_lowercase();
            let parent = img.parent().unwrap_or_else(|| Path::new(".")).to_path_buf();
            by_stem.entry(stem.clone()).or_default().push(img.clone());
            by_location
                .entry((parent.clone(), stem.clone()))
                .or_default()
                .push(img.clone());
            stems_in_dir.entry(parent).or_default().insert(stem);
        }

        Ok(Self {
            selected_image,
            gt,
            prediction,
            images: canon_images,
            image_root,
            by_stem,
            by_location,
            stems_in_dir,
            deleted_bound_gt: false,
        })
    }

    pub fn to_config(&self) -> ComparisonConfig {
        ComparisonConfig {
            selected_image: self.selected_image.to_string_lossy().into_owned(),
            gt: self.gt.as_ref().map(SourceSpec::to_config),
            prediction: self.prediction.as_ref().map(SourceSpec::to_config),
            image_root: self
                .image_root
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned()),
        }
    }

    pub fn from_config(cfg: &ComparisonConfig, images: &[PathBuf]) -> Result<Self> {
        let restore = |opt: &Option<SourceConfig>| -> Result<Option<PathBuf>> {
            match opt {
                None => Ok(None),
                Some(SourceConfig::File { file }) => {
                    let p = PathBuf::from(file);
                    if !p.is_absolute() || !p.is_file() || !is_label_file(&p) {
                        return Err(AnomaError::validation(
                            "工程中的对照标签来源无效或已移动，请重新选择文件或目录。",
                        ));
                    }
                    Ok(Some(p))
                }
                Some(SourceConfig::Directory { directory }) => {
                    let p = PathBuf::from(directory);
                    if !p.is_absolute() || !p.is_dir() {
                        return Err(AnomaError::validation(
                            "工程中的对照标签来源无效或已移动，请重新选择文件或目录。",
                        ));
                    }
                    Ok(Some(p))
                }
            }
        };
        let selected = PathBuf::from(&cfg.selected_image);
        if !selected.is_absolute() {
            return Err(AnomaError::validation("工程中的对照来源需要完整的绝对路径。"));
        }
        let gt_p = restore(&cfg.gt)?;
        let pred_p = restore(&cfg.prediction)?;
        let root_p = match &cfg.image_root {
            Some(r) => {
                let p = PathBuf::from(r);
                if !p.is_absolute() {
                    return Err(AnomaError::validation("工程中的对照来源需要完整的绝对路径。"));
                }
                Some(p)
            }
            None => None,
        };
        Self::new(
            &selected,
            gt_p.as_deref(),
            pred_p.as_deref(),
            images,
            root_p.as_deref(),
        )
    }

    pub fn mark_gt_deleted(&mut self, path: &Path) {
        if let Some(gt) = &self.gt {
            if let Some(bound) = &gt.bound_file {
                if same_path_or_file(path, bound) {
                    self.deleted_bound_gt = true;
                }
            }
        }
    }

    pub fn mark_gt_saved(&mut self, path: &Path) {
        if let Some(gt) = &self.gt {
            if let Some(bound) = &gt.bound_file {
                if same_path_or_file(path, bound) {
                    self.deleted_bound_gt = false;
                }
            }
        }
    }

    pub fn resolve(&self, image: &Path) -> Result<XmlPair> {
        let lookup = CachedDirectoryLookup::new();
        self.resolve_with_cache(image, &lookup)
    }

    pub fn resolve_with_cache(
        &self,
        image: &Path,
        lookup: &CachedDirectoryLookup,
    ) -> Result<XmlPair> {
        let image = self.checked_image(image)?;
        let mut gt = match &self.gt {
            Some(spec) => Some(self.explicit_path(spec, true, &image, lookup)?),
            None => None,
        };
        let mut prediction = match &self.prediction {
            Some(spec) => Some(self.explicit_path(spec, false, &image, lookup)?),
            None => None,
        };
        if gt.is_none() {
            gt = Some(one_match(self.nearby_candidates(
                &image,
                prediction.as_deref(),
                lookup,
            )?)?);
        }
        if prediction.is_none() {
            prediction = Some(one_match(self.nearby_candidates(
                &image,
                gt.as_deref(),
                lookup,
            )?)?);
        }
        let gt = gt.expect("gt resolved");
        let prediction = prediction.expect("prediction resolved");

        if same_path_or_file(&gt, &prediction) {
            return Err(AnomaError::validation(
                "可编辑标签与只读对照标签指向同一个文件。请选择不同的文件或目录。",
            ));
        }
        self.check_file_binding(&image, &[&gt, &prediction])?;

        for other in self.possible_prediction_owners(&gt) {
            if other == image {
                continue;
            }
            let candidates = if let Some(pred_spec) = &self.prediction {
                self.explicit_candidates(pred_spec, &other, lookup, true)?
            } else {
                self.nearby_protected_paths(&other, lookup)?
            };
            if candidates.iter().any(|p| same_path_or_file(&gt, p)) {
                let gt_name = gt.file_name().and_then(|s| s.to_str()).unwrap_or_default();
                return Err(AnomaError::validation(format!(
                    "{gt_name} 与另一张图片的只读对照标签冲突。"
                )));
            }
        }

        Ok(XmlPair { gt, prediction })
    }

    pub fn protects_prediction(&self, path: &Path) -> bool {
        let abs = if path.is_absolute() {
            path.to_path_buf()
        } else {
            std::env::current_dir()
                .map(|c| c.join(path))
                .unwrap_or_else(|_| path.to_path_buf())
        };
        if let Some(pred) = &self.prediction {
            if let Some(bound) = &pred.bound_file {
                if same_path_or_file(&abs, bound) {
                    return true;
                }
            }
        }
        let lookup = CachedDirectoryLookup::new();
        let owners = self.possible_prediction_owners(&abs);
        for img in &owners {
            if self
                .prediction_candidates(img, &lookup)
                .into_iter()
                .any(|p| same_path_or_file(&abs, &p))
            {
                return true;
            }
        }
        for img in &self.images {
            if owners.contains(img) {
                continue;
            }
            if self
                .prediction_candidates(img, &lookup)
                .into_iter()
                .any(|p| same_path_or_file(&abs, &p))
            {
                return true;
            }
        }
        false
    }

    fn checked_image(&self, image: &Path) -> Result<PathBuf> {
        let canon = fs::canonicalize(image).unwrap_or_else(|_| image.to_path_buf());
        if !self.images.contains(&canon) {
            return Err(AnomaError::validation("图片不在当前对照列表中。"));
        }
        let stem = canon
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_lowercase();
        let parent = canon.parent().unwrap_or_else(|| Path::new(".")).to_path_buf();
        let loc_count = self
            .by_location
            .get(&(parent, stem.clone()))
            .map(Vec::len)
            .unwrap_or(0);
        let stem_count = self.by_stem.get(&stem).map(Vec::len).unwrap_or(0);
        if loc_count > 1 || (self.image_root.is_none() && stem_count > 1) {
            let orig_stem = canon
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or_default();
            return Err(AnomaError::AmbiguousMatch(format!(
                "{orig_stem} 有多张同名图片，无法确定对应标签。"
            )));
        }
        Ok(canon)
    }

    fn check_file_binding(&self, image: &Path, paths: &[&Path]) -> Result<()> {
        if image == self.selected_image {
            return Ok(());
        }
        for spec in [&self.gt, &self.prediction].into_iter().flatten() {
            if let Some(bound) = &spec.bound_file {
                if paths.iter().any(|p| same_path_or_file(p, bound)) {
                    let b_name = bound.file_name().and_then(|s| s.to_str()).unwrap_or_default();
                    let s_name = self
                        .selected_image
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or_default();
                    return Err(AnomaError::validation(format!(
                        "{b_name} 已绑定到 {s_name}。"
                    )));
                }
            }
        }
        Ok(())
    }

    fn default_suffix(
        source: &SourceSpec,
        directory: &Path,
        lookup: &CachedDirectoryLookup,
    ) -> &'static str {
        if let Some(bound) = &source.bound_file {
            if bound
                .extension()
                .and_then(|s| s.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("txt"))
            {
                return ".txt";
            }
            return ".xml";
        }
        if let Some(contents) = lookup.get(directory) {
            if contents.has_txt && !contents.has_xml {
                return ".txt";
            }
            if contents.has_xml {
                return ".xml";
            }
        }
        if directory != source.directory {
            if let Some(root_contents) = lookup.get(&source.directory) {
                if root_contents.has_txt && !root_contents.has_xml {
                    return ".txt";
                }
            }
        }
        ".xml"
    }

    fn explicit_path(
        &self,
        source: &SourceSpec,
        is_gt: bool,
        image: &Path,
        lookup: &CachedDirectoryLookup,
    ) -> Result<PathBuf> {
        let path = one_match(self.explicit_candidates(source, image, lookup, false)?)?;
        if is_gt
            && image == self.selected_image
            && source.bound_file.is_some()
            && !path.is_file()
            && !self.deleted_bound_gt
        {
            return Err(AnomaError::validation(format!(
                "指定的可编辑标签文件已移动，请重新选择：{}",
                path.display()
            )));
        }
        Ok(path)
    }

    fn explicit_candidates(
        &self,
        source: &SourceSpec,
        image: &Path,
        lookup: &CachedDirectoryLookup,
        protect: bool,
    ) -> Result<Vec<PathBuf>> {
        if let Some(bound) = &source.bound_file {
            if image == self.selected_image {
                return Ok(vec![bound.clone()]);
            }
        }
        let stem = image
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("label");
        let stem_key = stem.to_lowercase();
        let rel_parent = match (&self.image_root, image.parent()) {
            (Some(root), Some(parent)) => parent.strip_prefix(root).unwrap_or(Path::new("")),
            _ => Path::new(""),
        };
        let mirror_dir = if rel_parent.as_os_str().is_empty() {
            source.directory.clone()
        } else {
            source.directory.join(rel_parent)
        };

        if mirror_dir == source.directory {
            if let Some(contents) = lookup.get(&source.directory) {
                if let Some(matches) = contents.by_stem.get(&stem_key) {
                    if !matches.is_empty() {
                        return Ok(matches.clone());
                    }
                }
            }
            if protect {
                return Ok(vec![
                    source.directory.join(format!("{stem}.xml")),
                    source.directory.join(format!("{stem}.txt")),
                ]);
            }
            let suffix = Self::default_suffix(source, &source.directory, lookup);
            return Ok(vec![source.directory.join(format!("{stem}{suffix}"))]);
        }

        if let Some(contents) = lookup.get(&mirror_dir) {
            if let Some(matches) = contents.by_stem.get(&stem_key) {
                if !matches.is_empty() {
                    return Ok(matches.clone());
                }
            }
        }

        let flat = lookup
            .get(&source.directory)
            .and_then(|c| c.by_stem.get(&stem_key).cloned())
            .unwrap_or_default();
        let suffix = Self::default_suffix(source, &mirror_dir, lookup);
        let mirror = mirror_dir.join(format!("{stem}{suffix}"));

        let root_has_same_stem = self
            .image_root
            .as_ref()
            .is_some_and(|r| self.by_location.contains_key(&(r.clone(), stem_key.clone())));

        if flat.is_empty() {
            if protect {
                let mut protected = vec![
                    mirror_dir.join(format!("{stem}.xml")),
                    mirror_dir.join(format!("{stem}.txt")),
                ];
                if !root_has_same_stem {
                    protected.push(source.directory.join(format!("{stem}.xml")));
                    protected.push(source.directory.join(format!("{stem}.txt")));
                }
                return Ok(protected);
            }
            return Ok(vec![mirror]);
        }

        if self.by_stem.get(&stem_key).map(Vec::len) == Some(1) {
            return Ok(flat);
        }
        if root_has_same_stem {
            if protect {
                return Ok(vec![
                    mirror_dir.join(format!("{stem}.xml")),
                    mirror_dir.join(format!("{stem}.txt")),
                ]);
            }
            return Ok(vec![mirror]);
        }
        if protect {
            let mut out = flat;
            out.push(mirror_dir.join(format!("{stem}.xml")));
            out.push(mirror_dir.join(format!("{stem}.txt")));
            return Ok(out);
        }

        Err(AnomaError::AmbiguousMatch(format!(
            "{stem} 对应多张同名图片，请按图片相对目录存放标签文件。"
        )))
    }

    fn nearby_matches(
        &self,
        image: &Path,
        lookup: &CachedDirectoryLookup,
    ) -> Result<(Vec<PathBuf>, PathBuf)> {
        let root = image.parent().unwrap_or_else(|| Path::new("."));
        let stem = image
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("label");
        let stem_key = stem.to_lowercase();
        let empty_set = HashSet::new();
        let image_stems = self.stems_in_dir.get(root).unwrap_or(&empty_set);

        let contents = lookup.get(root).unwrap_or_default();
        let mut candidates = contents
            .by_stem
            .get(&stem_key)
            .cloned()
            .unwrap_or_default();

        let xml_folders = contents.subdirs.get("xml").cloned().unwrap_or_default();
        if xml_folders.len() > 1 {
            return Err(AnomaError::AmbiguousMatch(
                "图片旁有多个名为 xml 的目录，请明确选择对应目录。".to_string(),
            ));
        }

        let mut txt_subdir_dirs: HashMap<&str, (PathBuf, DirectoryContents)> = HashMap::new();
        for folder_name in LABEL_SUBDIRS {
            let folders = contents
                .subdirs
                .get(folder_name)
                .cloned()
                .unwrap_or_default();
            if folders.len() > 1 {
                return Err(AnomaError::AmbiguousMatch(format!(
                    "图片旁有多个名为 {folder_name} 的目录，请明确选择对应目录。"
                )));
            }
            if let Some(folder) = folders.first() {
                let folder_contents = lookup.get(folder).unwrap_or_default();
                let expected_ext = if folder_name == "xml" { "xml" } else { "txt" };
                if let Some(list) = folder_contents.by_stem.get(&stem_key) {
                    for p in list {
                        if p.extension()
                            .and_then(|s| s.to_str())
                            .is_some_and(|e| e.eq_ignore_ascii_case(expected_ext))
                        {
                            candidates.push(p.clone());
                        }
                    }
                }
                if TXT_SUBDIRS.contains(&folder_name) {
                    txt_subdir_dirs.insert(folder_name, (folder.clone(), folder_contents));
                }
            }
        }

        let mirror_dir = yolo_mirror_directory(image, self.image_root.as_deref());
        if let Some(mdir) = &mirror_dir {
            if let Some(mcontents) = lookup.get(mdir) {
                if let Some(list) = mcontents.by_stem.get(&stem_key) {
                    for p in list {
                        if p.extension()
                            .and_then(|s| s.to_str())
                            .is_some_and(|e| e.eq_ignore_ascii_case("txt"))
                        {
                            candidates.push(p.clone());
                        }
                    }
                }
            }
        }

        let has_matched_txt = |dc: &DirectoryContents| -> bool {
            image_stems.iter().any(|ms| {
                dc.by_stem.get(ms).is_some_and(|list| {
                    list.iter().any(|p| {
                        p.extension()
                            .and_then(|s| s.to_str())
                            .is_some_and(|e| e.eq_ignore_ascii_case("txt"))
                    })
                })
            })
        };

        let fallback = if let Some(xf) = xml_folders.first() {
            xf.join(format!("{stem}.xml"))
        } else if let Some(mdir) = &mirror_dir {
            if !contents.has_xml {
                mdir.join(format!("{stem}.txt"))
            } else {
                root.join("xml").join(format!("{stem}.xml"))
            }
        } else if !contents.has_xml
            && txt_subdir_dirs
                .get("labels")
                .is_some_and(|(_, dc)| has_matched_txt(dc))
        {
            txt_subdir_dirs["labels"].0.join(format!("{stem}.txt"))
        } else if !contents.has_xml
            && txt_subdir_dirs
                .get("txt")
                .is_some_and(|(_, dc)| has_matched_txt(dc))
        {
            txt_subdir_dirs["txt"].0.join(format!("{stem}.txt"))
        } else if !contents.has_xml && has_matched_txt(&contents) {
            root.join(format!("{stem}.txt"))
        } else {
            root.join("xml").join(format!("{stem}.xml"))
        };

        Ok((candidates, fallback))
    }

    fn nearby_candidates(
        &self,
        image: &Path,
        explicit: Option<&Path>,
        lookup: &CachedDirectoryLookup,
    ) -> Result<Vec<PathBuf>> {
        let (mut candidates, mut fallback) = self.nearby_matches(image, lookup)?;
        if let Some(exp) = explicit {
            candidates.retain(|p| !same_path_or_file(p, exp));
            if same_path_or_file(&fallback, exp) {
                let img_parent = image.parent().unwrap_or_else(|| Path::new("."));
                let fname = fallback
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("label.xml")
                    .to_string();
                if fallback.parent() == Some(img_parent) {
                    let subdir = if fallback
                        .extension()
                        .and_then(|s| s.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("xml"))
                    {
                        "xml"
                    } else {
                        "labels"
                    };
                    fallback = img_parent.join(subdir).join(fname);
                } else {
                    fallback = img_parent.join(fname);
                }
            }
        }
        if candidates.is_empty() {
            Ok(vec![fallback])
        } else {
            Ok(candidates)
        }
    }

    fn nearby_protected_paths(
        &self,
        image: &Path,
        lookup: &CachedDirectoryLookup,
    ) -> Result<Vec<PathBuf>> {
        let stem = image
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("label");
        let parent = image.parent().unwrap_or_else(|| Path::new("."));
        let (mut possible, fallback) = self.nearby_matches(image, lookup)?;
        possible.extend([
            image.with_extension("xml"),
            image.with_extension("txt"),
            parent.join("xml").join(format!("{stem}.xml")),
            parent.join("labels").join(format!("{stem}.txt")),
            parent.join("txt").join(format!("{stem}.txt")),
            fallback,
        ]);
        if let Some(mdir) = yolo_mirror_directory(image, self.image_root.as_deref()) {
            possible.push(mdir.join(format!("{stem}.txt")));
        }
        Ok(possible)
    }

    fn prediction_candidates(
        &self,
        image: &Path,
        lookup: &CachedDirectoryLookup,
    ) -> Vec<PathBuf> {
        if let Some(pred_spec) = &self.prediction {
            return self
                .explicit_candidates(pred_spec, image, lookup, true)
                .unwrap_or_default();
        }
        let gt_candidates = self
            .gt
            .as_ref()
            .and_then(|g| self.explicit_candidates(g, image, lookup, false).ok())
            .unwrap_or_default();
        let mut possible = self.nearby_protected_paths(image, lookup).unwrap_or_default();
        if gt_candidates.len() == 1 {
            possible.retain(|p| !same_path_or_file(p, &gt_candidates[0]));
        }
        possible
    }

    fn possible_prediction_owners(&self, path: &Path) -> HashSet<PathBuf> {
        let mut owners = HashSet::new();
        let mut variants = vec![path.to_path_buf()];
        if let Ok(canon) = fs::canonicalize(path) {
            if canon != path {
                variants.push(canon);
            }
        }
        for cand in variants {
            let stem = cand
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or_default()
                .to_lowercase();
            let Some(parent) = cand.parent() else {
                continue;
            };
            if let Some(pred) = &self.prediction {
                let mut dirs = vec![pred.directory.clone()];
                if let Ok(cd) = fs::canonicalize(&pred.directory) {
                    if !dirs.contains(&cd) {
                        dirs.push(cd);
                    }
                }
                for dir in dirs {
                    if parent == dir {
                        if let Some(list) = self.by_stem.get(&stem) {
                            owners.extend(list.iter().cloned());
                        }
                    } else if let (Some(root), Ok(rel)) = (&self.image_root, parent.strip_prefix(&dir))
                    {
                        let rel_parent = root.join(rel);
                        if let Some(list) = self.by_location.get(&(rel_parent, stem.clone())) {
                            owners.extend(list.iter().cloned());
                        }
                    }
                }
            } else {
                if let Some(list) = self.by_location.get(&(parent.to_path_buf(), stem.clone())) {
                    owners.extend(list.iter().cloned());
                }
                let pname = parent
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or_default();
                if LABEL_SUBDIRS.iter().any(|&d| pname.eq_ignore_ascii_case(d)) {
                    if let Some(gp) = parent.parent() {
                        if let Some(list) = self.by_location.get(&(gp.to_path_buf(), stem.clone())) {
                            owners.extend(list.iter().cloned());
                        }
                    }
                }
                if let Some(root) = &self.image_root {
                    if let Ok(rel) = parent.strip_prefix(root) {
                        if let Some(img_parts) = yolo_images_parts(rel) {
                            let mut mirrored_dir = root.clone();
                            for part in img_parts {
                                mirrored_dir.push(part);
                            }
                            if let Some(list) = self.by_location.get(&(mirrored_dir, stem.clone())) {
                                owners.extend(list.iter().cloned());
                            }
                        }
                    }
                }
            }
        }
        owners
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetMetricsSummary {
    pub per_image: HashMap<PathBuf, (usize, usize, usize)>,
    pub errors: HashMap<PathBuf, String>,
    pub total_matched: usize,
    pub total_gt: usize,
    pub total_predicted: usize,
}

/// Multi-core parallel dataset recall evaluator across 1,000 to 100,000+ images without GIL contention.
pub fn scan_dataset_metrics_parallel(
    images: &[PathBuf],
    comparison: &ComparisonSources,
    min_coverage: f64,
    catalog: Option<&LabelCatalog>,
    cancel: Option<&AtomicBool>,
) -> Result<DatasetMetricsSummary> {
    if !min_coverage.is_finite() || !(0.0..=1.0).contains(&min_coverage) {
        return Err(AnomaError::validation("覆盖率阈值须在 0 和 1 之间。"));
    }

    let lookup = CachedDirectoryLookup::new();
    let results: Vec<(PathBuf, std::result::Result<(usize, usize, usize), String>)> = images
        .par_iter()
        .filter_map(|path| {
            if cancel.is_some_and(|c| c.load(AtomicOrdering::Relaxed)) {
                return None;
            }
            let image = fs::canonicalize(path).unwrap_or_else(|_| path.clone());
            let outcome = (|| -> Result<(usize, usize, usize)> {
                let pair = comparison.resolve_with_cache(&image, &lookup)?;
                let gt_doc =
                    AnnotationDocument::open_path(&pair.gt, false, None, Some(&image), catalog)?;
                let cached_size = match &gt_doc {
                    AnnotationDocument::Txt(t) => t.image_size(),
                    AnnotationDocument::Xml(_) => None,
                };
                let pred_doc = AnnotationDocument::open_path(
                    &pair.prediction,
                    false,
                    cached_size,
                    Some(&image),
                    catalog,
                )?;
                match_counts(gt_doc.boxes(), pred_doc.boxes(), min_coverage)
            })();
            Some((
                image,
                outcome.map_err(|e| {
                    let s = e.to_string();
                    if s.is_empty() {
                        "读取或匹配失败".to_string()
                    } else {
                        s
                    }
                }),
            ))
        })
        .collect();

    if cancel.is_some_and(|c| c.load(AtomicOrdering::Relaxed)) {
        return Err(AnomaError::Cancelled);
    }

    let mut per_image = HashMap::with_capacity(results.len());
    let mut errors = HashMap::new();
    let mut total_matched = 0usize;
    let mut total_gt = 0usize;
    let mut total_predicted = 0usize;

    for (img, res) in results {
        match res {
            Ok((tp, gt, pred)) => {
                total_matched += tp;
                total_gt += gt;
                total_predicted += pred;
                per_image.insert(img, (tp, gt, pred));
            }
            Err(err_msg) => {
                errors.insert(img, err_msg);
            }
        }
    }

    Ok(DatasetMetricsSummary {
        per_image,
        errors,
        total_matched,
        total_gt,
        total_predicted,
    })
}
