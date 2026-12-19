//! Panic-safe, zero-copy C-ABI FFI surface bridging `anomaslice-core` to
//! Windows (WinUI 3 / .NET) and macOS (SwiftUI / AppKit).

use std::collections::{HashMap, VecDeque};
use std::ffi::{c_char, c_void, CStr, CString};
use std::fs;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use anomaslice_core::catalog::label_color;
use anomaslice_core::{
    export_dataset_parallel, is_label_file, label_dataset_root, match_counts,
    probe_image_dimensions, scan_dataset_metrics_parallel, scan_folder, select_github_release,
    slice_image_parallel, AnomaError, AnnotationBox, AnnotationDocument, CachedDirectoryLookup,
    ComparisonSources, DecodedImage, ExportLayer, ExportMode, ExportRequest, GrayMask, GridRect,
    ImageEntry, LabelCatalog, LabelRecord, ProjectManager, Result, ReviewGrid, SliceParams,
};

const DEFAULT_CACHE_BUDGET_BYTES: u64 = 1536 * 1024 * 1024; // 1.5 GiB

#[repr(C)]
pub struct AnomaImageBuffer {
    pub data: *const u8,
    pub byte_len: usize,
    pub width: u64,
    pub height: u64,
    pub original_width: u64,
    pub original_height: u64,
    pub _internal: *mut c_void,
}

#[allow(dead_code)]
enum BufferBacking {
    SharedImage(Arc<DecodedImage>),
    OwnedBytes(Vec<u8>),
}

pub type AnomaProgressCallback =
    Option<unsafe extern "C" fn(completed: u64, total: u64, user_data: *mut c_void)>;

pub struct AnomaCancelToken {
    flag: AtomicBool,
}

struct CachedImageRecord {
    path: String,
    full: Arc<DecodedImage>,
    overviews: HashMap<u64, Arc<DecodedImage>>,
    approx_bytes: u64,
}

struct ByteBudgetImageCache {
    budget_bytes: u64,
    used_bytes: u64,
    lru: VecDeque<CachedImageRecord>,
}

impl ByteBudgetImageCache {
    fn new(budget_bytes: u64) -> Self {
        Self {
            budget_bytes: if budget_bytes == 0 {
                DEFAULT_CACHE_BUDGET_BYTES
            } else {
                budget_bytes.max(64 * 1024 * 1024)
            },
            used_bytes: 0,
            lru: VecDeque::new(),
        }
    }

    fn get_full(&mut self, path: &str) -> Option<Arc<DecodedImage>> {
        let pos = self.lru.iter().position(|r| r.path == path)?;
        let rec = self.lru.remove(pos)?;
        let img = Arc::clone(&rec.full);
        self.lru.push_back(rec);
        Some(img)
    }

    fn get_overview(&mut self, path: &str, max_dim: u64) -> Option<(Arc<DecodedImage>, u64, u64)> {
        let pos = self.lru.iter().position(|r| r.path == path)?;
        let rec = self.lru.remove(pos)?;
        let orig_w = rec.full.width;
        let orig_h = rec.full.height;
        let found = if max_dim == 0 || (orig_w <= max_dim && orig_h <= max_dim) {
            Some(Arc::clone(&rec.full))
        } else {
            rec.overviews.get(&max_dim).cloned()
        };
        self.lru.push_back(rec);
        found.map(|ov| (ov, orig_w, orig_h))
    }

    fn insert_full(&mut self, path: String, full: Arc<DecodedImage>) {
        if let Some(pos) = self.lru.iter().position(|r| r.path == path) {
            if let Some(old) = self.lru.remove(pos) {
                self.used_bytes = self.used_bytes.saturating_sub(old.approx_bytes);
            }
        }
        let approx = full.bgra.len() as u64;
        while !self.lru.is_empty() && self.used_bytes.saturating_add(approx) > self.budget_bytes {
            if let Some(evicted) = self.lru.pop_front() {
                self.used_bytes = self.used_bytes.saturating_sub(evicted.approx_bytes);
            }
        }
        self.used_bytes = self.used_bytes.saturating_add(approx);
        self.lru.push_back(CachedImageRecord {
            path,
            full,
            overviews: HashMap::new(),
            approx_bytes: approx,
        });
    }

    fn insert_overview(&mut self, path: &str, max_dim: u64, overview: Arc<DecodedImage>) {
        if let Some(rec) = self.lru.iter_mut().find(|r| r.path == path) {
            if !rec.overviews.contains_key(&max_dim) {
                let extra = overview.bgra.len() as u64;
                rec.approx_bytes = rec.approx_bytes.saturating_add(extra);
                self.used_bytes = self.used_bytes.saturating_add(extra);
                rec.overviews.insert(max_dim, overview);
            }
        }
    }
}

mod mask_history;
use mask_history::{MaskHistory, Overlay};

#[derive(Default)]
struct SessionState {
    dataset_root: Option<PathBuf>,
    entries: Vec<ImageEntry>,
    entry_map: HashMap<PathBuf, ImageEntry>,
    image_paths: Vec<PathBuf>,
    comparison: Option<ComparisonSources>,
    catalog: LabelCatalog,
    open_docs: HashMap<usize, AnnotationDocument>,
    masks: HashMap<String, MaskHistory>,
    overlay: Option<Overlay>,
    project: ProjectManager,
}

pub struct AnomaEngine {
    cache: Arc<Mutex<ByteBudgetImageCache>>,
    state: Mutex<SessionState>,
}

impl AnomaEngine {
    fn decode_or_get_full(&self, path: &str) -> Result<Arc<DecodedImage>> {
        if let Some(hit) = self
            .cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_full(path)
        {
            return Ok(hit);
        }
        let decoded = Arc::new(DecodedImage::decode_from_path(Path::new(path))?);
        self.cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert_full(path.to_string(), Arc::clone(&decoded));
        Ok(decoded)
    }

    fn decode_or_get_overview(
        &self,
        path: &str,
        max_dim: u64,
    ) -> Result<(Arc<DecodedImage>, u64, u64)> {
        if let Some(hit) = self
            .cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_overview(path, max_dim)
        {
            return Ok(hit);
        }
        let full = self.decode_or_get_full(path)?;
        let orig_w = full.width;
        let orig_h = full.height;
        if max_dim == 0 || (orig_w <= max_dim && orig_h <= max_dim) {
            return Ok((full, orig_w, orig_h));
        }
        let ov = Arc::new(full.downsample_overview(max_dim)?);
        self.cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert_overview(path, max_dim, Arc::clone(&ov));
        Ok((ov, orig_w, orig_h))
    }
}

#[derive(Serialize)]
struct Envelope<T: Serialize> {
    ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    data: Option<T>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

fn to_cstring_ptr(s: String) -> *mut c_char {
    let sanitized = if s.as_bytes().contains(&0) {
        s.replace('\0', " ")
    } else {
        s
    };
    CString::new(sanitized)
        .map(CString::into_raw)
        .unwrap_or(ptr::null_mut())
}

fn ok_json<T: Serialize>(data: T) -> *mut c_char {
    let env = Envelope {
        ok: true,
        data: Some(data),
        error: None,
    };
    let s = serde_json::to_string(&env)
        .unwrap_or_else(|e| format!("{{\"ok\":false,\"error\":\"JSON 序列化失败: {e}\"}}"));
    to_cstring_ptr(s)
}

fn err_json(msg: impl Into<String>) -> *mut c_char {
    let env: Envelope<()> = Envelope {
        ok: false,
        data: None,
        error: Some(msg.into()),
    };
    let s = serde_json::to_string(&env)
        .unwrap_or_else(|_| "{\"ok\":false,\"error\":\"内部错误\"}".to_string());
    to_cstring_ptr(s)
}

unsafe fn read_cstr<'a>(ptr: *const c_char) -> Result<&'a str> {
    if ptr.is_null() {
        return Err(AnomaError::validation("FFI 传入了空字符串指针"));
    }
    CStr::from_ptr(ptr)
        .to_str()
        .map_err(|e| AnomaError::validation(format!("UTF-8 编码错误：{e}")))
}

fn cancel_ref<'a>(tok: *const AnomaCancelToken) -> Option<&'a AtomicBool> {
    if tok.is_null() {
        None
    } else {
        unsafe { Some(&(*tok).flag) }
    }
}

fn make_shared_buffer(
    img: Arc<DecodedImage>,
    orig_w: u64,
    orig_h: u64,
) -> *mut AnomaImageBuffer {
    let ptr_data = img.bgra.as_ptr();
    let len = img.bgra.len();
    let w = img.width;
    let h = img.height;
    let backing = Box::new(BufferBacking::SharedImage(img));
    Box::into_raw(Box::new(AnomaImageBuffer {
        data: ptr_data,
        byte_len: len,
        width: w,
        height: h,
        original_width: orig_w,
        original_height: orig_h,
        _internal: Box::into_raw(backing) as *mut c_void,
    }))
}

fn make_owned_buffer(
    bytes: Vec<u8>,
    w: u64,
    h: u64,
    orig_w: u64,
    orig_h: u64,
) -> *mut AnomaImageBuffer {
    let ptr_data = bytes.as_ptr();
    let len = bytes.len();
    let backing = Box::new(BufferBacking::OwnedBytes(bytes));
    Box::into_raw(Box::new(AnomaImageBuffer {
        data: ptr_data,
        byte_len: len,
        width: w,
        height: h,
        original_width: orig_w,
        original_height: orig_h,
        _internal: Box::into_raw(backing) as *mut c_void,
    }))
}

unsafe fn write_out_error(out_error: *mut *mut c_char, msg: impl Into<String>) {
    if !out_error.is_null() {
        *out_error = to_cstring_ptr(msg.into());
    }
}

#[no_mangle]
pub extern "C" fn anomaslice_engine_new(cache_budget_bytes: u64) -> *mut AnomaEngine {
    catch_unwind(|| {
        let engine = AnomaEngine {
            cache: Arc::new(Mutex::new(ByteBudgetImageCache::new(cache_budget_bytes))),
            state: Mutex::new(SessionState {
                catalog: LabelCatalog::defaults(),
                ..SessionState::default()
            }),
        };
        Box::into_raw(Box::new(engine))
    })
    .unwrap_or(ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "C" fn anomaslice_engine_free(engine: *mut AnomaEngine) {
    if !engine.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            drop(Box::from_raw(engine));
        }));
    }
}

#[no_mangle]
pub extern "C" fn anomaslice_cancel_token_new() -> *mut AnomaCancelToken {
    Box::into_raw(Box::new(AnomaCancelToken {
        flag: AtomicBool::new(false),
    }))
}

#[no_mangle]
pub unsafe extern "C" fn anomaslice_cancel_token_cancel(token: *const AnomaCancelToken) {
    if !token.is_null() {
        (*token).flag.store(true, AtomicOrdering::Relaxed);
    }
}

#[no_mangle]
pub unsafe extern "C" fn anomaslice_cancel_token_free(token: *mut AnomaCancelToken) {
    if !token.is_null() {
        drop(Box::from_raw(token));
    }
}

#[no_mangle]
pub unsafe extern "C" fn anomaslice_string_free(str_ptr: *mut c_char) {
    if !str_ptr.is_null() {
        let _ = CString::from_raw(str_ptr);
    }
}

#[no_mangle]
pub unsafe extern "C" fn anomaslice_buffer_free(buffer: *mut AnomaImageBuffer) {
    if !buffer.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            let boxed = Box::from_raw(buffer);
            if !boxed._internal.is_null() {
                drop(Box::from_raw(boxed._internal as *mut BufferBacking));
            }
        }));
    }
}

#[derive(Deserialize)]
struct OpenDatasetReq {
    source_path: String,
    #[serde(default)]
    gt_source: Option<String>,
    #[serde(default)]
    prediction_source: Option<String>,
}

#[derive(Serialize)]
struct DatasetItemOut {
    index: usize,
    path: String,
    display_name: String,
    issue: String,
}

#[derive(Serialize)]
struct OpenDatasetOut {
    root_name: String,
    root_path: String,
    images: Vec<DatasetItemOut>,
    initial_index: usize,
    has_comparison: bool,
    default_normal_dir: String,
    default_abnormal_dir: String,
}

#[no_mangle]
pub unsafe extern "C" fn anomaslice_open_dataset_json(
    engine: *mut AnomaEngine,
    request_json: *const c_char,
    cancel_token: *const AnomaCancelToken,
) -> *mut c_char {
    catch_unwind(AssertUnwindSafe(|| -> Result<OpenDatasetOut> {
        if engine.is_null() {
            return Err(AnomaError::validation("无效的引擎实例"));
        }
        let eng = &*engine;
        let req_str = read_cstr(request_json)?;
        let req: OpenDatasetReq = serde_json::from_str(req_str)?;

        let source = PathBuf::from(&req.source_path);
        if !source.exists() {
            return Err(AnomaError::NotFound(source));
        }
        let selected = if source.is_dir() {
            None
        } else {
            Some(fs::canonicalize(&source).unwrap_or_else(|_| source.clone()))
        };
        let selected_label = selected.as_ref().is_some_and(|p| is_label_file(p));
        let root = if source.is_dir() {
            source.clone()
        } else if selected_label {
            label_dataset_root(&source)
        } else {
            source
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .to_path_buf()
        };
        let canon_root = fs::canonicalize(&root)?;

        let entries = scan_folder(
            &canon_root,
            selected.is_none() || selected_label,
            selected.as_deref(),
            cancel_ref(cancel_token),
        )?;

        let mut target_selected = selected.clone();
        if selected_label {
            let sel = selected.as_ref().unwrap();
            let matched: Vec<&ImageEntry> = entries
                .iter()
                .filter(|e| {
                    e.xml
                        .as_ref()
                        .is_some_and(|x| anomaslice_core::dataset::same_path_or_file(x, sel))
                })
                .collect();
            if matched.len() != 1 {
                return Err(AnomaError::validation(
                    "未找到标签文件唯一对应的图片。请选择图片或图片文件夹，再指定标签来源。",
                ));
            }
            target_selected = Some(matched[0].image.clone());
        }

        if entries.is_empty() {
            return Err(AnomaError::validation("所选位置没有可识别的图片。"));
        }
        let paths: Vec<PathBuf> = entries.iter().map(|e| e.image.clone()).collect();
        if let Some(sel) = &target_selected {
            if !paths.iter().any(|p| anomaslice_core::dataset::same_path_or_file(p, sel)) {
                return Err(AnomaError::validation("所选位置没有可识别的图片。"));
            }
        }

        let gt_opt = req
            .gt_source
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from);
        let pred_opt = req
            .prediction_source
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from);

        let comparison = if gt_opt.is_some() || pred_opt.is_some() {
            let mut eff_gt = gt_opt;
            if selected_label && eff_gt.is_none() {
                if pred_opt
                    .as_ref()
                    .is_none_or(|pr| !anomaslice_core::dataset::same_path_or_file(&source, pr))
                {
                    eff_gt = Some(source.clone());
                }
            }
            let anchor = target_selected
                .clone()
                .unwrap_or_else(|| paths[0].clone());
            let img_root = if source.is_dir() {
                Some(canon_root.as_path())
            } else {
                None
            };
            let comp = ComparisonSources::new(
                &anchor,
                eff_gt.as_deref(),
                pred_opt.as_deref(),
                &paths,
                img_root,
            )?;
            let _ = comp.resolve(&anchor)?;
            target_selected = Some(anchor);
            Some(comp)
        } else {
            None
        };

        let initial_index = target_selected
            .as_ref()
            .and_then(|sel| {
                paths
                    .iter()
                    .position(|p| anomaslice_core::dataset::same_path_or_file(p, sel))
            })
            .unwrap_or(0);

        let items_out: Vec<DatasetItemOut> = entries
            .iter()
            .enumerate()
            .map(|(i, e)| {
                let rel = e
                    .image
                    .strip_prefix(&canon_root)
                    .unwrap_or(&e.image)
                    .to_string_lossy()
                    .into_owned();
                DatasetItemOut {
                    index: i,
                    path: e.image.to_string_lossy().into_owned(),
                    display_name: rel,
                    issue: e.issue.clone(),
                }
            })
            .collect();

        let has_comparison = comparison.is_some();
        let root_name = canon_root
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("Dataset")
            .to_string();
        let default_normal = canon_root.join("Normal").to_string_lossy().into_owned();
        let default_abnormal = canon_root.join("Abnormal").to_string_lossy().into_owned();
        let root_path_str = canon_root.to_string_lossy().into_owned();

        let mut st = eng.state.lock().unwrap_or_else(|e| e.into_inner());
        st.dataset_root = Some(canon_root);
        st.entry_map = entries
            .iter()
            .map(|e| (e.image.clone(), e.clone()))
            .collect();
        st.image_paths = paths;
        st.entries = entries;
        st.comparison = comparison;
        st.open_docs.clear();
        st.overlay = None;
        st.masks.clear();
        let mut pm = ProjectManager::new();
        pm.set_images(
            st.image_paths
                .iter()
                .map(|p| p.to_string_lossy().into_owned())
                .collect(),
        );
        pm.normal_dir = Some(default_normal.clone());
        pm.abnormal_dir = Some(default_abnormal.clone());
        st.project = pm;

        Ok(OpenDatasetOut {
            root_name,
            root_path: root_path_str,
            images: items_out,
            initial_index,
            has_comparison,
            default_normal_dir: default_normal,
            default_abnormal_dir: default_abnormal,
        })
    }))
    .unwrap_or_else(|_| Err(AnomaError::validation("FFI 内部异常")))
    .map(ok_json)
    .unwrap_or_else(|e| err_json(e.to_string()))
}

#[no_mangle]
pub unsafe extern "C" fn anomaslice_prefetch_around(
    engine: *mut AnomaEngine,
    center_index: usize,
    radius: usize,
    overview_max_dim: u64,
) {
    if engine.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let eng = &*engine;
        let targets: Vec<String> = {
            let st = eng.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.image_paths.is_empty() {
                return;
            }
            let start = center_index.saturating_sub(radius);
            let end = (center_index + radius + 1).min(st.image_paths.len());
            (start..end)
                .filter(|&i| i != center_index)
                .map(|i| st.image_paths[i].to_string_lossy().into_owned())
                .collect()
        };
        let cache = Arc::clone(&eng.cache);
        std::thread::spawn(move || {
            for path in targets {
                let already = cache
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get_overview(&path, overview_max_dim)
                    .is_some();
                if already {
                    continue;
                }
                if let Ok(full) = DecodedImage::decode_from_path(Path::new(&path)) {
                    let full_arc = Arc::new(full);
                    let ov_opt = if overview_max_dim > 0
                        && (full_arc.width > overview_max_dim || full_arc.height > overview_max_dim)
                    {
                        full_arc.downsample_overview(overview_max_dim).ok().map(Arc::new)
                    } else {
                        None
                    };
                    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
                    guard.insert_full(path.clone(), full_arc);
                    if let Some(ov) = ov_opt {
                        guard.insert_overview(&path, overview_max_dim, ov);
                    }
                }
            }
        });
    }));
}

#[no_mangle]
pub unsafe extern "C" fn anomaslice_decode_overview_bgra8(
    engine: *mut AnomaEngine,
    image_path: *const c_char,
    max_dim: u64,
    out_error: *mut *mut c_char,
) -> *mut AnomaImageBuffer {
    if !out_error.is_null() {
        *out_error = ptr::null_mut();
    }
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<*mut AnomaImageBuffer> {
        if engine.is_null() {
            return Err(AnomaError::validation("无效的引擎实例"));
        }
        let path_str = read_cstr(image_path)?;
        let (ov, orig_w, orig_h) = (*engine).decode_or_get_overview(path_str, max_dim)?;
        Ok(make_shared_buffer(ov, orig_w, orig_h))
    }));

    match res {
        Ok(Ok(buf)) => buf,
        Ok(Err(e)) => {
            write_out_error(out_error, e.to_string());
            ptr::null_mut()
        }
        Err(_) => {
            write_out_error(out_error, "解码线程内部异常");
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn anomaslice_decode_region_bgra8(
    engine: *mut AnomaEngine,
    image_path: *const c_char,
    x: u64,
    y: u64,
    width: u64,
    height: u64,
    out_error: *mut *mut c_char,
) -> *mut AnomaImageBuffer {
    if !out_error.is_null() {
        *out_error = ptr::null_mut();
    }
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<*mut AnomaImageBuffer> {
        if engine.is_null() {
            return Err(AnomaError::validation("无效的引擎实例"));
        }
        let path_str = read_cstr(image_path)?;
        let full = (*engine).decode_or_get_full(path_str)?;
        let (cw, ch, bytes) = full.crop_to_bgra8(x, y, width, height)?;
        Ok(make_owned_buffer(bytes, cw, ch, full.width, full.height))
    }));

    match res {
        Ok(Ok(buf)) => buf,
        Ok(Err(e)) => {
            write_out_error(out_error, e.to_string());
            ptr::null_mut()
        }
        Err(_) => {
            write_out_error(out_error, "区域裁剪内部异常");
            ptr::null_mut()
        }
    }
}

#[derive(Serialize)]
struct LoadedAnnotationsOut {
    gt_path: String,
    gt_exists: bool,
    gt_boxes: Vec<AnnotationBox>,
    gt_deleted_on_load: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    gt_cleanup_error: Option<String>,
    has_comparison: bool,
    prediction_path: Option<String>,
    prediction_exists: bool,
    prediction_boxes: Vec<AnnotationBox>,
    prediction_error: Option<String>,
    image_width: u64,
    image_height: u64,
}

fn mark_gt_state(st: &mut SessionState, index: usize, doc_path: &Path, now_exists: bool) {
    if let Some(comp) = &mut st.comparison {
        if now_exists {
            comp.mark_gt_saved(doc_path);
        } else {
            comp.mark_gt_deleted(doc_path);
        }
    } else if let Some(entry) = st.entries.get_mut(index) {
        if now_exists {
            entry.xml = Some(doc_path.to_path_buf());
        } else {
            entry.xml = None;
            entry.default_target = Some(doc_path.to_path_buf());
        }
        st.entry_map.insert(entry.image.clone(), entry.clone());
    }
}

fn cleanup_empty_loaded_doc(
    gt_doc: &mut AnnotationDocument,
    catalog: &LabelCatalog,
) -> (bool, Option<String>) {
    if !gt_doc.is_empty_for_auto_cleanup() {
        return (false, None);
    }
    match gt_doc.save(&[], Some(catalog)) {
        Ok(()) => (true, None),
        Err(err) => (false, Some(err.to_string())),
    }
}

#[no_mangle]
pub unsafe extern "C" fn anomaslice_load_annotations_json(
    engine: *mut AnomaEngine,
    index: usize,
) -> *mut c_char {
    catch_unwind(AssertUnwindSafe(|| -> Result<LoadedAnnotationsOut> {
        if engine.is_null() {
            return Err(AnomaError::validation("无效的引擎实例"));
        }
        let eng = &*engine;
        let mut st = eng.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(img_path) = st.image_paths.get(index).cloned() else {
            return Err(AnomaError::validation("图片索引超出范围"));
        };
        let (img_w, img_h) = probe_image_dimensions(&img_path)?;
        let catalog = st.catalog.clone();

        if let Some(comp) = st.comparison.clone() {
            let pair = comp.resolve(&img_path)?;
            let mut pred_exists = false;
            let mut pred_boxes = Vec::new();
            let mut pred_err = None;
            match AnnotationDocument::open_path(
                &pair.prediction,
                true,
                Some((img_w, img_h)),
                Some(&img_path),
                Some(&catalog),
            ) {
                Ok(pdoc) => {
                    pred_exists = true;
                    pred_boxes = pdoc.boxes().to_vec();
                }
                Err(AnomaError::NotFound(_)) => {}
                Err(e) => {
                    pred_err = Some(e.to_string());
                }
            }
            let mut gt_doc = AnnotationDocument::open_path(
                &pair.gt,
                false,
                Some((img_w, img_h)),
                Some(&img_path),
                Some(&catalog),
            )?;
            let (gt_deleted_on_load, gt_cleanup_error) =
                cleanup_empty_loaded_doc(&mut gt_doc, &catalog);
            if gt_deleted_on_load {
                let doc_path = gt_doc.path().to_path_buf();
                mark_gt_state(&mut st, index, &doc_path, false);
            }
            let out = LoadedAnnotationsOut {
                gt_path: gt_doc.path().to_string_lossy().into_owned(),
                gt_exists: gt_doc.exists(),
                gt_boxes: gt_doc.boxes().to_vec(),
                gt_deleted_on_load,
                gt_cleanup_error,
                has_comparison: true,
                prediction_path: Some(pair.prediction.to_string_lossy().into_owned()),
                prediction_exists: pred_exists,
                prediction_boxes: pred_boxes,
                prediction_error: pred_err,
                image_width: img_w,
                image_height: img_h,
            };
            st.open_docs.insert(index, gt_doc);
            Ok(out)
        } else {
            let entry = st
                .entries
                .get(index)
                .cloned()
                .unwrap_or_else(|| ImageEntry::new(img_path.clone()));
            let key_str = img_path.to_string_lossy().into_owned();
            let embedded = st
                .project
                .annotations
                .get(&key_str)
                .cloned()
                .unwrap_or_default();
            let mut gt_doc =
                AnnotationDocument::for_image(&entry, img_w, img_h, &embedded, Some(&catalog))?;
            let (gt_deleted_on_load, gt_cleanup_error) =
                cleanup_empty_loaded_doc(&mut gt_doc, &catalog);
            if gt_deleted_on_load {
                let doc_path = gt_doc.path().to_path_buf();
                mark_gt_state(&mut st, index, &doc_path, false);
            }
            let out = LoadedAnnotationsOut {
                gt_path: gt_doc.path().to_string_lossy().into_owned(),
                gt_exists: gt_doc.exists(),
                gt_boxes: gt_doc.boxes().to_vec(),
                gt_deleted_on_load,
                gt_cleanup_error,
                has_comparison: false,
                prediction_path: None,
                prediction_exists: false,
                prediction_boxes: Vec::new(),
                prediction_error: None,
                image_width: img_w,
                image_height: img_h,
            };
            st.open_docs.insert(index, gt_doc);
            Ok(out)
        }
    }))
    .unwrap_or_else(|_| Err(AnomaError::validation("读取标注内部异常")))
    .map(ok_json)
    .unwrap_or_else(|e| err_json(e.to_string()))
}

#[derive(Serialize)]
struct SaveAnnotationsOut {
    gt_path: String,
    exists: bool,
    box_count: usize,
    deleted: bool,
}

#[no_mangle]
pub unsafe extern "C" fn anomaslice_save_annotations_json(
    engine: *mut AnomaEngine,
    index: usize,
    boxes_json: *const c_char,
) -> *mut c_char {
    catch_unwind(AssertUnwindSafe(|| -> Result<SaveAnnotationsOut> {
        if engine.is_null() {
            return Err(AnomaError::validation("无效的引擎实例"));
        }
        let boxes: Vec<AnnotationBox> = serde_json::from_str(read_cstr(boxes_json)?)?;
        let eng = &*engine;
        let mut st = eng.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(img_path) = st.image_paths.get(index).cloned() else {
            return Err(AnomaError::validation("图片索引超出范围"));
        };
        let catalog = st.catalog.clone();

        if !st.open_docs.contains_key(&index) {
            if boxes.is_empty() {
                return Err(AnomaError::validation(
                    "当前图片标注尚未加载，已阻止删除标签文件。",
                ));
            }
            let (w, h) = probe_image_dimensions(&img_path)?;
            let doc = if let Some(comp) = &st.comparison {
                let pair = comp.resolve(&img_path)?;
                AnnotationDocument::open_path(
                    &pair.gt,
                    false,
                    Some((w, h)),
                    Some(&img_path),
                    Some(&catalog),
                )?
            } else {
                let entry = st.entries[index].clone();
                AnnotationDocument::for_image(&entry, w, h, &[], Some(&catalog))?
            };
            st.open_docs.insert(index, doc);
        }

        // Verify target path hasn't shifted on disk before saving.
        let expected_target = if let Some(comp) = &st.comparison {
            comp.resolve(&img_path)?.gt
        } else {
            st.entries[index].target()?
        };

        let (was_existing, doc_path, now_exists) = {
            let doc = st.open_docs.get_mut(&index).unwrap();
            if !anomaslice_core::dataset::same_path_or_file(doc.path(), &expected_target)
                && doc.path() != expected_target
            {
                return Err(AnomaError::validation(
                    "图片的同名标签已变化，请重新打开图片。",
                ));
            }
            let was = doc.exists();
            doc.save(&boxes, Some(&catalog))?;
            (was, doc.path().to_path_buf(), doc.exists())
        };

        mark_gt_state(&mut st, index, &doc_path, now_exists);

        Ok(SaveAnnotationsOut {
            gt_path: doc_path.to_string_lossy().into_owned(),
            exists: now_exists,
            box_count: boxes.len(),
            deleted: was_existing && !now_exists,
        })
    }))
    .unwrap_or_else(|_| Err(AnomaError::validation("保存标注内部异常")))
    .map(ok_json)
    .unwrap_or_else(|e| err_json(e.to_string()))
}

#[derive(Serialize)]
struct CleanupEmptyLabelsOut {
    scanned: usize,
    deleted: usize,
    deleted_paths: Vec<String>,
    errors: Vec<String>,
    cancelled: bool,
}

#[no_mangle]
pub unsafe extern "C" fn anomaslice_cleanup_empty_labels_json(
    engine: *mut AnomaEngine,
    cancel_token: *const AnomaCancelToken,
) -> *mut c_char {
    catch_unwind(AssertUnwindSafe(|| -> Result<CleanupEmptyLabelsOut> {
        if engine.is_null() {
            return Err(AnomaError::validation("无效的引擎实例"));
        }
        let eng = &*engine;
        let (entries, image_paths, comparison, catalog) = {
            let st = eng.state.lock().unwrap_or_else(|e| e.into_inner());
            (
                st.entries.clone(),
                st.image_paths.clone(),
                st.comparison.clone(),
                st.catalog.clone(),
            )
        };

        let cancel = cancel_ref(cancel_token);
        let lookup = CachedDirectoryLookup::new();
        let mut scanned = 0usize;
        let mut deleted_items: Vec<(usize, PathBuf)> = Vec::new();
        let mut errors: Vec<String> = Vec::new();
        let mut cancelled = false;

        for (index, img_path) in image_paths.iter().enumerate() {
            if cancel.is_some_and(|c| c.load(AtomicOrdering::Relaxed)) {
                cancelled = true;
                break;
            }
            let img_name = img_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or_default();

            let target = if let Some(comp) = &comparison {
                match comp.resolve_with_cache(img_path, &lookup) {
                    Ok(pair) => {
                        if comp.protects_prediction(&pair.gt) {
                            continue;
                        }
                        pair.gt
                    }
                    Err(err) => {
                        errors.push(format!("{img_name}：{err}"));
                        continue;
                    }
                }
            } else {
                let Some(entry) = entries.get(index) else {
                    continue;
                };
                if !entry.issue.is_empty() {
                    errors.push(format!("{img_name}：{}", entry.issue));
                    continue;
                }
                match entry.target() {
                    Ok(path) => path,
                    Err(err) => {
                        errors.push(format!("{img_name}：{err}"));
                        continue;
                    }
                }
            };

            if !target.is_file() {
                continue;
            }
            scanned += 1;

            let mut doc = match AnnotationDocument::open_path(
                &target,
                true,
                None,
                Some(img_path),
                Some(&catalog),
            ) {
                Ok(doc) => doc,
                Err(AnomaError::NotFound(_)) => continue,
                Err(err) => {
                    let label_name = target
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or(img_name);
                    errors.push(format!("{label_name}：{err}"));
                    continue;
                }
            };

            if doc.is_empty_for_auto_cleanup() {
                match doc.save(&[], Some(&catalog)) {
                    Ok(()) => deleted_items.push((index, target)),
                    Err(err) => {
                        let label_name = target
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or(img_name);
                        errors.push(format!("{label_name}：{err}"));
                    }
                }
            }
        }

        if !deleted_items.is_empty() {
            let mut st = eng.state.lock().unwrap_or_else(|e| e.into_inner());
            for (index, doc_path) in &deleted_items {
                mark_gt_state(&mut st, *index, doc_path, false);
                st.open_docs.remove(index);
            }
        }

        let deleted_paths: Vec<String> = deleted_items
            .iter()
            .map(|(_, p)| p.to_string_lossy().into_owned())
            .collect();
        Ok(CleanupEmptyLabelsOut {
            scanned,
            deleted: deleted_paths.len(),
            deleted_paths,
            errors,
            cancelled,
        })
    }))
    .unwrap_or_else(|_| Err(AnomaError::validation("清理空标签内部异常")))
    .map(ok_json)
    .unwrap_or_else(|e| err_json(e.to_string()))
}

#[derive(Serialize)]
struct DatasetMetricsOut {
    total_matched: usize,
    total_gt: usize,
    total_predicted: usize,
    error_count: usize,
    sample_errors: Vec<String>,
}

#[no_mangle]
pub unsafe extern "C" fn anomaslice_scan_dataset_metrics_json(
    engine: *mut AnomaEngine,
    min_coverage: f64,
    cancel_token: *const AnomaCancelToken,
) -> *mut c_char {
    catch_unwind(AssertUnwindSafe(|| -> Result<DatasetMetricsOut> {
        if engine.is_null() {
            return Err(AnomaError::validation("无效的引擎实例"));
        }
        let (images, comp, cat) = {
            let st = (*engine).state.lock().unwrap_or_else(|e| e.into_inner());
            let Some(c) = st.comparison.clone() else {
                return Ok(DatasetMetricsOut {
                    total_matched: 0,
                    total_gt: 0,
                    total_predicted: 0,
                    error_count: 0,
                    sample_errors: Vec::new(),
                });
            };
            (st.image_paths.clone(), c, st.catalog.clone())
        };
        let summary = scan_dataset_metrics_parallel(
            &images,
            &comp,
            min_coverage,
            Some(&cat),
            cancel_ref(cancel_token),
        )?;
        let sample_errors: Vec<String> = summary
            .errors
            .iter()
            .take(5)
            .map(|(p, err)| {
                let name = p.file_name().and_then(|s| s.to_str()).unwrap_or_default();
                format!("{name}：{err}")
            })
            .collect();
        Ok(DatasetMetricsOut {
            total_matched: summary.total_matched,
            total_gt: summary.total_gt,
            total_predicted: summary.total_predicted,
            error_count: summary.errors.len(),
            sample_errors,
        })
    }))
    .unwrap_or_else(|_| Err(AnomaError::validation("数据集评测异常")))
    .map(ok_json)
    .unwrap_or_else(|e| err_json(e.to_string()))
}

#[derive(Serialize)]
struct SingleMetricsOut {
    matched: usize,
    gt_count: usize,
    pred_count: usize,
}

#[no_mangle]
pub unsafe extern "C" fn anomaslice_evaluate_image_metrics_json(
    gt_boxes_json: *const c_char,
    pred_boxes_json: *const c_char,
    min_coverage: f64,
) -> *mut c_char {
    catch_unwind(AssertUnwindSafe(|| -> Result<SingleMetricsOut> {
        let gt: Vec<AnnotationBox> = serde_json::from_str(read_cstr(gt_boxes_json)?)?;
        let pred: Vec<AnnotationBox> = serde_json::from_str(read_cstr(pred_boxes_json)?)?;
        let (tp, g, p) = match_counts(&gt, &pred, min_coverage)?;
        Ok(SingleMetricsOut {
            matched: tp,
            gt_count: g,
            pred_count: p,
        })
    }))
    .unwrap_or_else(|_| Err(AnomaError::validation("单图评测异常")))
    .map(ok_json)
    .unwrap_or_else(|e| err_json(e.to_string()))
}

#[derive(Deserialize)]
struct CatalogReq {
    action: String,
    #[serde(default)]
    token: String,
    #[serde(default)]
    records: Vec<LabelRecord>,
}

#[derive(Serialize)]
struct CatalogOut {
    resolved: String,
    is_alias: bool,
    has_longer_token: bool,
    color: String,
    records: Vec<LabelRecord>,
}

#[no_mangle]
pub unsafe extern "C" fn anomaslice_catalog_action_json(
    engine: *mut AnomaEngine,
    request_json: *const c_char,
) -> *mut c_char {
    catch_unwind(AssertUnwindSafe(|| -> Result<CatalogOut> {
        if engine.is_null() {
            return Err(AnomaError::validation("无效的引擎实例"));
        }
        let req: CatalogReq = serde_json::from_str(read_cstr(request_json)?)?;
        let mut st = (*engine).state.lock().unwrap_or_else(|e| e.into_inner());

        match req.action.as_str() {
            "get" | "preview_defaults" => Ok(CatalogOut {
                resolved: String::new(),
                is_alias: false,
                has_longer_token: false,
                color: "#49baff".to_string(),
                records: if req.action == "preview_defaults" {
                    LabelCatalog::defaults().to_vec()
                } else {
                    st.catalog.to_vec()
                },
            }),
            "defaults" => {
                st.catalog = LabelCatalog::defaults();
                Ok(CatalogOut {
                    resolved: String::new(),
                    is_alias: false,
                    has_longer_token: false,
                    color: "#49baff".to_string(),
                    records: st.catalog.to_vec(),
                })
            }
            "set" => {
                st.catalog = LabelCatalog::new(req.records)?;
                Ok(CatalogOut {
                    resolved: String::new(),
                    is_alias: false,
                    has_longer_token: false,
                    color: "#49baff".to_string(),
                    records: st.catalog.to_vec(),
                })
            }
            "resolve" => {
                let trimmed = req.token.trim();
                let resolved = if trimmed.is_empty() {
                    String::new()
                } else {
                    st.catalog.resolve(trimmed)?
                };
                let is_alias = !trimmed.is_empty() && resolved != trimmed;
                let has_longer = !trimmed.is_empty() && st.catalog.has_longer_token(trimmed);
                let color = if resolved.is_empty() {
                    "#49baff".to_string()
                } else {
                    label_color(&resolved)
                };
                Ok(CatalogOut {
                    resolved,
                    is_alias,
                    has_longer_token: has_longer,
                    color,
                    records: st.catalog.to_vec(),
                })
            }
            other => Err(AnomaError::validation(format!("未知的类别表操作：{other}"))),
        }
    }))
    .unwrap_or_else(|_| Err(AnomaError::validation("类别表操作异常")))
    .map(ok_json)
    .unwrap_or_else(|e| err_json(e.to_string()))
}

#[derive(Deserialize)]
struct MaskActionReq {
    action: String,
    image_path: String,
    #[serde(default)]
    width: u64,
    #[serde(default)]
    height: u64,
    #[serde(default = "default_stride")]
    stride: u64,
    #[serde(default)]
    cell_index: u64,
    #[serde(default)]
    value: u8,
}

fn default_stride() -> u64 {
    128
}

#[derive(Serialize)]
struct MaskGridOut {
    columns: u64,
    rows: u64,
    total_cells: u64,
    cell_x: u64,
    cell_y: u64,
    cell_w: u64,
    cell_h: u64,
    marked_pixels: u64,
    dirty: bool,
    can_undo: bool,
    can_redo: bool,
}

#[no_mangle]
pub unsafe extern "C" fn anomaslice_mask_action_json(
    engine: *mut AnomaEngine,
    request_json: *const c_char,
) -> *mut c_char {
    catch_unwind(AssertUnwindSafe(|| -> Result<MaskGridOut> {
        if engine.is_null() {
            return Err(AnomaError::validation("无效的引擎实例"));
        }
        let req: MaskActionReq = serde_json::from_str(read_cstr(request_json)?)?;
        let mut st = (*engine).state.lock().unwrap_or_else(|e| e.into_inner());

        if !st.masks.contains_key(&req.image_path) {
            let existing = st.project.get_mask(&req.image_path)?;
            let mask = match existing {
                Some(m) => m,
                None => {
                    let (w, h) = if req.width > 0 && req.height > 0 {
                        (req.width, req.height)
                    } else {
                        probe_image_dimensions(Path::new(&req.image_path))?
                    };
                    GrayMask::new_zeroed(w, h)?
                }
            };
            st.masks.insert(req.image_path.clone(), MaskHistory::new(mask));
        }

        let hist = st.masks.get_mut(&req.image_path).unwrap();
        let grid = ReviewGrid::new(hist.current.width, hist.current.height, req.stride);

        match req.action.as_str() {
            "init" | "grid_info" => {}
            "fill_cell" => {
                if let Some(cell) = grid.cell(req.cell_index) {
                    hist.fill(cell, req.value);
                }
            }
            "clear" => hist.clear(),
            "undo" => hist.undo(),
            "redo" => hist.redo(),
            other => return Err(AnomaError::validation(format!("未知的掩膜操作：{other}"))),
        }

        let cell = grid.cell(req.cell_index).unwrap_or(GridRect {
            x: 0,
            y: 0,
            width: 0,
            height: 0,
        });
        let marked = hist.marked;
        let dirty = hist.is_dirty();

        Ok(MaskGridOut {
            columns: grid.columns(),
            rows: grid.rows(),
            total_cells: grid.len(),
            cell_x: cell.x,
            cell_y: cell.y,
            cell_w: cell.width,
            cell_h: cell.height,
            marked_pixels: marked,
            dirty,
            can_undo: hist.can_undo(),
            can_redo: hist.can_redo(),
        })
    }))
    .unwrap_or_else(|_| Err(AnomaError::validation("掩膜操作异常")))
    .map(ok_json)
    .unwrap_or_else(|e| err_json(e.to_string()))
}

#[no_mangle]
pub unsafe extern "C" fn anomaslice_mask_overlay_bgra8(
    engine: *mut AnomaEngine,
    image_path: *const c_char,
    max_dim: u64,
    opacity_alpha: u8,
    out_error: *mut *mut c_char,
) -> *mut AnomaImageBuffer {
    if !out_error.is_null() {
        *out_error = ptr::null_mut();
    }
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<*mut AnomaImageBuffer> {
        if engine.is_null() {
            return Err(AnomaError::validation("无效的引擎实例"));
        }
        let path_str = read_cstr(image_path)?;
        let mut state = (*engine).state.lock().unwrap_or_else(|e| e.into_inner());
        let SessionState { masks, overlay, .. } = &mut *state;
        let hist = masks.get_mut(path_str)
            .ok_or_else(|| AnomaError::validation("尚未初始化当前图片的切图掩膜"))?;
        let image = hist.render(overlay, path_str, max_dim, opacity_alpha);
        Ok(make_shared_buffer(image, hist.current.width, hist.current.height))
    }));

    match res {
        Ok(Ok(buf)) => buf,
        Ok(Err(e)) => {
            write_out_error(out_error, e.to_string());
            ptr::null_mut()
        }
        Err(_) => {
            write_out_error(out_error, "掩膜渲染异常");
            ptr::null_mut()
        }
    }
}

#[derive(Deserialize)]
struct SliceReq {
    patch_w: u64,
    patch_h: u64,
    stride: u64,
    threshold: f64,
    normal_dir: String,
    abnormal_dir: String,
    #[serde(default)]
    save_mask: bool,
    #[serde(default)]
    mask_dir: Option<String>,
}

#[derive(Serialize)]
struct SliceOut {
    normal_paths: Vec<String>,
    abnormal_paths: Vec<String>,
}

#[no_mangle]
pub unsafe extern "C" fn anomaslice_slice_image_json(
    engine: *mut AnomaEngine,
    index: usize,
    params_json: *const c_char,
    cancel_token: *const AnomaCancelToken,
    progress_cb: AnomaProgressCallback,
    user_data: *mut c_void,
) -> *mut c_char {
    catch_unwind(AssertUnwindSafe(|| -> Result<SliceOut> {
        if engine.is_null() {
            return Err(AnomaError::validation("无效的引擎实例"));
        }
        let req: SliceReq = serde_json::from_str(read_cstr(params_json)?)?;
        let eng = &*engine;

        let (img_path_str, mask_opt, base_name) = {
            let mut st = eng.state.lock().unwrap_or_else(|e| e.into_inner());
            let Some(p) = st.image_paths.get(index) else {
                return Err(AnomaError::validation("图片索引超出范围"));
            };
            let p_str = p.to_string_lossy().into_owned();
            let base = st.project.patch_stem(&p_str);
            let m = match st.masks.get(&p_str) {
                Some(h) => Some(h.current.clone()),
                None => st.project.get_mask(&p_str)?,
            };
            (p_str, m, base)
        };

        let full_img = eng.decode_or_get_full(&img_path_str)?;
        let ud_addr = user_data as usize;

        let res = slice_image_parallel(
            &full_img,
            mask_opt.as_ref(),
            &SliceParams {
                patch_w: req.patch_w,
                patch_h: req.patch_h,
                stride: req.stride,
                threshold: req.threshold,
                normal_dir: PathBuf::from(&req.normal_dir),
                abnormal_dir: PathBuf::from(&req.abnormal_dir),
                save_mask: req.save_mask,
                mask_dir: req.mask_dir.map(PathBuf::from),
                base_name,
            },
            cancel_ref(cancel_token),
            |pct| {
                if let Some(cb) = progress_cb {
                    unsafe {
                        cb(pct as u64, 100, ud_addr as *mut c_void);
                    }
                }
            },
        )?;

        Ok(SliceOut {
            normal_paths: res
                .normal_paths
                .into_iter()
                .map(|p| p.to_string_lossy().into_owned())
                .collect(),
            abnormal_paths: res
                .abnormal_paths
                .into_iter()
                .map(|p| p.to_string_lossy().into_owned())
                .collect(),
        })
    }))
    .unwrap_or_else(|_| Err(AnomaError::validation("切图任务内部异常")))
    .map(ok_json)
    .unwrap_or_else(|e| err_json(e.to_string()))
}

#[derive(Deserialize)]
struct VisualExportFfiReq {
    mode: ExportMode,
    layers: Vec<ExportLayer>,
    directory: String,
    current_index: usize,
    #[serde(default)]
    current_gt: Option<Vec<AnnotationBox>>,
    #[serde(default)]
    current_prediction: Option<Vec<AnnotationBox>>,
    #[serde(default)]
    selected: Vec<(ExportLayer, usize)>,
    #[serde(default)]
    label: String,
}

#[no_mangle]
pub unsafe extern "C" fn anomaslice_export_visuals_json(
    engine: *mut AnomaEngine,
    request_json: *const c_char,
    cancel_token: *const AnomaCancelToken,
    progress_cb: AnomaProgressCallback,
    user_data: *mut c_void,
) -> *mut c_char {
    catch_unwind(AssertUnwindSafe(|| -> Result<anomaslice_core::ExportSummary> {
        if engine.is_null() {
            return Err(AnomaError::validation("无效的引擎实例"));
        }
        let req: VisualExportFfiReq = serde_json::from_str(read_cstr(request_json)?)?;
        let (paths, comp, entry_map, cat) = {
            let st = (*engine).state.lock().unwrap_or_else(|e| e.into_inner());
            (
                st.image_paths.clone(),
                st.comparison.clone(),
                st.entry_map.clone(),
                st.catalog.clone(),
            )
        };
        let ud_addr = user_data as usize;
        export_dataset_parallel(
            &ExportRequest {
                mode: req.mode,
                layers: req.layers,
                directory: PathBuf::from(&req.directory),
                selected: req.selected,
                label: req.label,
            },
            &paths,
            req.current_index,
            req.current_gt.as_deref(),
            req.current_prediction.as_deref(),
            comp.as_ref(),
            &entry_map,
            Some(&cat),
            cancel_ref(cancel_token),
            |completed, total| {
                if let Some(cb) = progress_cb {
                    unsafe {
                        cb(completed as u64, total as u64, ud_addr as *mut c_void);
                    }
                }
            },
        )
    }))
    .unwrap_or_else(|_| Err(AnomaError::validation("导出任务内部异常")))
    .map(ok_json)
    .unwrap_or_else(|e| err_json(e.to_string()))
}

#[derive(Deserialize)]
struct ProjectActionReq {
    action: String,
    #[serde(default)]
    path: String,
    #[serde(default)]
    current_index: i64,
    #[serde(default)]
    config: serde_json::Map<String, Value>,
    #[serde(default)]
    normal_files: Vec<String>,
    #[serde(default)]
    abnormal_files: Vec<String>,
    #[serde(default)]
    release_json: Value,
    #[serde(default)]
    current_version: String,
    #[serde(default)]
    os_name: String,
    #[serde(default)]
    arch_name: String,
}

#[no_mangle]
pub unsafe extern "C" fn anomaslice_project_action_json(
    engine: *mut AnomaEngine,
    request_json: *const c_char,
) -> *mut c_char {
    catch_unwind(AssertUnwindSafe(|| -> Result<Value> {
        if engine.is_null() {
            return Err(AnomaError::validation("无效的引擎实例"));
        }
        let req: ProjectActionReq = serde_json::from_str(read_cstr(request_json)?)?;
        let mut st = (*engine).state.lock().unwrap_or_else(|e| e.into_inner());

        match req.action.as_str() {
            "load" => {
                let p = PathBuf::from(&req.path);
                let (idx, cfg, normal, abnormal) = st.project.load_project(&p)?;
                st.catalog = LabelCatalog::from_config(&cfg, &st.catalog)?;
                st.image_paths = st.project.images.iter().map(PathBuf::from).collect();
                st.entries = st
                    .image_paths
                    .iter()
                    .map(|ip| ImageEntry::new(ip.clone()))
                    .collect();
                st.entry_map = st
                    .entries
                    .iter()
                    .map(|e| (e.image.clone(), e.clone()))
                    .collect();
                st.open_docs.clear();
                st.overlay = None;
                st.masks.clear();
                Ok(serde_json::json!({
                    "current_index": idx,
                    "images": st.project.images,
                    "config": cfg,
                    "normal_files": normal,
                    "abnormal_files": abnormal
                }))
            }
            "save" => {
                let p = PathBuf::from(&req.path);
                let st_ref = &mut *st;
                for (img, hist) in &st_ref.masks {
                    if hist.is_dirty() {
                        st_ref.project.set_mask(img.clone(), hist.current.clone());
                    }
                }
                st_ref.project.save_project(
                    &p,
                    req.current_index,
                    &req.config,
                    &req.normal_files,
                    &req.abnormal_files,
                    None,
                )?;
                for hist in st.masks.values_mut() {
                    hist.mark_saved();
                }
                Ok(serde_json::json!({ "saved_path": req.path }))
            }
            "check_release" => {
                let rel = select_github_release(
                    &req.release_json,
                    &req.current_version,
                    &req.os_name,
                    &req.arch_name,
                )?;
                Ok(serde_json::to_value(rel)?)
            }
            other => Err(AnomaError::validation(format!("未知的工程操作：{other}"))),
        }
    }))
    .unwrap_or_else(|_| Err(AnomaError::validation("工程操作内部异常")))
    .map(ok_json)
    .unwrap_or_else(|e| err_json(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn ffi_end_to_end_zero_copy_decode_annotate_and_slice() {
        unsafe {
            let engine = anomaslice_engine_new(256 * 1024 * 1024);
            assert!(!engine.is_null());

            let dir = TempDir::new().unwrap();
            let img_path = dir.path().join("frame_01.png");
            let (_, _, rgba) = DecodedImage::solid_bgra(512, 512, 30, 60, 90, 255)
                .unwrap()
                .crop_to_rgba8(0, 0, 512, 512)
                .unwrap();
            anomaslice_core::fs_atomic::save_png_atomic(
                &img_path,
                512,
                512,
                png::ColorType::Rgba,
                &rgba,
                false,
            )
            .unwrap();

            let open_req = CString::new(
                serde_json::json!({
                    "source_path": dir.path().to_string_lossy()
                })
                .to_string(),
            )
            .unwrap();
            let open_resp_ptr =
                anomaslice_open_dataset_json(engine, open_req.as_ptr(), ptr::null());
            let open_resp: Value =
                serde_json::from_str(CStr::from_ptr(open_resp_ptr).to_str().unwrap()).unwrap();
            anomaslice_string_free(open_resp_ptr);
            assert_eq!(open_resp["ok"], true);
            assert_eq!(open_resp["data"]["images"].as_array().unwrap().len(), 1);

            let c_img = CString::new(img_path.to_string_lossy().as_ref()).unwrap();
            let mut err_ptr: *mut c_char = ptr::null_mut();
            let buf = anomaslice_decode_overview_bgra8(engine, c_img.as_ptr(), 256, &mut err_ptr);
            assert!(!buf.is_null());
            assert_eq!((*buf).width, 256);
            assert_eq!((*buf).original_width, 512);
            assert_eq!((*buf).byte_len, 256 * 256 * 4);
            anomaslice_buffer_free(buf);

            // Save annotation via FFI
            let boxes_c = CString::new(
                serde_json::json!([{"label": "划痕", "bbox": [10.0, 20.0, 50.0, 60.0]}])
                    .to_string(),
            )
            .unwrap();
            let save_ptr = anomaslice_save_annotations_json(engine, 0, boxes_c.as_ptr());
            let save_v: Value =
                serde_json::from_str(CStr::from_ptr(save_ptr).to_str().unwrap()).unwrap();
            anomaslice_string_free(save_ptr);
            assert_eq!(save_v["ok"], true);
            assert_eq!(save_v["data"]["box_count"], 1);

            anomaslice_engine_free(engine);
        }
    }

    #[test]
    fn ffi_auto_deletes_empty_xml_on_load_and_cleans_up_dataset() {
        unsafe {
            let engine = anomaslice_engine_new(64 * 1024 * 1024);
            assert!(!engine.is_null());

            let dir = TempDir::new().unwrap();
            let xml_dir = dir.path().join("xml");
            let pred_dir = dir.path().join("preds");
            fs::create_dir_all(&xml_dir).unwrap();
            fs::create_dir_all(&pred_dir).unwrap();

            let (_, _, rgba) = DecodedImage::solid_bgra(32, 32, 20, 40, 60, 255)
                .unwrap()
                .crop_to_rgba8(0, 0, 32, 32)
                .unwrap();
            for name in ["a.png", "b.png", "c.png", "d.png"] {
                anomaslice_core::fs_atomic::save_png_atomic(
                    &dir.path().join(name),
                    32,
                    32,
                    png::ColorType::Rgba,
                    &rgba,
                    false,
                )
                .unwrap();
            }

            let empty_xml = "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<DefectDetection>\n  <RawCount>0</RawCount>\n  <Count>0</Count>\n  <Detections/>\n</DefectDetection>";
            let non_empty_xml = "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<DefectDetection>\n  <RawCount>1</RawCount>\n  <Count>1</Count>\n  <Detections>\n    <Detection index=\"1\"><x>1</x><y>2</y><width>5</width><height>6</height><message>划痕</message></Detection>\n  </Detections>\n</DefectDetection>";
            let xml_a = xml_dir.join("a.xml");
            let xml_b = xml_dir.join("b.xml");
            let xml_c = xml_dir.join("c.xml");
            let txt_d = dir.path().join("d.txt");
            let pred_a = pred_dir.join("a.xml");
            fs::write(&xml_a, empty_xml).unwrap();
            fs::write(&xml_b, empty_xml).unwrap();
            fs::write(&xml_c, non_empty_xml).unwrap();
            fs::write(&txt_d, "   \r\n\n").unwrap();
            fs::write(&pred_a, empty_xml).unwrap();

            let open_req = CString::new(
                serde_json::json!({
                    "source_path": dir.path().to_string_lossy(),
                    "prediction_source": pred_dir.to_string_lossy()
                })
                .to_string(),
            )
            .unwrap();
            let open_ptr = anomaslice_open_dataset_json(engine, open_req.as_ptr(), ptr::null());
            let open_v: Value =
                serde_json::from_str(CStr::from_ptr(open_ptr).to_str().unwrap()).unwrap();
            anomaslice_string_free(open_ptr);
            assert_eq!(open_v["ok"], true);

            // Loading image 0 ("a.png") auto-deletes its empty editable XML, while read-only prediction XML stays intact.
            let load_ptr = anomaslice_load_annotations_json(engine, 0);
            let load_v: Value =
                serde_json::from_str(CStr::from_ptr(load_ptr).to_str().unwrap()).unwrap();
            anomaslice_string_free(load_ptr);
            assert_eq!(load_v["ok"], true);
            assert_eq!(load_v["data"]["gt_deleted_on_load"], true);
            assert_eq!(load_v["data"]["gt_exists"], false);
            assert!(!xml_a.exists());
            assert!(pred_a.exists());

            // Batch cleanup deletes remaining empty editable XML (b.xml) and empty YOLO TXT (d.txt),
            // preserves non-empty GT (c.xml) and read-only prediction (preds/a.xml).
            let clean_ptr = anomaslice_cleanup_empty_labels_json(engine, ptr::null());
            let clean_v: Value =
                serde_json::from_str(CStr::from_ptr(clean_ptr).to_str().unwrap()).unwrap();
            anomaslice_string_free(clean_ptr);
            assert_eq!(clean_v["ok"], true);
            assert_eq!(clean_v["data"]["deleted"], 2);
            assert_eq!(clean_v["data"]["scanned"], 3);
            assert!(!xml_b.exists());
            assert!(!txt_d.exists());
            assert!(xml_c.exists());
            assert!(pred_a.exists());

            // Adding a box to a cleaned image recreates its XML cleanly without concurrency errors.
            let boxes_c = CString::new(
                serde_json::json!([{"label": "污渍", "bbox": [2.0, 3.0, 10.0, 12.0]}]).to_string(),
            )
            .unwrap();
            let save_ptr = anomaslice_save_annotations_json(engine, 0, boxes_c.as_ptr());
            let save_v: Value =
                serde_json::from_str(CStr::from_ptr(save_ptr).to_str().unwrap()).unwrap();
            anomaslice_string_free(save_ptr);
            assert_eq!(save_v["ok"], true);
            assert_eq!(save_v["data"]["exists"], true);
            assert!(xml_a.exists());

            // Safety checks: suspicious Count>0 with empty Detections, unrecognized child element inside Detections,
            // non-DefectDetection XML, and saving [] on an unloaded image must NEVER delete files.
            let dir_safe = TempDir::new().unwrap();
            let safe_xml_dir = dir_safe.path().join("xml");
            fs::create_dir_all(&safe_xml_dir).unwrap();
            for name in ["mismatch.png", "unknown_child.png", "voc.png", "unloaded.png"] {
                anomaslice_core::fs_atomic::save_png_atomic(
                    &dir_safe.path().join(name),
                    32,
                    32,
                    png::ColorType::Rgba,
                    &rgba,
                    false,
                )
                .unwrap();
            }
            let mismatch_xml = safe_xml_dir.join("mismatch.xml");
            let unknown_child_xml = safe_xml_dir.join("unknown_child.xml");
            let voc_xml = safe_xml_dir.join("voc.xml");
            let unloaded_xml = safe_xml_dir.join("unloaded.xml");
            fs::write(
                &mismatch_xml,
                "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<DefectDetection><Count>2</Count><Detections/></DefectDetection>",
            )
            .unwrap();
            fs::write(
                &unknown_child_xml,
                "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<DefectDetection><Count>0</Count><Detections><detection><x>1</x></detection></Detections></DefectDetection>",
            )
            .unwrap();
            fs::write(
                &voc_xml,
                "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<annotation><object><name>scratch</name></object></annotation>",
            )
            .unwrap();
            fs::write(&unloaded_xml, non_empty_xml).unwrap();

            let open_safe_req = CString::new(
                serde_json::json!({ "source_path": dir_safe.path().to_string_lossy() }).to_string(),
            )
            .unwrap();
            let open_safe_ptr =
                anomaslice_open_dataset_json(engine, open_safe_req.as_ptr(), ptr::null());
            let open_safe_v: Value =
                serde_json::from_str(CStr::from_ptr(open_safe_ptr).to_str().unwrap()).unwrap();
            anomaslice_string_free(open_safe_ptr);
            assert_eq!(open_safe_v["ok"], true);

            // Loading mismatch.png (idx 0) and unknown_child.png (idx 1) must NOT auto-delete them.
            for idx in [0usize, 1usize] {
                let p = anomaslice_load_annotations_json(engine, idx);
                let v: Value = serde_json::from_str(CStr::from_ptr(p).to_str().unwrap()).unwrap();
                anomaslice_string_free(p);
                assert_eq!(v["ok"], true);
                assert_eq!(v["data"]["gt_deleted_on_load"], false);
            }
            assert!(mismatch_xml.exists());
            assert!(unknown_child_xml.exists());

            // Batch cleanup must delete 0 files here.
            let clean_safe_ptr = anomaslice_cleanup_empty_labels_json(engine, ptr::null());
            let clean_safe_v: Value =
                serde_json::from_str(CStr::from_ptr(clean_safe_ptr).to_str().unwrap()).unwrap();
            anomaslice_string_free(clean_safe_ptr);
            assert_eq!(clean_safe_v["ok"], true);
            assert_eq!(clean_safe_v["data"]["deleted"], 0);
            assert!(mismatch_xml.exists());
            assert!(unknown_child_xml.exists());
            assert!(voc_xml.exists());
            assert!(unloaded_xml.exists());

            // Saving [] on unloaded.png (idx 2, never loaded via load_annotations) must be rejected and keep unloaded.xml!
            let empty_boxes_c = CString::new("[]").unwrap();
            let bad_save_ptr = anomaslice_save_annotations_json(engine, 2, empty_boxes_c.as_ptr());
            let bad_save_v: Value =
                serde_json::from_str(CStr::from_ptr(bad_save_ptr).to_str().unwrap()).unwrap();
            anomaslice_string_free(bad_save_ptr);
            assert_eq!(bad_save_v["ok"], false);
            assert!(unloaded_xml.exists());

            anomaslice_engine_free(engine);
        }
    }
}
