use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde::Serialize;
use tempfile::NamedTempFile;

use crate::error::{AnomaError, Result};

pub const EXPORT_MARKER: &str = ".anomaslice-export";
pub const EXPORT_PNG_KEY: &str = "AnomaSlice-Export";

/// Process-wide lock synchronizing atomic label file commits/unlinks with concurrent readers on Windows.
pub static XML_IO_LOCK: Mutex<()> = Mutex::new(());

/// Exclusive lockfile guard analogous to `QLockFile(..., tryLock(0))`.
pub struct FileLockGuard {
    path: PathBuf,
    _file: Option<File>,
}

impl FileLockGuard {
    pub fn acquire(lock_path: impl AsRef<Path>, resource_kind: &str) -> Result<Self> {
        let path = lock_path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(|_| {
                AnomaError::Io(std::io::Error::new(
                    std::io::ErrorKind::WouldBlock,
                    format!("无法锁定 {resource_kind}，请检查目录写权限或稍后重试。"),
                ))
            })?;
        let _ = writeln!(file, "pid={}", std::process::id());
        Ok(Self {
            path,
            _file: Some(file),
        })
    }
}

impl Drop for FileLockGuard {
    fn drop(&mut self) {
        self._file.take();
        let _ = fs::remove_file(&self.path);
    }
}

/// Atomically write annotation bytes only if the on-disk file still matches `expected_source`.
pub fn write_annotation_bytes(
    path: &Path,
    encoded: &[u8],
    expected_source: Option<&[u8]>,
    kind: &str,
) -> Result<()> {
    let parent = path.parent().ok_or_else(|| {
        AnomaError::validation(format!("无效的 {kind} 保存路径：{}", path.display()))
    })?;
    fs::create_dir_all(parent)?;

    let lock_path = PathBuf::from(format!("{}.anomaslice.lock", path.display()));
    let _lock = FileLockGuard::acquire(&lock_path, kind)?;

    let mut temp = tempfile::Builder::new()
        .prefix(".anomaslice-write-")
        .suffix(".tmp")
        .tempfile_in(parent)?;
    temp.write_all(encoded)?;
    temp.as_file().sync_all()?;

    let current = match fs::read(path) {
        Ok(bytes) => Some(bytes),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
        Err(err) => return Err(AnomaError::Io(err)),
    };

    if current.as_deref() != expected_source {
        return Err(AnomaError::concurrent(format!(
            "{kind} 已被其他程序修改。请重新打开图片后再审核。"
        )));
    }

    let _io_guard = XML_IO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    temp.persist(path).map_err(|e| AnomaError::Io(e.error))?;
    Ok(())
}

/// Atomically delete an annotation file only if on-disk bytes still match `expected_source`.
pub fn delete_annotation_file(
    path: &Path,
    expected_source: Option<&[u8]>,
    kind: &str,
) -> Result<bool> {
    if expected_source.is_none() {
        let exists = {
            let _io_guard = XML_IO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            fs::metadata(path).is_ok()
        };
        if !exists {
            return Ok(false);
        }
        return Err(AnomaError::concurrent(format!(
            "{kind} 已被其他程序修改。请重新打开图片后再审核。"
        )));
    }

    let parent = path.parent().ok_or_else(|| {
        AnomaError::concurrent(format!(
            "{kind} 已被其他程序修改。请重新打开图片后再审核。"
        ))
    })?;
    if !parent.is_dir() {
        return Err(AnomaError::concurrent(format!(
            "{kind} 已被其他程序修改。请重新打开图片后再审核。"
        )));
    }

    let lock_path = PathBuf::from(format!("{}.anomaslice.lock", path.display()));
    let _lock = FileLockGuard::acquire(&lock_path, kind)?;

    let current = match fs::read(path) {
        Ok(bytes) => Some(bytes),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
        Err(err) => return Err(AnomaError::Io(err)),
    };
    if current.as_deref() != expected_source {
        return Err(AnomaError::concurrent(format!(
            "{kind} 已被其他程序修改。请重新打开图片后再审核。"
        )));
    }

    let _io_guard = XML_IO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    fs::remove_file(path)?;
    Ok(true)
}

/// Atomically write a pretty-printed UTF-8 JSON file with fsync before replacement.
pub fn write_json_atomic<T: Serialize>(path: &Path, data: &T) -> Result<()> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    let parent = abs.parent().ok_or_else(|| {
        AnomaError::validation(format!("无效的 JSON 路径：{}", abs.display()))
    })?;
    fs::create_dir_all(parent)?;

    let mut temp = tempfile::Builder::new()
        .prefix(".anomaslice-json-")
        .suffix(".tmp")
        .tempfile_in(parent)?;
    let mut json_bytes = serde_json::to_vec_pretty(data)?;
    json_bytes.push(b'\n');
    temp.write_all(&json_bytes)?;
    temp.as_file().sync_all()?;
    temp.persist(&abs).map_err(|e| AnomaError::Io(e.error))?;
    Ok(())
}

/// Fast header-only inspection for the `AnomaSlice-Export=1` PNG `tEXt` chunk without decoding pixels.
pub fn png_has_export_marker(path: &Path) -> bool {
    let Ok(file) = File::open(path) else {
        return false;
    };
    let mut reader = std::io::BufReader::with_capacity(8192, file);
    let mut sig = [0u8; 8];
    if reader.read_exact(&mut sig).is_err() || sig != [137, 80, 78, 71, 13, 10, 26, 10] {
        return false;
    }
    let mut header = [0u8; 8];
    while reader.read_exact(&mut header).is_ok() {
        let len = u32::from_be_bytes([header[0], header[1], header[2], header[3]]) as usize;
        let chunk_type = &header[4..8];
        if chunk_type == b"IDAT" || chunk_type == b"IEND" {
            // In our encoder, tEXt metadata is written before IDAT. Stop before reading compressed pixels.
            if chunk_type == b"IEND" {
                break;
            }
            if len > 256 * 1024 {
                // Skip large IDAT chunks using seek instead of reading megabytes of compressed pixels.
                if reader
                    .seek_relative(len as i64 + 4)
                    .is_err()
                {
                    break;
                }
                continue;
            }
        }
        if chunk_type == b"tEXt" && len <= 4096 {
            let mut buf = vec![0u8; len];
            if reader.read_exact(&mut buf).is_err() {
                break;
            }
            let mut crc = [0u8; 4];
            let _ = reader.read_exact(&mut crc);
            if let Some(nul_pos) = buf.iter().position(|&b| b == 0) {
                if &buf[..nul_pos] == EXPORT_PNG_KEY.as_bytes() && &buf[nul_pos + 1..] == b"1" {
                    return true;
                }
            }
        } else if reader.seek_relative(len as i64 + 4).is_err() {
            break;
        }
    }
    false
}

/// Encode an RGBA8 or Grayscale8 buffer to PNG with the `AnomaSlice-Export=1` `tEXt` chunk.
pub fn encode_png_to_tempfile(
    parent: &Path,
    width: u32,
    height: u32,
    color_type: png::ColorType,
    pixels: &[u8],
    embed_export_marker: bool,
) -> Result<NamedTempFile> {
    fs::create_dir_all(parent)?;
    let temp = tempfile::Builder::new()
        .prefix(".anomaslice-write-")
        .suffix(".tmp")
        .tempfile_in(parent)?;
    {
        let writer = BufWriter::new(temp.as_file());
        let mut encoder = png::Encoder::new(writer, width, height);
        encoder.set_color(color_type);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Fast);
        if embed_export_marker {
            encoder
                .add_text_chunk(EXPORT_PNG_KEY.to_string(), "1".to_string())
                .map_err(|e| AnomaError::Image(e.to_string()))?;
        }
        let mut png_writer = encoder
            .write_header()
            .map_err(|e| AnomaError::Image(e.to_string()))?;
        png_writer
            .write_image_data(pixels)
            .map_err(|e| AnomaError::Image(e.to_string()))?;
        png_writer
            .finish()
            .map_err(|e| AnomaError::Image(e.to_string()))?;
    }
    temp.as_file().sync_all()?;
    Ok(temp)
}

/// Save a PNG atomically, overwriting `destination` if it exists.
pub fn save_png_atomic(
    destination: &Path,
    width: u32,
    height: u32,
    color_type: png::ColorType,
    pixels: &[u8],
    embed_export_marker: bool,
) -> Result<()> {
    let parent = destination.parent().ok_or_else(|| {
        AnomaError::validation(format!("无效的 PNG 保存路径：{}", destination.display()))
    })?;
    let temp = encode_png_to_tempfile(
        parent,
        width,
        height,
        color_type,
        pixels,
        embed_export_marker,
    )?;
    temp.persist(destination)
        .map_err(|e| AnomaError::Io(e.error))?;
    Ok(())
}

/// Publish a complete PNG without ever clobbering an existing file, appending ` (2)`, ` (3)` on collision.
pub fn save_png_noclobber_numbered(
    desired_path: &Path,
    width: u32,
    height: u32,
    color_type: png::ColorType,
    pixels: &[u8],
    occupied: &Mutex<HashSet<String>>,
) -> Result<PathBuf> {
    let parent = desired_path.parent().ok_or_else(|| {
        AnomaError::validation(format!("无效的导出路径：{}", desired_path.display()))
    })?;
    let stem = desired_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("export");
    let ext = desired_path
        .extension()
        .and_then(|s| s.to_str())
        .map(|e| format!(".{e}"))
        .unwrap_or_else(|| ".png".to_string());

    let mut temp = encode_png_to_tempfile(parent, width, height, color_type, pixels, true)?;

    for number in 1u64.. {
        let candidate = if number == 1 {
            desired_path.to_path_buf()
        } else {
            parent.join(format!("{stem} ({number}){ext}"))
        };
        let key = candidate
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_lowercase();
        {
            let guard = occupied.lock().unwrap_or_else(|e| e.into_inner());
            if guard.contains(&key) {
                continue;
            }
        }
        match temp.persist_noclobber(&candidate) {
            Ok(_) => {
                let mut guard = occupied.lock().unwrap_or_else(|e| e.into_inner());
                guard.insert(key);
                return Ok(candidate);
            }
            Err(err) if err.error.kind() == std::io::ErrorKind::AlreadyExists => {
                temp = err.file;
                let mut guard = occupied.lock().unwrap_or_else(|e| e.into_inner());
                guard.insert(key);
                continue;
            }
            Err(err) => return Err(AnomaError::Io(err.error)),
        }
    }
    unreachable!()
}
