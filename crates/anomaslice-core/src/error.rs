use std::path::PathBuf;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum AnomaError {
    #[error("{0}")]
    Validation(String),

    #[error("{0}")]
    ConcurrentModification(String),

    #[error("{0}")]
    AmbiguousMatch(String),

    #[error("操作已取消")]
    Cancelled,

    #[error("文件未找到：{0}")]
    NotFound(PathBuf),

    #[error("I/O 错误：{0}")]
    Io(#[from] std::io::Error),

    #[error("图像编解码错误：{0}")]
    Image(String),

    #[error("JSON 解析错误：{0}")]
    Json(#[from] serde_json::Error),
}

pub type Result<T> = std::result::Result<T, AnomaError>;

impl AnomaError {
    pub fn validation(msg: impl Into<String>) -> Self {
        Self::Validation(msg.into())
    }

    pub fn concurrent(msg: impl Into<String>) -> Self {
        Self::ConcurrentModification(msg.into())
    }
}
