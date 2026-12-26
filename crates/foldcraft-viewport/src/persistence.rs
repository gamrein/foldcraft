//! Cross-platform persistence helpers for recent-files history and autosave backup paths.

use std::fs;
use std::path::{Path, PathBuf};

pub(crate) const MAX_RECENT_FILES: usize = 10;

pub(crate) fn normalize_recent_path(path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else if let Ok(cwd) = std::env::current_dir() {
        cwd.join(path)
    } else {
        path.to_path_buf()
    }
}

pub(crate) fn default_recent_files_store_path() -> Option<PathBuf> {
    if cfg!(target_os = "windows") {
        if let Some(appdata) = std::env::var_os("APPDATA") {
            return Some(PathBuf::from(appdata).join("FoldCraft").join("recent_files.txt"));
        }
        return std::env::var_os("USERPROFILE")
            .map(|home| PathBuf::from(home).join(".foldcraft_recent.txt"));
    }
    if cfg!(target_os = "macos") {
        return std::env::var_os("HOME").map(|home| {
            PathBuf::from(home)
                .join("Library")
                .join("Application Support")
                .join("FoldCraft")
                .join("recent_files.txt")
        });
    }
    if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME")
        && !xdg.is_empty()
    {
        return Some(PathBuf::from(xdg).join("foldcraft").join("recent_files.txt"));
    }
    std::env::var_os("HOME").map(|home| {
        PathBuf::from(home)
            .join(".config")
            .join("foldcraft")
            .join("recent_files.txt")
    })
}

pub(crate) fn default_autosave_path() -> Option<PathBuf> {
    default_recent_files_store_path()
        .and_then(|p| p.parent().map(|dir| dir.join("autosave.foldcraft")))
}

pub(crate) fn default_unfold_presets_path() -> Option<PathBuf> {
    default_recent_files_store_path()
        .and_then(|p| p.parent().map(|dir| dir.join("unfold_presets.txt")))
}

pub(crate) fn load_recent_files_from_path(path: &Path) -> Vec<PathBuf> {
    let Ok(content) = fs::read_to_string(path) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let pb = PathBuf::from(trimmed);
        if !out.contains(&pb) {
            out.push(pb);
            if out.len() >= MAX_RECENT_FILES {
                break;
            }
        }
    }
    out
}

pub(crate) fn save_recent_files_to_path(path: &Path, files: &[PathBuf]) -> std::io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let mut content = String::new();
    for file in files.iter().take(MAX_RECENT_FILES) {
        if let Some(s) = file.to_str()
            && !s.contains('\n')
            && !s.contains('\r')
        {
            content.push_str(s);
            content.push('\n');
        }
    }
    fs::write(path, content)
}
