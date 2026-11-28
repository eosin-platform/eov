//! The user configuration file (`~/.eov/config.toml`, `$EOV_CONFIG` or
//! `--config`).
//!
//! The file is read once and edited in place with `toml_edit`, so keys this
//! version does not know (written by a newer eov or by hand) and comments
//! survive saving. Saving re-reads the file first, so changes made by
//! another running eov are kept, and writes atomically. A file that cannot
//! be parsed is set aside as `config.toml.broken` with a warning and eov
//! starts with defaults instead of refusing to start; unknown values of
//! known keys are ignored with a warning (SH-3).

use crate::shortcuts::Problem as ShortcutProblem;
use anyhow::{Context, Result};
use eov_common::{FilteringMode, RenderBackend};
use parking_lot::Mutex;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use toml_edit::{DocumentMut, value};
use tracing::warn;

static CONFIG_PATH_OVERRIDE: OnceLock<PathBuf> = OnceLock::new();

/// The parsed file, cached per path.
struct Loaded {
    path: PathBuf,
    document: DocumentMut,
}

fn loaded() -> &'static Mutex<Option<Loaded>> {
    static LOADED: OnceLock<Mutex<Option<Loaded>>> = OnceLock::new();
    LOADED.get_or_init(|| Mutex::new(None))
}

pub fn set_config_path_override(path: PathBuf) -> Result<()> {
    if let Some(existing) = CONFIG_PATH_OVERRIDE.get() {
        if existing == &path {
            return Ok(());
        }

        anyhow::bail!(
            "config path override already set to {}; cannot replace with {}",
            existing.display(),
            path.display()
        );
    }

    CONFIG_PATH_OVERRIDE
        .set(path)
        .map_err(|_| anyhow::anyhow!("failed to initialize config path override"))
}

pub fn resolve_config_path() -> Result<PathBuf> {
    if let Some(path) = CONFIG_PATH_OVERRIDE.get() {
        return Ok(path.clone());
    }

    Ok(crate::paths::config_file())
}

/// Reads and parses the file. `None` when it is missing; a file that
/// cannot be parsed is moved aside (when `quarantine`) and also gives
/// `None`.
fn read_document(path: &Path, quarantine: bool) -> Option<DocumentMut> {
    let text = match fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return None,
        Err(error) => {
            warn!("Could not read {}: {error}; using defaults", path.display());
            return None;
        }
    };
    match text.parse::<DocumentMut>() {
        Ok(document) => Some(document),
        Err(error) => {
            if quarantine {
                let backup = path.with_extension("toml.broken");
                match fs::rename(path, &backup) {
                    Ok(()) => warn!(
                        "{} is not valid TOML ({error}); it was moved to {} and defaults are used",
                        path.display(),
                        backup.display()
                    ),
                    Err(rename_error) => warn!(
                        "{} is not valid TOML ({error}) and could not be moved aside: \
                         {rename_error}; defaults are used",
                        path.display()
                    ),
                }
            }
            None
        }
    }
}

fn with_document<R>(read: impl FnOnce(&Path, &DocumentMut) -> R) -> Result<R> {
    let path = resolve_config_path()?;
    let mut slot = loaded().lock();
    if slot.as_ref().is_none_or(|loaded| loaded.path != path) {
        let document = read_document(&path, true).unwrap_or_default();
        *slot = Some(Loaded {
            path: path.clone(),
            document,
        });
    }
    let loaded = slot.as_ref().expect("just loaded");
    Ok(read(&loaded.path, &loaded.document))
}

/// Applies `update` to the file as it is on disk now (keeping changes made
/// by other eov instances) and writes it atomically.
fn save(update: impl FnOnce(&mut DocumentMut)) -> Result<()> {
    let path = resolve_config_path()?;
    let mut slot = loaded().lock();
    let mut document = read_document(&path, false)
        .or_else(|| {
            slot.as_ref()
                .filter(|loaded| loaded.path == path)
                .map(|loaded| loaded.document.clone())
        })
        .unwrap_or_default();
    update(&mut document);
    write_atomically(&path, &document.to_string())?;
    *slot = Some(Loaded { path, document });
    Ok(())
}

fn write_atomically(path: &Path, text: &str) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create config directory {}", parent.display()))?;
    }
    let temp = path.with_extension("toml.tmp");
    fs::write(&temp, text)
        .with_context(|| format!("failed to write config file at {}", temp.display()))?;
    fs::rename(&temp, path)
        .with_context(|| format!("failed to replace config file at {}", path.display()))
}

fn string(document: &DocumentMut, key: &str) -> Option<String> {
    document.get(key)?.as_str().map(str::to_string)
}

fn ignore_value(path: &Path, key: &str, found: &str) {
    warn!("Ignoring unknown {key} = {found:?} in {}", path.display());
}

pub fn load_render_backend() -> Result<Option<RenderBackend>> {
    with_document(|path, document| {
        let found = string(document, "render_backend")?;
        match found.to_ascii_lowercase().as_str() {
            "cpu" => Some(RenderBackend::Cpu),
            "gpu" => Some(RenderBackend::Gpu),
            _ => {
                ignore_value(path, "render_backend", &found);
                None
            }
        }
    })
}

pub fn save_render_backend(backend: RenderBackend) -> Result<()> {
    let name = match backend {
        RenderBackend::Cpu => "cpu",
        RenderBackend::Gpu => "gpu",
    };
    save(|document| document["render_backend"] = value(name))
}

/// Parses a filtering mode as written in the file or on the command line
/// (`lanczos` and `lanczos3` are the same).
fn parse_filtering_mode(text: &str) -> Option<FilteringMode> {
    match text.to_ascii_lowercase().as_str() {
        "bilinear" => Some(FilteringMode::Bilinear),
        "trilinear" => Some(FilteringMode::Trilinear),
        "lanczos" | "lanczos3" => Some(FilteringMode::Lanczos3),
        _ => None,
    }
}

pub fn load_filtering_mode() -> Result<Option<FilteringMode>> {
    with_document(|path, document| {
        let found = string(document, "filtering_mode")?;
        let mode = parse_filtering_mode(&found);
        if mode.is_none() {
            ignore_value(path, "filtering_mode", &found);
        }
        mode
    })
}

pub fn save_filtering_mode(mode: FilteringMode) -> Result<()> {
    let name = match mode {
        FilteringMode::Bilinear => "bilinear",
        FilteringMode::Trilinear => "trilinear",
        FilteringMode::Lanczos3 => "lanczos3",
    };
    save(|document| document["filtering_mode"] = value(name))
}

/// Whether panes show the slide's pixels as squares above 100%
/// (`show_pixels`, off by default).
pub fn load_pixel_view() -> bool {
    with_document(|_, document| {
        document
            .get("show_pixels")
            .and_then(|item| item.as_bool())
            .unwrap_or(false)
    })
    .unwrap_or(false)
}

pub fn save_pixel_view(on: bool) -> Result<()> {
    save(|document| document["show_pixels"] = value(on))
}

/// The plugin whose sidebar should be restored at startup.
pub fn load_sidebar_plugin() -> Result<Option<String>> {
    with_document(|_, document| {
        string(document, "sidebar_plugin").or_else(|| {
            // The `[active_sidebar]` table written by eov < 1.0.
            document
                .get("active_sidebar")?
                .get("plugin_id")?
                .as_str()
                .filter(|id| !id.is_empty())
                .map(str::to_string)
        })
    })
}

pub fn save_sidebar_plugin(plugin_id: Option<&str>) -> Result<()> {
    save(|document| {
        match plugin_id {
            Some(id) => document["sidebar_plugin"] = value(id),
            None => {
                document.remove("sidebar_plugin");
            }
        }
        document.remove("active_sidebar");
    })
}

pub fn load_measure_mode() -> Result<Option<String>> {
    with_document(|_, document| string(document, "measure_mode"))
}

pub fn save_measure_mode(mode: &str) -> Result<()> {
    save(|document| document["measure_mode"] = value(mode))
}

/// Whether recently opened files are remembered (`remember_recent_files`,
/// on by default).
pub fn load_remember_recent_files() -> bool {
    with_document(|_, document| {
        document
            .get("remember_recent_files")
            .and_then(|item| item.as_bool())
            .unwrap_or(true)
    })
    .unwrap_or(true)
}

/// Whether a slide's region of interest and measurements are kept for the
/// next time it opens (`remember_measurements`, on by default).
pub fn load_remember_measurements() -> bool {
    with_document(|_, document| {
        document
            .get("remember_measurements")
            .and_then(|item| item.as_bool())
            .unwrap_or(true)
    })
    .unwrap_or(true)
}

/// Whether slide labels (and macro photos, which show them) are hidden in
/// the Slide Information panel (`hide_slide_label`).
pub fn load_hide_slide_label() -> bool {
    with_document(|_, document| {
        document
            .get("hide_slide_label")
            .and_then(|item| item.as_bool())
            .unwrap_or(false)
    })
    .unwrap_or(false)
}

pub fn save_hide_slide_label(hidden: bool) -> Result<()> {
    save(|document| document["hide_slide_label"] = value(hidden))
}

/// Whether the last session is reopened on a start without files
/// (`restore_session`, on by default).
pub fn load_restore_session() -> bool {
    with_document(|_, document| {
        document
            .get("restore_session")
            .and_then(|item| item.as_bool())
            .unwrap_or(true)
    })
    .unwrap_or(true)
}

/// The colour theme (`theme = "dark" | "light" | "high-contrast"`; the dark
/// one when there is none).
pub fn load_theme() -> Option<crate::ThemeKind> {
    with_document(theme_in).ok().flatten()
}

fn theme_in(path: &Path, document: &DocumentMut) -> Option<crate::ThemeKind> {
    let found = string(document, "theme")?;
    let kind = crate::ThemeKind::from_id(&found);
    if kind.is_none() {
        ignore_value(path, "theme", &found);
    }
    kind
}

pub fn save_theme(kind: crate::ThemeKind) -> Result<()> {
    save(|document| document["theme"] = value(kind.id()))
}

/// The language of the interface chosen in the settings (`language`, a tag
/// such as `"de"` or `"pt-BR"`); `None` when it follows the system
/// (`"auto"`, or no key). A value that is no language of eov is ignored
/// with a warning.
pub fn load_language() -> Option<&'static eov_plugin_api::i18n::Language> {
    with_document(language_in).ok().flatten()
}

fn language_in(
    path: &Path,
    document: &DocumentMut,
) -> Option<&'static eov_plugin_api::i18n::Language> {
    let found = string(document, "language")?;
    if found.trim().is_empty() || found.trim().eq_ignore_ascii_case("auto") {
        return None;
    }
    let language = eov_plugin_api::i18n::by_tag(&found);
    if language.is_none() {
        ignore_value(path, "language", &found);
    }
    language
}

/// Keeps the language chosen in the settings; `None` follows the system
/// again.
pub fn save_language(language: Option<&eov_plugin_api::i18n::Language>) -> Result<()> {
    save(|document| match language {
        Some(language) => document["language"] = value(language.tag),
        None => {
            document.remove("language");
        }
    })
}

/// `series_case_pattern`: a regular expression whose first group is a
/// slide's case in the series bar's Case order.
pub fn load_series_case_pattern() -> Option<String> {
    with_document(|_, document| {
        document
            .get("series_case_pattern")
            .and_then(|item| item.as_str())
            .map(str::to_string)
    })
    .ok()
    .flatten()
    .filter(|pattern| !pattern.trim().is_empty())
}

/// The `[shortcuts]` table: action ids with their keys (a key or a list of
/// keys; an empty list leaves the action without one), and entries that
/// are not keys, as problems for the user.
pub fn load_shortcuts() -> (Vec<(String, Vec<String>)>, Vec<ShortcutProblem>) {
    with_document(shortcuts_in).unwrap_or_default()
}

fn shortcuts_in(
    path: &Path,
    document: &DocumentMut,
) -> (Vec<(String, Vec<String>)>, Vec<ShortcutProblem>) {
    let mut bindings = Vec::new();
    let mut problems = Vec::new();
    let Some(item) = document.get("shortcuts") else {
        return (bindings, problems);
    };
    let Some(table) = item.as_table_like() else {
        problems.push(ShortcutProblem::NotATable {
            file: path.to_path_buf(),
        });
        return (bindings, problems);
    };
    for (action, item) in table.iter() {
        let keys = match (item.as_str(), item.as_array()) {
            (Some(key), _) => Some(vec![key.to_string()]),
            (None, Some(array)) => array
                .iter()
                .map(|key| key.as_str().map(str::to_string))
                .collect(),
            _ => None,
        };
        match keys {
            Some(keys) => bindings.push((action.to_string(), keys)),
            None => problems.push(ShortcutProblem::NotKeys {
                action: action.to_string(),
            }),
        }
    }
    (bindings, problems)
}

/// Whether `eov FILES` hands the files to an eov that is running
/// (`single_instance`, on by default; SH-8).
pub fn load_single_instance() -> bool {
    with_document(|_, document| {
        document
            .get("single_instance")
            .and_then(|item| item.as_bool())
            .unwrap_or(true)
    })
    .unwrap_or(true)
}

/// Whether scripts may drive eov through its local endpoint (`scripting`,
/// on by default; see [`crate::scripting`]).
pub fn load_scripting() -> bool {
    with_document(|_, document| {
        document
            .get("scripting")
            .and_then(|item| item.as_bool())
            .unwrap_or(true)
    })
    .unwrap_or(true)
}

/// Servers whose network folders `eov://` links may open on Windows, and
/// whose slide URIs (`omero://server/…`) links and scripts may open
/// (`trusted_link_servers`, none by default; see
/// [`crate::launch::link_path_refusal`]).
pub fn load_trusted_link_servers() -> Vec<String> {
    with_document(|_, document| {
        document
            .get("trusted_link_servers")
            .and_then(|item| item.as_array())
            .map(|servers| {
                servers
                    .iter()
                    .filter_map(|server| server.as_str())
                    .map(|server| server.trim().trim_start_matches('\\').to_string())
                    .filter(|server| !server.is_empty())
                    .collect()
            })
            .unwrap_or_default()
    })
    .unwrap_or_default()
}

pub fn load_scroll_pans() -> Result<bool> {
    with_document(|_, document| {
        document
            .get("scroll_pans")
            .and_then(|item| item.as_bool())
            .unwrap_or(false)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shortcuts_are_read_as_keys_or_lists() {
        let document: DocumentMut = "[shortcuts]\nbookmark-add = \"Ctrl+D\"\nzoom-in = [\"+\", \"=\"]\nslide-info = []\nfit = 3\n"
            .parse()
            .unwrap();
        let (bindings, problems) = shortcuts_in(Path::new("config.toml"), &document);
        assert_eq!(
            bindings,
            vec![
                ("bookmark-add".to_string(), vec!["Ctrl+D".to_string()]),
                (
                    "zoom-in".to_string(),
                    vec!["+".to_string(), "=".to_string()]
                ),
                ("slide-info".to_string(), vec![]),
            ]
        );
        assert_eq!(problems.len(), 1);
    }

    #[test]
    fn edits_keep_unknown_keys_and_comments() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        fs::write(
            &path,
            "# my settings\nfuture_key = 3\nfiltering_mode = \"lanczos\"\n",
        )
        .unwrap();
        let mut document = read_document(&path, true).unwrap();
        assert_eq!(
            string(&document, "filtering_mode")
                .as_deref()
                .and_then(parse_filtering_mode),
            Some(FilteringMode::Lanczos3)
        );
        document["render_backend"] = value("gpu");
        write_atomically(&path, &document.to_string()).unwrap();
        let text = fs::read_to_string(&path).unwrap();
        assert!(text.contains("# my settings"));
        assert!(text.contains("future_key = 3"));
        assert!(text.contains("render_backend = \"gpu\""));
        assert!(!dir.path().join("config.toml.tmp").exists());
    }

    #[test]
    fn broken_files_are_set_aside() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        fs::write(&path, "render_backend = = \"gpu\"").unwrap();
        assert!(read_document(&path, true).is_none());
        assert!(!path.exists());
        assert!(dir.path().join("config.toml.broken").exists());
    }

    #[test]
    fn the_theme_is_read_by_name() {
        let read = |text: &str| theme_in(Path::new("config.toml"), &text.parse().unwrap());
        assert_eq!(read(""), None);
        assert_eq!(read("theme = \"light\""), Some(crate::ThemeKind::Light));
        assert_eq!(
            read("theme = \"high-contrast\""),
            Some(crate::ThemeKind::HighContrast)
        );
        assert_eq!(read("theme = \"neon\""), None);
        assert_eq!(read("theme = 3"), None);
    }

    #[test]
    fn the_language_is_read_by_tag() {
        let read = |text: &str| {
            language_in(Path::new("config.toml"), &text.parse().unwrap()).map(|l| l.tag)
        };
        assert_eq!(read(""), None);
        assert_eq!(read("language = \"auto\""), None);
        assert_eq!(read("language = \"ja\""), Some("ja"));
        assert_eq!(read("language = \"pt_BR\""), Some("pt-BR"));
        assert_eq!(read("language = \"zh-hant\""), Some("zh-Hant"));
        assert_eq!(read("language = \"klingon\""), None);
        assert_eq!(read("language = 3"), None);
    }

    #[test]
    fn the_language_is_saved_and_cleared_in_place() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        fs::write(&path, "# mine\ntheme = \"light\"\n").unwrap();
        let mut document = read_document(&path, true).unwrap();
        document["language"] = value("pt-BR");
        write_atomically(&path, &document.to_string()).unwrap();
        let text = fs::read_to_string(&path).unwrap();
        assert!(text.contains("# mine") && text.contains("language = \"pt-BR\""));
        assert_eq!(
            language_in(&path, &read_document(&path, false).unwrap()).map(|l| l.tag),
            Some("pt-BR")
        );
        document.remove("language");
        write_atomically(&path, &document.to_string()).unwrap();
        assert!(!fs::read_to_string(&path).unwrap().contains("language"));
    }

    #[test]
    fn unknown_values_are_not_fatal() {
        assert_eq!(parse_filtering_mode("bicubic"), None);
        assert_eq!(
            parse_filtering_mode("Trilinear"),
            Some(FilteringMode::Trilinear)
        );
    }
}
