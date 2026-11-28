// Prevent console window in addition to Slint window in Windows release builds
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod audit;
mod backend;
mod batch;
mod blitter;
mod bookmarks;
mod cache_budget;
mod calibration_store;
mod callbacks;
mod channel_store;
mod channels;
mod cli;
mod clipboard;
mod color;
mod config;
mod dataset_dialog;
mod desktop;
mod distribution;
mod export_dialog;
mod file_ops;
mod file_types;
mod fonts;
mod gpu;
mod history;
mod host_ui;
mod i18n;
mod instance;
mod interaction;
mod launch;
mod logging;
#[cfg(target_os = "macos")]
mod macos_open;
mod measurement_store;
mod model_store;
mod open_address;
mod overlay;
mod pane_ui;
mod paths;
mod plugin_runtime;
mod plugins;
mod probe;
mod processing_text;
mod qc_cli;
mod quantify_panel;
mod recent;
mod render;
mod render_pool;
mod rotation;
mod save_copy;
mod scripting;
mod series_case;
mod session;
mod shortcuts;
mod slide_info;
mod slide_link;
mod stain_target;
mod state;
#[cfg(test)]
mod test_support;
mod theme;
mod tile_loader;
#[cfg(test)]
mod ui_tests;
mod ui_update;
mod update;
mod version;
mod win_console;
mod zoom_display;

use anyhow::Result;
use eov_common::{RenderBackend, TileCache};
use gpu::GpuRenderer;
use parking_lot::RwLock;
use slint::{SharedString, Timer, TimerMode};
use state::{AppState, PaneId};
use std::cell::RefCell;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;

use std::time::Duration;
use tracing::{info, warn};

use backend::select_backend;
use cli::{apply_config_override, maybe_run_cli_command, parse_launch_options};
pub(crate) use pane_ui::{
    PaneRenderCacheEntry, PaneUiModels, clear_cached_pane, insert_pane_ui_state, pane_from_index,
    set_cached_pane_content, set_cached_pane_cpu_result, set_cached_pane_minimap,
    with_gpu_renderer, with_pane_render_cache,
};
use pane_ui::{set_gpu_renderer_handle, with_pane_ui_models, with_pane_view_model};

// Debug macro - set to no-op for release, enable for debugging
#[allow(unused_macros)]
macro_rules! dbg_print {
    ($($arg:tt)*) => {{
        // Uncomment for verbose debugging:
        // eprintln!($($arg)*);
        // let _ = std::io::stderr().flush();
    }};
}

slint::include_modules!();

/// Frame rate for viewport updates.
///
/// Frame pacing: the render loop is a repeating 16 ms Slint timer, not
/// vsync-aligned. Slint 1.19 has no frame callback for applications (its
/// rendering notifier runs inside the window's rendering, too late to
/// change that frame's properties), and winit 0.30 has none on X11 or
/// Windows. Slint presents the window with `AutoVsync`, so frames are never
/// torn, but a display above 60 Hz shows eov's updates at 60 fps. A window
/// the compositor does not present (covered, on another workspace) can
/// block the UI thread in the present: frames about a second apart were
/// seen under GNOME's Xwayland, which delays plugin commands too (a shown
/// window applies a plugin's `set_view` within a frame, ~17 ms). The loop
/// stops altogether while nothing changes and while the window is
/// minimised (see `render::update_and_render`).
const TARGET_FPS: f64 = 60.0;
const FRAME_DURATION_MS: u64 = (1000.0 / TARGET_FPS) as u64;
const APP_XDG_ID: &str = "io.eosin.eov";

/// The warning about an unknown `--language` for standard error: in
/// English, as all command-line output, whatever the interface's language
/// (the window says it in that language, see
/// [`i18n::unknown_language_message`]). The interface's language is named
/// in English.
fn unknown_language_english(value: &str) -> String {
    let tags: Vec<&str> = eov_plugin_api::i18n::LANGUAGES
        .iter()
        .map(|language| language.tag)
        .collect();
    format!(
        "Unknown language '{value}' given with --language: it is not one of eov's languages ({}). The interface is in {}.",
        tags.join(", "),
        eov_plugin_api::i18n::current().english_name
    )
}

/// Refreshes tabs and panes after tabs moved, closed or panes changed; the
/// per-pane caches follow the panes, so nothing goes blank (UI-16).
fn refresh_tab_ui(ui: &AppWindow, state: &AppState) {
    update_tabs(ui, state);
}

fn slider_value_to_zoom(value: f32) -> f64 {
    ui_update::slider_value_to_zoom(value)
}

fn request_render_loop(
    render_timer: &Rc<Timer>,
    ui_weak: &slint::Weak<AppWindow>,
    state: &Arc<RwLock<AppState>>,
    tile_cache: &Arc<TileCache>,
) {
    let should_start = {
        // Taking the write lock while this thread already holds the state
        // lock hangs the window (SH-1, PLG-2). Debug builds give up after a
        // few seconds and say why instead (AUDIT §15.2).
        #[cfg(debug_assertions)]
        let mut state = state
            .try_write_for(std::time::Duration::from_secs(5))
            .expect(
                "the app state stayed locked for 5 s: is it already locked further up this \
                 thread's stack?",
            );
        #[cfg(not(debug_assertions))]
        let mut state = state.write();
        state.request_render();
        if state.render_loop_running {
            false
        } else {
            state.render_loop_running = true;
            true
        }
    };

    if !should_start {
        return;
    }

    let timer_for_callback = Rc::clone(render_timer);
    let ui_weak = ui_weak.clone();
    let state = Arc::clone(state);
    let tile_cache = Arc::clone(tile_cache);
    render_timer.start(
        TimerMode::Repeated,
        Duration::from_millis(FRAME_DURATION_MS),
        move || {
            let Some(ui) = ui_weak.upgrade() else {
                timer_for_callback.stop();
                state.write().render_loop_running = false;
                return;
            };

            if !render::update_and_render(&ui, &state, &tile_cache) {
                timer_for_callback.stop();
                let mut state = state.write();
                state.render_loop_running = false;
            }
        },
    );
}

fn main() -> Result<()> {
    // Before anything can change it: programs eov starts get this
    // environment back (SH-15).
    desktop::remember_launch_environment();
    // Windows GUI build: attach to the terminal for CLI use, or show fatal
    // errors in a message box (SH-2). No-op elsewhere.
    win_console::init();
    let launch_options = parse_launch_options()?;
    apply_config_override(launch_options.config_path.as_ref())?;
    logging::init(launch_options.log_level, launch_options.launches_ui());
    if launch_options.launches_ui() {
        logging::install_panic_hook();
    }
    // The interface language (`--language`, then config.toml, then the
    // system's), before the window's texts are made. Subcommands stay in
    // English: their output is read by scripts and pasted into reports
    // (and `eov batch` runs its plugins in English). An unknown
    // `--language` is reported on standard error and, below, in the window.
    let unknown_language = if launch_options.launches_ui() {
        i18n::init(launch_options.language.as_deref())
    } else {
        None
    };
    if let Some(value) = &unknown_language {
        // In English, as all command-line output.
        eprintln!("eov: {}", unknown_language_english(value));
    }
    let unknown_language = unknown_language.map(|value| i18n::unknown_language_message(&value));

    if maybe_run_cli_command(&launch_options)? {
        return Ok(());
    }

    // Arguments that cannot be used are reported here for the terminal and
    // in the window once it is up (SH-7).
    let open_request = launch_options.open_request();
    for problem in &open_request.problems {
        eprintln!("eov: {problem}");
    }

    // One eov per user and setup (SH-8): hand the request to the running
    // eov, before this one loads plugins, opens a window or a log file.
    // An eov that does not hand over still takes the endpoint for scripts
    // when no other eov holds it.
    let mut instance_server = None;
    let forwards = launch_options.may_forward() && config::load_single_instance();
    let scripting_enabled = config::load_scripting();
    if forwards || scripting_enabled {
        let endpoint = instance::Endpoint::for_setup(
            &config::resolve_config_path()?,
            &launch_options.plugin_dir,
        );
        if forwards {
            match instance::claim(&endpoint, &open_request, instance::Timing::default()) {
                instance::Claim::Forwarded => {
                    info!("Handed the files to the running eov");
                    return Ok(());
                }
                instance::Claim::Primary(server) => instance_server = Some(server),
                instance::Claim::Standalone(reason) => warn!("{reason}"),
            }
        } else {
            match instance::Server::bind(&endpoint) {
                Ok(server) => instance_server = server,
                Err(error) => warn!("Scripts cannot reach this eov: {error}"),
            }
            if instance_server.is_none() {
                info!("Another eov serves scripts for this setup");
            }
        }
    }
    logging::start_session_log();

    info!("Starting EOV WSI Viewer");

    let persisted_backend = config::load_render_backend()?;
    let persisted_filtering = config::load_filtering_mode()?;
    let initial_filtering = launch_options
        .filtering_mode_override
        .or(persisted_filtering);
    let initial_backend = launch_options
        .render_backend_override
        .or(persisted_backend)
        .unwrap_or(RenderBackend::Gpu);

    if launch_options.debug_mode {
        info!("Debug mode enabled - FPS overlay will be shown");
    }

    if !open_request.opens_nothing() {
        info!(
            "Opening {} file(s) in {} pane(s) from the command line",
            open_request.tabs.len() + open_request.panes.iter().map(Vec::len).sum::<usize>(),
            1 + open_request.panes.len()
        );
    }

    // The software renderer draws the window when no GPU can (RND-4).
    let ui_renderer = select_backend(launch_options.window_geometry)
        .inspect_err(backend::report_startup_error)?;
    slint::set_xdg_app_id(APP_XDG_ID)?;

    let mut initial_state = AppState::new();
    initial_state.viewport_lock_enabled = launch_options.viewport_lock_enabled;
    initial_state.pixel_view = config::load_pixel_view();
    let state = Arc::new(RwLock::new(initial_state));
    let tile_cache = Arc::new(TileCache::with_budget(cache_budget::init(
        launch_options.cache_size_bytes,
        launch_options.max_tiles,
    )));
    render_pool::init_global()?;

    info!(
        "Creating application window (DISPLAY={:?}, WAYLAND_DISPLAY={:?})",
        std::env::var("DISPLAY").ok(),
        std::env::var("WAYLAND_DISPLAY").ok()
    );
    let ui = AppWindow::new()
        .map_err(anyhow::Error::from)
        .inspect_err(backend::report_startup_error)?;
    info!("Application window created");
    // Slint selects the bundled translation after the first component.
    i18n::apply_to_window(&ui);
    i18n::setup_callbacks(&ui);
    ui.set_use_native_window_controls(cfg!(target_os = "macos"));
    theme::apply_saved(&ui);

    // Apply CLI window size override. This must happen after AppWindow::new() so it
    // takes priority over the preferred-width/preferred-height set in the .slint file.
    {
        let geom = launch_options.window_geometry;
        if geom.width.is_some() || geom.height.is_some() {
            let current = ui.window().size();
            let scale = ui.window().scale_factor();
            let current_logical = current.to_logical(scale);
            let w = geom.width.unwrap_or(current_logical.width as u32);
            let h = geom.height.unwrap_or(current_logical.height as u32);
            ui.window()
                .set_size(slint::LogicalSize::new(w as f32, h as f32));
        }
    }

    let ui_weak = ui.as_weak();
    let gpu_renderer = Rc::new(RefCell::new(GpuRenderer::new()));
    info!("Installing GPU renderer");
    // Slides can be drawn on the GPU only when the window is drawn with wgpu.
    // Why not: in English for the log, in the interface's language for the
    // window.
    let gpu_unavailable: Option<(String, String)> = match &ui_renderer {
        backend::UiRenderer::Gpu => GpuRenderer::install(&ui, Rc::clone(&gpu_renderer))
            .err()
            .map(|failure| (failure.to_string(), failure.localized())),
        backend::UiRenderer::Software(reason) => Some((reason.to_string(), reason.localized())),
    };
    set_gpu_renderer_handle(Rc::clone(&gpu_renderer));
    info!("GPU renderer installed");

    // Before plugins start: their hotkeys are checked against it.
    shortcuts::install_from_config();
    host_ui::key_help::apply_labels(&ui);
    let render_timer = Rc::new(Timer::default());
    let host = host_ui::init(
        &ui,
        &state,
        &tile_cache,
        &render_timer,
        host_ui::InitOptions {
            plugin_dir: launch_options.plugin_dir.clone(),
            safe_mode: launch_options.safe_mode,
        },
    );
    info!("Plugin host initialized");

    callbacks::setup_callbacks(
        &ui,
        Arc::clone(&state),
        Arc::clone(&tile_cache),
        Rc::clone(&render_timer),
    );
    info!("UI callbacks installed");

    ui.set_debug_mode(launch_options.debug_mode);
    {
        let mut state = state.write();
        state.gpu_backend_available = gpu_unavailable.is_none();
        state.select_render_backend(initial_backend);
        if let Some(filtering) = initial_filtering {
            state.select_filtering_mode(filtering);
        }
        update_render_backend(&ui, &state);
        update_filtering_mode(&ui, &state);
        if let Some((reason, localized_reason)) = &gpu_unavailable {
            tracing::warn!("GPU renderer unavailable: {reason}");
            let message = eov_plugin_api::i18n::tr!(
                "GPU renderer unavailable; slides are drawn by the CPU renderer"
            );
            ui.set_status_text(SharedString::from(message.as_str()));
            host_ui::with_host(|host| {
                host.notify(
                    eov_plugin_api::protocol::NotifyLevel::Warning,
                    &message,
                    Some(localized_reason),
                    None,
                )
            });
        }
    }

    {
        let state = state.read();
        update_recent_files(&ui, &state);
    }

    let problems = open_request.problems.clone();
    if open_request.opens_nothing() {
        // Reopen the last session's slides where they were (AUDIT §14.1);
        // the Home tab otherwise, or when the files given could not be
        // used.
        if !problems.is_empty() || !session::restore(&ui, &state, &tile_cache, &render_timer) {
            {
                let mut state = state.write();
                state.create_home_tab();
            }
            let state = state.read();
            update_tabs(&ui, &state);
            info!("Initialized home tab state");
        }
    } else {
        launch::open(
            &ui,
            &state,
            &tile_cache,
            &render_timer,
            launch::OpenRequest {
                problems: Vec::new(),
                ..open_request
            },
        );
    }

    request_render_loop(&render_timer, &ui_weak, &state, &tile_cache);
    info!("Initial render loop requested");

    info!("Showing application window");
    ui.show()?;
    info!("Application window shown");
    backend::warn_if_position_ignored(&ui, launch_options.window_geometry);
    clipboard::init(&ui);

    host.ready();
    launch::report_problems(&problems);
    if let Some(message) = &unknown_language {
        host.notify(
            eov_plugin_api::protocol::NotifyLevel::Warning,
            &eov_plugin_api::i18n::tr!("Unknown language"),
            Some(message),
            None,
        );
    }

    // Files handed over by eovs started from now on open here, and scripts'
    // calls are answered (the listener only queues them; the event loop
    // handles them).
    if let Some(server) = instance_server.as_mut() {
        server.serve(
            instance::Timing::default(),
            instance::Handlers {
                open: Arc::new(|request, answer| {
                    let _ = slint::invoke_from_event_loop(move || {
                        let _ = answer.send(launch::open_handed_over(request));
                    });
                }),
                script: Some(scripting::handler(
                    scripting_enabled,
                    Arc::clone(&host.shared),
                )),
            },
        );
    }
    // Slides opened from the Finder and eov:// links arrive as Apple
    // events, also while the event loop starts (SH-8).
    #[cfg(target_os = "macos")]
    macos_open::install();

    info!("Entering Slint UI event loop");

    // Save the session now and then, so a crash loses little.
    let session_timer = Timer::default();
    {
        let state = Arc::clone(&state);
        session_timer.start(TimerMode::Repeated, Duration::from_secs(60), move || {
            session::save(&state.read());
        });
    }

    let ran = ui.run();
    // The Wayland clipboard uses the window's connection, which closes
    // after `main`.
    clipboard::shutdown();
    ran?;

    // Copies still being written are cancelled, so no partial file is left.
    save_copy::shutdown();
    // A new eov may take over while this one finishes.
    drop(instance_server);
    info!("Application shutting down");
    session::save(&state.read());
    host.shutdown();
    Ok(())
}

pub(crate) fn prepare_launch_panes(
    ui: &AppWindow,
    state: &Arc<RwLock<AppState>>,
    pane_count: usize,
) {
    if pane_count <= 1 {
        return;
    }

    let mut inserted_panes = Vec::new();
    {
        let mut state = state.write();
        while state.panes.len() < pane_count {
            let next_index = state.panes.len();
            let source_pane = PaneId(next_index.saturating_sub(1));
            let Some(new_pane) = state.insert_pane(next_index) else {
                tracing::warn!(
                    "{}; the other panes' slides open as tabs",
                    crate::state::MAX_PANES_MESSAGE
                );
                break;
            };
            inserted_panes.push((state.pane_uid(new_pane), state.pane_uid(source_pane)));
        }
        state.set_focused_pane(PaneId::PRIMARY);
    }

    for (new_pane, source_pane) in inserted_panes {
        insert_pane_ui_state(new_pane, source_pane);
    }

    let state = state.read();
    ui.set_split_enabled(state.split_enabled);
    ui.set_focused_pane(state.focused_pane.as_index());
    update_tabs(ui, &state);
}

pub(crate) fn open_file(
    ui: &AppWindow,
    state: &Arc<RwLock<AppState>>,
    tile_cache: &Arc<TileCache>,
    render_timer: &Rc<Timer>,
    path: PathBuf,
) {
    open_file_with_mode(
        ui,
        state,
        tile_cache,
        render_timer,
        path,
        file_ops::OpenFileMode::ReuseExistingTab,
    );
}

/// Opens one slide of a launch (see [`file_ops::Placement`]).
pub(crate) fn open_file_placed(
    ui: &AppWindow,
    state: &Arc<RwLock<AppState>>,
    tile_cache: &Arc<TileCache>,
    render_timer: &Rc<Timer>,
    path: PathBuf,
    placement: file_ops::Placement,
) {
    open_file_in(
        ui,
        state,
        tile_cache,
        render_timer,
        path,
        file_ops::OpenFileMode::ReuseExistingTab,
        Some(placement),
    );
}

fn open_file_with_mode(
    ui: &AppWindow,
    state: &Arc<RwLock<AppState>>,
    tile_cache: &Arc<TileCache>,
    render_timer: &Rc<Timer>,
    path: PathBuf,
    mode: file_ops::OpenFileMode,
) {
    open_file_in(ui, state, tile_cache, render_timer, path, mode, None);
}

fn open_file_in(
    ui: &AppWindow,
    state: &Arc<RwLock<AppState>>,
    tile_cache: &Arc<TileCache>,
    render_timer: &Rc<Timer>,
    path: PathBuf,
    mode: file_ops::OpenFileMode,
    placement: Option<file_ops::Placement>,
) {
    let pane_count = state.read().panes.len().max(1);
    with_pane_render_cache(pane_count, |pane_render_cache| {
        with_pane_ui_models(pane_count, |pane_ui_models| {
            with_pane_view_model(|pane_view_model| {
                file_ops::open_file(
                    ui,
                    state,
                    tile_cache,
                    render_timer,
                    path,
                    mode,
                    placement,
                    file_ops::OpenFileUiContext {
                        pane_render_cache,
                        pane_ui_models,
                        pane_view_model,
                    },
                );
            });
        });
    });
}

pub(crate) fn update_tabs(ui: &AppWindow, state: &AppState) {
    let pane_count = state.panes.len().max(1);
    with_pane_render_cache(pane_count, |pane_render_cache| {
        with_pane_ui_models(pane_count, |pane_ui_models| {
            with_pane_view_model(|pane_view_model| {
                ui_update::update_tabs(
                    ui,
                    state,
                    pane_render_cache,
                    pane_ui_models,
                    pane_view_model,
                );
            });
        });
    });
}

fn update_recent_files(ui: &AppWindow, state: &AppState) {
    ui_update::update_recent_files(ui, state)
}

fn build_recent_menu_items(state: &AppState) -> Vec<ContextMenuItem> {
    ui_update::build_recent_menu_items(state)
}

fn update_render_backend(ui: &AppWindow, state: &AppState) {
    ui_update::update_render_backend(ui, state)
}

fn update_filtering_mode(ui: &AppWindow, state: &AppState) {
    ui_update::update_filtering_mode(ui, state)
}

/// Makes again the texts made in Rust that the window keeps showing, after
/// the interface changed language ([`i18n::switch_to`]).
pub(crate) fn refresh_translated_texts(ui: &AppWindow) {
    host_ui::key_help::apply_labels(ui);
    host_ui::with_host(|host| {
        ui_update::refresh_translated_texts(ui, host);
        let state = host.state.read();
        update_tabs(ui, &state);
        update_recent_files(ui, &state);
        update_render_backend(ui, &state);
        update_filtering_mode(ui, &state);
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An unknown `--language` is reported on standard error in English,
    /// whatever the interface's language, and without the marks that keep
    /// text in order in right-to-left languages.
    #[test]
    fn the_unknown_language_warning_on_standard_error_is_english() {
        use eov_plugin_api::i18n;
        struct English;
        impl Drop for English {
            fn drop(&mut self) {
                i18n::set_catalog(i18n::source(), None);
            }
        }
        let _english = English;
        for tag in ["de", "fa"] {
            let language = i18n::by_tag(tag).unwrap();
            let messages: [(Option<&str>, &str, &[&str]); 1] = [(
                None,
                "Unknown language '{value}' given with --language: it is not one of eov's languages ({languages}). The interface is in {current}.",
                &["Unbekannte Sprache „{value}“ ({languages}): {current}."],
            )];
            i18n::set_catalog(
                language,
                Some(i18n::Catalog::from_messages(language, "", messages).unwrap()),
            );
            let warning = unknown_language_english("xx");
            assert!(
                warning.starts_with("Unknown language 'xx' given with --language: it is not one of eov's languages (en, "),
                "{warning}"
            );
            assert!(
                warning.ends_with(&format!(
                    "). The interface is in {}.",
                    language.english_name
                )),
                "{warning}"
            );
            assert!(!warning.contains(['\u{2068}', '\u{2069}']), "{warning}");
            // The window says it in the interface's language.
            assert!(crate::i18n::unknown_language_message("xx").starts_with("Unbekannte Sprache"));
        }
    }
}
