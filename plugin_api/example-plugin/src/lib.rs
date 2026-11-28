//! A complete, small eov plugin.
//!
//! It shows the main parts of the plugin API:
//!
//! - a toolbar button that toggles a sidebar surface ([`SurfaceSpec`]),
//! - a point tool whose markers live in an overlay layer and can be undone,
//! - a context-menu item and a HUD button,
//! - a CPU viewport filter,
//! - persisted settings and a background job with progress,
//! - a batch command for headless runs over many slides (`eov batch run
//!   example_plugin:tissue-stats SLIDES --out DIR`),
//! - a slide format: `.excheck` files, whose first line is
//!   `eov-example-checker`, open as an 8192 × 6144 checkerboard slide with
//!   three levels (`[[slide_formats]]` in `plugin.toml`, [`CheckerSlide`]),
//!   and so do `excheck://…` addresses, as slides from an image server
//!   would ([`RemoteCheckerSlide`]),
//! - translations: every text a user reads is written in English and
//!   marked, with [`tr!`] in Rust and `@tr` in the sidebar, for the
//!   catalogs in `translations/` (`[i18n]` in `plugin.toml`); what the
//!   plugin hands to eov is handed over again when the language changes
//!   ([`HostEvent::LanguageChanged`]).
//!
//! Build it with `cargo build --release -p eov-example-plugin` and package
//! `plugin.toml`, `ui/`, the catalogs (`translations/<tag>/LC_MESSAGES/*.po`)
//! and the library into a tar archive named `example_plugin.eop` (see the
//! README).

use eov_plugin_api::i18n;
use eov_plugin_api::prelude::*;
use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

const SIDEBAR_BUTTON: &str = "toggle_sidebar";
const INVERT_BUTTON: &str = "toggle_invert";
const POINT_TOOL: &str = "place_marker";
const FILTER: &str = "invert";
const BATCH_COMMAND: &str = "tissue-stats";
/// Layer ids are unique per plugin across slides, hence one id per file.
fn layer_id(file_id: FileId) -> String {
    format!("markers-{file_id}")
}

const ICON: &str = "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'><circle cx='12' cy='12' r='8' fill='none' stroke='white' stroke-width='2'/></svg>";

// What the plugin hands to eov, with its texts in the language of the
// interface (`tr!`). Built in one place, so that `create` and a change of
// language hand over the same.

fn sidebar_button() -> ToolbarButtonSpec {
    ToolbarButtonSpec {
        button_id: SIDEBAR_BUTTON.into(),
        tooltip: tr!("Example sidebar"),
        icon_svg: ICON.into(),
        ..Default::default()
    }
}

fn marker_tool() -> ToolSpec {
    ToolSpec::new(POINT_TOOL, tr!("Place marker"), ICON, ToolKind::Point)
        .with_hotkey(Hotkey::key("k"))
}

fn invert_button() -> HudButtonSpec {
    HudButtonSpec {
        button_id: INVERT_BUTTON.into(),
        tooltip: tr!("Invert colours"),
        icon_svg: ICON.into(),
        ..Default::default()
    }
}

fn invert_filter(enabled: bool) -> FilterSpec {
    FilterSpec {
        filter_id: FILTER.into(),
        name: tr!("Invert"),
        priority: 0,
        enabled,
    }
}

fn tissue_stats_command() -> BatchCommandSpec {
    BatchCommandSpec {
        command_id: BATCH_COMMAND.into(),
        description: tr!("Tissue fraction and mean tissue colour of each slide"),
        params: vec![BatchParam {
            name: "max_pixels".into(),
            description: tr!("Read the finest level with at most this many pixels"),
            default: json!(4_000_000),
        }],
    }
}

fn marker_layer(file_id: FileId) -> LayerSpec {
    LayerSpec::new(layer_id(file_id), file_id)
        .named(tr!("Markers"))
        .interactive(true)
        .editable(true)
        .with_style(Style {
            stroke: Rgba::rgb(0xFF, 0x9F, 0x1C),
            point_radius: 6.0,
            ..Style::default()
        })
}

#[derive(Default)]
struct State {
    sidebar: Option<Surface>,
    /// Markers per open file, by object id.
    markers: BTreeMap<FileId, BTreeMap<String, Shape>>,
    /// Undo entries: entry id → (file, object id, shape).
    history: BTreeMap<String, (FileId, String, Shape)>,
    active_file: Option<FileInfo>,
}

pub struct ExamplePlugin {
    host: Host,
    state: Mutex<State>,
    invert: AtomicBool,
    next_id: AtomicU64,
}

impl ExamplePlugin {
    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        // A panic elsewhere must not wedge the plugin forever.
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn refresh_sidebar(&self, state: &State) {
        let Some(sidebar) = &state.sidebar else {
            return;
        };
        let count = state
            .active_file
            .as_ref()
            .and_then(|file| state.markers.get(&file.file_id))
            .map_or(0, BTreeMap::len);
        let mut properties = Map::new();
        properties.insert("marker-count".into(), json!(count));
        // Data only: the sidebar says "No slide" itself (`@tr`).
        properties.insert(
            "active-file".into(),
            json!(
                state
                    .active_file
                    .as_ref()
                    .map_or(String::new(), |f| f.filename.clone())
            ),
        );
        properties.insert(
            "invert-enabled".into(),
            json!(self.invert.load(Ordering::Relaxed)),
        );
        let _ = sidebar.set_many(properties);
    }

    fn toggle_sidebar(&self) -> Result<(), String> {
        let mut state = self.state();
        if let Some(sidebar) = state.sidebar.take()
            && sidebar.is_open()
        {
            sidebar.close().map_err(String::from)?;
            self.host
                .set_toolbar_button_active(SIDEBAR_BUTTON, false)
                .map_err(String::from)?;
            return Ok(());
        }
        let surface = self
            .host
            .open_surface(
                SurfaceSpec::new(
                    SurfaceKind::Sidebar,
                    "ui/example-sidebar.slint",
                    "ExampleSidebar",
                )
                .with_size(260.0, None),
            )
            .map_err(String::from)?;
        state.sidebar = Some(surface);
        self.refresh_sidebar(&state);
        self.host
            .set_toolbar_button_active(SIDEBAR_BUTTON, true)
            .map_err(String::from)
    }

    fn set_invert(&self, enabled: bool) -> Result<(), String> {
        self.invert.store(enabled, Ordering::Relaxed);
        self.host
            .set_filter_enabled(FILTER, enabled)
            .map_err(String::from)?;
        let _ = self.host.update_hud_button(ButtonUpdate {
            button_id: INVERT_BUTTON.into(),
            active: Some(enabled),
            ..Default::default()
        });
        self.host
            .set_setting("invert", &enabled)
            .map_err(String::from)?;
        self.refresh_sidebar(&self.state());
        Ok(())
    }

    fn ensure_layer(&self, file_id: FileId) -> Result<Layer, String> {
        self.host
            .create_layer(marker_layer(file_id))
            .map_err(String::from)
    }

    fn redraw_layer(&self, state: &State, file_id: FileId) -> Result<(), String> {
        // `{}` takes the value. Values written left to right in every
        // language (identifiers, file names) are isolated, so that they
        // keep their order in right-to-left ones.
        let objects = state
            .markers
            .get(&file_id)
            .into_iter()
            .flatten()
            .map(|(id, shape)| {
                let tooltip = tr!("Marker {}", i18n::isolate(id));
                OverlayObject::new(id.clone(), shape.clone()).with_tooltip(tooltip)
            })
            .collect();
        self.host
            .layer(layer_id(file_id))
            .replace_all(objects)
            .map_err(String::from)
    }

    fn add_marker(&self, file_id: FileId, x: f64, y: f64) -> Result<(), String> {
        let id = format!("m{}", self.next_id.fetch_add(1, Ordering::Relaxed));
        let shape = Shape::Point { x, y };
        let mut state = self.state();
        state
            .markers
            .entry(file_id)
            .or_default()
            .insert(id.clone(), shape.clone());
        let entry_id = format!("add-{id}");
        state.history.insert(entry_id.clone(), (file_id, id, shape));
        self.redraw_layer(&state, file_id)?;
        self.refresh_sidebar(&state);
        self.host
            .push_undo(entry_id, Some(file_id), tr!("Add marker"))
            .map_err(String::from)
    }

    /// Undoes (`present = false`) or redoes an "add marker" entry.
    fn apply_history(&self, entry_id: &str, present: bool) -> Result<(), String> {
        let mut state = self.state();
        let Some((file_id, id, shape)) = state.history.get(entry_id).cloned() else {
            return Ok(());
        };
        let markers = state.markers.entry(file_id).or_default();
        if present {
            markers.insert(id, shape);
        } else {
            markers.remove(&id);
        }
        self.redraw_layer(&state, file_id)?;
        self.refresh_sidebar(&state);
        Ok(())
    }

    fn run_job(&self) -> Result<(), String> {
        let job = self
            .host
            .start_job(tr!("Counting to ten"), true)
            .map_err(String::from)?;
        std::thread::spawn(move || {
            let total = 10;
            for step in 1..=total {
                std::thread::sleep(Duration::from_millis(100));
                // Translators: the progress of the background job, e.g. "3 of 10"
                let message = tr!("{step} of {total}", step, total);
                job.update(Some(step as f32 / total as f32), Some(&message));
            }
            job.finish(None);
        });
        Ok(())
    }

    /// The user chose another language. `tr!` answers in it already, and
    /// the sidebar's `@tr` texts have changed by themselves; what the
    /// plugin handed to eov keeps its language until it is handed over
    /// again.
    fn language_changed(&self) -> Result<(), String> {
        let host = &self.host;
        host.update_toolbar_button(ButtonUpdate {
            button_id: SIDEBAR_BUTTON.into(),
            tooltip: Some(sidebar_button().tooltip),
            ..Default::default()
        })
        .map_err(String::from)?;
        host.update_hud_button(ButtonUpdate {
            button_id: INVERT_BUTTON.into(),
            tooltip: Some(invert_button().tooltip),
            ..Default::default()
        })
        .map_err(String::from)?;
        // Registered again under the same id, the tool, the filter (with
        // its state) and the batch command are replaced.
        host.register_tool(marker_tool()).map_err(String::from)?;
        host.register_filter(invert_filter(self.invert.load(Ordering::Relaxed)))
            .map_err(String::from)?;
        host.register_batch_command(tissue_stats_command())
            .map_err(String::from)?;
        // The layers' names, and the markers' tooltips.
        let state = self.state();
        for &file_id in state.markers.keys() {
            host.layer(layer_id(file_id))
                .update(LayerUpdate {
                    name: Some(marker_layer(file_id).name),
                    ..Default::default()
                })
                .map_err(String::from)?;
            self.redraw_layer(&state, file_id)?;
        }
        Ok(())
    }
}

/// Reads the finest level of `file` with at most `max_pixels` pixels and
/// measures its tissue: pixels with some colour that are neither glass nor
/// near-black.
fn tissue_stats(
    host: &Host,
    run_id: &str,
    file: &FileInfo,
    max_pixels: u64,
) -> Result<Value, String> {
    let level = file
        .levels
        .iter()
        .find(|level| level.width * level.height <= max_pixels)
        .or(file.levels.last())
        .ok_or("the slide has no levels")?;
    let (width, height) = (level.width as u32, level.height as u32);
    const CHUNK: u32 = 2048;
    let chunks = width.div_ceil(CHUNK) * height.div_ceil(CHUNK);
    let (mut tissue, mut total, mut sum) = (0u64, 0u64, [0u64; 3]);
    let mut done = 0;
    for y0 in (0..height).step_by(CHUNK as usize) {
        for x0 in (0..width).step_by(CHUNK as usize) {
            let image = host
                .read_region(RegionRequest {
                    file_id: file.file_id,
                    level: level.level,
                    x: (f64::from(x0) * level.downsample) as i64,
                    y: (f64::from(y0) * level.downsample) as i64,
                    width: CHUNK.min(width - x0),
                    height: CHUNK.min(height - y0),
                    background: 0xFFFF_FFFF,
                })
                .map_err(|error| error.to_string())?;
            for px in image.data.as_chunks::<4>().0 {
                total += 1;
                let (max, min) = (px[0].max(px[1]).max(px[2]), px[0].min(px[1]).min(px[2]));
                if max >= 40 && u32::from(max - min) * 255 >= 18 * u32::from(max) {
                    tissue += 1;
                    for c in 0..3 {
                        sum[c] += u64::from(px[c]);
                    }
                }
            }
            done += 1;
            let _ = host.batch_progress(run_id, Some(done as f32 / chunks as f32), None);
        }
    }
    let mean = |c: usize| {
        if tissue == 0 {
            0.0
        } else {
            sum[c] as f64 / tissue as f64
        }
    };
    Ok(json!({
        "level": level.level,
        "downsample": level.downsample,
        "pixels": total,
        "tissue_fraction": if total == 0 { 0.0 } else { tissue as f64 / total as f64 },
        "mean_tissue_rgb": [mean(0), mean(1), mean(2)],
    }))
}

/// The first line of an `.excheck` file.
pub const CHECKER_HEADER: &str = "eov-example-checker";

/// A slide of the example format: 256-pixel squares (at full resolution)
/// in two colours, on three levels.
pub struct CheckerSlide;

impl CheckerSlide {
    const WIDTH: u64 = 8192;
    const HEIGHT: u64 = 6144;
    const SQUARE: u64 = 256;
    const DARK: [u8; 4] = [150, 60, 120, 255];
    const LIGHT: [u8; 4] = [240, 220, 235, 255];

    /// The colour at level-0 pixel (`x`, `y`).
    pub fn color(x: u64, y: u64) -> [u8; 4] {
        if (x / Self::SQUARE + y / Self::SQUARE).is_multiple_of(2) {
            Self::DARK
        } else {
            Self::LIGHT
        }
    }
}

impl SlideReader for CheckerSlide {
    fn info(&self) -> SlideInfo {
        SlideInfo {
            levels: (0..3)
                .map(|level| SlideLevel {
                    width: Self::WIDTH >> (2 * level),
                    height: Self::HEIGHT >> (2 * level),
                    downsample: Some(f64::from(1u32 << (2 * level))),
                    tile_width: Some(256),
                    tile_height: Some(256),
                })
                .collect(),
            vendor: Some("example-checker".into()),
            mpp_x: Some(0.5),
            mpp_y: Some(0.5),
            objective_power: Some(20.0),
            ..Default::default()
        }
    }

    fn read_region(&self, region: &SlideRegion, out: &mut [u8]) -> Result<(), String> {
        let downsample = 1u64 << (2 * region.level);
        for (row, line) in out.chunks_exact_mut(region.width as usize * 4).enumerate() {
            let y = (region.y + row as u64) * downsample;
            for (col, px) in line.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let x = (region.x + col as u64) * downsample;
                *px = Self::color(x, y);
            }
        }
        Ok(())
    }
}

/// A checkerboard opened from an `excheck://host/name` address, as a slide
/// on an image server would be: there is no file, so the slide names
/// itself with [`SlideInfo::identity`], the key eov keeps its annotations
/// and results under.
pub struct RemoteCheckerSlide {
    identity: String,
}

impl SlideReader for RemoteCheckerSlide {
    fn info(&self) -> SlideInfo {
        SlideInfo {
            identity: Some(self.identity.clone()),
            ..CheckerSlide.info()
        }
    }

    fn read_region(&self, region: &SlideRegion, out: &mut [u8]) -> Result<(), String> {
        CheckerSlide.read_region(region, out)
    }
}

impl Plugin for ExamplePlugin {
    /// Opens `.excheck` files that start with [`CHECKER_HEADER`], and
    /// `excheck://host/name` addresses. Why a slide does not open is said
    /// in English, as eov's own readers say it: eov writes it to its log,
    /// returns it to scripts, and shows it to the user inside its own,
    /// translated message.
    fn open_slide(&self, request: &SlideOpenRequest) -> Result<Box<dyn SlideReader>, String> {
        use std::io::Read;
        if request.is_uri {
            // A real plugin would ask its server here. The id must stay the
            // same for the same image, whichever address reached it.
            let name = request
                .location
                .split_once("://")
                .map(|(_, rest)| rest.trim_end_matches('/'))
                .filter(|rest| !rest.is_empty())
                .ok_or_else(|| format!("{} names no board", request.location))?;
            return Ok(Box::new(RemoteCheckerSlide {
                identity: format!("example-checker:{name}"),
            }));
        }
        let mut start = Vec::with_capacity(CHECKER_HEADER.len());
        std::fs::File::open(&request.location)
            .and_then(|file| {
                file.take(CHECKER_HEADER.len() as u64)
                    .read_to_end(&mut start)
            })
            .map_err(|error| error.to_string())?;
        if start != CHECKER_HEADER.as_bytes() {
            return Err(format!(
                "not an example checkerboard (it must start with {CHECKER_HEADER})"
            ));
        }
        Ok(Box::new(CheckerSlide))
    }

    /// eov has loaded the plugin's catalog for the language of the
    /// interface before this: `tr!` answers in it from the start.
    fn create(host: Host, init: PluginInit) -> Result<Self, String> {
        host.add_toolbar_button(sidebar_button())
            .map_err(String::from)?;
        host.register_tool(marker_tool()).map_err(String::from)?;
        host.add_hud_button(invert_button()).map_err(String::from)?;
        let invert = init
            .settings
            .get("invert")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        host.register_filter(invert_filter(invert))
            .map_err(String::from)?;
        host.register_batch_command(tissue_stats_command())
            .map_err(String::from)?;
        Ok(Self {
            host,
            state: Mutex::new(State::default()),
            invert: AtomicBool::new(invert),
            next_id: AtomicU64::new(1),
        })
    }

    fn on_event(&self, event: HostEvent) -> Result<(), String> {
        match event {
            HostEvent::Ready { restore_sidebar } => {
                if restore_sidebar {
                    self.toggle_sidebar()?;
                }
            }
            HostEvent::FileOpened { file } => {
                self.ensure_layer(file.file_id)?;
                let mut state = self.state();
                state.markers.entry(file.file_id).or_default();
                self.redraw_layer(&state, file.file_id)?;
            }
            HostEvent::FileClosed { file_id } => {
                let mut state = self.state();
                state.markers.remove(&file_id);
                state.history.retain(|_, (file, _, _)| *file != file_id);
            }
            HostEvent::ActiveChanged { file_id, .. } => {
                let snapshot = self.host.snapshot().map_err(String::from)?;
                let mut state = self.state();
                state.active_file = file_id.and_then(|id| snapshot.file(id).cloned());
                self.refresh_sidebar(&state);
            }
            HostEvent::ToolbarButtonClicked { button_id } if button_id == SIDEBAR_BUTTON => {
                self.toggle_sidebar()?;
            }
            HostEvent::HudButtonClicked { button_id, .. } if button_id == INVERT_BUTTON => {
                let enabled = !self.invert.load(Ordering::Relaxed);
                self.set_invert(enabled)?;
            }
            HostEvent::FilterToggled { filter_id, enabled } if filter_id == FILTER => {
                self.set_invert(enabled)?;
            }
            HostEvent::ShapeDrawn {
                tool_id,
                file_id,
                shape: Shape::Point { x, y },
                ..
            } if tool_id == POINT_TOOL => {
                self.add_marker(file_id, x, y)?;
            }
            HostEvent::ContextMenuItemSelected { item_id, context } if item_id == "add_marker" => {
                self.add_marker(context.view.file_id, context.image_x, context.image_y)?;
            }
            HostEvent::ObjectEdited { object, shape } => {
                let mut state = self.state();
                for (file_id, markers) in state.markers.iter_mut() {
                    if object.layer_id == layer_id(*file_id) {
                        markers.insert(object.object_id.clone(), shape.clone());
                    }
                }
            }
            HostEvent::ObjectsDeleteRequested { objects } => {
                let mut state = self.state();
                let Some(file_id) = state.active_file.as_ref().map(|f| f.file_id) else {
                    return Ok(());
                };
                if let Some(markers) = state.markers.get_mut(&file_id) {
                    for object in objects.iter().filter(|o| o.layer_id == layer_id(file_id)) {
                        markers.remove(&object.object_id);
                    }
                }
                self.redraw_layer(&state, file_id)?;
                self.refresh_sidebar(&state);
            }
            HostEvent::Undo { entry_id } => self.apply_history(&entry_id, false)?,
            HostEvent::Redo { entry_id } => self.apply_history(&entry_id, true)?,
            HostEvent::SurfaceClosed { surface_id } => {
                let mut state = self.state();
                if state.sidebar.as_ref().is_some_and(|s| s.id() == surface_id) {
                    state.sidebar = None;
                    let _ = self.host.set_toolbar_button_active(SIDEBAR_BUTTON, false);
                }
            }
            HostEvent::LanguageChanged { .. } => self.language_changed()?,
            HostEvent::BatchRun {
                run_id,
                command_id,
                file,
                output_dir,
                params,
            } if command_id == BATCH_COMMAND => {
                // The analysis runs on a thread of its own; the host waits
                // for `finish_batch`. Its messages go to the terminal and
                // into `batch.json`, which stay in English.
                let host = self.host.clone();
                std::thread::spawn(move || {
                    let max_pixels = params
                        .get("max_pixels")
                        .and_then(Value::as_u64)
                        .unwrap_or(4_000_000);
                    let result = match tissue_stats(&host, &run_id, &file, max_pixels) {
                        Ok(stats) => {
                            let path = std::path::Path::new(&output_dir).join("tissue.json");
                            match std::fs::write(&path, stats.to_string()) {
                                Ok(()) => BatchFinishArgs {
                                    run_id,
                                    ok: true,
                                    outputs: vec!["tissue.json".into()],
                                    summary: stats,
                                    ..Default::default()
                                },
                                Err(error) => BatchFinishArgs {
                                    run_id,
                                    ok: false,
                                    message: Some(format!("could not write tissue.json: {error}")),
                                    ..Default::default()
                                },
                            }
                        }
                        Err(error) => BatchFinishArgs {
                            run_id,
                            ok: false,
                            message: Some(error),
                            ..Default::default()
                        },
                    };
                    let _ = host.finish_batch(result);
                });
            }
            _ => {}
        }
        Ok(())
    }

    fn context_menu(&self, _context: &MenuContext) -> Vec<MenuItem> {
        vec![MenuItem {
            item_id: "add_marker".into(),
            label: tr!("Add marker here"),
            ..Default::default()
        }]
    }

    fn ui_callback(&self, _surface_id: &str, name: &str, args: &[Value]) -> Result<Value, String> {
        match name {
            "clear-markers" => {
                let mut state = self.state();
                if let Some(file_id) = state.active_file.as_ref().map(|f| f.file_id) {
                    state.markers.remove(&file_id);
                    self.redraw_layer(&state, file_id)?;
                    self.host.clear_undo(Some(file_id)).map_err(String::from)?;
                }
                self.refresh_sidebar(&state);
                Ok(Value::Null)
            }
            "toggle-invert" => {
                let enabled = args.first().and_then(Value::as_bool).unwrap_or(false);
                self.set_invert(enabled)?;
                Ok(Value::Null)
            }
            "start-job" => {
                self.run_job()?;
                Ok(Value::Null)
            }
            "describe" => {
                // A text with a number: `{n}` is the count, and each
                // language has its own forms (English: one, many).
                let state = self.state();
                let total: usize = state.markers.values().map(BTreeMap::len).sum();
                // Translators: the answer to the sidebar's Describe button
                Ok(json!(tr!(
                    "{n} marker on the open slides" | "{n} markers on the open slides" % total
                )))
            }
            _ => Ok(Value::Null),
        }
    }

    fn apply_filter(&self, filter_id: &str, frame: &mut Frame<'_>) -> Result<(), String> {
        if filter_id == FILTER {
            for row in frame.rows_mut() {
                for px in row.as_chunks_mut::<4>().0 {
                    px[0] = 255 - px[0];
                    px[1] = 255 - px[1];
                    px[2] = 255 - px[2];
                }
            }
        }
        Ok(())
    }
}

eov_plugin_api::export_plugin!(ExamplePlugin);

/// The plugin's root module, for hosts that link it in-process (tests).
pub fn module() -> eov_plugin_api::abi::PluginModuleRef {
    eov_plugin_api::sdk::root_module::<ExamplePlugin>()
}

/// `tr!` speaks one language in the whole library, and creating a plugin
/// sets it (from `PluginInit::language`): tests that create plugins take
/// turns with the one that checks the translations.
#[cfg(test)]
fn language_lock() -> std::sync::MutexGuard<'static, ()> {
    static LANGUAGE: Mutex<()> = Mutex::new(());
    LANGUAGE.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;
    use eov_plugin_api::testing::{MockHost, TestHarness, test_init};
    use std::path::Path;

    fn harness() -> TestHarness<ExamplePlugin> {
        let host = MockHost::new();
        host.state().snapshot.files.push(FileInfo {
            file_id: 1,
            filename: "slide.svs".into(),
            ..Default::default()
        });
        let _language = language_lock();
        TestHarness::with_host(host, test_init("example_plugin")).unwrap()
    }

    #[test]
    fn registers_its_contributions() {
        let h = harness();
        let state = h.state();
        assert!(state.toolbar_buttons.contains_key(SIDEBAR_BUTTON));
        assert!(state.tools.contains_key(POINT_TOOL));
        assert!(state.hud_buttons.contains_key(INVERT_BUTTON));
        assert!(!state.filters[FILTER].enabled);
    }

    #[test]
    fn markers_are_drawn_and_undone() {
        let h = harness();
        h.send(HostEvent::FileOpened {
            file: FileInfo {
                file_id: 1,
                ..Default::default()
            },
        })
        .unwrap();
        h.send(HostEvent::ActiveChanged {
            pane: Some(1),
            file_id: Some(1),
        })
        .unwrap();
        h.send(HostEvent::ShapeDrawn {
            tool_id: POINT_TOOL.into(),
            pane: 1,
            file_id: 1,
            shape: Shape::Point { x: 5.0, y: 6.0 },
            modifiers: Modifiers::default(),
        })
        .unwrap();
        let layer = layer_id(1);
        assert_eq!(h.state().objects(&layer).len(), 1);
        let entry = h.state().undo[0].entry_id.clone();
        h.send(HostEvent::Undo {
            entry_id: entry.clone(),
        })
        .unwrap();
        assert!(h.state().objects(&layer).is_empty());
        h.send(HostEvent::Redo { entry_id: entry }).unwrap();
        assert_eq!(h.state().objects(&layer).len(), 1);
    }

    #[test]
    fn the_sidebar_round_trips_through_callbacks() {
        let h = harness();
        h.send(HostEvent::ToolbarButtonClicked {
            button_id: SIDEBAR_BUTTON.into(),
        })
        .unwrap();
        let surface_id = h.state().surfaces.keys().next().unwrap().clone();
        assert!(h.state().surfaces[&surface_id].open);
        let reply = h.ui_callback(&surface_id, "describe", vec![]).unwrap();
        assert_eq!(reply, json!("0 markers on the open slides"));
        h.ui_callback(&surface_id, "toggle-invert", vec![json!(true)])
            .unwrap();
        assert!(h.state().filters[FILTER].enabled);
        assert_eq!(h.state().settings.get("invert"), Some(&json!(true)));
    }

    #[test]
    fn the_filter_inverts_rgb() {
        let h = harness();
        let mut pixels = vec![0, 10, 255, 255];
        h.apply_filter(FILTER, &mut pixels, 1, 1, FilterView::default())
            .unwrap();
        assert_eq!(pixels, vec![255, 245, 0, 255]);
    }

    /// The plugin's texts are in the language of the interface from the
    /// start, and in the new one after a change. A copy of the plugin gets
    /// a German catalog that translates one text; the others stay English.
    #[test]
    fn texts_follow_the_language_of_the_interface() {
        let root = tempfile::tempdir().unwrap();
        std::fs::copy(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("plugin.toml"),
            root.path().join("plugin.toml"),
        )
        .unwrap();
        let german = i18n::by_tag("de").unwrap();
        let catalog =
            i18n::catalog_path(&root.path().join("translations"), "example_plugin", german);
        std::fs::create_dir_all(catalog.parent().unwrap()).unwrap();
        std::fs::write(
            &catalog,
            i18n::empty_catalog(german, "example_plugin")
                + "\nmsgid \"Example sidebar\"\nmsgstr \"Beispiel-Seitenleiste\"\n",
        )
        .unwrap();
        let init = PluginInit {
            plugin_root: root.path().to_string_lossy().into_owned(),
            language: Some("de".into()),
            ..test_init("example_plugin")
        };
        let _language = language_lock();
        let h = TestHarness::<ExamplePlugin>::with_init(init).unwrap();
        let tooltip = || h.state().toolbar_buttons[SIDEBAR_BUTTON].tooltip.clone();
        assert_eq!(tooltip(), "Beispiel-Seitenleiste");
        assert_eq!(h.state().tools[POINT_TOOL].label, "Place marker");

        // eov switched the plugin's `tr!` to English before the event: the
        // plugin hands its texts over again.
        h.send(HostEvent::LanguageChanged {
            language: "en".into(),
        })
        .unwrap();
        assert_eq!(tooltip(), "Example sidebar");
    }
}

#[cfg(test)]
mod slide_tests {
    use super::*;
    use eov_plugin_api::testing::TestHarness;

    fn request(path: &std::path::Path) -> SlideOpenRequest {
        SlideOpenRequest {
            format_id: "checker".into(),
            location: path.to_string_lossy().into_owned(),
            is_uri: false,
        }
    }

    #[test]
    fn checkerboard_slides_open_through_the_slide_source() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("board.excheck");
        std::fs::write(&path, format!("{CHECKER_HEADER}\n")).unwrap();
        let harness = {
            let _language = language_lock();
            TestHarness::<ExamplePlugin>::new().unwrap()
        };
        let slide = harness.open_slide(&request(&path)).unwrap();
        let info = slide.info().unwrap();
        assert_eq!(info.levels.len(), 3);
        assert_eq!((info.levels[2].width, info.levels[2].height), (512, 384));
        // Level 0 at a square's corner, and level 2 (16 level-0 pixels per
        // pixel) across a square boundary.
        let corner = slide
            .read_region(SlideRegion {
                level: 0,
                x: 255,
                y: 0,
                width: 2,
                height: 1,
            })
            .unwrap();
        assert_eq!(&corner[..4], CheckerSlide::DARK);
        assert_eq!(&corner[4..8], CheckerSlide::LIGHT);
        let coarse = slide
            .read_region(SlideRegion {
                level: 2,
                x: 15,
                y: 0,
                width: 2,
                height: 1,
            })
            .unwrap();
        assert_eq!(&coarse[..4], CheckerSlide::DARK);
        assert_eq!(&coarse[4..8], CheckerSlide::LIGHT);

        // An address opens the same board, named by its identity.
        let remote = harness
            .open_slide(&SlideOpenRequest {
                format_id: "checker".into(),
                location: "excheck://example/board".into(),
                is_uri: true,
            })
            .unwrap();
        let remote_info = remote.info().unwrap();
        assert_eq!(
            remote_info.identity.as_deref(),
            Some("example-checker:example/board")
        );
        assert_eq!(remote_info.levels, info.levels);

        // Other files are refused with the reason, in English as eov's own
        // readers give it (eov logs it and returns it to scripts).
        let other = dir.path().join("other.excheck");
        std::fs::write(&other, "something else").unwrap();
        let error = harness.open_slide(&request(&other)).err().unwrap();
        assert!(
            error.message.ends_with(&format!(
                "not an example checkerboard (it must start with {CHECKER_HEADER})"
            )),
            "{}",
            error.message
        );
    }
}
