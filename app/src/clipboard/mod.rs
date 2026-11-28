//! The system clipboard, served off the UI thread so the UI never waits on
//! it (SH-10).
//!
//! When eov's window runs on Wayland, copies go through the window's own
//! Wayland connection (see `wayland`): compositors give the clipboard only
//! to the client whose window has keyboard focus, and the Flatpak has no X11
//! there. Otherwise, and when the compositor does not take a copy, arboard
//! sets the clipboard (X11, Windows, macOS) on one long-lived worker thread.

#[cfg(target_os = "linux")]
mod wayland;

use crate::gpu::SurfaceSlot;
use crate::pane_ui::{with_gpu_renderer, with_pane_render_cache};
use crate::state::PaneId;
use eov_common::{RgbaImageData, crop_transparent_edges};
use std::borrow::Cow;
use std::sync::OnceLock;
use std::sync::mpsc;
use std::thread;
use tracing::warn;

pub(crate) type PaneClipboardImage = RgbaImageData;

/// What a copy puts on the clipboard.
enum Content {
    Text(String),
    Image(PaneClipboardImage),
}

/// Runs with whether a copy succeeded, on the thread that finished it.
type Finished = Box<dyn FnOnce(bool) + Send>;

/// A copy for the arboard worker.
struct ArboardCopy {
    content: Content,
    finished: Finished,
}

static ARBOARD_WORKER: OnceLock<mpsc::Sender<ArboardCopy>> = OnceLock::new();

/// The Wayland clipboard, once the window shows on Wayland (see [`init`]).
#[cfg(target_os = "linux")]
static WAYLAND: OnceLock<wayland::WaylandClipboard> = OnceLock::new();

/// Copies text to the clipboard (off the UI thread).
pub(crate) fn copy_text(text: String) {
    copy(
        Content::Text(text),
        Box::new(|copied| {
            if !copied {
                warn!("Failed to copy text to clipboard");
            }
        }),
    );
}

/// Copies an image to the clipboard without blocking; `done` runs on the UI
/// thread with the outcome.
pub(crate) fn copy_image(image: PaneClipboardImage, done: impl FnOnce(bool) + Send + 'static) {
    let image = crop_transparent_edges(image);
    copy(
        Content::Image(image),
        Box::new(move |copied| {
            let _ = slint::invoke_from_event_loop(move || done(copied));
        }),
    );
}

/// Starts the Wayland clipboard if eov's window shows on Wayland. Called when
/// the window is shown; it starts once winit has created the window.
pub(crate) fn init(ui: &crate::AppWindow) {
    #[cfg(target_os = "linux")]
    {
        use slint::ComponentHandle;
        use slint::winit_030::WinitWindowAccessor;
        let ui = ui.as_weak();
        let started = slint::spawn_local(async move {
            let Some(ui) = ui.upgrade() else {
                return;
            };
            match ui.window().winit_window().await {
                Ok(window) => start_wayland(&window),
                Err(err) => warn!("No window to copy through: {err}"),
            }
        });
        if let Err(err) = started {
            warn!("Cannot set up the Wayland clipboard: {err}");
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = ui;
}

/// Stops the Wayland clipboard before the window's connection closes. Called
/// when the event loop has ended.
pub(crate) fn shutdown() {
    #[cfg(target_os = "linux")]
    if let Some(wayland) = WAYLAND.get() {
        wayland.stop();
    }
}

#[cfg(target_os = "linux")]
fn start_wayland(window: &slint::winit_030::winit::window::Window) {
    use raw_window_handle::{HasDisplayHandle, RawDisplayHandle};

    // On X11, arboard sets the clipboard.
    let Ok(RawDisplayHandle::Wayland(handle)) =
        window.display_handle().map(|handle| handle.as_raw())
    else {
        return;
    };
    let display = handle.display;
    // SAFETY: the display is winit's connection, which stays open as long as
    // the event loop exists; `shutdown` stops the worker when the event loop
    // has ended, before `main` returns.
    match unsafe { wayland::WaylandClipboard::start(display) } {
        Ok(clipboard) => {
            if WAYLAND.set(clipboard).is_ok() {
                tracing::info!("Copying through the window's Wayland connection");
            }
        }
        Err(err) => warn!("Cannot use the Wayland clipboard ({err}); copying through arboard"),
    }
}

/// Puts `content` on the clipboard: through Wayland when eov runs there, and
/// through arboard otherwise, or when the compositor did not take it (it
/// does not while eov's window has no keyboard focus; X11 outside the
/// Flatpak does not ask for focus).
fn copy(content: Content, finished: Finished) {
    #[cfg(target_os = "linux")]
    if let Some(wayland) = WAYLAND.get() {
        wayland.copy(
            content,
            Box::new(move |result| match result {
                Ok(()) => finished(true),
                Err(content) => {
                    tracing::info!("The Wayland compositor did not take the copy; trying arboard");
                    copy_with_arboard(content, finished);
                }
            }),
        );
        return;
    }
    copy_with_arboard(content, finished);
}

fn copy_with_arboard(content: Content, finished: Finished) {
    if let Err(mpsc::SendError(ArboardCopy { finished, .. })) =
        arboard_worker().send(ArboardCopy { content, finished })
    {
        finished(false);
    }
}

/// The pane's frame on screen (with its plugin filters), without overlays.
pub(crate) fn capture_pane_clipboard_image(pane: PaneId) -> Option<PaneClipboardImage> {
    // CPU frames (also filtered GPU frames) are shown from pixel buffers;
    // a GPU surface is read back instead.
    let cached_image = with_pane_render_cache(pane.0 + 1, |cache| {
        let buffer = cache.get(pane.0)?.content.as_ref()?.to_rgba8()?;
        Some(PaneClipboardImage {
            width: buffer.width() as usize,
            height: buffer.height() as usize,
            pixels: buffer.as_bytes().to_vec(),
        })
    });

    if cached_image.is_some() {
        return cached_image;
    }

    with_gpu_renderer(|renderer| renderer.borrow_mut().read_surface_rgba(SurfaceSlot(pane.0)))
        .flatten()
        .map(|(width, height, pixels)| PaneClipboardImage {
            width: width as usize,
            height: height as usize,
            pixels,
        })
}

fn arboard_worker() -> &'static mpsc::Sender<ArboardCopy> {
    ARBOARD_WORKER.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<ArboardCopy>();
        thread::Builder::new()
            .name("clipboard-worker".to_string())
            .spawn(move || arboard_worker_loop(rx))
            .expect("failed to spawn clipboard worker");
        tx
    })
}

fn arboard_worker_loop(rx: mpsc::Receiver<ArboardCopy>) {
    // The clipboard object lives as long as the worker, so it keeps
    // serving what it owns (X11) without waiting per copy.
    let mut clipboard: Option<arboard::Clipboard> = None;
    while let Ok(ArboardCopy { content, finished }) = rx.recv() {
        if clipboard.is_none() {
            clipboard = arboard::Clipboard::new()
                .inspect_err(|err| warn!("Failed to initialize the clipboard: {err}"))
                .ok();
        }
        let copied = clipboard
            .as_mut()
            .is_some_and(|clipboard| set_with_arboard(clipboard, content));
        finished(copied);
    }
}

fn set_with_arboard(clipboard: &mut arboard::Clipboard, content: Content) -> bool {
    let result = match content {
        Content::Text(text) => clipboard.set_text(text),
        Content::Image(image) => clipboard.set_image(arboard::ImageData {
            width: image.width,
            height: image.height,
            bytes: Cow::Owned(image.pixels),
        }),
    };
    if let Err(err) = result {
        warn!("Failed to copy to clipboard: {err}");
        return false;
    }
    true
}
