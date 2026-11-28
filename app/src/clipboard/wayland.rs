//! The clipboard of a Wayland session, set on the connection eov's windows
//! use (SH-10).
//!
//! A compositor gives the clipboard only to the client whose window has
//! keyboard focus, so eov cannot set it from a connection of its own, and
//! the data-control protocol that arboard can use instead is not offered by
//! GNOME. Like Slint's text clipboard (smithay-clipboard), this worker runs
//! its own event queue on winit's connection: it follows the seats' input
//! serials and focus, offers text as UTF-8 and images as PNG through
//! `wl_data_device`, and serves the data whenever a program pastes.

use std::ffi::c_void;
use std::io::{ErrorKind, Write};
use std::os::fd::{AsRawFd, RawFd};
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, mpsc};
use std::thread::JoinHandle;
use std::time::Duration;

use smithay_client_toolkit::data_device_manager::data_device::{DataDevice, DataDeviceHandler};
use smithay_client_toolkit::data_device_manager::data_offer::{DataOfferHandler, DragOffer};
use smithay_client_toolkit::data_device_manager::data_source::{
    CopyPasteSource, DataSourceHandler,
};
use smithay_client_toolkit::data_device_manager::{DataDeviceManagerState, WritePipe};
use smithay_client_toolkit::reexports::calloop::{EventLoop, LoopHandle, PostAction, channel};
use smithay_client_toolkit::reexports::calloop_wayland_source::WaylandSource;
use smithay_client_toolkit::reexports::client::globals::registry_queue_init;
use smithay_client_toolkit::reexports::client::protocol::wl_callback::{self, WlCallback};
use smithay_client_toolkit::reexports::client::protocol::wl_data_device::WlDataDevice;
use smithay_client_toolkit::reexports::client::protocol::wl_data_device_manager::DndAction;
use smithay_client_toolkit::reexports::client::protocol::wl_data_source::WlDataSource;
use smithay_client_toolkit::reexports::client::protocol::wl_display::WlDisplay;
use smithay_client_toolkit::reexports::client::protocol::wl_keyboard::{self, WlKeyboard};
use smithay_client_toolkit::reexports::client::protocol::wl_pointer::{self, WlPointer};
use smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface;
use smithay_client_toolkit::reexports::client::protocol::wl_touch::{self, WlTouch};
use smithay_client_toolkit::reexports::client::{Connection, Dispatch, Proxy, QueueHandle};
use smithay_client_toolkit::registry::{ProvidesRegistryState, RegistryState};
use smithay_client_toolkit::seat::{Capability, SeatHandler, SeatState};
use smithay_client_toolkit::{
    delegate_data_device, delegate_registry, delegate_seat, registry_handlers,
};
use tracing::{debug, warn};
use wayland_backend::client::{Backend, ObjectId};

use super::{Content, PaneClipboardImage};

/// Text is offered as most programs ask for it (as Slint's text clipboard
/// offers it).
const TEXT_MIME_TYPES: &[&str] = &["text/plain;charset=utf-8", "UTF8_STRING", "text/plain"];
const IMAGE_MIME_TYPES: &[&str] = &["image/png"];

/// How long `start` waits for the worker to read the compositor's globals.
const START_TIMEOUT: Duration = Duration::from_secs(5);

/// Runs with the outcome of a copy, on the worker thread (or on the caller's
/// when the worker has stopped). The content comes back when the compositor
/// did not take it, so that another clipboard can be tried.
pub(super) type Finished = Box<dyn FnOnce(Result<(), Content>) + Send>;

/// The worker that holds eov's Wayland clipboard.
pub(super) struct WaylandClipboard {
    commands: channel::Sender<Command>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

enum Command {
    Copy(Request),
    Exit,
}

impl WaylandClipboard {
    /// Starts the worker on the connection of `display`, once it has found
    /// the compositor's data device manager.
    ///
    /// # Safety
    ///
    /// `display` must be the connected `wl_display` of eov's windows, and it
    /// must stay connected until [`WaylandClipboard::stop`] has returned.
    pub(super) unsafe fn start(display: NonNull<c_void>) -> Result<Self, String> {
        // SAFETY: the caller keeps the display connected while the worker
        // runs; a foreign display is not disconnected when it is dropped.
        let backend = unsafe { Backend::from_foreign_display(display.as_ptr().cast()) };
        let connection = Connection::from_backend(backend);
        let (commands, receiver) = channel::channel();
        let (started, start_result) = mpsc::channel();
        let worker = std::thread::Builder::new()
            .name("clipboard-wayland".to_string())
            .spawn(move || run(connection, receiver, started))
            .map_err(|err| format!("cannot start its thread: {err}"))?;
        let clipboard = Self {
            commands,
            worker: Mutex::new(Some(worker)),
        };
        match start_result.recv_timeout(START_TIMEOUT) {
            Ok(Ok(())) => Ok(clipboard),
            Ok(Err(err)) => {
                clipboard.stop();
                Err(err)
            }
            Err(_) => {
                // The thread quits once it gets to the command.
                let _ = clipboard.commands.send(Command::Exit);
                Err("the compositor did not answer".to_string())
            }
        }
    }

    /// Puts `content` on the clipboard; `finished` is told whether the
    /// compositor took it.
    pub(super) fn copy(&self, content: Content, finished: Finished) {
        // A request the worker can no longer take answers when dropped.
        let _ = self
            .commands
            .send(Command::Copy(Request::new(content, finished)));
    }

    /// Stops the worker; it no longer uses the connection once this returns.
    pub(super) fn stop(&self) {
        let _ = self.commands.send(Command::Exit);
        let worker = self.worker.lock().ok().and_then(|mut worker| worker.take());
        if let Some(worker) = worker {
            let _ = worker.join();
        }
    }
}

/// A copy waiting for the compositor. Unless it is answered or abandoned,
/// it hands its content back when dropped (the worker stopped).
struct Request {
    content: Option<Content>,
    finished: Option<Finished>,
}

impl Request {
    fn new(content: Content, finished: Finished) -> Self {
        Self {
            content: Some(content),
            finished: Some(finished),
        }
    }

    fn content(&self) -> Option<&Content> {
        self.content.as_ref()
    }

    /// Tells the copier whether the compositor took the copy.
    fn answer(mut self, taken: bool) {
        if let (Some(content), Some(finished)) = (self.content.take(), self.finished.take()) {
            finished(if taken { Ok(()) } else { Err(content) });
        }
    }

    /// Drops the request without an answer: eov is closing.
    fn abandon(mut self) {
        self.finished = None;
    }
}

impl Drop for Request {
    fn drop(&mut self) {
        if let (Some(content), Some(finished)) = (self.content.take(), self.finished.take()) {
            finished(Err(content));
        }
    }
}

/// What eov offers on the clipboard through one data source.
struct Offer {
    source: CopyPasteSource,
    id: ObjectId,
    mime_types: &'static [&'static str],
    data: Arc<[u8]>,
}

/// One seat: its input devices, its data device, and the latest input
/// serial, which a selection is set with.
struct Seat {
    id: ObjectId,
    keyboard: Option<WlKeyboard>,
    pointer: Option<WlPointer>,
    touch: Option<WlTouch>,
    data_device: Option<DataDevice>,
    /// The keyboard focus is in one of eov's windows.
    focused: bool,
    serial: Option<u32>,
    /// When the seat last had input, on the worker's input clock.
    last_input: u64,
}

impl Seat {
    fn new(id: ObjectId) -> Self {
        Self {
            id,
            keyboard: None,
            pointer: None,
            touch: None,
            data_device: None,
            focused: false,
            serial: None,
            last_input: 0,
        }
    }
}

impl Drop for Seat {
    fn drop(&mut self) {
        release_keyboard(self.keyboard.take());
        release_pointer(self.pointer.take());
        release_touch(self.touch.take());
    }
}

fn release_keyboard(keyboard: Option<WlKeyboard>) {
    if let Some(keyboard) = keyboard.filter(|keyboard| keyboard.version() >= 3) {
        keyboard.release();
    }
}

fn release_pointer(pointer: Option<WlPointer>) {
    if let Some(pointer) = pointer.filter(|pointer| pointer.version() >= 3) {
        pointer.release();
    }
}

fn release_touch(touch: Option<WlTouch>) {
    if let Some(touch) = touch.filter(|touch| touch.version() >= 3) {
        touch.release();
    }
}

struct Worker {
    registry: RegistryState,
    seat_state: SeatState,
    data_device_manager: DataDeviceManagerState,
    display: WlDisplay,
    queue: QueueHandle<Worker>,
    loop_handle: LoopHandle<'static, Worker>,
    /// The seats, usually one.
    seats: Vec<Seat>,
    /// Counts input events, to tell which seat had input last.
    input_clock: u64,
    /// Data sources not yet cancelled, oldest first.
    offers: Vec<Offer>,
    /// Copies whose selection the compositor has not yet answered, by data
    /// source.
    pending: Vec<(ObjectId, Request)>,
    exit: bool,
}

fn run(
    connection: Connection,
    commands: channel::Channel<Command>,
    started: mpsc::Sender<Result<(), String>>,
) {
    let set_up = EventLoop::<Worker>::try_new()
        .map_err(|err| format!("cannot create its event loop: {err}"))
        .and_then(|event_loop| {
            let worker = Worker::start(&connection, commands, &event_loop)?;
            Ok((event_loop, worker))
        });
    let (mut event_loop, mut worker) = match set_up {
        Ok(set_up) => set_up,
        Err(err) => {
            let _ = started.send(Err(err));
            return;
        }
    };
    let _ = started.send(Ok(()));
    drop(started);

    while !worker.exit {
        if let Err(err) = event_loop.dispatch(None, &mut worker) {
            warn!("The Wayland clipboard stopped: {err}");
            break;
        }
    }
    if worker.exit {
        for (_, request) in worker.pending.drain(..) {
            request.abandon();
        }
    }
    // Destroys eov's data sources and devices before the thread ends.
    drop(worker);
    let _ = connection.flush();
}

impl Worker {
    /// Binds the compositor's globals and the seats' devices, then watches
    /// the connection and `commands` from `event_loop`.
    fn start(
        connection: &Connection,
        commands: channel::Channel<Command>,
        event_loop: &EventLoop<'static, Worker>,
    ) -> Result<Self, String> {
        let (globals, mut queue) = registry_queue_init::<Worker>(connection)
            .map_err(|err| format!("cannot read the compositor's globals: {err}"))?;
        let qh = queue.handle();
        let data_device_manager = DataDeviceManagerState::bind(&globals, &qh)
            .map_err(|err| format!("the compositor offers no data device manager: {err}"))?;
        let seat_state = SeatState::new(&globals, &qh);
        let seats = seat_state
            .seats()
            .map(|seat| Seat::new(seat.id()))
            .collect();
        let mut worker = Self {
            registry: RegistryState::new(&globals),
            seat_state,
            data_device_manager,
            display: connection.display(),
            queue: qh,
            loop_handle: event_loop.handle(),
            seats,
            input_clock: 0,
            offers: Vec::new(),
            pending: Vec::new(),
            exit: false,
        };
        // The seats answer with their keyboards, through which the selection
        // is set, so that a copy right away finds them.
        queue
            .roundtrip(&mut worker)
            .map_err(|err| format!("cannot set up the seats: {err}"))?;
        event_loop
            .handle()
            .insert_source(commands, |event, _, worker: &mut Worker| match event {
                channel::Event::Msg(Command::Copy(request)) => worker.copy(request),
                channel::Event::Msg(Command::Exit) | channel::Event::Closed => {
                    worker.exit = true;
                }
            })
            .map_err(|err| format!("cannot watch its commands: {err}"))?;
        WaylandSource::new(connection.clone(), queue)
            .insert(event_loop.handle())
            .map_err(|err| format!("cannot watch its connection: {err}"))?;
        Ok(worker)
    }

    /// Offers the request's content as the selection, then asks the
    /// compositor for a reply: a data source it refuses (eov has no keyboard
    /// focus) is cancelled before the reply arrives.
    fn copy(&mut self, request: Request) {
        let Some((device, serial, focused)) = self.selection_device() else {
            debug!("No Wayland seat has a keyboard to set the selection with");
            request.answer(false);
            return;
        };
        let offered = match request.content() {
            Some(Content::Text(text)) => Ok((TEXT_MIME_TYPES, text.as_bytes().to_vec())),
            Some(Content::Image(image)) => encode_png(image).map(|png| (IMAGE_MIME_TYPES, png)),
            None => return,
        };
        let (mime_types, data) = match offered {
            Ok(offered) => offered,
            Err(err) => {
                warn!("Cannot encode the image for the clipboard: {err}");
                request.answer(false);
                return;
            }
        };
        let source = self
            .data_device_manager
            .create_copy_paste_source(&self.queue, mime_types.iter().copied());
        source.set_selection(device, serial);
        debug!("Setting the Wayland selection (serial {serial}, keyboard focus in eov: {focused})");
        let id = source.inner().id();
        self.display.sync(&self.queue, id.clone());
        self.offers.push(Offer {
            source,
            id: id.clone(),
            mime_types,
            data: Arc::from(data),
        });
        self.pending.push((id, request));
    }

    /// The data device and serial to set the selection with, and whether
    /// the keyboard focus is in eov: those of the seat whose keyboard focus
    /// is in eov, or else of the seat with the latest input. Compositors
    /// that check the serial want a recent one; GNOME and KDE check the
    /// focus instead.
    fn selection_device(&self) -> Option<(&DataDevice, u32, bool)> {
        self.seats
            .iter()
            .filter_map(|seat| seat.data_device.as_ref().map(|device| (device, seat)))
            .max_by_key(|(_, seat)| (seat.focused, seat.last_input))
            .map(|(device, seat)| (device, seat.serial.unwrap_or(0), seat.focused))
    }

    /// The compositor has handled the selection of `source`: it took it
    /// unless it cancelled the source.
    fn settle(&mut self, source: &ObjectId) {
        let Some(index) = self.pending.iter().position(|(id, _)| id == source) else {
            return;
        };
        let (_, request) = self.pending.remove(index);
        let position = self.offers.iter().position(|offer| offer.id == *source);
        if let Some(position) = position {
            // Older offers are no longer the selection.
            self.offers.drain(..position);
        }
        request.answer(position.is_some());
    }

    fn seat(&mut self, id: &ObjectId) -> Option<&mut Seat> {
        self.seats.iter_mut().find(|seat| seat.id == *id)
    }

    fn input(&mut self, seat: &ObjectId, serial: u32, focused: Option<bool>) {
        self.input_clock += 1;
        let now = self.input_clock;
        if let Some(seat) = self.seat(seat) {
            seat.serial = Some(serial);
            seat.last_input = now;
            if let Some(focused) = focused {
                seat.focused = focused;
            }
        }
    }

    /// Writes the offered data to a program that pastes, as fast as it
    /// reads.
    fn send(&self, pipe: WritePipe, data: Arc<[u8]>) {
        if let Err(err) = set_nonblocking(pipe.as_raw_fd()) {
            warn!("Cannot hand over the clipboard: {err}");
            return;
        }
        let mut written = 0;
        let inserted = self.loop_handle.insert_source(pipe, move |(), file, _| {
            let mut file: &std::fs::File = file;
            while written < data.len() {
                match file.write(&data[written..]) {
                    Ok(0) => return PostAction::Remove,
                    Ok(count) => written += count,
                    Err(err) if err.kind() == ErrorKind::Interrupted => {}
                    Err(err) if err.kind() == ErrorKind::WouldBlock => {
                        return PostAction::Continue;
                    }
                    // The program stopped reading (the viewer ignores
                    // SIGPIPE, see cli.rs).
                    Err(_) => return PostAction::Remove,
                }
            }
            PostAction::Remove
        });
        if let Err(err) = inserted {
            warn!("Cannot hand over the clipboard: {err}");
        }
    }
}

/// The image as PNG, the format images are pasted in.
fn encode_png(image: &PaneClipboardImage) -> Result<Vec<u8>, image::ImageError> {
    use image::ImageEncoder;
    use image::codecs::png::{CompressionType, FilterType, PngEncoder};

    let mut png = Vec::new();
    PngEncoder::new_with_quality(&mut png, CompressionType::Fast, FilterType::Adaptive)
        .write_image(
            &image.pixels,
            image.width as u32,
            image.height as u32,
            image::ExtendedColorType::Rgba8,
        )?;
    Ok(png)
}

fn set_nonblocking(fd: RawFd) -> std::io::Result<()> {
    // SAFETY: fcntl only reads and sets the flags of an open descriptor.
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    if flags < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: as above.
    if unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) } < 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

impl SeatHandler for Worker {
    fn seat_state(&mut self) -> &mut SeatState {
        &mut self.seat_state
    }

    fn new_seat(&mut self, _: &Connection, _: &QueueHandle<Self>, seat: WlSeat) {
        if self.seat(&seat.id()).is_none() {
            self.seats.push(Seat::new(seat.id()));
        }
    }

    fn new_capability(
        &mut self,
        conn: &Connection,
        qh: &QueueHandle<Self>,
        seat: WlSeat,
        capability: Capability,
    ) {
        let id = seat.id();
        self.new_seat(conn, qh, seat.clone());
        let data_device_manager = &self.data_device_manager;
        let Some(slot) = self.seats.iter_mut().find(|slot| slot.id == id) else {
            return;
        };
        match capability {
            Capability::Keyboard => {
                if slot.keyboard.is_none() {
                    slot.keyboard = Some(seat.get_keyboard(qh, id));
                }
                // The selection follows the keyboard focus.
                if slot.data_device.is_none() {
                    slot.data_device = Some(data_device_manager.get_data_device(qh, &seat));
                }
            }
            Capability::Pointer if slot.pointer.is_none() => {
                slot.pointer = Some(seat.get_pointer(qh, id));
            }
            Capability::Touch if slot.touch.is_none() => {
                slot.touch = Some(seat.get_touch(qh, id));
            }
            _ => {}
        }
    }

    fn remove_capability(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        seat: WlSeat,
        capability: Capability,
    ) {
        let Some(slot) = self.seat(&seat.id()) else {
            return;
        };
        match capability {
            Capability::Keyboard => {
                slot.data_device = None;
                slot.focused = false;
                release_keyboard(slot.keyboard.take());
            }
            Capability::Pointer => release_pointer(slot.pointer.take()),
            Capability::Touch => release_touch(slot.touch.take()),
            _ => {}
        }
    }

    fn remove_seat(&mut self, _: &Connection, _: &QueueHandle<Self>, seat: WlSeat) {
        let id = seat.id();
        self.seats.retain(|seat| seat.id != id);
    }
}

impl Dispatch<WlKeyboard, ObjectId> for Worker {
    fn event(
        worker: &mut Self,
        _: &WlKeyboard,
        event: wl_keyboard::Event,
        seat: &ObjectId,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            wl_keyboard::Event::Enter { serial, .. } => worker.input(seat, serial, Some(true)),
            wl_keyboard::Event::Leave { serial, .. } => worker.input(seat, serial, Some(false)),
            wl_keyboard::Event::Key { serial, .. }
            | wl_keyboard::Event::Modifiers { serial, .. } => {
                worker.input(seat, serial, None);
            }
            _ => {}
        }
    }
}

impl Dispatch<WlPointer, ObjectId> for Worker {
    fn event(
        worker: &mut Self,
        _: &WlPointer,
        event: wl_pointer::Event,
        seat: &ObjectId,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wl_pointer::Event::Enter { serial, .. } | wl_pointer::Event::Button { serial, .. } =
            event
        {
            worker.input(seat, serial, None);
        }
    }
}

impl Dispatch<WlTouch, ObjectId> for Worker {
    fn event(
        worker: &mut Self,
        _: &WlTouch,
        event: wl_touch::Event,
        seat: &ObjectId,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wl_touch::Event::Down { serial, .. } | wl_touch::Event::Up { serial, .. } = event {
            worker.input(seat, serial, None);
        }
    }
}

impl Dispatch<WlCallback, ObjectId> for Worker {
    fn event(
        worker: &mut Self,
        _: &WlCallback,
        event: wl_callback::Event,
        source: &ObjectId,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wl_callback::Event::Done { .. } = event {
            worker.settle(source);
        }
    }
}

impl DataSourceHandler for Worker {
    fn accept_mime(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &WlDataSource,
        _: Option<String>,
    ) {
    }

    fn send_request(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        source: &WlDataSource,
        mime: String,
        pipe: WritePipe,
    ) {
        let offer = self
            .offers
            .iter()
            .find(|offer| offer.source.inner() == source);
        // Anything else is answered with nothing: the pipe closes.
        if let Some(offer) = offer.filter(|offer| offer.mime_types.contains(&mime.as_str())) {
            self.send(pipe, Arc::clone(&offer.data));
        }
    }

    fn cancelled(&mut self, _: &Connection, _: &QueueHandle<Self>, source: &WlDataSource) {
        self.offers.retain(|offer| offer.source.inner() != source);
    }

    fn dnd_dropped(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &WlDataSource) {}

    fn dnd_finished(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &WlDataSource) {}

    fn action(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &WlDataSource, _: DndAction) {}
}

// eov only offers data: what others offer, and drags over its windows, are
// ignored here.
impl DataDeviceHandler for Worker {
    fn enter(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &WlDataDevice,
        _: f64,
        _: f64,
        _: &WlSurface,
    ) {
    }

    fn leave(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &WlDataDevice) {}

    fn motion(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &WlDataDevice, _: f64, _: f64) {}

    fn selection(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &WlDataDevice) {}

    fn drop_performed(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &WlDataDevice) {}
}

impl DataOfferHandler for Worker {
    fn source_actions(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &mut DragOffer,
        _: DndAction,
    ) {
    }

    fn selected_action(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &mut DragOffer,
        _: DndAction,
    ) {
    }
}

impl ProvidesRegistryState for Worker {
    fn registry(&mut self) -> &mut RegistryState {
        &mut self.registry
    }

    registry_handlers![SeatState];
}

delegate_registry!(Worker);
delegate_seat!(Worker);
delegate_data_device!(Worker);

#[cfg(test)]
mod tests {
    use super::*;

    fn image() -> PaneClipboardImage {
        PaneClipboardImage {
            width: 3,
            height: 2,
            pixels: (0..24).map(|value| (value * 10) as u8).collect(),
        }
    }

    #[test]
    fn images_are_offered_as_png() {
        let image = image();
        let png = encode_png(&image).unwrap();
        let decoded = image::load_from_memory_with_format(&png, image::ImageFormat::Png)
            .unwrap()
            .to_rgba8();
        assert_eq!((decoded.width(), decoded.height()), (3, 2));
        assert_eq!(decoded.into_raw(), image.pixels);
    }

    fn recorder() -> (Finished, mpsc::Receiver<Result<(), Content>>) {
        let (sender, receiver) = mpsc::channel();
        let finished: Finished = Box::new(move |result| {
            let _ = sender.send(result);
        });
        (finished, receiver)
    }

    #[test]
    fn a_taken_copy_is_reported() {
        let (finished, outcome) = recorder();
        Request::new(Content::Text("slide.svs".into()), finished).answer(true);
        assert!(matches!(outcome.try_recv(), Ok(Ok(()))));
    }

    #[test]
    fn a_refused_copy_hands_its_content_back() {
        let (finished, outcome) = recorder();
        Request::new(Content::Image(image()), finished).answer(false);
        match outcome.try_recv() {
            Ok(Err(Content::Image(back))) => assert_eq!(back.pixels, image().pixels),
            _ => panic!("the image did not come back"),
        }
    }

    #[test]
    fn a_dropped_copy_hands_its_content_back() {
        let (finished, outcome) = recorder();
        drop(Request::new(Content::Text("slide.svs".into()), finished));
        assert!(matches!(outcome.try_recv(), Ok(Err(Content::Text(text))) if text == "slide.svs"));
    }

    #[test]
    fn an_abandoned_copy_reports_nothing() {
        let (finished, outcome) = recorder();
        Request::new(Content::Text("slide.svs".into()), finished).abandon();
        assert!(outcome.try_recv().is_err());
    }
}
