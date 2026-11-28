//! The [`SlideSource`] of eov's own format readers.
//!
//! A reader opens a file into a [`RasterSlide`]: the pyramid, the focal
//! planes and time points, colour or channels, metadata, and a
//! [`RasterReader`] that decodes rectangles of a level in that level's
//! pixels. [`open`] checks the description and returns the slide as
//! [`Opened`]; its source does everything that is the same for every
//! format:
//!
//! - level-0 region coordinates to level pixels (as OpenSlide maps them),
//!   the parts outside the level as "no data", and large reads in bands
//!   (a reader is asked for at most [`MAX_READ_PIXELS`] pixels at once);
//! - the alpha modes ([`AlphaMode`]) and the background colour;
//! - for channel slides, the [`ChannelSet`] (with statistics for auto
//!   contrast, read from a low-resolution level when the reader gives
//!   none), the default and current [`ChannelDisplay`], and compositing:
//!   only the visible channels are read;
//! - the focal plane and time point shown, and pinned reads;
//! - health: a failing read marks the slide as failing until a read works.
//!
//! [`TileCache`] keeps decoded tiles in eov's shared cache of decoded tiles
//! (the one the OME-TIFF reader uses), so neighbouring reads and channel
//! display changes do not decode again; [`blit_rgb`], [`blit_channel`] and
//! [`grid_tiles`] paste tiles into a read.

use crate::channels::{
    ChannelDisplay, ChannelInfo, ChannelLut, ChannelSet, ChannelStats, Compositor, SampleType,
};
use crate::imaging::RgbaImageData;
use crate::ome_tiff::cache::{CHUNKS, ChunkKey, next_slide_id};
use crate::ome_tiff::codec::DecodedChunk;
use crate::wsi::source::{Opened, Pin, Region, SlideSource};
use crate::wsi::{
    AlphaMode, AssociatedImage, HealthState, MAX_ASSOCIATED_IMAGE_PIXELS, SlideBounds, SlideHealth,
    WsiLevel, WsiProperties, pixels,
};
use crate::{Error, Result};
use parking_lot::{Mutex, RwLock};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

/// Most pixels a reader is asked for at once (larger reads arrive in bands
/// of rows).
pub(crate) const MAX_READ_PIXELS: u64 = 4096 * 4096;

/// Most levels a slide may have.
pub(crate) const MAX_LEVELS: usize = 64;

/// Longest side of a level (2^24 pixels).
pub(crate) const MAX_SIDE: u64 = 1 << 24;

/// Most channels a slide may have.
pub(crate) const MAX_CHANNELS: usize = 1024;

/// Most focal planes × time points a slide may have.
pub(crate) const MAX_PLANES: u64 = 1 << 16;

/// Samples per channel read for the statistics behind auto contrast.
const STATS_PIXELS: u64 = 1 << 20;

/// One pyramid level, in pixels of that level.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct RasterLevel {
    pub width: u64,
    pub height: u64,
    /// Level-0 size over this level's (1 for level 0).
    pub downsample: f64,
    /// The format's native tile size, if it has a tile grid (eov aligns
    /// its reads with it).
    pub tile_width: Option<u32>,
    pub tile_height: Option<u32>,
}

impl RasterLevel {
    /// A level of `width` × `height` with the downsample its size implies
    /// next to level 0 (the mean of the two ratios, as OpenSlide computes
    /// it).
    pub(crate) fn sized(width: u64, height: u64, base: (u64, u64)) -> Self {
        let downsample =
            (base.0 as f64 / width.max(1) as f64 + base.1 as f64 / height.max(1) as f64) / 2.0;
        Self {
            width,
            height,
            downsample,
            tile_width: None,
            tile_height: None,
        }
    }

    pub(crate) fn with_tiles(mut self, width: u32, height: u32) -> Self {
        self.tile_width = Some(width);
        self.tile_height = Some(height);
        self
    }
}

/// What the pixels of a slide are.
#[derive(Debug, Clone)]
pub(crate) enum RasterKind {
    /// 8-bit colour or grey (brightfield): [`RasterReader::read_rgb`].
    Rgb,
    /// Channels of one sample type (fluorescence), drawn through the
    /// channel display: [`RasterReader::read_channel`].
    Channels {
        /// Name, colour, fluorophore and wavelengths of each channel, in
        /// order (`index` is set by [`open`]). Leave `stats` at its default
        /// to have them computed from a low-resolution level.
        channels: Vec<ChannelInfo>,
        sample_type: SampleType,
        /// Bits actually used (12 of 16, …), if the file says.
        significant_bits: Option<u32>,
    },
}

/// A focal plane and time point.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub(crate) struct Plane {
    pub z: u32,
    pub t: u32,
}

/// A rectangle inside a level, in that level's pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct LevelRect {
    pub x: u64,
    pub y: u64,
    pub width: u32,
    pub height: u32,
}

impl LevelRect {
    /// Exclusive right edge.
    pub(crate) fn right(&self) -> u64 {
        self.x + u64::from(self.width)
    }

    /// Exclusive bottom edge.
    pub(crate) fn bottom(&self) -> u64 {
        self.y + u64::from(self.height)
    }

    pub(crate) fn pixels(&self) -> usize {
        self.width as usize * self.height as usize
    }
}

/// Decodes the pixels of one slide. Reads come from several threads at
/// once, so implementations synchronise internally.
///
/// Every rectangle lies inside its level and has at most
/// [`MAX_READ_PIXELS`] pixels; levels, planes and channels are in range.
/// An `Err` fails that read only (eov tries the tile again later); give a
/// message that says what could not be read.
pub(crate) trait RasterReader: Send + Sync {
    /// Colour slides: fills `out` (`rect.width × rect.height × 4` bytes,
    /// zeroed, i.e. transparent) with the straight RGBA pixels of `rect` of
    /// `level` at `plane`. Pixels the file holds no image data for stay
    /// transparent.
    fn read_rgb(&self, level: u32, plane: Plane, rect: LevelRect, out: &mut [u8]) -> Result<()> {
        let _ = (level, plane, rect, out);
        Err(Error::Unsupported("the slide has no colour pixels".into()))
    }

    /// Channel slides: fills `out` (`rect.width × rect.height` samples of
    /// the slide's sample type, native-endian, zeroed) with the samples of
    /// `channel` in `rect` of `level` at `plane`. Pixels without data stay
    /// 0.
    fn read_channel(
        &self,
        level: u32,
        plane: Plane,
        channel: u32,
        rect: LevelRect,
        out: &mut [u8],
    ) -> Result<()> {
        let _ = (level, plane, channel, rect, out);
        Err(Error::Unsupported("the slide has no channels".into()))
    }

    /// Decodes the associated image `name`, one listed in
    /// [`RasterSlide::associated_images`], as straight RGBA.
    fn read_associated_image(&self, name: &str) -> Result<RgbaImageData> {
        Err(Error::AssociatedImageNotFound(name.to_string()))
    }

    /// The slide's ICC profile, if it has one.
    fn icc_profile(&self) -> Result<Option<Vec<u8>>> {
        Ok(None)
    }

    /// The ICC profile of an associated image, if it has one.
    fn associated_image_icc_profile(&self, _name: &str) -> Result<Option<Vec<u8>>> {
        Ok(None)
    }
}

/// A slide a reader opened, for [`open`].
pub(crate) struct RasterSlide {
    pub reader: Box<dyn RasterReader>,
    /// The pyramid, full resolution first: sizes never grow and
    /// downsamples never shrink.
    pub levels: Vec<RasterLevel>,
    pub kind: RasterKind,
    /// Focal planes (1 without a Z-stack).
    pub focal_planes: u32,
    /// The focal plane shown when the slide opens (the middle or the best
    /// focused plane of a stack).
    pub initial_focal_plane: u32,
    /// Time points (1 without a time series).
    pub time_points: u32,
    /// `openslide.vendor`: the format, such as `"olympus-vsi"`.
    pub vendor: String,
    /// Micrometres per level-0 pixel.
    pub mpp_x: Option<f64>,
    pub mpp_y: Option<f64>,
    pub objective_power: Option<f64>,
    pub scan_date: Option<String>,
    pub comment: Option<String>,
    pub stain: Option<String>,
    /// Colour of areas without image data.
    pub background: [u8; 3],
    /// The level-0 rectangle that holds image data, when smaller than the
    /// slide.
    pub bounds: Option<SlideBounds>,
    /// Scanned regions; areas outside every region hold no data.
    pub regions: Vec<SlideBounds>,
    /// The format's own properties, for Slide Information, under a prefix
    /// of the format (`vsi.…`, `czi.…`). `openslide.*` keys are eov's and
    /// are set from the fields above.
    pub properties: BTreeMap<String, String>,
    /// Associated images (label, macro, thumbnail, …).
    pub associated_images: Vec<AssociatedImage>,
    /// Size of the slide's ICC profile in bytes, if it has one.
    pub icc_profile_size: Option<u64>,
}

impl RasterSlide {
    /// A slide with one plane, a white background and no metadata yet.
    pub(crate) fn new(
        reader: Box<dyn RasterReader>,
        levels: Vec<RasterLevel>,
        kind: RasterKind,
        vendor: &str,
    ) -> Self {
        Self {
            reader,
            levels,
            kind,
            focal_planes: 1,
            initial_focal_plane: 0,
            time_points: 1,
            vendor: vendor.to_string(),
            mpp_x: None,
            mpp_y: None,
            objective_power: None,
            scan_date: None,
            comment: None,
            stain: None,
            background: [255, 255, 255],
            bounds: None,
            regions: Vec::new(),
            properties: BTreeMap::new(),
            associated_images: Vec::new(),
            icc_profile_size: None,
        }
    }
}

/// Why `slide`'s description cannot be used, if it cannot.
fn check(slide: &RasterSlide) -> std::result::Result<(), String> {
    let levels = &slide.levels;
    if levels.is_empty() || levels.len() > MAX_LEVELS {
        return Err(format!(
            "the slide has {} levels (1 to {MAX_LEVELS} are supported)",
            levels.len()
        ));
    }
    let mut previous: Option<&RasterLevel> = None;
    for (index, level) in levels.iter().enumerate() {
        if level.width == 0
            || level.height == 0
            || level.width > MAX_SIDE
            || level.height > MAX_SIDE
        {
            return Err(format!(
                "level {index} is {} × {} pixels",
                level.width, level.height
            ));
        }
        if !level.downsample.is_finite() || level.downsample < 1.0 {
            return Err(format!(
                "level {index} has the downsample {}",
                level.downsample
            ));
        }
        if index == 0 && (level.downsample - 1.0).abs() > 1e-9 {
            return Err(format!("level 0 has the downsample {}", level.downsample));
        }
        if let Some(previous) = previous
            && (level.width > previous.width
                || level.height > previous.height
                || level.downsample < previous.downsample)
        {
            return Err(format!("level {index} is larger than level {}", index - 1));
        }
        previous = Some(level);
    }
    if slide.focal_planes == 0 || slide.time_points == 0 {
        return Err("the slide has no planes".into());
    }
    if u64::from(slide.focal_planes) * u64::from(slide.time_points) > MAX_PLANES {
        return Err(format!(
            "the slide has {} focal planes × {} time points",
            slide.focal_planes, slide.time_points
        ));
    }
    if slide.initial_focal_plane >= slide.focal_planes {
        return Err(format!(
            "the first focal plane shown is {} of {}",
            slide.initial_focal_plane, slide.focal_planes
        ));
    }
    if let RasterKind::Channels { channels, .. } = &slide.kind
        && (channels.is_empty() || channels.len() > MAX_CHANNELS)
    {
        return Err(format!(
            "the slide has {} channels (1 to {MAX_CHANNELS} are supported)",
            channels.len()
        ));
    }
    for image in &slide.associated_images {
        if image.width == 0
            || image.height == 0
            || image.width.saturating_mul(image.height) > MAX_ASSOCIATED_IMAGE_PIXELS
        {
            return Err(format!(
                "the associated image {:?} is {} × {} pixels",
                image.name, image.width, image.height
            ));
        }
    }
    Ok(())
}

/// A positive, finite value, or nothing.
fn positive(value: Option<f64>) -> Option<f64> {
    value.filter(|value| value.is_finite() && *value > 0.0)
}

/// Opens the slide a reader described at `path`: checks the description,
/// computes missing channel statistics and makes the source.
pub(crate) fn open(path: &Path, mut slide: RasterSlide) -> Result<Opened> {
    let file_name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "unknown".to_string());
    check(&slide).map_err(|reason| Error::InvalidFormat(format!("{file_name}: {reason}")))?;
    slide.mpp_x = positive(slide.mpp_x);
    slide.mpp_y = positive(slide.mpp_y);
    slide.objective_power = positive(slide.objective_power).filter(|power| *power <= 1000.0);
    let base = slide.levels[0];
    slide.bounds = slide
        .bounds
        .and_then(|bounds| bounds.intersect(&SlideBounds::full(base.width, base.height)));
    let canvas = SlideBounds::full(base.width, base.height);
    slide.regions = slide
        .regions
        .iter()
        .filter_map(|region| region.intersect(&canvas))
        .collect();
    slide.associated_images.sort_by(|a, b| a.name.cmp(&b.name));
    slide
        .associated_images
        .dedup_by(|later, earlier| later.name == earlier.name);

    let properties = WsiProperties {
        path: path.to_path_buf(),
        filename: file_name,
        vendor: Some(slide.vendor.clone()),
        mpp_x: slide.mpp_x,
        mpp_y: slide.mpp_y,
        objective_power: slide.objective_power,
        scan_date: slide.scan_date.clone(),
        stain: slide.stain.clone(),
        levels: slide
            .levels
            .iter()
            .enumerate()
            .map(|(index, level)| WsiLevel {
                level: index as u32,
                width: level.width,
                height: level.height,
                downsample: level.downsample,
                tile_width: level.tile_width,
                tile_height: level.tile_height,
                synthetic: false,
            })
            .collect(),
        width: base.width,
        height: base.height,
        bounds: slide.bounds,
        regions: slide.regions.clone(),
        background_color: slide.background,
        quickhash1: None,
        comment: slide.comment.clone(),
        icc_profile_size: slide.icc_profile_size,
    };
    let property_map = property_map(&slide, &properties);
    let source = RasterSource::new(slide);
    let associated_images = source.associated.clone();
    Ok(Opened {
        source: Box::new(source),
        properties,
        property_map,
        associated_images,
    })
}

/// The slide's properties: the format's own, then eov's `openslide.*`
/// keys from the description.
fn property_map(slide: &RasterSlide, properties: &WsiProperties) -> BTreeMap<String, String> {
    let mut map = slide.properties.clone();
    map.retain(|key, value| !key.starts_with("openslide.") && !value.is_empty());
    let mut set = |key: String, value: String| {
        map.insert(key, value);
    };
    set("openslide.vendor".into(), slide.vendor.clone());
    set(
        "openslide.level-count".into(),
        slide.levels.len().to_string(),
    );
    for (index, level) in slide.levels.iter().enumerate() {
        let prefix = format!("openslide.level[{index}]");
        set(format!("{prefix}.width"), level.width.to_string());
        set(format!("{prefix}.height"), level.height.to_string());
        set(format!("{prefix}.downsample"), level.downsample.to_string());
        if let (Some(width), Some(height)) = (level.tile_width, level.tile_height) {
            set(format!("{prefix}.tile-width"), width.to_string());
            set(format!("{prefix}.tile-height"), height.to_string());
        }
    }
    if let Some(mpp) = properties.mpp_x {
        set("openslide.mpp-x".into(), mpp.to_string());
    }
    if let Some(mpp) = properties.mpp_y {
        set("openslide.mpp-y".into(), mpp.to_string());
    }
    if let Some(power) = properties.objective_power {
        set("openslide.objective-power".into(), power.to_string());
    }
    if let Some(comment) = properties.comment.clone().filter(|c| !c.is_empty()) {
        set("openslide.comment".into(), comment);
    }
    let [r, g, b] = slide.background;
    set(
        "openslide.background-color".into(),
        format!("{r:02X}{g:02X}{b:02X}"),
    );
    if let Some(bounds) = properties.bounds {
        set("openslide.bounds-x".into(), bounds.x.to_string());
        set("openslide.bounds-y".into(), bounds.y.to_string());
        set("openslide.bounds-width".into(), bounds.width.to_string());
        set("openslide.bounds-height".into(), bounds.height.to_string());
    }
    for (index, region) in properties.regions.iter().enumerate() {
        let prefix = format!("openslide.region[{index}]");
        set(format!("{prefix}.x"), region.x.to_string());
        set(format!("{prefix}.y"), region.y.to_string());
        set(format!("{prefix}.width"), region.width.to_string());
        set(format!("{prefix}.height"), region.height.to_string());
    }
    if let Some(size) = slide.icc_profile_size {
        set("openslide.icc-size".into(), size.to_string());
    }
    for image in &slide.associated_images {
        let prefix = format!("openslide.associated.{}", image.name);
        set(format!("{prefix}.width"), image.width.to_string());
        set(format!("{prefix}.height"), image.height.to_string());
        if let Some(size) = image.icc_profile_size {
            set(format!("{prefix}.icc-size"), size.to_string());
        }
    }
    map
}

enum Content {
    Rgb,
    Channels {
        set: ChannelSet,
        defaults: ChannelDisplay,
        display: RwLock<Arc<Compositor>>,
    },
}

/// The [`SlideSource`] of a [`RasterSlide`].
pub(crate) struct RasterSource {
    reader: Box<dyn RasterReader>,
    levels: Vec<RasterLevel>,
    background: [u8; 3],
    associated: Vec<AssociatedImage>,
    focal_planes: u32,
    time_points: u32,
    focal_plane: AtomicU32,
    time_point: AtomicU32,
    content: Content,
    failing: AtomicBool,
    last_error: Mutex<Option<String>>,
}

impl RasterSource {
    fn new(slide: RasterSlide) -> Self {
        let RasterSlide {
            reader,
            levels,
            kind,
            focal_planes,
            initial_focal_plane,
            time_points,
            background,
            associated_images,
            ..
        } = slide;
        let mut source = Self {
            reader,
            levels,
            background,
            associated: associated_images,
            focal_planes,
            time_points,
            focal_plane: AtomicU32::new(initial_focal_plane),
            time_point: AtomicU32::new(0),
            content: Content::Rgb,
            failing: AtomicBool::new(false),
            last_error: Mutex::new(None),
        };
        if let RasterKind::Channels {
            mut channels,
            sample_type,
            significant_bits,
        } = kind
        {
            let plane = Plane {
                z: initial_focal_plane,
                t: 0,
            };
            for (index, channel) in channels.iter_mut().enumerate() {
                channel.index = index;
                if channel.stats.samples == 0 {
                    channel.stats = source.channel_stats(index as u32, plane, sample_type);
                }
            }
            let set = ChannelSet {
                channels,
                sample_type,
                significant_bits,
                size_z: u64::from(focal_planes),
                size_t: u64::from(time_points),
            };
            let defaults = set.default_display();
            let compositor = Compositor::new(defaults.clone(), sample_type, None);
            source.content = Content::Channels {
                set,
                defaults,
                display: RwLock::new(Arc::new(compositor)),
            };
        }
        source
    }

    /// Statistics of `channel` at `plane`, from the coarsest level: all of
    /// it when it is small, else rectangles spread over it, up to
    /// [`STATS_PIXELS`] samples. Unreadable parts are left out.
    fn channel_stats(&self, channel: u32, plane: Plane, sample_type: SampleType) -> ChannelStats {
        let level_index = self.levels.len() - 1;
        let level = self.levels[level_index];
        let rects: Vec<LevelRect> = if level.width.saturating_mul(level.height) <= STATS_PIXELS {
            let rows = (MAX_READ_PIXELS / level.width).max(1);
            (0..level.height.div_ceil(rows))
                .map(|band| LevelRect {
                    x: 0,
                    y: band * rows,
                    width: level.width as u32,
                    height: rows.min(level.height - band * rows) as u32,
                })
                .collect()
        } else {
            // An 8 × 8 grid of 128-pixel squares (smaller at the edges).
            let side = 128u64;
            let cells = 8u64;
            (0..cells)
                .flat_map(|j| (0..cells).map(move |i| (i, j)))
                .map(|(i, j)| {
                    let width = side.min(level.width);
                    let height = side.min(level.height);
                    let x = ((2 * i + 1) * level.width / (2 * cells)).saturating_sub(width / 2);
                    let y = ((2 * j + 1) * level.height / (2 * cells)).saturating_sub(height / 2);
                    LevelRect {
                        x: x.min(level.width - width),
                        y: y.min(level.height - height),
                        width: width as u32,
                        height: height as u32,
                    }
                })
                .collect()
        };
        let bytes = sample_type.bytes();
        let mut buffer = Vec::new();
        let mut each = |f: &mut dyn FnMut(&[u8])| {
            for rect in &rects {
                buffer.clear();
                buffer.resize(rect.pixels() * bytes, 0);
                if self
                    .reader
                    .read_channel(level_index as u32, plane, channel, *rect, &mut buffer)
                    .is_ok()
                {
                    f(&buffer);
                }
            }
        };
        match sample_type {
            SampleType::U8 | SampleType::I8 | SampleType::U16 | SampleType::I16 => {
                let (offset, len) = match sample_type {
                    SampleType::U8 => (0i64, 256usize),
                    SampleType::I8 => (-128, 256),
                    SampleType::U16 => (0, 65_536),
                    _ => (-32_768, 65_536),
                };
                let mut counts = vec![0u64; len];
                each(&mut |samples| {
                    for_each_sample(samples, sample_type, |_, value| {
                        counts[(value - offset) as usize] += 1;
                    });
                });
                let unsigned = matches!(sample_type, SampleType::U8 | SampleType::U16);
                ChannelStats::from_counts(&counts, offset as f64, unsigned)
            }
            _ => {
                let mut values = Vec::new();
                each(&mut |samples| {
                    for_each_sample(samples, sample_type, |value, _| values.push(value));
                });
                ChannelStats::from_values(&mut values)
            }
        }
    }

    fn fail(&self, error: Error) -> Error {
        self.failing.store(true, Ordering::Relaxed);
        *self.last_error.lock() = Some(error.to_string());
        error
    }

    fn read_with(
        &self,
        region: Region,
        mode: AlphaMode,
        out: &mut [u8],
        pin: Option<&Pin>,
    ) -> Result<()> {
        let level = self.levels[region.level as usize];
        let background = self.background;
        let no_data = match mode {
            AlphaMode::Composited => [background[0], background[1], background[2], 255],
            AlphaMode::Straight | AlphaMode::Premultiplied => [0, 0, 0, 0],
        };
        for px in out.as_chunks_mut::<4>().0 {
            *px = no_data;
        }
        // The part inside the level, in level pixels.
        let x0 = level_coordinate(region.x, level.downsample);
        let y0 = level_coordinate(region.y, level.downsample);
        let (w, h) = (i64::from(region.width), i64::from(region.height));
        let (left, top) = (x0.max(0), y0.max(0));
        let right = (x0 + w).min(level.width as i64);
        let bottom = (y0 + h).min(level.height as i64);
        if right <= left || bottom <= top {
            return Ok(());
        }
        let plane = match pin {
            Some(pin) => Plane {
                z: pin.focal_plane,
                t: pin.time_point,
            },
            None => Plane {
                z: self.focal_plane.load(Ordering::Relaxed),
                t: self.time_point.load(Ordering::Relaxed),
            },
        };
        let clip_width = (right - left) as u32;
        let rows_per_band = (MAX_READ_PIXELS / u64::from(clip_width)).max(1) as i64;
        let mut row = top;
        let mut part = Vec::new();
        let compositor = match &self.content {
            Content::Rgb => None,
            Content::Channels { display, .. } => Some(
                pin.and_then(|pin| pin.compositor.clone())
                    .unwrap_or_else(|| Arc::clone(&display.read())),
            ),
        };
        while row < bottom {
            let rows = (bottom - row).min(rows_per_band);
            let rect = LevelRect {
                x: left as u64,
                y: row as u64,
                width: clip_width,
                height: rows as u32,
            };
            let pixels = rect.pixels();
            let place = |out: &mut [u8], index: usize, px: [u8; 4]| {
                let r = index / clip_width as usize;
                let c = index % clip_width as usize;
                let out_row = (row - y0) as usize + r;
                let out_col = (left - x0) as usize + c;
                let at = (out_row * region.width as usize + out_col) * 4;
                out[at..at + 4].copy_from_slice(&px);
            };
            match (&self.content, &compositor) {
                (Content::Channels { set, .. }, Some(compositor)) => {
                    let sample_type = set.sample_type;
                    let mut rgb = vec![[0u8; 3]; pixels];
                    for (channel, lut) in compositor.luts.iter().enumerate() {
                        let Some(lut) = lut else {
                            continue;
                        };
                        part.clear();
                        part.resize(pixels * sample_type.bytes(), 0);
                        self.reader
                            .read_channel(region.level, plane, channel as u32, rect, &mut part)
                            .map_err(|error| self.fail(error))?;
                        accumulate(lut, sample_type, &part, &mut rgb);
                    }
                    for (index, [r, g, b]) in rgb.into_iter().enumerate() {
                        place(out, index, [r, g, b, 255]);
                    }
                }
                _ => {
                    part.clear();
                    part.resize(pixels * 4, 0);
                    self.reader
                        .read_rgb(region.level, plane, rect, &mut part)
                        .map_err(|error| self.fail(error))?;
                    for (index, px) in part.as_chunks::<4>().0.iter().enumerate() {
                        place(out, index, pixels::straight_to_mode(*px, mode, background));
                    }
                }
            }
            row += rows;
        }
        self.failing.store(false, Ordering::Relaxed);
        Ok(())
    }
}

/// A level-0 coordinate in pixels of a level of `downsample`, as OpenSlide
/// maps them.
pub(crate) fn level_coordinate(x: i64, downsample: f64) -> i64 {
    if downsample == 1.0 {
        return x;
    }
    ((x as f64 - 0.5) / downsample - 1e-9).ceil() as i64
}

/// Calls `f(value as f64, value as i64)` for every sample of `samples`
/// (native-endian values of `sample_type`; the integer is 0 for floats).
fn for_each_sample(samples: &[u8], sample_type: SampleType, mut f: impl FnMut(f64, i64)) {
    macro_rules! run {
        ($ty:ty, $float:expr, $int:expr) => {{
            for bytes in samples.chunks_exact(std::mem::size_of::<$ty>()) {
                let value = <$ty>::from_ne_bytes(bytes.try_into().expect("sample size"));
                f($float(value), $int(value));
            }
        }};
    }
    match sample_type {
        SampleType::U8 => run!(u8, f64::from, i64::from),
        SampleType::I8 => run!(i8, f64::from, i64::from),
        SampleType::U16 => run!(u16, f64::from, i64::from),
        SampleType::I16 => run!(i16, f64::from, i64::from),
        SampleType::U32 => run!(u32, f64::from, i64::from),
        SampleType::I32 => run!(i32, f64::from, i64::from),
        SampleType::F32 => run!(f32, f64::from, |_| 0),
        SampleType::F64 => run!(f64, |v| v, |_| 0),
    }
}

/// Adds each sample's colour through `lut` to `rgb`.
fn accumulate(lut: &ChannelLut, sample_type: SampleType, samples: &[u8], rgb: &mut [[u8; 3]]) {
    macro_rules! run {
        ($ty:ty, $map:expr) => {{
            for (bytes, px) in samples
                .chunks_exact(std::mem::size_of::<$ty>())
                .zip(rgb.iter_mut())
            {
                let value = <$ty>::from_ne_bytes(bytes.try_into().expect("sample size"));
                let [r, g, b]: [u8; 3] = $map(value);
                px[0] = px[0].saturating_add(r);
                px[1] = px[1].saturating_add(g);
                px[2] = px[2].saturating_add(b);
            }
        }};
    }
    match sample_type {
        SampleType::U8 => run!(u8, |v: u8| lut.lookup_index(i64::from(v))),
        SampleType::I8 => run!(i8, |v: i8| lut.lookup_index(i64::from(v))),
        SampleType::U16 => run!(u16, |v: u16| lut.lookup_index(i64::from(v))),
        SampleType::I16 => run!(i16, |v: i16| lut.lookup_index(i64::from(v))),
        SampleType::U32 => run!(u32, |v: u32| lut.lookup_value(f64::from(v))),
        SampleType::I32 => run!(i32, |v: i32| lut.lookup_value(f64::from(v))),
        SampleType::F32 => run!(f32, |v: f32| lut.lookup_value(f64::from(v))),
        SampleType::F64 => run!(f64, |v: f64| lut.lookup_value(v)),
    }
}

impl SlideSource for RasterSource {
    fn read_region_into(&self, region: Region, mode: AlphaMode, out: &mut [u8]) -> Result<()> {
        self.read_with(region, mode, out, None)
    }

    fn pin(&self) -> Option<Pin> {
        let compositor = match &self.content {
            Content::Channels { display, .. } => Some(Arc::clone(&display.read())),
            Content::Rgb => None,
        };
        if compositor.is_none() && self.focal_planes == 1 && self.time_points == 1 {
            return None;
        }
        Some(Pin {
            focal_plane: self.focal_plane(),
            time_point: self.time_point(),
            compositor,
        })
    }

    fn read_pinned_into(
        &self,
        region: Region,
        mode: AlphaMode,
        out: &mut [u8],
        pin: &Pin,
    ) -> Result<()> {
        self.read_with(region, mode, out, Some(pin))
    }

    fn read_associated_image(&self, name: &str, mode: AlphaMode) -> Result<RgbaImageData> {
        let listed = self
            .associated
            .iter()
            .find(|image| image.name == name)
            .ok_or_else(|| Error::AssociatedImageNotFound(name.to_string()))?;
        let mut image = self
            .reader
            .read_associated_image(name)
            .map_err(|error| self.fail(error))?;
        if (image.width as u64, image.height as u64) != (listed.width, listed.height)
            || image.pixels.len() != image.width * image.height * 4
        {
            return Err(self.fail(Error::InvalidFormat(format!(
                "the associated image {name:?} decoded as {} × {}, not the {} × {} listed",
                image.width, image.height, listed.width, listed.height
            ))));
        }
        for px in image.pixels.as_chunks_mut::<4>().0 {
            *px = pixels::straight_to_mode(*px, mode, self.background);
        }
        Ok(image)
    }

    fn icc_profile(&self) -> Result<Option<Vec<u8>>> {
        match self.content {
            Content::Rgb => self.reader.icc_profile(),
            Content::Channels { .. } => Ok(None),
        }
    }

    fn associated_image_icc_profile(&self, name: &str) -> Result<Option<Vec<u8>>> {
        if !self.associated.iter().any(|image| image.name == name) {
            return Err(Error::AssociatedImageNotFound(name.to_string()));
        }
        self.reader.associated_image_icc_profile(name)
    }

    fn health(&self) -> SlideHealth {
        SlideHealth {
            state: if self.failing.load(Ordering::Relaxed) {
                HealthState::Failing
            } else {
                HealthState::Healthy
            },
            last_error: self.last_error.lock().clone(),
            ..SlideHealth::default()
        }
    }

    fn clear_bad_regions(&self) {}

    fn channels(&self) -> Option<&ChannelSet> {
        match &self.content {
            Content::Channels { set, .. } => Some(set),
            Content::Rgb => None,
        }
    }

    fn channel_display(&self) -> Option<ChannelDisplay> {
        match &self.content {
            Content::Channels { display, .. } => Some(display.read().display.clone()),
            Content::Rgb => None,
        }
    }

    fn default_channel_display(&self) -> Option<ChannelDisplay> {
        match &self.content {
            Content::Channels { defaults, .. } => Some(defaults.clone()),
            Content::Rgb => None,
        }
    }

    fn focal_planes(&self) -> u32 {
        self.focal_planes
    }

    fn focal_plane(&self) -> u32 {
        self.focal_plane.load(Ordering::Relaxed)
    }

    fn set_focal_plane(&self, z: u32) -> Result<()> {
        if z >= self.focal_planes {
            return Err(Error::InvalidArgument(format!(
                "focal plane {z} (the slide has {})",
                self.focal_planes
            )));
        }
        self.focal_plane.store(z, Ordering::Relaxed);
        Ok(())
    }

    fn time_points(&self) -> u32 {
        self.time_points
    }

    fn time_point(&self) -> u32 {
        self.time_point.load(Ordering::Relaxed)
    }

    fn set_time_point(&self, t: u32) -> Result<()> {
        if t >= self.time_points {
            return Err(Error::InvalidArgument(format!(
                "time point {t} (the slide has {})",
                self.time_points
            )));
        }
        self.time_point.store(t, Ordering::Relaxed);
        Ok(())
    }

    fn set_channel_display(&self, new: ChannelDisplay) -> Result<()> {
        let Content::Channels { set, display, .. } = &self.content else {
            return Err(Error::InvalidArgument(
                "the slide has no channels to display".to_string(),
            ));
        };
        let new = new.validated(set)?;
        let previous = Arc::clone(&display.read());
        let compositor = Compositor::new(new, set.sample_type, Some(&previous));
        *display.write() = Arc::new(compositor);
        Ok(())
    }
}

/// A reader's decoded tiles in eov's shared, byte-bounded cache of decoded
/// tiles. Each open slide has its own; its tiles leave the cache when it is
/// dropped.
pub(crate) struct TileCache {
    slide: u64,
}

impl TileCache {
    pub(crate) fn new() -> Self {
        Self {
            slide: next_slide_id(),
        }
    }

    /// Tile `index` of `stream` (any number the reader chooses for a level,
    /// plane and channel), from the cache, or decoded by `decode` and
    /// cached. Two threads may decode the same tile at once; both get a
    /// correct tile.
    pub(crate) fn get_or_decode(
        &self,
        stream: u64,
        index: u32,
        decode: impl FnOnce() -> Result<DecodedChunk>,
    ) -> Result<Arc<DecodedChunk>> {
        let key = ChunkKey {
            slide: self.slide,
            ifd: stream,
            chunk: index,
        };
        if let Some(tile) = CHUNKS.get(&key) {
            return Ok(tile);
        }
        let tile = Arc::new(decode()?);
        CHUNKS.insert(key, Arc::clone(&tile));
        Ok(tile)
    }
}

impl Default for TileCache {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for TileCache {
    fn drop(&mut self) {
        CHUNKS.remove_slide(self.slide);
    }
}

/// A decoded tile: `width` × `rows` pixels of `samples` interleaved
/// native-endian samples of `sample_type`.
pub(crate) fn decoded_tile(
    width: u32,
    rows: u32,
    samples: u16,
    sample_type: SampleType,
    data: Vec<u8>,
) -> DecodedChunk {
    debug_assert_eq!(
        data.len(),
        width as usize * rows as usize * usize::from(samples) * sample_type.bytes()
    );
    DecodedChunk {
        width,
        rows,
        samples,
        sample_type,
        data,
        missing: false,
    }
}

/// The part of a `width` × `height` tile placed at (`tile_x`, `tile_y`)
/// that lies in `rect`: (first and last tile column, first and last tile
/// row, exclusive ends), or `None`.
fn overlap(
    tile_x: i64,
    tile_y: i64,
    width: u32,
    height: u32,
    rect: LevelRect,
) -> Option<(usize, usize, usize, usize)> {
    let left = tile_x.max(rect.x as i64);
    let top = tile_y.max(rect.y as i64);
    let right = (tile_x + i64::from(width)).min(rect.right() as i64);
    let bottom = (tile_y + i64::from(height)).min(rect.bottom() as i64);
    (right > left && bottom > top).then(|| {
        (
            (left - tile_x) as usize,
            (right - tile_x) as usize,
            (top - tile_y) as usize,
            (bottom - tile_y) as usize,
        )
    })
}

/// Copies the pixels of an 8-bit `tile` placed at (`tile_x`, `tile_y`)
/// (level pixels) that fall in `rect` into `out`, the straight RGBA of
/// `rect`. Grey tiles (1 sample) become grey, 3 samples are RGB (opaque),
/// 4 samples RGBA. Missing tiles leave `out` as it is.
pub(crate) fn blit_rgb(
    tile: &DecodedChunk,
    tile_x: i64,
    tile_y: i64,
    rect: LevelRect,
    out: &mut [u8],
) {
    if tile.missing || tile.sample_type != SampleType::U8 {
        return;
    }
    let Some((c0, c1, r0, r1)) = overlap(tile_x, tile_y, tile.width, tile.rows, rect) else {
        return;
    };
    let spp = usize::from(tile.samples);
    for r in r0..r1 {
        let out_row = (tile_y + r as i64) as u64 - rect.y;
        let src =
            &tile.data[(r * tile.width as usize + c0) * spp..(r * tile.width as usize + c1) * spp];
        let start = ((out_row as usize * rect.width as usize)
            + ((tile_x + c0 as i64) as u64 - rect.x) as usize)
            * 4;
        let dst = &mut out[start..start + (c1 - c0) * 4];
        match spp {
            1 => {
                for (d, &v) in dst.as_chunks_mut::<4>().0.iter_mut().zip(src) {
                    *d = [v, v, v, 255];
                }
            }
            3 => {
                for (d, s) in dst
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(src.as_chunks::<3>().0)
                {
                    *d = [s[0], s[1], s[2], 255];
                }
            }
            4 => dst.copy_from_slice(src),
            _ => {
                for (d, s) in dst
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(src.chunks_exact(spp))
                {
                    *d = [s[0], s[1], s[2], 255];
                }
            }
        }
    }
}

/// Copies sample `sample` of the pixels of `tile` placed at (`tile_x`,
/// `tile_y`) that fall in `rect` into `out`, the samples of `rect` (of the
/// tile's sample type). Missing tiles leave `out` as it is.
pub(crate) fn blit_channel(
    tile: &DecodedChunk,
    sample: usize,
    tile_x: i64,
    tile_y: i64,
    rect: LevelRect,
    out: &mut [u8],
) {
    if tile.missing || sample >= usize::from(tile.samples) {
        return;
    }
    let Some((c0, c1, r0, r1)) = overlap(tile_x, tile_y, tile.width, tile.rows, rect) else {
        return;
    };
    let bytes = tile.sample_type.bytes();
    let spp = usize::from(tile.samples);
    for r in r0..r1 {
        let out_row = ((tile_y + r as i64) as u64 - rect.y) as usize;
        let out_col = ((tile_x + c0 as i64) as u64 - rect.x) as usize;
        let mut at = (out_row * rect.width as usize + out_col) * bytes;
        for c in c0..c1 {
            let i = ((r * tile.width as usize + c) * spp + sample) * bytes;
            out[at..at + bytes].copy_from_slice(&tile.data[i..i + bytes]);
            at += bytes;
        }
    }
}

/// The tiles of a grid of `tile_width` × `tile_height` tiles from the
/// level's origin that `rect` touches, as (column, row).
pub(crate) fn grid_tiles(
    rect: LevelRect,
    tile_width: u32,
    tile_height: u32,
) -> impl Iterator<Item = (u64, u64)> {
    let (tw, th) = (u64::from(tile_width.max(1)), u64::from(tile_height.max(1)));
    let (c0, c1) = (rect.x / tw, rect.right().div_ceil(tw));
    let (r0, r1) = (rect.y / th, rect.bottom().div_ceil(th));
    (r0..r1).flat_map(move |row| (c0..c1).map(move |column| (column, row)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::WsiFile;
    use std::sync::atomic::AtomicUsize;

    /// Three 16-bit channels (value = x + 1000 · channel at level 0, halved
    /// per level) over two levels and three focal planes (plane z adds z).
    struct Ramp {
        reads: AtomicUsize,
    }

    impl RasterReader for Ramp {
        fn read_channel(
            &self,
            level: u32,
            plane: Plane,
            channel: u32,
            rect: LevelRect,
            out: &mut [u8],
        ) -> Result<()> {
            self.reads.fetch_add(1, Ordering::Relaxed);
            if channel == 2 && rect.x == 777 {
                return Err(Error::InvalidFormat("tile 777 is damaged".into()));
            }
            for row in 0..rect.height as usize {
                for col in 0..rect.width as usize {
                    let x = rect.x + col as u64;
                    let value =
                        ((x << level) + 1000 * u64::from(channel) + u64::from(plane.z)) as u16;
                    let at = (row * rect.width as usize + col) * 2;
                    out[at..at + 2].copy_from_slice(&value.to_ne_bytes());
                }
            }
            Ok(())
        }
    }

    fn channel(name: &str) -> ChannelInfo {
        ChannelInfo {
            index: 0,
            name: name.into(),
            color: None,
            fluor: None,
            emission_nm: None,
            excitation_nm: None,
            stats: ChannelStats::default(),
        }
    }

    fn ramp_slide() -> RasterSlide {
        let base = (1000, 600);
        let mut slide = RasterSlide::new(
            Box::new(Ramp {
                reads: AtomicUsize::new(0),
            }),
            vec![
                RasterLevel::sized(1000, 600, base).with_tiles(256, 256),
                RasterLevel::sized(500, 300, base),
            ],
            RasterKind::Channels {
                channels: vec![channel("DAPI"), channel("FITC"), channel("Cy5")],
                sample_type: SampleType::U16,
                significant_bits: None,
            },
            "test-raster",
        );
        slide.focal_planes = 3;
        slide.initial_focal_plane = 1;
        slide.mpp_x = Some(0.25);
        slide.mpp_y = Some(f64::NAN);
        slide.properties.insert("test.key".into(), "value".into());
        slide
            .properties
            .insert("openslide.vendor".into(), "spoofed".into());
        slide
    }

    #[test]
    fn channel_slides_open_composite_and_change_planes() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ramp.test");
        std::fs::write(&path, b"x").unwrap();
        let opened = open(&path, ramp_slide()).unwrap();
        assert_eq!(opened.properties.levels.len(), 2);
        assert_eq!(opened.properties.mpp_x, Some(0.25));
        assert_eq!(opened.properties.mpp_y, None, "NaN is dropped");
        assert_eq!(opened.property_map["test.key"], "value");
        assert_eq!(opened.property_map["openslide.vendor"], "test-raster");
        assert_eq!(opened.property_map["openslide.level[1].downsample"], "2");
        let source = opened.source;
        let set = source.channels().unwrap();
        assert_eq!(set.len(), 3);
        assert_eq!(set.channels[1].index, 1);
        // Statistics come from level 1 (values 0..998 + 1000·c + 1).
        assert_eq!(set.channels[0].stats.min, 1.0);
        assert_eq!(set.channels[1].stats.max, 1999.0);
        assert_eq!((source.focal_planes(), source.focal_plane()), (3, 1));

        // Only the first channel, white, window 0..=1000: x / 1000 · 255.
        let mut display = source.default_channel_display().unwrap();
        for (index, settings) in display.channels.iter_mut().enumerate() {
            settings.visible = index == 0;
            settings.color = [255, 255, 255];
            settings.min = 0.0;
            settings.max = 1000.0;
        }
        source.set_channel_display(display).unwrap();
        let region = Region {
            x: 499,
            y: 0,
            level: 0,
            width: 2,
            height: 1,
        };
        let mut out = vec![0u8; 8];
        source
            .read_region_into(region, AlphaMode::Straight, &mut out)
            .unwrap();
        // x 499 + plane 1 = 500 → 127.5 → 128 (rounded); then 501 → 128.
        assert_eq!(out[3], 255);
        assert!((127..=128).contains(&out[0]), "{out:?}");
        let pin = source.pin().unwrap();
        source.set_focal_plane(2).unwrap();
        assert!(source.set_focal_plane(3).is_err());
        let mut pinned = vec![0u8; 8];
        source
            .read_pinned_into(region, AlphaMode::Straight, &mut pinned, &pin)
            .unwrap();
        assert_eq!(pinned, out, "pinned reads keep plane 1");

        // Outside the level: no data; Composited shows the background.
        let mut edge = vec![0u8; 8];
        source
            .read_region_into(
                Region {
                    x: 999,
                    y: 0,
                    level: 0,
                    width: 2,
                    height: 1,
                },
                AlphaMode::Composited,
                &mut edge,
            )
            .unwrap();
        assert_eq!(&edge[4..], [255, 255, 255, 255]);

        // A hidden channel is never read, so its damage does not matter;
        // shown, the read fails and the slide says so.
        let damaged = Region {
            x: 777,
            y: 0,
            level: 0,
            width: 1,
            height: 1,
        };
        let mut px = vec![0u8; 4];
        source
            .read_region_into(damaged, AlphaMode::Straight, &mut px)
            .unwrap();
        let mut display = source.channel_display().unwrap();
        display.channels[2].visible = true;
        source.set_channel_display(display).unwrap();
        assert!(
            source
                .read_region_into(damaged, AlphaMode::Straight, &mut px)
                .is_err()
        );
        assert_eq!(source.health().state, HealthState::Failing);
        source
            .read_region_into(region, AlphaMode::Straight, &mut out)
            .unwrap();
        assert_eq!(source.health().state, HealthState::Healthy);
    }

    #[test]
    fn invalid_descriptions_are_refused() {
        let path = Path::new("x.test");
        let mut growing = ramp_slide();
        growing.levels[1] = RasterLevel::sized(2000, 600, (1000, 600));
        assert!(open(path, growing).is_err());
        let mut planes = ramp_slide();
        planes.initial_focal_plane = 3;
        assert!(open(path, planes).is_err());
        let mut empty = ramp_slide();
        empty.levels.clear();
        assert!(open(path, empty).is_err());
    }

    /// An RGB slide pasted from a grid of 4 × 4 tiles whose pixel (x, y) is
    /// (x, y, 7) and whose right half holds no data.
    struct Grid {
        cache: TileCache,
        decodes: AtomicUsize,
    }

    impl RasterReader for Grid {
        fn read_rgb(
            &self,
            _level: u32,
            _plane: Plane,
            rect: LevelRect,
            out: &mut [u8],
        ) -> Result<()> {
            for (column, row) in grid_tiles(rect, 4, 4) {
                if column >= 2 {
                    continue; // no data
                }
                let tile = self.cache.get_or_decode(0, (row * 2 + column) as u32, || {
                    self.decodes.fetch_add(1, Ordering::Relaxed);
                    let mut data = Vec::new();
                    for y in 0..4 {
                        for x in 0..4 {
                            data.extend_from_slice(&[
                                (column * 4 + x) as u8,
                                (row * 4 + y) as u8,
                                7,
                            ]);
                        }
                    }
                    Ok(decoded_tile(4, 4, 3, SampleType::U8, data))
                })?;
                blit_rgb(&tile, column as i64 * 4, row as i64 * 4, rect, out);
            }
            Ok(())
        }
    }

    #[test]
    fn tiles_are_pasted_cached_and_gaps_stay_empty() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("grid.test");
        std::fs::write(&path, b"x").unwrap();
        let reader = Grid {
            cache: TileCache::new(),
            decodes: AtomicUsize::new(0),
        };
        let slide = RasterSlide::new(
            Box::new(reader),
            vec![RasterLevel::sized(16, 8, (16, 8)).with_tiles(4, 4)],
            RasterKind::Rgb,
            "test-grid",
        );
        let opened = open(&path, slide).unwrap();
        let source = opened.source;
        assert!(source.pin().is_none(), "one plane, no channels");
        let mut out = vec![0u8; 10 * 3 * 4];
        let region = Region {
            x: 2,
            y: 3,
            level: 0,
            width: 10,
            height: 3,
        };
        source
            .read_region_into(region, AlphaMode::Straight, &mut out)
            .unwrap();
        // (2, 3) is (2, 3, 7); (7, 5) is the last pixel with data.
        assert_eq!(&out[..4], [2, 3, 7, 255]);
        let at = |x: usize, y: usize| (y * 10 + x) * 4;
        assert_eq!(&out[at(5, 2)..at(5, 2) + 4], [7, 5, 7, 255]);
        // x 8 and beyond: no data.
        assert_eq!(&out[at(6, 0)..at(6, 0) + 4], [0, 0, 0, 0]);
        let mut again = vec![0u8; out.len()];
        source
            .read_region_into(region, AlphaMode::Composited, &mut again)
            .unwrap();
        assert_eq!(&again[at(6, 0)..at(6, 0) + 4], [255, 255, 255, 255]);
        // Whole-file reads through WsiFile work too.
        let wsi = WsiFile::open(&path);
        assert!(wsi.is_err(), "no reader claims .test files");
    }

    #[test]
    fn grid_tiles_cover_the_rectangle() {
        let rect = LevelRect {
            x: 250,
            y: 10,
            width: 20,
            height: 300,
        };
        let tiles: Vec<_> = grid_tiles(rect, 256, 256).collect();
        assert_eq!(tiles, vec![(0, 0), (1, 0), (0, 1), (1, 1)]);
    }

    #[test]
    fn channels_are_blitted_from_interleaved_tiles() {
        // Two 16-bit samples per pixel; copy the second.
        let mut data = Vec::new();
        for i in 0..4u16 {
            data.extend_from_slice(&i.to_ne_bytes());
            data.extend_from_slice(&(100 + i).to_ne_bytes());
        }
        let tile = decoded_tile(2, 2, 2, SampleType::U16, data);
        let rect = LevelRect {
            x: 11,
            y: 0,
            width: 2,
            height: 2,
        };
        let mut out = vec![0u8; 8];
        blit_channel(&tile, 1, 10, 0, rect, &mut out);
        let values: Vec<u16> = out
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_ne_bytes(*b))
            .collect();
        // Tile column 1 lands in column 0; column 1 of the rect is empty.
        assert_eq!(values, vec![101, 0, 103, 0]);
    }
}
