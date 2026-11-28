//! Zeiss CZI slides (ZISRAW files), for what OpenSlide does not read.
//!
//! OpenSlide reads brightfield CZI: one channel of Bgr24 or Bgr48 pixels,
//! uncompressed or zstd-compressed, without focal planes or time points,
//! mosaic tiles and scenes included. It refuses everything else when the
//! file opens (other pixel types, a channel other than 0, dimensions such
//! as Z and T, JPEG, LZW and JPEG XR compression). So [`claim`] reads the
//! subblock directory: files with grey pixels (fluorescence) or several
//! channels are eov's own; OpenSlide gets the others first and eov reads
//! those it refuses.
//!
//! What eov reads (the modules below): the container ([`zisraw`]), its
//! subblocks laid out as a pyramid ([`layout`]), their pixels ([`decode`])
//! and the metadata XML ([`metadata`]).
//!
//! - Grey channels (Gray8, Gray16, Gray32, Gray32Float, Gray64) are shown
//!   as channels with the names, colours and wavelengths of the metadata;
//!   a colour channel next to others becomes three (red, green, blue); a
//!   single colour channel (Bgr24, Bgr48, Bgra32) is shown as RGB.
//! - Z indices are focal planes, T indices time points; scenes and mosaic
//!   tiles are placed at their positions on one canvas (higher M on top),
//!   the scenes listed as regions.
//! - The pyramid's levels are the zoom factors of its subblocks
//!   (full size over stored size), resampled (nearest neighbour) when
//!   the stored size does not match the level exactly.
//! - The label, slide preview and thumbnail attachments, as associated
//!   images.
//! - Uncompressed, JPEG, JPEG XR (which Zeiss slide scanners use by
//!   default), LZW, zstd and zstd-with-header data (HiLo byte packing
//!   included). JPEG XR images are grey or colour of 8 or 16 bits; other
//!   ones are refused when the file opens, by the first subblock of each
//!   channel.

mod associated;
mod decode;
mod layout;
mod metadata;
mod reader;
#[cfg(test)]
mod tests;
mod zisraw;

use self::decode::{Compression, Target};
use self::layout::Layout;
use self::metadata::Metadata;
use self::reader::CziReader;
use self::zisraw::Container;
use super::Claim;
use super::jxr::{self, JxrError};
use super::raster::{self, RasterKind, RasterLevel, RasterSlide};
use crate::channels::{ChannelInfo, ChannelStats, SampleType};
use crate::ome_tiff::tiff::PositionalFile;
use crate::wsi::SlideBounds;
use crate::wsi::source::Opened;
use crate::{Error, Result};
use std::collections::BTreeSet;
use std::path::Path;
use tracing::{debug, warn};

/// `openslide.vendor` of CZI slides, as OpenSlide names it.
const VENDOR: &str = "zeiss";

/// Whether `path` is a CZI and who opens it (see the module docs).
pub(crate) fn claim(path: &Path) -> Claim {
    let Ok(file) = PositionalFile::open(path) else {
        return Claim::No;
    };
    let container = Container::whole(&file);
    if !zisraw::is_czi(&container) {
        return Claim::No;
    }
    match reads_it(&container) {
        Ok(true) => Claim::Own,
        Ok(false) => Claim::Fallback,
        Err(error) => {
            debug!("the subblock directory of the CZI could not be read: {error}");
            Claim::Fallback
        }
    }
}

/// Whether eov reads the CZI rather than OpenSlide: some subblock is not
/// Bgr24 or Bgr48, or there are several channels.
fn reads_it(container: &Container) -> Result<bool> {
    let header = zisraw::file_header(container)?;
    let mut first_channel = None;
    let mut own = false;
    zisraw::scan_directory(container, &header, |entry| {
        if entry.x.is_none() || entry.y.is_none() {
            return true;
        }
        let channel = *first_channel.get_or_insert(entry.c);
        own = !matches!(entry.pixel_type, 3 | 4) || channel != entry.c;
        !own
    })?;
    Ok(own)
}

/// Opens `path`.
pub(crate) fn open(path: &Path) -> Result<Opened> {
    let name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "unknown".to_string());
    let slide = read(path).map_err(|error| named(error, &name))?;
    raster::open(path, slide)
}

/// `error` with the file's name.
fn named(error: Error, name: &str) -> Error {
    match error {
        Error::InvalidFormat(message) => Error::InvalidFormat(format!("{name}: {message}")),
        Error::Unsupported(message) => Error::Unsupported(format!("{name}: {message}")),
        other => other,
    }
}

/// Reads the structure of the CZI at `path`.
fn read(path: &Path) -> Result<RasterSlide> {
    let parsed = Parsed::read(path)?;
    Ok(parsed.into_slide())
}

/// What [`Parsed::read`] learns about a CZI; nothing is decoded yet.
struct Parsed {
    file: PositionalFile,
    header: zisraw::FileHeader,
    layout: Layout,
    metadata: Metadata,
    associated: Vec<associated::Associated>,
}

impl Parsed {
    /// Reads the structure of a CZI and checks that eov can decode it.
    fn read(path: &Path) -> Result<Self> {
        let file = PositionalFile::open(path)?;
        let container = Container::whole(&file);
        if !zisraw::is_czi(&container) {
            return Err(Error::InvalidFormat("not a Zeiss CZI file".into()));
        }
        let header = zisraw::file_header(&container)?;
        if header.file_part != 0 {
            return Err(Error::Unsupported(format!(
                "part {} of a CZI split into several files (open its first part)",
                header.file_part
            )));
        }
        let entries = zisraw::directory(&container, &header, zisraw::MAX_ENTRIES)?;
        let layout = layout::build(&entries)?;
        drop(entries);
        for note in &layout.notes {
            warn!("CZI: {note}");
        }
        check_jpeg_xr(&container, &layout)?;
        let metadata = match zisraw::metadata_xml(&container, &header) {
            Ok(Some(xml)) => metadata::parse(&xml).unwrap_or_else(|error| {
                warn!("CZI metadata is unreadable: {error}");
                Metadata::default()
            }),
            Ok(None) => Metadata::default(),
            Err(error) => {
                warn!("CZI metadata could not be read: {error}");
                Metadata::default()
            }
        };
        let attachments = zisraw::attachments(&container, &header).unwrap_or_else(|error| {
            debug!("the CZI's attachments could not be read: {error}");
            Vec::new()
        });
        let associated = associated::find(&file, &attachments);
        Ok(Self {
            file,
            header,
            layout,
            metadata,
            associated,
        })
    }

    /// Describes the slide.
    fn into_slide(self) -> RasterSlide {
        let Self {
            file,
            header,
            layout,
            metadata,
            associated,
        } = self;
        let base = layout.levels[0];
        let levels: Vec<RasterLevel> = layout
            .levels
            .iter()
            .map(|&factor| RasterLevel {
                // Whole level pixels, as OpenSlide sizes CZI levels (a
                // partial last column would hold no data).
                width: (layout.size.0 / u64::from(factor)).max(1),
                height: (layout.size.1 / u64::from(factor)).max(1),
                downsample: f64::from(factor) / f64::from(base),
                tile_width: None,
                tile_height: None,
            })
            .collect();

        let (kind, targets, shown) = channels(&layout, &metadata);
        let rgb = matches!(kind, RasterKind::Rgb);
        let focal_planes = layout.planes.len() as u32;
        let time_points = layout.times.len() as u32;
        let regions: Vec<SlideBounds> = layout
            .scenes
            .iter()
            .map(|scene| {
                let k = i64::from(base);
                let left = (scene.x - layout.origin.0).div_euclid(k);
                let top = (scene.y - layout.origin.1).div_euclid(k);
                let right = (scene.x + scene.width as i64 - layout.origin.0 + k - 1).div_euclid(k);
                let bottom =
                    (scene.y + scene.height as i64 - layout.origin.1 + k - 1).div_euclid(k);
                SlideBounds {
                    x: left,
                    y: top,
                    width: (right - left).max(0) as u64,
                    height: (bottom - top).max(0) as u64,
                }
            })
            .collect();
        let mut properties = metadata.properties.clone();
        describe(&mut properties, &header, &layout, &metadata);
        let scale = |mpp: Option<f64>| mpp.map(|mpp| mpp * f64::from(base));
        let reader = CziReader::new(file, layout, targets, shown, associated.clone());
        let mut slide = RasterSlide::new(Box::new(reader), levels, kind, VENDOR);
        slide.focal_planes = focal_planes;
        slide.initial_focal_plane = focal_planes / 2;
        slide.time_points = time_points;
        slide.mpp_x = scale(metadata.mpp_x);
        slide.mpp_y = scale(metadata.mpp_y);
        slide.objective_power = metadata.objective_power;
        slide.scan_date = metadata.scan_date;
        slide.comment = metadata.comment;
        slide.background = if rgb { [255, 255, 255] } else { [0, 0, 0] };
        slide.regions = regions;
        slide.properties = properties;
        slide.associated_images = associated.iter().map(|image| image.listing()).collect();
        slide
    }
}

/// Most bytes of a subblock read for its JPEG XR headers.
const JPEG_XR_HEAD_BYTES: u64 = 64 << 10;

/// Refuses JPEG XR images that eov does not decode, as the headers of the
/// first such subblock of each channel and pixel type say: a file's
/// subblocks are written with the same settings. What cannot be read is
/// damage, which fails only the reads of that subblock.
fn check_jpeg_xr(container: &Container, layout: &Layout) -> Result<()> {
    let mut seen = BTreeSet::new();
    for block in &layout.blocks {
        if block.compression != Compression::JpegXr
            || !seen.insert((block.channel, block.pixel.code()))
        {
            continue;
        }
        let head = zisraw::subblock_data(
            container,
            block.position,
            block.pixel.code(),
            block.compression.code(),
        )
        .and_then(|data| {
            let length = data.len.min(JPEG_XR_HEAD_BYTES);
            Ok(container.file.read_vec_at(data.offset, length)?)
        });
        let refused = match head.as_deref().map(jxr::info) {
            Ok(Ok(info)) => decode::check_jpeg_xr(block.pixel, info).err(),
            Ok(Err(error @ JxrError::Unsupported(_))) => Some(error.to_string()),
            Ok(Err(JxrError::Invalid(_))) | Err(_) => None,
        };
        if let Some(reason) = refused {
            return Err(Error::Unsupported(reason));
        }
    }
    Ok(())
}

/// What the slide's pixels are, what each file channel's blocks decode to,
/// and for each shown channel its file channel and sample.
fn channels(layout: &Layout, metadata: &Metadata) -> (RasterKind, Vec<Target>, Vec<(u32, u16)>) {
    if let [only] = &layout.channels[..]
        && only.colour
    {
        let target = Target {
            samples: 3,
            sample_type: SampleType::U8,
        };
        return (RasterKind::Rgb, vec![target], Vec::new());
    }
    let sample_type = layout
        .channels
        .iter()
        .map(|channel| channel.sample_type)
        .reduce(decode::widest)
        .unwrap_or(SampleType::U16);
    let mut infos = Vec::new();
    let mut targets = Vec::new();
    let mut shown = Vec::new();
    for (position, channel) in layout.channels.iter().enumerate() {
        let described = metadata
            .channels
            .iter()
            .find(|c| c.id.as_deref() == Some(format!("Channel:{}", channel.index).as_str()))
            .or_else(|| {
                usize::try_from(channel.index)
                    .ok()
                    .and_then(|index| metadata.channels.get(index))
            });
        let name = described
            .and_then(|c| c.name.clone())
            .unwrap_or_else(|| format!("Channel {}", position + 1));
        let info = |name: String, color: Option<[u8; 3]>, meta: Option<&metadata::ChannelMeta>| {
            ChannelInfo {
                index: 0,
                name,
                color,
                fluor: meta.and_then(|m| m.fluor.clone()),
                emission_nm: meta.and_then(|m| m.emission_nm),
                excitation_nm: meta.and_then(|m| m.excitation_nm),
                stats: ChannelStats::default(),
            }
        };
        let file_channel = position as u32;
        if channel.colour {
            targets.push(Target {
                samples: 3,
                sample_type,
            });
            for (sample, (label, color)) in [
                ("red", [255, 0, 0]),
                ("green", [0, 255, 0]),
                ("blue", [0, 0, 255]),
            ]
            .into_iter()
            .enumerate()
            {
                infos.push(info(format!("{name} ({label})"), Some(color), None));
                shown.push((file_channel, sample as u16));
            }
        } else {
            targets.push(Target {
                samples: 1,
                sample_type,
            });
            infos.push(info(name, described.and_then(|c| c.color), described));
            shown.push((file_channel, 0));
        }
    }
    let significant_bits = metadata
        .component_bits
        .filter(|&bits| !sample_type.is_float() && bits as usize <= sample_type.bytes() * 8);
    (
        RasterKind::Channels {
            channels: infos,
            sample_type,
            significant_bits,
        },
        targets,
        shown,
    )
}

/// Adds the `czi.*` properties: what the file holds and eov shows.
fn describe(
    properties: &mut std::collections::BTreeMap<String, String>,
    header: &zisraw::FileHeader,
    layout: &Layout,
    metadata: &Metadata,
) {
    let mut set = |key: &str, value: String| {
        properties.insert(format!("czi.{key}"), value);
    };
    set("version", format!("{}.{}", header.major, header.minor));
    let pixel_types: BTreeSet<&str> = layout
        .channels
        .iter()
        .flat_map(|channel| channel.pixels.iter().copied())
        .collect();
    set(
        "pixel-types",
        pixel_types.into_iter().collect::<Vec<_>>().join(", "),
    );
    let compressions: BTreeSet<String> = layout
        .blocks
        .iter()
        .map(|block| decode::compression_name(block.compression.code()))
        .collect();
    set(
        "compressions",
        compressions.into_iter().collect::<Vec<_>>().join(", "),
    );
    set(
        "zoom-factors",
        layout
            .levels
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(", "),
    );
    set("subblocks", layout.blocks.len().to_string());
    if layout.mosaic_tiles > 0 {
        set("mosaic-tiles", layout.mosaic_tiles.to_string());
    }
    if layout.scenes.len() > 1 || !metadata.scene_names.is_empty() {
        for (position, scene) in layout.scenes.iter().enumerate() {
            let name = metadata
                .scene_names
                .get(&scene.index)
                .cloned()
                .unwrap_or_else(|| format!("Scene {}", scene.index));
            set(&format!("scene[{position}].name"), name);
        }
    }
    if let Some(step) = metadata.z_step_um.filter(|_| layout.planes.len() > 1) {
        set("focal-plane-spacing-um", step.to_string());
    }
    if let Some(objective) = &metadata.objective_name {
        set("objective", objective.clone());
    }
    if let Some(microscope) = &metadata.microscope {
        set("microscope", microscope.clone());
    }
    if !layout.notes.is_empty() {
        set("not-shown", layout.notes.join("; "));
    }
    if layout.skipped > 0 {
        set("subblocks-without-data", layout.skipped.to_string());
    }
    if header.update_pending {
        set("update-pending", "true".to_string());
    }
}
