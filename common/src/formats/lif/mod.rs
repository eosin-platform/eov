//! Leica LIF files (Leica Application Suite X, LAS AF).
//!
//! A LIF file is a project: an XML description of a tree of images
//! ([`xml`]), then one memory block of raw samples per image
//! ([`container`]). Images are confocal or widefield fields, Z-stacks,
//! time series, λ series and tile scans (mosaics), in any combination;
//! their samples are uncompressed, addressed by byte increments
//! ([`layout`]).
//!
//! eov shows one image per file, as a slide: the largest (by area, with
//! the tiles of a mosaic assembled). Every image of the file is listed in
//! the properties (`lif.image[i].*`) so the others can be seen to exist;
//! eov offers no way to open them.
//!
//! - 8-, 16- (and 12-in-16-) and 32-bit integer and 32- and 64-bit float
//!   channels make a channel slide, named after their dyes and drawn in the
//!   colours of their LUTs; λ series add a channel per wavelength;
//! - the three 8-bit channels of a colour camera make a colour slide
//!   (`ChannelTag`, or LUTs of interleaved channels);
//! - Z-stacks are focal planes, time series are time points;
//! - the tiles of a tile scan are placed at their stage positions, later
//!   tiles over earlier ones, without blending or registration; areas no
//!   tile covers hold no data;
//! - the pixel size comes from the X and Y dimensions: their `Length`
//!   spans the centres of the first and last pixel, so it covers one step
//!   less than the number of pixels (LAS X writes a merged tile scan with
//!   exactly the pixel size of its tiles only then);
//! - the objective comes from the hardware settings, the scan date from
//!   the first time stamp.
//!
//! What eov refuses, per image: X or Y dimensions missing (line scans),
//! other dimensions than X, Y, Z, T, λ and mosaic tiles, bit-packed or
//! unsupported sample types, mixed sample types, and tile scans of more
//! than 65,536 tiles; the file opens if any other image can be shown.
//!
//! LIF stores no pyramid: [`reader`] computes coarser levels from the full
//! resolution samples (and explains how).

mod container;
mod layout;
mod reader;
#[cfg(test)]
mod tests;
mod xml;

use super::Claim;
use super::raster::{self, RasterKind, RasterLevel, RasterSlide};
use crate::channels::{ChannelInfo, ChannelStats};
use crate::ome_tiff::tiff::PositionalFile;
use crate::wsi::source::Opened;
use crate::{Error, Result};
use container::MemoryBlock;
use layout::{Layout, Problem};
use reader::{LifReader, TILE};
use std::collections::BTreeMap;
use std::path::Path;
use tracing::{debug, warn};
use xml::ImageElement;

/// `openslide.vendor` of LIF slides.
pub(crate) const VENDOR: &str = "leica-lif";

/// Most images listed in the properties.
const MAX_LISTED_IMAGES: usize = 1000;

/// Whether `path` is a file of this reader: a `.lif` file that starts like
/// one (OpenSlide does not read LIF).
pub(crate) fn claim(path: &Path) -> Claim {
    use std::io::Read;
    let mut head = [0u8; container::HEADER_PREFIX as usize];
    let Ok(mut file) = std::fs::File::open(path) else {
        return Claim::No;
    };
    if file.read_exact(&mut head).is_err() {
        return Claim::No;
    }
    if container::starts_like_lif(&head) {
        Claim::Own
    } else {
        Claim::No
    }
}

/// Opens `path`: the largest image of the file.
pub(crate) fn open(path: &Path) -> Result<Opened> {
    let name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    let slide = open_image(path, None).map_err(|error| match error {
        Error::InvalidFormat(message) => Error::InvalidFormat(format!("{name}: {message}")),
        Error::Unsupported(message) => Error::Unsupported(format!("{name}: {message}")),
        other => other,
    })?;
    raster::open(path, slide)
}

/// An image of the file, and whether it can be shown.
struct Entry<'a> {
    image: &'a ImageElement,
    shown: std::result::Result<(Layout, MemoryBlock), Problem>,
}

impl Entry<'_> {
    fn area(&self) -> u64 {
        match &self.shown {
            Ok((layout, _)) => layout.width.saturating_mul(layout.height),
            Err(_) => 0,
        }
    }
}

/// The memory block of `image`, if it holds the samples `layout` needs.
fn locate(
    image: &ImageElement,
    layout: Layout,
    blocks: &container::Blocks,
) -> std::result::Result<(Layout, MemoryBlock), Problem> {
    let Some(id) = &image.memory_id else {
        return Err(Problem::Invalid("it names no memory block".into()));
    };
    let Some(block) = blocks.by_id.get(id) else {
        let why = blocks
            .problem
            .as_ref()
            .map(|problem| format!(" ({problem})"))
            .unwrap_or_default();
        return Err(Problem::Invalid(format!(
            "its memory block {id:?} is not in the file{why}"
        )));
    };
    if block.size < layout.bytes_needed {
        let cut = if block.size < block.declared {
            ", the file ends early"
        } else {
            ""
        };
        return Err(Problem::Invalid(format!(
            "its samples need {} bytes, but its memory block {id:?} holds {}{cut}",
            layout.bytes_needed, block.size
        )));
    }
    Ok((layout, *block))
}

/// Reads the description of `path` and opens image `wanted` (an index
/// into the file's images), or the largest image that can be shown.
fn open_image(path: &Path, wanted: Option<usize>) -> Result<RasterSlide> {
    let file = PositionalFile::open(path)?;
    let header = container::read_header(&file)?;
    let blocks_start = header.blocks_start;
    let description = xml::parse(&header.xml).map_err(Error::InvalidFormat)?;
    drop(header);
    if description.images.is_empty() {
        return Err(Error::InvalidFormat("the file holds no images".into()));
    }
    let wide_sizes = match description.version {
        Some(1) => false,
        Some(_) => true,
        None => container::probe_wide_sizes(&file, blocks_start),
    };
    let blocks = container::scan_blocks(&file, blocks_start, wide_sizes);
    if let Some(problem) = &blocks.problem {
        warn!("Leica LIF: {problem}");
    }
    let mut budget = layout::Budget::default();
    let entries: Vec<Entry<'_>> = description
        .images
        .iter()
        .map(|image| Entry {
            image,
            shown: layout::build(image, &mut budget)
                .and_then(|layout| locate(image, layout, &blocks)),
        })
        .collect();

    let chosen = match wanted {
        Some(index) => {
            let entry = entries
                .get(index)
                .ok_or_else(|| Error::InvalidArgument(format!("image {index}")))?;
            if let Err(problem) = &entry.shown {
                return Err(error_of(entry.image, problem));
            }
            index
        }
        None => {
            // The largest; the first of equals.
            let best = entries
                .iter()
                .enumerate()
                .filter(|(_, entry)| entry.shown.is_ok())
                .max_by(|(ia, a), (ib, b)| a.area().cmp(&b.area()).then(ib.cmp(ia)));
            match best {
                Some((index, _)) => index,
                None => return Err(nothing_to_show(&entries)),
            }
        }
    };
    log_problems(&entries);
    let properties = properties(&description, &entries, chosen, blocks.problem.as_deref());
    let entry = &entries[chosen];
    let image = entry.image;
    let Ok((layout, block)) = entry.shown.clone() else {
        return Err(Error::InvalidFormat(
            "the chosen image cannot be shown".into(),
        ));
    };
    slide(file, image, layout, block, properties)
}

/// Says which images of the file cannot be shown (one line; the details
/// are in the properties).
fn log_problems(entries: &[Entry<'_>]) {
    let problems: Vec<(&ImageElement, &Problem)> = entries
        .iter()
        .filter_map(|entry| entry.shown.as_ref().err().map(|p| (entry.image, p)))
        .collect();
    let Some((image, problem)) = problems.first() else {
        return;
    };
    if problems.len() == entries.len() {
        // Nothing to show: the error says so.
        return;
    }
    warn!(
        "Leica LIF: {} of {} images cannot be shown, the first is {:?}: {}",
        problems.len(),
        entries.len(),
        image.path,
        problem.message()
    );
    for (image, problem) in &problems {
        debug!("Leica LIF: {:?}: {}", image.path, problem.message());
    }
}

fn error_of(image: &ImageElement, problem: &Problem) -> Error {
    match problem {
        Problem::Unsupported(what) => Error::Unsupported(format!(
            "the image {:?} uses {what}, which eov cannot read",
            image.path
        )),
        Problem::Invalid(why) => {
            Error::InvalidFormat(format!("the image {:?} cannot be read: {why}", image.path))
        }
    }
}

/// The error when no image of a file can be shown: what is wrong with the
/// first few.
fn nothing_to_show(entries: &[Entry<'_>]) -> Error {
    let problems: Vec<(&ImageElement, &Problem)> = entries
        .iter()
        .filter_map(|entry| entry.shown.as_ref().err().map(|p| (entry.image, p)))
        .collect();
    if let [(image, problem)] = problems[..] {
        return error_of(image, problem);
    }
    let listed: Vec<String> = problems
        .iter()
        .take(3)
        .map(|(image, problem)| format!("{:?}: {}", image.path, problem.message()))
        .collect();
    let more = if problems.len() > 3 { "; …" } else { "" };
    let message = format!(
        "none of its {} images can be shown ({}{more})",
        problems.len(),
        listed.join("; ")
    );
    if problems
        .iter()
        .all(|(_, problem)| matches!(problem, Problem::Unsupported(_)))
    {
        Error::Unsupported(message)
    } else {
        Error::InvalidFormat(message)
    }
}

/// A Windows FILETIME (100 ns since 1601-01-01 UTC) as
/// `YYYY-MM-DD HH:MM:SS UTC`, for dates from 1980 to 2200.
fn filetime_text(filetime: u64) -> Option<String> {
    let seconds = filetime / 10_000_000;
    // 1601-01-01 is 134774 days before 1970-01-01.
    let days = (seconds / 86_400) as i64 - 134_774;
    let of_day = seconds % 86_400;
    // Days since 1970 to a civil date (proleptic Gregorian calendar), in
    // 400-year eras shifted to start on 1 March.
    let shifted = days + 719_468;
    let era = shifted.div_euclid(146_097);
    let day_of_era = shifted.rem_euclid(146_097);
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_index = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_index + 2) / 5 + 1;
    let month = if month_index < 10 {
        month_index + 3
    } else {
        month_index - 9
    };
    let year = year_of_era + era * 400 + i64::from(month <= 2);
    if !(1980..=2200).contains(&year) {
        return None;
    }
    Some(format!(
        "{year:04}-{month:02}-{day:02} {:02}:{:02}:{:02} UTC",
        of_day / 3600,
        of_day / 60 % 60,
        of_day % 60
    ))
}

/// A number for people: up to six significant digits.
fn number(value: f64) -> String {
    crate::format_significant(value, 6)
}

/// The format's own properties: the images of the file, then the shown
/// image, its channels and how it was acquired.
fn properties(
    description: &xml::Description,
    entries: &[Entry<'_>],
    chosen: usize,
    blocks_problem: Option<&str>,
) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    let mut set = |key: String, value: String| {
        if !value.is_empty() {
            map.insert(key, value);
        }
    };
    if let Some(version) = description.version {
        set("lif.version".into(), version.to_string());
    }
    set("lif.image-count".into(), entries.len().to_string());
    if description.truncated {
        set(
            "lif.images-read".into(),
            format!("the first {}: the file has more", entries.len()),
        );
    }
    for (index, entry) in entries.iter().enumerate().take(MAX_LISTED_IMAGES) {
        let prefix = format!("lif.image[{index}]");
        set(format!("{prefix}.name"), entry.image.path.clone());
        match &entry.shown {
            Ok((layout, _)) => {
                set(
                    format!("{prefix}.size"),
                    format!("{} x {}", layout.width, layout.height),
                );
                set(
                    format!("{prefix}.channels"),
                    layout.channels.len().to_string(),
                );
                if layout.z.count > 1 {
                    set(format!("{prefix}.focal-planes"), layout.z.count.to_string());
                }
                if layout.t.count > 1 {
                    set(format!("{prefix}.time-points"), layout.t.count.to_string());
                }
                if layout.placements.len() > 1 {
                    set(
                        format!("{prefix}.tiles"),
                        layout.placements.len().to_string(),
                    );
                }
            }
            Err(problem) => {
                set(format!("{prefix}.not-shown"), problem.message().to_string());
            }
        }
    }
    if let Some(problem) = blocks_problem {
        set("lif.damage".into(), problem.to_string());
    }
    let entry = &entries[chosen];
    let image = entry.image;
    set("lif.image.index".into(), chosen.to_string());
    set("lif.image.name".into(), image.path.clone());
    if let Some(text) = &image.description {
        set("lif.image.description".into(), text.clone());
    }
    if let Ok((layout, _)) = &entry.shown {
        let bits = match layout.significant_bits {
            Some(bits) => format!(
                "{bits} of {} ({:?})",
                layout.sample_bytes * 8,
                layout.sample_type
            ),
            None => format!("{} ({:?})", layout.sample_bytes * 8, layout.sample_type),
        };
        set("lif.image.bits".into(), bits);
        if layout.placements.len() > 1 {
            set(
                "lif.image.tiles".into(),
                layout.placements.len().to_string(),
            );
            set(
                "lif.image.tile-size".into(),
                format!("{} x {}", layout.field_width, layout.field_height),
            );
            set(
                "lif.image.tile-placement".into(),
                layout.mosaic.name().to_string(),
            );
        }
        if let Some(step) = layout.z_step_um {
            set("lif.image.z-step".into(), format!("{} µm", number(step)));
        }
        if let Some(interval) = layout.time_interval_s {
            set(
                "lif.image.time-interval".into(),
                format!("{} s", number(interval)),
            );
        }
        if layout.rgb.is_none() {
            for (index, channel) in layout.channels.iter().enumerate() {
                let prefix = format!("lif.channel[{index}]");
                set(format!("{prefix}.name"), channel.name.clone());
                set(
                    format!("{prefix}.lut"),
                    channel.lut.clone().unwrap_or_default(),
                );
                set(
                    format!("{prefix}.dye"),
                    channel.dye.clone().unwrap_or_default(),
                );
                set(
                    format!("{prefix}.detector"),
                    channel.detector.clone().unwrap_or_default(),
                );
                set(format!("{prefix}.bits"), channel.bits.to_string());
                if let Some(nm) = channel.emission_nm {
                    set(
                        format!("{prefix}.emission-wavelength"),
                        format!("{} nm", number(nm)),
                    );
                }
                if let Some(nm) = channel.excitation_nm {
                    set(
                        format!("{prefix}.excitation-wavelength"),
                        format!("{} nm", number(nm)),
                    );
                }
            }
        }
    }
    let hardware = &image.hardware;
    let text = |value: &Option<String>| value.clone().unwrap_or_default();
    set("lif.system".into(), text(&hardware.system));
    set("lif.software".into(), text(&hardware.software));
    set("lif.microscope".into(), text(&hardware.microscope));
    set("lif.objective".into(), text(&hardware.objective));
    if let Some(magnification) = hardware.magnification {
        set("lif.objective.magnification".into(), number(magnification));
    }
    if let Some(na) = hardware.numerical_aperture {
        set("lif.objective.numerical-aperture".into(), number(na));
    }
    set("lif.objective.immersion".into(), text(&hardware.immersion));
    if let Some(date) = image.first_time_stamp.and_then(filetime_text) {
        set("lif.acquisition-date".into(), date);
    }
    map
}

/// The slide of an image.
fn slide(
    file: PositionalFile,
    image: &ImageElement,
    layout: Layout,
    block: MemoryBlock,
    properties: BTreeMap<String, String>,
) -> Result<RasterSlide> {
    let kind = match layout.rgb {
        Some(_) => RasterKind::Rgb,
        None => RasterKind::Channels {
            channels: layout
                .channels
                .iter()
                .map(|channel| ChannelInfo {
                    index: 0,
                    name: channel.name.clone(),
                    color: channel.color,
                    fluor: channel.dye.clone(),
                    emission_nm: channel.emission_nm,
                    excitation_nm: channel.excitation_nm,
                    stats: ChannelStats::default(),
                })
                .collect(),
            sample_type: layout.sample_type,
            significant_bits: layout.significant_bits,
        },
    };
    let rgb = layout.rgb.is_some();
    let (focal_planes, time_points) = (layout.z.count, layout.t.count);
    let (mpp_x, mpp_y) = (layout.mpp_x, layout.mpp_y);
    let reader = LifReader::new(file, block.offset, layout);
    let levels: Vec<RasterLevel> = reader
        .levels()
        .iter()
        .enumerate()
        .map(|(level, &(width, height))| RasterLevel {
            width,
            height,
            downsample: (1u64 << level) as f64,
            tile_width: Some(TILE),
            tile_height: Some(TILE),
        })
        .collect();
    let mut slide = RasterSlide::new(Box::new(reader), levels, kind, VENDOR);
    slide.focal_planes = focal_planes;
    slide.initial_focal_plane = focal_planes / 2;
    slide.time_points = time_points;
    slide.mpp_x = mpp_x;
    slide.mpp_y = mpp_y;
    slide.objective_power = image.hardware.magnification;
    slide.scan_date = image.first_time_stamp.and_then(filetime_text);
    slide.comment = image.description.clone();
    slide.background = if rgb { [255, 255, 255] } else { [0, 0, 0] };
    slide.properties = properties;
    Ok(slide)
}
