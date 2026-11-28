//! One scanned image of a VSI slide: its `.ets` file, and what the
//! dimensions of the file mean to eov.

use super::codec::Compression;
use super::ets::{self, Ets};
use super::metadata::{Meaning, Stack};
use crate::channels::{ChannelInfo, ChannelStats, SampleType};
use crate::{Error, Result};
use std::path::Path;

/// What each dimension after width and height is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Slot {
    Z,
    Channel,
    Time,
    /// A dimension of one plane.
    Single,
}

/// Where the channels of a channel image are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ChannelSource {
    /// Each channel is a plane of the channel dimension.
    Planes,
    /// Each channel is a sample of the pixels.
    Samples,
}

/// What the pixels of an image are.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum Pixels {
    /// 8-bit RGB (brightfield).
    Rgb,
    /// Channels of one sample type.
    Channels {
        channels: Vec<ChannelInfo>,
        source: ChannelSource,
    },
}

/// The focal planes of an image.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Focus {
    pub planes: u32,
    /// Position of the first plane and distance between planes, in
    /// micrometres, when the file says.
    pub start_um: Option<f64>,
    pub step_um: Option<f64>,
}

impl Focus {
    /// The plane to open at: the one nearest the focus position (0 µm)
    /// when the file says where the planes are, else the middle one.
    pub(super) fn initial_plane(&self) -> u32 {
        let last = self.planes.saturating_sub(1);
        match (self.start_um, self.step_um) {
            (Some(start), Some(step)) if step.abs() > 1e-12 => {
                (-start / step).round().clamp(0.0, f64::from(last)) as u32
            }
            _ => last / 2,
        }
    }
}

/// A scanned image eov can show.
pub(super) struct Image {
    /// Its index in [`Document::stacks`](super::metadata::Document::stacks).
    pub stack: usize,
    pub ets: Ets,
    /// What each of the file's dimensions after width and height is.
    pub slots: Vec<Slot>,
    pub pixels: Pixels,
    pub focus: Focus,
    pub time_points: u32,
}

/// `dims` without its trailing dimensions of one plane.
pub(super) fn trim_single(dims: &[u32]) -> &[u32] {
    let len = dims
        .iter()
        .rposition(|&size| size != 1)
        .map_or(0, |i| i + 1);
    &dims[..len]
}

impl Image {
    /// Opens the image `stack` (the `index`-th of the document) of the
    /// slide `name` from `file`.
    pub(super) fn open(name: &str, index: usize, stack: &Stack, file: &Path) -> Result<Self> {
        let ets = Ets::open(
            file,
            &ets::Hints {
                size: stack.size,
                extra: stack.dims.clone(),
            },
        )?;
        let format = ets.format;
        if let Some(why) = format.unsupported() {
            return Err(Error::Unsupported(format!(
                "{name}: {why} in {}",
                ets.name()
            )));
        }
        if format.compression == Compression::Raw
            && format.components > 1
            && ets.component_order != 1
        {
            return Err(Error::Unsupported(format!(
                "{name}: uncompressed colour tiles with component order {} in {}",
                ets.component_order,
                ets.name()
            )));
        }
        check_tiles(name, &ets)?;

        // The dimensions after width and height, as the .vsi file describes
        // them (when it describes the ones the .ets file has).
        let described = trim_single(&stack.dims) == trim_single(&ets.extra);
        let mut slots = Vec::with_capacity(ets.extra.len());
        let mut focus = Focus {
            planes: 1,
            start_um: None,
            step_um: None,
        };
        let mut channels = None;
        let mut time_points = 1u32;
        let mut has_z = false;
        for (position, &size) in ets.extra.iter().enumerate() {
            let meaning = described
                .then(|| stack.meanings.get(position))
                .flatten()
                .unwrap_or(&Meaning::Unknown);
            let slot = match meaning {
                Meaning::Z { start_um, step_um } if !has_z => {
                    has_z = true;
                    focus = Focus {
                        planes: size,
                        start_um: *start_um,
                        step_um: *step_um,
                    };
                    Slot::Z
                }
                Meaning::Channel(meta) if channels.is_none() => {
                    channels = Some((size, meta.clone()));
                    Slot::Channel
                }
                Meaning::Time if time_points == 1 => {
                    time_points = size;
                    Slot::Time
                }
                _ if size == 1 => Slot::Single,
                _ => {
                    return Err(Error::Unsupported(format!(
                        "{name}: the image {} has a dimension of {size} planes that the .vsi \
                         file does not describe",
                        stack.label()
                    )));
                }
            };
            slots.push(slot);
        }
        let channel_planes = channels.as_ref().map_or(1, |(size, _)| *size);
        let components = format.components;
        let pixels =
            if format.sample_type == SampleType::U8 && components == 3 && channel_planes == 1 {
                Pixels::Rgb
            } else if components == 1 {
                let meta = channels.map(|(_, meta)| meta).unwrap_or_default();
                let infos = (0..channel_planes as usize)
                    .map(|index| {
                        let meta = meta.get(index).cloned().unwrap_or_default();
                        let fallback = stack.channel_name.clone().filter(|_| channel_planes == 1);
                        channel_info(
                            meta.name
                                .or(fallback)
                                .unwrap_or_else(|| format!("Channel {}", index + 1)),
                            meta.color,
                            meta.emission_nm,
                        )
                    })
                    .collect();
                Pixels::Channels {
                    channels: infos,
                    source: ChannelSource::Planes,
                }
            } else if components == 3 && channel_planes == 1 {
                let infos = [
                    ("Red", [255, 0, 0]),
                    ("Green", [0, 255, 0]),
                    ("Blue", [0, 0, 255]),
                ]
                .into_iter()
                .map(|(name, color)| channel_info(name.to_string(), Some(color), None))
                .collect();
                Pixels::Channels {
                    channels: infos,
                    source: ChannelSource::Samples,
                }
            } else {
                return Err(Error::Unsupported(format!(
                    "{name}: images of {components} {} samples per pixel{}",
                    format.sample_type.name(),
                    if channel_planes > 1 {
                        format!(" in {channel_planes} channels")
                    } else {
                        String::new()
                    }
                )));
            };
        Ok(Self {
            stack: index,
            ets,
            slots,
            pixels,
            focus,
            time_points,
        })
    }

    /// Why `other` cannot be shown with this image on one canvas, if it
    /// cannot.
    pub(super) fn mismatch(&self, other: &Self) -> Option<&'static str> {
        let (a, b) = (&self.ets.format, &other.ets.format);
        if a.components != b.components || a.sample_type != b.sample_type {
            return Some("another pixel format");
        }
        if trim_single(&self.ets.extra) != trim_single(&other.ets.extra)
            || self.focus.planes != other.focus.planes
            || self.time_points != other.time_points
        {
            return Some("other focal planes, channels or time points");
        }
        let names = |pixels: &Pixels| match pixels {
            Pixels::Rgb => Vec::new(),
            Pixels::Channels { channels, .. } => channels.iter().map(|c| c.name.clone()).collect(),
        };
        if names(&self.pixels) != names(&other.pixels) {
            return Some("other channels");
        }
        if matches!(self.pixels, Pixels::Rgb) != matches!(other.pixels, Pixels::Rgb) {
            return Some("another kind of image");
        }
        None
    }
}

fn channel_info(name: String, color: Option<[u8; 3]>, emission_nm: Option<f64>) -> ChannelInfo {
    ChannelInfo {
        index: 0,
        name,
        color,
        fluor: None,
        emission_nm: emission_nm.filter(|nm| (100.0..=2000.0).contains(nm)),
        excitation_nm: None,
        stats: ChannelStats::default(),
    }
}

/// Checks that a tile of the coarsest level holds what the file says, so
/// a file whose tiles eov cannot decode fails to open rather than tile by
/// tile.
fn check_tiles(name: &str, ets: &Ets) -> Result<()> {
    let level = ets.levels.len() as u32 - 1;
    let Some(index) = ets.any_tile(level) else {
        return Ok(());
    };
    let data = ets.read_tile(index).map_err(|error| {
        Error::InvalidFormat(format!(
            "{name}: a tile of {} is unreadable: {error}",
            ets.name()
        ))
    })?;
    if let Err(why) = ets.format.check(&data) {
        return Err(match Compression::sniff(&data) {
            Some(found @ Compression::LosslessJpeg) => Error::Unsupported(format!(
                "{name}: {} tiles in {} (eov has no {} decoder)",
                found.name(),
                ets.name(),
                found.name()
            )),
            Some(Compression::Jpeg2000) => {
                Error::Unsupported(format!("{name}: {}: {why}", ets.name()))
            }
            _ => Error::InvalidFormat(format!("{name}: {}: {why}", ets.name())),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slides_open_at_the_focus_position() {
        let focus = |planes, start_um, step_um| Focus {
            planes,
            start_um,
            step_um,
        };
        assert_eq!(focus(5, Some(-2.3625), Some(1.18125)).initial_plane(), 2);
        assert_eq!(focus(5, Some(2.0), Some(-1.0)).initial_plane(), 2);
        assert_eq!(
            focus(3, Some(5.0), Some(1.0)).initial_plane(),
            0,
            "all above focus"
        );
        assert_eq!(focus(3, Some(-100.0), Some(1.0)).initial_plane(), 2);
        assert_eq!(focus(4, None, None).initial_plane(), 1);
        assert_eq!(focus(1, None, None).initial_plane(), 0);
        assert_eq!(focus(3, Some(0.0), Some(0.0)).initial_plane(), 1);
        assert_eq!(focus(0, None, None).initial_plane(), 0);
    }
}
