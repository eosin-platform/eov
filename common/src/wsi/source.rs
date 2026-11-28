//! The backends a [`WsiFile`](super::WsiFile) reads slides through.
//!
//! [`open`] picks one per file: eov's own readers ([`crate::formats`]) for
//! the formats they claim (VSI, LIF, iSyntax, fluorescence CZI,
//! multi-focal DICOM), eov's OME-TIFF reader ([`crate::ome_tiff`]) for
//! OME-TIFF and Akoya QPTIFF, recognised by their extensions or by OME-XML
//! or PerkinElmer-QPI XML in the first ImageDescription, and OpenSlide
//! ([`super::openslide_source`]) for everything else, with the focal planes
//! it leaves out of NDPI and VMS Z-stacks added by
//! [`crate::formats::zplanes`]. A file OpenSlide cannot open goes to a
//! built-in reader that reads what OpenSlide does not, then to an external
//! reader that claims its extension ([`super::external`]: plugins' slide
//! sources). The rest of eov only sees `WsiFile`: a backend reads regions
//! of real levels and associated images, and `WsiFile` builds synthetic
//! levels, thumbnails and tiles on top, the same way for every backend.

use super::{AlphaMode, AssociatedImage, SlideHealth, WsiProperties};
use crate::channels::{ChannelDisplay, ChannelSet, Compositor};
use crate::imaging::RgbaImageData;
use crate::{Error, Result};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use tracing::{debug, warn};

/// What a source's reads show at one moment (focal plane, time point,
/// channel display), so a long read such as a copy or an export keeps
/// showing it while the viewer moves on (see [`crate::WsiFile::pinned`]).
#[derive(Clone)]
pub(crate) struct Pin {
    pub focal_plane: u32,
    pub time_point: u32,
    /// The channel display of a multichannel slide.
    pub compositor: Option<Arc<Compositor>>,
}

/// A region of a real level: `x`, `y` in level-0 pixels (may be negative),
/// `width` x `height` pixels of `level`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Region {
    pub x: i64,
    pub y: i64,
    pub level: u32,
    pub width: u32,
    pub height: u32,
}

/// Reads one slide. Shared by every clone of a `WsiFile` and called from
/// any thread, so implementations synchronise internally.
pub(crate) trait SlideSource: Send + Sync {
    /// Reads `region` into `out` (`width * height * 4` bytes) as RGBA in
    /// `mode`. The caller has checked the level and the size. Areas
    /// without image data read as transparent, or as the slide's
    /// background colour when composited.
    fn read_region_into(&self, region: Region, mode: AlphaMode, out: &mut [u8]) -> Result<()>;

    /// Decodes the associated image `name`, which the caller has checked
    /// exists and is not too large.
    fn read_associated_image(&self, name: &str, mode: AlphaMode) -> Result<RgbaImageData>;

    /// The slide's ICC profile.
    fn icc_profile(&self) -> Result<Option<Vec<u8>>>;

    /// The ICC profile of an associated image.
    fn associated_image_icc_profile(&self, name: &str) -> Result<Option<Vec<u8>>>;

    fn health(&self) -> SlideHealth;

    /// Forgets regions remembered as unreadable.
    fn clear_bad_regions(&self);

    /// The channels of a multichannel slide; `None` for RGB slides.
    fn channels(&self) -> Option<&ChannelSet> {
        None
    }

    /// How the channels are drawn now.
    fn channel_display(&self) -> Option<ChannelDisplay> {
        None
    }

    /// How the channels are drawn when the slide opens.
    fn default_channel_display(&self) -> Option<ChannelDisplay> {
        None
    }

    /// Focal planes the slide has (Z-stacks; 1 for most slides).
    fn focal_planes(&self) -> u32 {
        1
    }

    /// The focal plane reads come from.
    fn focal_plane(&self) -> u32 {
        0
    }

    /// Reads come from focal plane `z` from now on.
    fn set_focal_plane(&self, z: u32) -> Result<()> {
        if z == 0 {
            Ok(())
        } else {
            Err(Error::InvalidArgument(
                "the slide has one focal plane".to_string(),
            ))
        }
    }

    /// What reads show now, for sources whose pixels can change (planes,
    /// channel displays); `None` for the others.
    fn pin(&self) -> Option<Pin> {
        None
    }

    /// [`read_region_into`](Self::read_region_into), showing `pin` rather
    /// than what reads show now.
    fn read_pinned_into(
        &self,
        region: Region,
        mode: AlphaMode,
        out: &mut [u8],
        _pin: &Pin,
    ) -> Result<()> {
        self.read_region_into(region, mode, out)
    }

    /// Time points the slide has (time series; 1 for most slides).
    fn time_points(&self) -> u32 {
        1
    }

    /// The time point reads come from.
    fn time_point(&self) -> u32 {
        0
    }

    /// Reads come from time point `t` from now on.
    fn set_time_point(&self, t: u32) -> Result<()> {
        if t == 0 {
            Ok(())
        } else {
            Err(Error::InvalidArgument(
                "the slide has one time point".to_string(),
            ))
        }
    }

    /// Changes how the channels are drawn, for every later read.
    fn set_channel_display(&self, _display: ChannelDisplay) -> Result<()> {
        Err(Error::InvalidArgument(
            "the slide has no channels to display".to_string(),
        ))
    }

    /// For a slide opened from a URI, the key its annotations and results
    /// are kept under: the reader's stable id of the image, or the URI.
    /// `None` for files, which are identified by their content.
    fn remote_identity(&self) -> Option<String> {
        None
    }

    /// The files the slide consists of, when the reader lists them (a
    /// plugin's `SlideInfo::member_files`); `None` leaves them to
    /// [`crate::file_id::slide_member_files`].
    fn member_files(&self) -> Option<Vec<std::path::PathBuf>> {
        None
    }

    /// The OpenSlide handle behind the source, for tests that poison it.
    #[cfg(test)]
    fn openslide_handle(&self) -> Option<&super::health::HandleCell> {
        None
    }
}

/// A slide opened by a backend: the source and what it read up front.
pub(crate) struct Opened {
    pub source: Box<dyn SlideSource>,
    pub properties: WsiProperties,
    pub property_map: BTreeMap<String, String>,
    pub associated_images: Vec<AssociatedImage>,
}

/// Opens the slide at `uri` (a [`super::location`] URI whose scheme is
/// `scheme`) with the plugin that declares the scheme.
pub(crate) fn open_uri(location: &Path, uri: &str, scheme: &str) -> Result<Opened> {
    match super::external::opener_for_scheme(scheme) {
        Some(opener) => super::external::open_uri(location, uri, opener.as_ref()),
        None => Err(Error::UnsupportedFormat(format!(
            "no installed plugin opens {scheme}:// slides"
        ))),
    }
}

/// Opens `path` with the backend that reads it.
///
/// OME-TIFF goes to eov's reader. If that fails, OpenSlide is tried too
/// (it reads some RGB OME-TIFFs, e.g. with compressions eov does not
/// decode); when both fail, the OME-TIFF reader's error says more.
pub(crate) fn open(path: &Path) -> Result<Opened> {
    let claimed = crate::formats::claimed(path);
    if let Some((format, crate::formats::Claim::Own)) = claimed {
        debug!(
            "Opening {} with eov's {} reader",
            path.display(),
            format.name
        );
        return (format.open)(path);
    }
    if crate::ome_tiff::has_own_extension(path) || crate::ome_tiff::is_own_tiff(path) {
        match crate::ome_tiff::open(path) {
            Ok(opened) => return Ok(opened),
            Err(ome_error) => {
                debug!("OME-TIFF reader failed: {ome_error}; trying OpenSlide");
                return match super::openslide_source::open(path) {
                    Ok(opened) => {
                        warn!(
                            "{} is read by OpenSlide, without its OME metadata: {ome_error}",
                            path.file_name().unwrap_or_default().to_string_lossy()
                        );
                        Ok(opened)
                    }
                    Err(_) => Err(ome_error),
                };
            }
        }
    }
    match super::openslide_source::open(path) {
        Ok(opened) => Ok(crate::formats::zplanes::extend(path, opened)),
        Err(error) => {
            // What OpenSlide does not read of a format eov reads too.
            if let Some((format, crate::formats::Claim::Fallback)) = claimed {
                match (format.open)(path) {
                    Ok(opened) => return Ok(opened),
                    // The reader knows the file and says what it cannot
                    // decode: more useful than OpenSlide's message.
                    Err(own @ Error::Unsupported(_)) => return Err(own),
                    Err(own) => debug!("eov's {} reader failed too: {own}", format.name),
                }
            }
            // Formats eov does not read: a plugin's slide source may.
            match super::external::opener_for(path) {
                Some(opener) => super::external::open(path, opener.as_ref()),
                None => Err(error),
            }
        }
    }
}
