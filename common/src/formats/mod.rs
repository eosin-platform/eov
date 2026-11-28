//! eov's own readers for slide formats that OpenSlide does not read, or
//! reads only in part.
//!
//! | Module | Format | When eov's reader is used |
//! |---|---|---|
//! | [`vsi`] | Olympus/Evident cellSens VSI (`.vsi` + `.ets`) | always |
//! | [`lif`] | Leica LIF | always |
//! | [`isyntax`] | Philips iSyntax | always |
//! | [`czi`] | Zeiss CZI | fluorescence (OpenSlide reads brightfield CZI) |
//! | [`dicom`] | DICOM whole-slide images | multi-focal series (OpenSlide refuses them) |
//! | [`zplanes`] | the other focal planes of NDPI and VMS slides | on top of OpenSlide, which reads one plane |
//!
//! A reader recognises its files ([`Claim`]) and describes an opened slide
//! as a [`raster::RasterSlide`]: its levels, focal planes, time points and
//! either colour or channels, plus a [`raster::RasterReader`] that decodes
//! regions of a level. [`raster`] turns that into the
//! [`SlideSource`](crate::wsi::source::SlideSource) every other part of eov
//! reads through, the same way for every reader: level-0 coordinates, areas
//! without data, alpha modes, channel compositing with the slide's
//! [`ChannelDisplay`](crate::channels::ChannelDisplay), focal planes, time
//! points and pinned reads. Decoded tiles go to the process-wide cache of
//! decoded tiles ([`raster::TileCache`]).
//!
//! Readers parse files that come from anywhere: every size, count and
//! offset read from a file is checked before it is used, allocations are
//! bounded, and a file that cannot be read fails to open with an error
//! that says what eov could not read, never with a panic.

// The readers are being written; until they all use the framework, parts
// of it are unused.
#![allow(dead_code)]

pub(crate) mod czi;
pub(crate) mod dicom;
pub(crate) mod isyntax;
pub(crate) mod jp2k;
pub(crate) mod jpeg;
pub(crate) mod lif;
pub(crate) mod raster;
pub(crate) mod vsi;
pub(crate) mod zplanes;

use crate::Result;
use crate::wsi::source::Opened;
use std::path::Path;

/// How a built-in reader relates to a file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Claim {
    /// Not a file of this reader.
    No,
    /// This reader opens the file; OpenSlide is not asked.
    Own,
    /// OpenSlide opens the file if it can; this reader if it cannot.
    Fallback,
}

/// A slide format eov reads itself.
pub(crate) struct Format {
    /// The format's name, for logs and messages ("Olympus VSI").
    pub name: &'static str,
    /// The extensions of its files, lower case, without the dot.
    pub extensions: &'static [&'static str],
    /// Whether `path` (a file with one of the extensions) is this reader's.
    /// Reads at most a header; never fails.
    pub claim: fn(&Path) -> Claim,
    pub open: fn(&Path) -> Result<Opened>,
}

/// The formats eov reads itself, besides OME-TIFF and QPTIFF.
pub(crate) static FORMATS: &[Format] = &[
    Format {
        name: "Olympus VSI",
        extensions: &["vsi"],
        claim: vsi::claim,
        open: vsi::open,
    },
    Format {
        name: "Leica LIF",
        extensions: &["lif"],
        claim: lif::claim,
        open: lif::open,
    },
    Format {
        name: "Philips iSyntax",
        extensions: &["isyntax"],
        claim: isyntax::claim,
        open: isyntax::open,
    },
    Format {
        name: "Zeiss CZI",
        extensions: &["czi"],
        claim: czi::claim,
        open: czi::open,
    },
    Format {
        name: "DICOM",
        extensions: &["dcm"],
        claim: dicom::claim,
        open: dicom::open,
    },
];

/// Every extension a built-in reader opens (lower case, without the dot,
/// sorted). OpenSlide reads some of them too.
pub fn extensions() -> Vec<&'static str> {
    let mut extensions: Vec<&'static str> = FORMATS
        .iter()
        .flat_map(|format| format.extensions.iter().copied())
        .collect();
    extensions.sort_unstable();
    extensions.dedup();
    extensions
}

fn extension_of(path: &Path) -> Option<String> {
    path.extension()
        .map(|extension| extension.to_string_lossy().to_ascii_lowercase())
}

/// The format of `path`, with its claim, when a built-in reader claims it.
pub(crate) fn claimed(path: &Path) -> Option<(&'static Format, Claim)> {
    let extension = extension_of(path)?;
    FORMATS
        .iter()
        .filter(|format| format.extensions.contains(&extension.as_str()))
        .map(|format| (format, (format.claim)(path)))
        .find(|(_, claim)| *claim != Claim::No)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extensions_are_lower_case_and_unique() {
        let all = extensions();
        assert!(all.contains(&"vsi") && all.contains(&"czi"));
        for extension in &all {
            assert_eq!(*extension, extension.to_ascii_lowercase());
            assert!(!extension.starts_with('.'));
        }
        let mut sorted = all.clone();
        sorted.dedup();
        assert_eq!(sorted, all);
    }

    #[test]
    fn files_nobody_claims_are_left_to_openslide() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("slide.svs");
        std::fs::write(&path, b"not a slide").unwrap();
        assert!(claimed(&path).is_none());
        assert!(claimed(Path::new("no-extension")).is_none());
    }
}
