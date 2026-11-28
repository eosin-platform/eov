//! DICOM whole-slide images (VL Whole Slide Microscopy Image Storage) that
//! OpenSlide refuses, above all series with several focal planes
//! (Z-stacks).
//!
//! OpenSlide reads DICOM series of one focal plane. It refuses a series in
//! which an image has more than one (Total Pixel Matrix Focal Planes > 1)
//! and one in which two images of one size are not parts of a
//! concatenation, such as one image per focal plane or optical path; it
//! reads a `TILED_SPARSE` image of several planes as if it had one (the
//! last frame of each position). Images whose frames lie off the tile grid
//! it opens, but cannot read. Those series are [`Claim::Own`]ed when eov can
//! read them; other whole-slide images go to OpenSlide first and here only
//! if it fails (a [`Claim::Fallback`]). Frames of different places at
//! different Z offsets are not several focal planes (they may follow the
//! focus found at each place); frames of one place at different Z offsets
//! are.
//! Other DICOM files (annotations, reports, segmentations) are not
//! claimed.
//!
//! - [`part10`] parses the files (explicit and implicit VR little endian),
//!   [`dict`] is the part of the data dictionary it needs.
//! - [`series`] finds the instances of a series in the folder of one of
//!   them and describes it: levels, focal planes, optical paths,
//!   associated images.
//! - [`frames`] finds the frames in the (encapsulated or native) pixel
//!   data; [`reader`] decodes them (JPEG, JPEG 2000 and uncompressed, 8
//!   bits per sample) and pastes them where the layout says.
//! - [`properties`] publishes the attributes of the level-0 image as
//!   `dicom.*` properties, as OpenSlide does.
//!
//! Besides the attributes, these properties describe the series:
//!
//! | Key | Value |
//! |---|---|
//! | `dicom.focal-planes` | number of focal planes (when more than one) |
//! | `dicom.focal-plane[i].z-offset-um` | Z offset of plane `i` in µm (when known), from the plane nearest the glass to the one nearest the cover slip; where a file gives a spacing of the planes but no offset of the first, the first counts as 0 |
//! | `dicom.optical-paths` | number of optical paths (when more than one) |
//! | `dicom.optical-path-shown` | identifier of the optical path shown (when there are several) |
//!
//! The slide's comment says when the series has other optical paths than
//! the one shown. The slide's identity is its series: `openslide.quickhash-1`
//! is OpenSlide's (the hash of the Series Instance UID), so that it is the
//! same whichever reader opens the series.

pub(crate) mod dict;
pub(crate) mod frames;
pub(crate) mod part10;
pub(crate) mod properties;
pub(crate) mod reader;
pub(crate) mod series;
#[cfg(test)]
mod tests;

use super::Claim;
use super::raster::{RasterKind, RasterLevel, RasterSlide, TileCache};
use crate::dataset::{DICOM_WSI_SOP_CLASS, DicomHeader};
use crate::wsi::AssociatedImage;
use crate::wsi::metadata;
use crate::wsi::source::Opened;
use crate::{Error, Result};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::Path;

/// Whether `path` is a file of this reader: a whole-slide image series that
/// OpenSlide cannot show and eov can (several focal planes, frames off the
/// tile grid: [`Claim::Own`]), another whole-slide image
/// ([`Claim::Fallback`]), or neither.
pub(crate) fn claim(path: &Path) -> Claim {
    let Some(header) = DicomHeader::read(path, 1 << 16) else {
        return Claim::No;
    };
    if header.non_slide_reason().is_some() {
        return Claim::No;
    }
    if header.sop_class_uid.as_deref() != Some(DICOM_WSI_SOP_CLASS) {
        return Claim::No;
    }
    if series::needs_eov(path) {
        Claim::Own
    } else {
        Claim::Fallback
    }
}

/// Opens the series of the DICOM whole-slide image at `path`.
pub(crate) fn open(path: &Path) -> Result<Opened> {
    let instances = series::load(path)?;
    let described = series::describe(&instances)?;
    let primary = instances
        .get(described.primary)
        .or(instances.first())
        .ok_or_else(|| Error::InvalidFormat("the series has no images".into()))?;
    let quickhash = primary.series_uid().map(|uid| quickhash(&uid));
    let mut opened = super::raster::open(path, slide(primary, described))?;
    // OpenSlide's identity of a DICOM series, so that a slide keeps its key
    // whichever reader opens it.
    if let Some(quickhash) = quickhash {
        opened
            .property_map
            .insert("openslide.quickhash-1".into(), quickhash.clone());
        opened.properties.quickhash1 = Some(quickhash);
    }
    Ok(opened)
}

/// OpenSlide's quickhash-1 of a DICOM series: SHA-256 of its Series Instance
/// UID (and the NUL that ends the string).
fn quickhash(series_uid: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(series_uid.as_bytes());
    hasher.update([0]);
    crate::file_id::hex_digest(&hasher.finalize().into())
}

/// The raster slide of a described series, with the attributes of
/// `primary`.
fn slide(primary: &series::Instance, described: series::Series) -> RasterSlide {
    let series::Series {
        levels,
        planes,
        initial_plane,
        associated,
        path,
        paths,
        ..
    } = described;
    let base = levels
        .first()
        .map_or((1, 1), |level| (level.width, level.height));
    let raster_levels: Vec<RasterLevel> = levels
        .iter()
        .map(|level| {
            RasterLevel::sized(level.width, level.height, base)
                .with_tiles(level.tile.0, level.tile.1)
        })
        .collect();

    let mut properties = BTreeMap::new();
    properties::publish(&primary.parsed.meta, primary.data(), &mut properties);
    if planes.len() > 1 {
        properties.insert("dicom.focal-planes".into(), planes.len().to_string());
        for (index, plane) in planes.iter().enumerate() {
            if let Some(micrometres) = plane.micrometres() {
                properties.insert(
                    format!("dicom.focal-plane[{index}].z-offset-um"),
                    micrometres.to_string(),
                );
            }
        }
    }
    let comment = (paths > 1).then(|| {
        properties.insert("dicom.optical-paths".into(), paths.to_string());
        properties.insert("dicom.optical-path-shown".into(), path.clone());
        format!(
            "The DICOM series has {paths} optical paths; eov shows one ({}).",
            if path.is_empty() { "unnamed" } else { &path }
        )
    });

    let icc_profile = primary.icc_profile(Some(&path));
    let associated_images = associated
        .iter()
        .map(|image| AssociatedImage {
            name: image.name.to_string(),
            width: image.width,
            height: image.height,
            icc_profile_size: image
                .icc_profile
                .as_ref()
                .map(|profile| profile.len() as u64),
        })
        .collect();
    let scan_date = metadata::parse_scan_date(&properties);
    let stain = metadata::extract_stain_metadata(&properties);
    let spacing = primary.pixel_spacing();
    let objective_power = primary.objective_power(Some(&path));
    let reader = reader::DicomReader {
        levels,
        associated,
        icc_profile: icc_profile.clone(),
        cache: TileCache::new(),
    };
    let mut slide = RasterSlide::new(Box::new(reader), raster_levels, RasterKind::Rgb, "dicom");
    slide.focal_planes = u32::try_from(planes.len()).unwrap_or(u32::MAX).max(1);
    slide.initial_focal_plane = initial_plane;
    // Pixel Spacing is row spacing, then column spacing, in millimetres.
    slide.mpp_x = spacing.map(|(_, column)| column * 1000.0);
    slide.mpp_y = spacing.map(|(row, _)| row * 1000.0);
    slide.objective_power = objective_power;
    slide.scan_date = scan_date;
    slide.stain = stain;
    slide.comment = comment;
    slide.properties = properties;
    slide.associated_images = associated_images;
    slide.icc_profile_size = icc_profile.as_ref().map(|profile| profile.len() as u64);
    slide
}
