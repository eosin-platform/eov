//! Olympus/Evident cellSens VSI slides (`.vsi`, with their `.ets` image files).
//!
//! Not written yet: [`claim`] claims no file.

use super::Claim;
use crate::wsi::source::Opened;
use crate::{Error, Result};
use std::path::Path;

/// Whether `path` is a file of this reader.
pub(crate) fn claim(_path: &Path) -> Claim {
    Claim::No
}

/// Opens `path`.
pub(crate) fn open(path: &Path) -> Result<Opened> {
    Err(Error::UnsupportedFormat(format!(
        "{}: eov cannot read Olympus VSI files yet",
        path.file_name().unwrap_or_default().to_string_lossy()
    )))
}
