//! The focal planes of NDPI and VMS Z-stacks that OpenSlide does not show
//! (it reads the middle plane only).
//!
//! Not written yet: [`extend`] returns the slide as OpenSlide opened it.

use crate::wsi::source::Opened;
use std::path::Path;

/// `opened`, a slide OpenSlide opened from `path`, with the focal planes
/// OpenSlide leaves out, when it has any; otherwise as it is. Never fails:
/// planes that cannot be read are left out with a warning in the log.
pub(crate) fn extend(_path: &Path, opened: Opened) -> Opened {
    opened
}
