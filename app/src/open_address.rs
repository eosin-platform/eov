//! Open Address…: a slide on an image server, opened by its address
//! (`omero://server/image/1`) through the plugin that declares the scheme
//! (see `eov_common::wsi::location` and the plugin API's "Slide formats").
//! The open menu offers it once an installed plugin declares a scheme;
//! plugins with a browser of their own open addresses with
//! `Host::open_file`.

use crate::AppWindow;
use eov_common::wsi::{external, location};
use eov_plugin_api::i18n::{isolate, tr};
use std::path::PathBuf;

/// Whether any installed plugin opens slide addresses.
pub(crate) fn offered() -> bool {
    !external::external_schemes().is_empty()
}

/// The schemes plugins open, as they start an address (`omero://`).
fn listed_schemes() -> String {
    external::external_schemes()
        .iter()
        .map(|scheme| format!("{scheme}://"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// What the dialog says above the field.
fn hint() -> String {
    // Translators: in the Open Address dialog; after "with", the beginnings
    // of the addresses the installed plugins open, such as "omero://".
    tr!(
        "The address of a slide on an image server. Installed plugins open addresses that start with {}.",
        isolate(listed_schemes())
    )
}

/// Shows the dialog, with the address typed last time.
pub(crate) fn show(ui: &AppWindow) {
    ui.set_open_address_hint(hint().into());
    ui.set_open_address_visible(true);
}

/// The slide `text` names, or why it names none (in the interface's
/// language).
pub(crate) fn checked(text: &str) -> Result<PathBuf, String> {
    let text = text.trim();
    let Some(scheme) = location::uri_scheme_of(text) else {
        // Translators: in the Open Address dialog, when what was typed is
        // not an address such as omero://server/image/1.
        return Err(tr!(
            "{} is not the address of a slide (scheme://…)",
            isolate(text)
        ));
    };
    if !external::external_schemes().contains(&scheme) {
        return Err(tr!(
            "No installed plugin opens {} addresses",
            isolate(format!("{scheme}://"))
        ));
    }
    Ok(PathBuf::from(text))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_addresses_a_plugin_opens_are_accepted() {
        assert!(checked("/slides/a.svs").is_err());
        assert!(checked("not an address").is_err());
        let refused = checked("nosuchscheme://server/1").unwrap_err();
        assert!(refused.contains("nosuchscheme://"), "{refused}");
    }
}
