//! Where a slide comes from: a file, or a URI (`omero://server/image/1`)
//! that a plugin's slide source reads.
//!
//! eov names a slide by a [`Path`] everywhere (tabs, recent files, scripts,
//! links). A slide opened from a URI keeps the URI, exactly as given, as
//! its path: [`uri_scheme`] tells the two apart. Such a path never touches
//! the file system: [`WsiFile::open`](crate::WsiFile::open) hands it to the
//! plugin that declares its scheme, and the slide's identity comes from the
//! plugin ([`crate::file_id::SlideIdentity`]).
//!
//! `file://` URIs are not slide URIs: they name files, and eov decodes them
//! to paths before opening them.

use std::path::Path;

/// Longest URI eov accepts as a slide location.
pub const MAX_URI_LEN: usize = 8192;

/// The scheme of a slide URI, lower case: `scheme://…` where the scheme is
/// a letter followed by letters, digits, `+`, `-` or `.`, at least two
/// characters long (so that `C://x` stays a Windows path), and is not
/// `file`.
pub fn uri_scheme_of(text: &str) -> Option<String> {
    let (scheme, rest) = text.split_once(':')?;
    if scheme.len() < 2
        || text.len() > MAX_URI_LEN
        || !rest.starts_with("//")
        || !scheme.starts_with(|c: char| c.is_ascii_alphabetic())
        || !scheme
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
        || text.chars().any(char::is_control)
    {
        return None;
    }
    let scheme = scheme.to_ascii_lowercase();
    (scheme != "file").then_some(scheme)
}

/// The scheme of `path` when it is a slide URI (see [`uri_scheme_of`]).
pub fn uri_scheme(path: &Path) -> Option<String> {
    uri_scheme_of(path.to_str()?)
}

/// Whether `path` is a slide URI rather than a file path.
pub fn is_uri(path: &Path) -> bool {
    uri_scheme(path).is_some()
}

/// The host of a slide URI (`server` in `omero://user@server:4064/x`),
/// lower case, if it names one.
pub fn uri_host(path: &Path) -> Option<String> {
    let text = path.to_str()?;
    uri_scheme_of(text)?;
    let after = text.split_once("://")?.1;
    let authority = after.split(['/', '?', '#']).next().unwrap_or_default();
    let host_port = authority.rsplit('@').next().unwrap_or_default();
    let host = if let Some(bracketed) = host_port.strip_prefix('[') {
        bracketed.split(']').next().unwrap_or_default()
    } else {
        host_port.split(':').next().unwrap_or_default()
    };
    (!host.is_empty()).then(|| host.to_ascii_lowercase())
}

/// `path` for messages and logs: a slide URI without any user name or
/// password in it (`omero://server/x` for `omero://me:secret@server/x`),
/// a file path as it is.
pub fn redacted(path: &Path) -> String {
    let Some(text) = path.to_str().filter(|text| uri_scheme_of(text).is_some()) else {
        return path.display().to_string();
    };
    let Some((scheme, after)) = text.split_once("://") else {
        return text.to_string();
    };
    let end = after.find(['/', '?', '#']).unwrap_or(after.len());
    let (authority, rest) = after.split_at(end);
    match authority.rfind('@') {
        Some(at) => format!("{scheme}://{}{rest}", &authority[at + 1..]),
        None => text.to_string(),
    }
}

/// A short name for a slide: the file name, or for a URI its last path
/// segment (percent-decoded), else its host, else the URI.
pub fn display_name(path: &Path) -> String {
    let Some(text) = path.to_str().filter(|text| uri_scheme_of(text).is_some()) else {
        return path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.display().to_string());
    };
    let after = text
        .split_once("://")
        .map(|(_, after)| after)
        .unwrap_or(text);
    let without_fragment = after.split('#').next().unwrap_or_default();
    let (address, query) = without_fragment
        .split_once('?')
        .unwrap_or((without_fragment, ""));
    let mut segments = address.split('/');
    let _authority = segments.next();
    if let Some(last) = segments.rev().find(|segment| !segment.is_empty()) {
        return percent_decoded(last);
    }
    if !query.is_empty() {
        return percent_decoded(query);
    }
    uri_host(path).unwrap_or_else(|| redacted(path))
}

/// `text` with `%XX` escapes decoded (lossily, as UTF-8); malformed
/// escapes stay as they are.
fn percent_decoded(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(high), Some(low)) = (hex(bytes[i + 1]), hex(bytes[i + 2]))
        {
            out.push(high << 4 | low);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex(byte: u8) -> Option<u8> {
    (byte as char).to_digit(16).map(|digit| digit as u8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uris_are_told_from_paths() {
        assert_eq!(
            uri_scheme(Path::new("omero://server/image/1")),
            Some("omero".into())
        );
        assert_eq!(
            uri_scheme_of("DICOMweb+HTTPS://pacs/studies/1"),
            Some("dicomweb+https".into())
        );
        for path in [
            "/home/me/slide.svs",
            "C://slide.svs",
            "C:\\slides\\a.svs",
            "relative/omero://x",
            "file:///home/me/slide.svs",
            "omero:/one-slash",
            "1omero://x",
            "om ero://x",
            "",
        ] {
            assert!(!is_uri(Path::new(path)), "{path}");
        }
        assert!(uri_scheme_of(&format!("omero://{}", "a".repeat(MAX_URI_LEN))).is_none());
        assert!(uri_scheme_of("omero://x\ny").is_none());
    }

    #[test]
    fn hosts_names_and_redaction() {
        let uri = Path::new("omero://me:secret@Server.Example:4064/webclient/img%20one?x=1#top");
        assert_eq!(uri_host(uri), Some("server.example".into()));
        assert_eq!(
            redacted(uri),
            "omero://Server.Example:4064/webclient/img%20one?x=1#top"
        );
        assert_eq!(display_name(uri), "img one");
        assert_eq!(
            uri_host(Path::new("dicomweb://[::1]:8080/s")),
            Some("::1".into())
        );
        assert_eq!(display_name(Path::new("omero://server/")), "server");
        assert_eq!(
            display_name(Path::new("omero://server/?show=image-12")),
            "show=image-12"
        );
        assert_eq!(display_name(Path::new("/data/a b.svs")), "a b.svs");
        assert_eq!(redacted(Path::new("/data/a.svs")), "/data/a.svs");
        assert_eq!(percent_decoded("100%"), "100%");
        assert_eq!(percent_decoded("%zz%41"), "%zzA");
    }
}
