//! Public keys trusted for eov release metadata.
//!
//! Release manifests (`release.toml`) are signed with
//! [minisign](https://jedisct1.github.io/minisign/) keys. eov verifies
//! `release.toml.minisig` against the keys listed here, which are compiled
//! into the binary so a compromised GitHub account or release token cannot
//! substitute its own key.
//!
//! The release key's public half is also `eov-release.pub` at the root of
//! the repository, so a release can be checked by hand:
//! `minisign -Vm release.toml -p eov-release.pub`. Its secret half and
//! password are the GitHub Actions secrets `EOV_RELEASE_SIGNING_KEY` and
//! `EOV_RELEASE_SIGNING_KEY_PASSWORD`, with which the release workflow signs
//! every `release.toml` (`scripts/release_signing.py`), and refuses to
//! publish a signature that does not verify against a key listed here.
//!
//! To rotate a key, create the new pair offline
//! (`python3 scripts/release_signing.py keygen --secret-key eov-release.key --public-key eov-release.pub`
//! or `minisign -G`) and add it next to the old one for at least one release
//! before removing the old key.

/// A trusted minisign public key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrustedKey {
    /// A human-readable name shown in diagnostics.
    pub name: &'static str,
    /// The base64 public key (the second line of a minisign `.pub` file).
    pub public_key: &'static str,
}

/// Keys whose signatures are accepted on eov release manifests.
pub const RELEASE_KEYS: &[TrustedKey] = &[TrustedKey {
    name: "eov release key 0F919E5F816A42AE",
    public_key: "RWSuQmqBX56RD1JBEWKjRAL9iGVsEp7InQJwkK+hjYM1sJqyo1V2T0f6",
}];

/// The first eov release whose metadata must be signed: builds refuse
/// unsigned metadata for this release and every later one. Older releases
/// (manual downgrades) are accepted unsigned and reported as such.
pub const SIGNED_SINCE: &str = "1.1.1";
