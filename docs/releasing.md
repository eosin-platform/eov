# Releasing eov

eov is released together with its official plugins, annotations, gamepad
and eovae (the `plugins/annotations`, `plugins/gamepad` and `plugins/vae`
submodules, each its own repository). Releases are **tag-first**: you decide exactly what is
released by pushing a tag, and the release workflows release the commit that
tag points at. No workflow creates or moves a tag.

## What the workflows guarantee

- **The tag is the release.** A release workflow only runs on its tag
  `v<version>` (the dispatch scripts start it there), checks that the tag
  points at the commit it runs for, and checks again before publishing that
  the tag has not moved.
- **Plugins build against an exact eov.** A plugin release builds against
  the eov tag named by `[package.metadata.eov] ref` in the tagged
  `Cargo.toml`, and records what it was built from in its `release.toml`:

  ```toml
  [source]
  commit = "…"           # the plugin commit (its tag's commit)
  eov_ref = "v1.1.1"     # the eov tag it was built against
  eov_commit = "…"       # that tag's commit
  plugin_api_tree = "…"  # the git tree of plugin_api in that commit
  ```

- **Plugin releases are signed.** A plugin release signs its
  `release.toml` with the official plugin key (`release.toml.minisig`) and
  checks the signature against eov's `eov-plugin-release.pub` before it
  publishes anything. GitHub's release immutability is not required, in
  eov or the plugins: eov's catalog pins every package by SHA-256, so eov
  refuses an asset that changed after its release.
- **eov's catalog takes only the plugins eov's tree pins.** For each catalog
  plugin, eov's release reads the commit its `plugins/<id>` gitlink pins and
  the version in that commit's `plugin.toml`, and requires the published
  release `v<version>` whose tag points at exactly that commit,
  whose `release.toml` is signed for exactly that plugin release with a key
  in `eov-plugin-release.pub`, and whose `[source]` says it was built
  against the same `plugin_api` tree as the eov commit being released.
  Otherwise the release fails before anything is built; it never falls back
  to an older plugin release. The `aggregate` job checks the downloaded
  `release.toml` files and their signatures again before the catalog pins
  their artifact hashes.
- **The catalog is signed.** `release.toml` is signed with the eov release
  key (see [Signing](#signing)), and the workflow refuses to publish a
  signature that does not verify against the key compiled into eov.

## Releasing eov and the plugins

Lockstep versions are the convention (eov X.Y.Z with annotations, gamepad
and eovae X.Y.Z), but only eov's own crates must share a version. Changing
eov's version changes `plugin_api` (its `Cargo.toml`), so every catalog
plugin is released again with each eov release.

1. **Bump eov in your working tree.** The versions of `app`, `common` and
   `plugin_api`, app's `eov-common` and `eov-plugin-api` dependencies, and
   the first `<release>` in `assets/linux/io.eosin.eov.metainfo.xml`.
   `python3 scripts/release.py validate-source --kind eov --root . --version X.Y.Z`
   checks them. Don't commit yet: the plugins in `plugins/*` build against
   this working tree's `plugin_api`.
2. **Bump each plugin** (in `plugins/annotations`, `plugins/gamepad` and
   `plugins/vae`): the
   version in `Cargo.toml` and `plugin.toml`, `[package.metadata.eov] ref`
   to `"vX.Y.Z"` (the eov tag of step 4), and every `Cargo.lock`, including
   `tools/*/Cargo.lock` (`cargo update -p eov-plugin-api`; CI builds with
   `--locked`). Commit in each plugin.
3. **Commit eov**, with the `plugins/*` gitlinks at the commits of step 2.
4. **Tag eov and push the tag first:**
   `git tag vX.Y.Z && git push origin vX.Y.Z`. eov's CI does not run on
   tags; the plugins' CI and releases need this tag.
5. **Push** each plugin's `master`, then eov's `master`. Plugin CI builds
   against the eov tag, and eov's CI checks out the plugin commits.
6. **Tag and release each plugin.** In each plugin:
   `git tag vX.Y.Z && git push origin vX.Y.Z`, then
   `scripts/dispatch-release-workflow.sh X.Y.Z`.
7. **Release eov** once all three plugin releases are published:
   `scripts/dispatch-release-workflow.sh X.Y.Z`. It checks the plugin
   releases, runs the full CI for the tagged commit, builds, signs and
   publishes the packages, publishes the crates and updates the Homebrew
   tap, and finally commits the README install links to `master`.

eovae's plugin id is `eovae`, but its submodule is `plugins/vae`
(`PLUGIN_PATHS` in `scripts/release_infrastructure.py`); eov's catalog
includes it from 1.1.3 on. Cellaris (`plugins/cellaris`) is not part of the
release pipeline.

No release builds for Intel Macs: eov since 1.1.2 and the plugins since
1.1.3 ([#15](https://github.com/eosin-platform/eov/issues/15)).

## When a release workflow fails

- **"has no published release vX.Y.Z"**: a plugin release is missing or
  still running. Wait until it is published and dispatch eov's release
  again.
- **"tag … points at …, but eov's tree pins …"**: the plugin was tagged at
  another commit than eov's gitlink. Fix the gitlink or the plugin tag
  (before the plugin release is published), then release again.
- **"built against plugin_api tree …"**: `plugin_api` changed after the
  plugin was released. Release the plugin again against the new eov tag.
- **"no release.toml.minisig" or "not signed by any key"**: the plugin
  release was not signed with a key in `eov-plugin-release.pub`. Check the
  plugin repository's `release` environment secrets, delete the unsigned
  release (keep its tag) and release it again (under a new version if
  that repository has release immutability on).
- **A later job failed** (crates.io, the tap): `gh run rerun <id> --failed`
  resumes the run; the draft release is reused.

A tag that has not been released yet can be moved
(`git tag -f vX.Y.Z <commit> && git push -f origin vX.Y.Z`). Once a release
is published its tag must stay where it is.

## Signing

Two [minisign](https://jedisct1.github.io/minisign/) keys sign releases, so
that the key behind eov's own update metadata never leaves this repository:

- **The eov release key** signs eov's `release.toml`, the catalog eov
  installs and updates from. eov's `aggregate` job signs with the secrets
  `EOV_RELEASE_SIGNING_KEY` (the secret key file's contents) and
  `EOV_RELEASE_SIGNING_KEY_PASSWORD`, and checks the signature against the
  public keys in `app/src/update/keys.rs` (also `eov-release.pub`). eov
  1.1.1 and later refuse unsigned or tampered release metadata for 1.1.1
  and later.
- **The official plugin key** signs each plugin's `release.toml`. Each
  plugin's `aggregate` job signs with the secrets
  `PLUGIN_RELEASE_SIGNING_KEY` and `PLUGIN_RELEASE_SIGNING_KEY_PASSWORD`,
  using `scripts/release_signing.py` from the eov commit it was built
  against, and checks the signature against that commit's
  `eov-plugin-release.pub`, the keys eov's release trusts. eov itself does
  not read plugin signatures: the signed catalog pins the plugin hashes.

Each repository keeps its release secrets in a protected `release`
environment (a required reviewer, deployments only from `v*` tags, since
releases run on tags), which only the jobs that need them use, and approve
each of those jobs when the release reaches it. eov's holds
`EOV_RELEASE_SIGNING_KEY`, `EOV_RELEASE_SIGNING_KEY_PASSWORD` and
`HOMEBREW_TAP_TOKEN` (the `aggregate`, `publish-crates` and
`update-homebrew` jobs); publishing to crates.io needs no stored token
(trusted publishing). Each plugin's holds `PLUGIN_RELEASE_SIGNING_KEY` and
`PLUGIN_RELEASE_SIGNING_KEY_PASSWORD` (its `aggregate` job). To create a
key pair, offline:

```bash
python3 scripts/release_signing.py keygen --secret-key ~/eov-plugin-release.key --public-key eov-plugin-release.pub
```

then store the secret key file's contents and its password as the
environment secrets, keep an offline backup, and never commit the `.key`
file (`.gitignore` ignores `*.key`). To rotate a key, add the new public key
next to the old one (in `keys.rs`, or as another key in
`eov-plugin-release.pub`) for at least one release before removing the old
one. `scripts/release_signing.py` documents the commands.
