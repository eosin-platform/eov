#!/usr/bin/env python3

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import plistlib
import subprocess
import tempfile
import tomllib
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from release_signing import encode_public_key, generate_key, sign_bytes, trusted_comment
from release_infrastructure import (
    CASK_ZAP_PATHS,
    EOV_MANIFEST_END,
    EOV_MANIFEST_START,
    EOV_REPOSITORY,
    PLUGIN_METADATA,
    PluginSource,
    ReleaseError,
    artifact_specs,
    bounded_requirement,
    cask_content,
    gitlinked_plugin,
    host_compatible,
    macos_cask_symbol,
    main,
    parse_requirement,
    plugin_api_tree,
    plugin_path,
    read_plugin_release,
    render_manifest,
    requirement_is_bounded,
    resolve_catalog_plugin,
    semver_requirement_satisfied,
    stage_artifacts,
    transform_readme,
    validate_manifest_data,
    validate_readme_text,
    validate_version,
    write_historical,
)

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
SEMVER_TABLE = REPOSITORY_ROOT / "app/tests/data/semver-cases.json"
FIXTURES = REPOSITORY_ROOT / "app/tests/fixtures"
GENERATED_PLUGIN_FIXTURE = FIXTURES / "generated-gamepad-release.toml"
GENERATED_EOV_FIXTURE = FIXTURES / "generated-eov-catalog-release.toml"
FIXTURE_VERSION = "1.0.1"
FIXTURE_ENVIRONMENT = ">=1.0.0, <2.0.0"
FIXTURE_SOURCE = PluginSource(
    commit="1" * 40,
    eov_ref="v1.0.1",
    eov_commit="2" * 40,
    plugin_api_tree="3" * 40,
)
# A throwaway plugin release key for the tests; never the real one.
TEST_PLUGIN_KEY = generate_key()
GIT_ENVIRONMENT = {
    **os.environ,
    "GIT_AUTHOR_NAME": "eov release tests",
    "GIT_AUTHOR_EMAIL": "release-tests@example.invalid",
    "GIT_COMMITTER_NAME": "eov release tests",
    "GIT_COMMITTER_EMAIL": "release-tests@example.invalid",
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
}


def write_artifacts(source_dir: Path, specs) -> None:
    """Fake build outputs with deterministic contents and checksum sidecars."""

    for index, spec in enumerate(specs):
        source = source_dir / f"job-{index}" / spec.filename
        source.parent.mkdir(parents=True)
        source.write_bytes(f"artifact:{spec.filename}".encode("ascii"))
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        (source.parent / f"{spec.filename}.sha256").write_text(
            f"{digest}  {spec.filename}\n", encoding="ascii"
        )


def generate_release_fixtures(root: Path) -> tuple[str, str]:
    """Run the release pipeline's manifest steps on deterministic inputs.

    Returns the gamepad plugin's release.toml and the eov release.toml whose
    catalog pins the plugin's per-platform hashes. The committed copies in
    app/tests/fixtures are parsed by the Rust manifest tests, so both
    implementations are checked against the same bytes.
    """

    plugin_repository = "eosin-platform/eov-gamepad-plugin"
    plugin_specs = artifact_specs("plugin", "gamepad", FIXTURE_VERSION)
    write_artifacts(root / "plugin-artifacts", plugin_specs)
    plugin_staged = stage_artifacts(
        root / "plugin-artifacts", root / "plugin-staging", plugin_specs
    )
    plugin_text = render_manifest(
        FIXTURE_VERSION,
        plugin_repository,
        plugin_specs,
        plugin_staged,
        None,
        FIXTURE_ENVIRONMENT,
        ("gamepad", "Gamepad", PLUGIN_METADATA["gamepad"][2], None),
        signed=True,
        plugin_source=FIXTURE_SOURCE,
    )
    validate_manifest_data(
        tomllib.loads(plugin_text),
        FIXTURE_VERSION,
        plugin_repository,
        plugin_specs,
        FIXTURE_ENVIRONMENT,
        "plugin",
    )
    plugin_path = root / "gamepad-release.toml"
    plugin_path.write_text(plugin_text, encoding="utf-8")
    sign_plugin_release(plugin_path, version=FIXTURE_VERSION)
    release = read_plugin_release(
        plugin_path,
        "gamepad",
        PLUGIN_METADATA["gamepad"][0],
        FIXTURE_VERSION,
        FIXTURE_VERSION,
        source_commit=FIXTURE_SOURCE.commit,
        plugin_api_tree=FIXTURE_SOURCE.plugin_api_tree,
        keys_file=write_plugin_keys(root),
    )

    eov_specs = artifact_specs("eov", None, FIXTURE_VERSION)
    write_artifacts(root / "eov-artifacts", eov_specs)
    eov_staged = stage_artifacts(root / "eov-artifacts", root / "eov-staging", eov_specs)
    eov_text = render_manifest(
        FIXTURE_VERSION,
        EOV_REPOSITORY,
        eov_specs,
        eov_staged,
        {"annotations": FIXTURE_VERSION, "gamepad": FIXTURE_VERSION},
        plugin_releases={"gamepad": release},
        signed=True,
    )
    validate_manifest_data(
        tomllib.loads(eov_text), FIXTURE_VERSION, EOV_REPOSITORY, eov_specs
    )
    return plugin_text, eov_text


def write_plugin_release_toml(
    path: Path,
    environment: str,
    repository: str | None = None,
    *,
    plugin_id: str = "gamepad",
    source: PluginSource | None = FIXTURE_SOURCE,
    signed: bool = True,
) -> None:
    canonical = PLUGIN_METADATA[plugin_id][0]
    repository = repository or canonical
    lines = [
        "[plugin]",
        f"id = {json.dumps(plugin_id)}",
        'version = "1.0.1"',
        f"environment = {json.dumps(environment)}",
        "",
    ]
    if source is not None:
        lines.extend(
            (
                "[source]",
                f"commit = {json.dumps(source.commit)}",
                f"eov_ref = {json.dumps(source.eov_ref)}",
                f"eov_commit = {json.dumps(source.eov_commit)}",
                f"plugin_api_tree = {json.dumps(source.plugin_api_tree)}",
                "",
            )
        )
    for platform in ("linux.x86_64", "macos.arm64"):
        file_name = f"{plugin_id}-v1.0.1-{platform.replace('.', '-')}.eop"
        lines.extend(
            (
                f"[platform.{platform}]",
                'version = "1.0.1"',
                f'sha256 = "{"a" * 64}"',
                f'url = "{repository}/releases/download/v1.0.1/{file_name}"',
                "",
            )
        )
    path.write_text("\n".join(lines), encoding="utf-8")
    if signed:
        sign_plugin_release(path, plugin_id=plugin_id)


def sign_plugin_release(
    path: Path,
    *,
    version: str = "1.0.1",
    repository: str | None = None,
    plugin_id: str = "gamepad",
    kind: str = "plugin",
    key=None,
) -> None:
    """Sign a plugin release.toml the way a plugin release does (path.minisig)."""

    comment = trusted_comment(
        kind,
        version,
        repository or PLUGIN_METADATA[plugin_id][0],
        "release.toml",
        1795000000,
    )
    path.with_name(f"{path.name}.minisig").write_text(
        sign_bytes(key or TEST_PLUGIN_KEY, path.read_bytes(), comment), encoding="ascii"
    )


def write_plugin_keys(directory: Path, *keys) -> Path:
    """A trusted plugin keys file (eov-plugin-release.pub) holding `keys`."""

    path = directory / "eov-plugin-release.pub"
    path.write_text(
        "".join(encode_public_key(key) for key in (keys or (TEST_PLUGIN_KEY,))),
        encoding="ascii",
    )
    return path


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        env=GIT_ENVIRONMENT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def make_eov_checkout(root: Path, plugin_versions: dict[str, str]) -> dict[str, str]:
    """An eov repository with plugin_api and official plugins as checked-out
    submodules, the way a release job checks it out. Returns each plugin's
    gitlinked commit."""

    git(root, "init", "-q")
    (root / "plugin_api").mkdir()
    (root / "plugin_api" / "Cargo.toml").write_text(
        '[package]\nname = "eov-plugin-api"\n', encoding="utf-8"
    )
    git(root, "add", "plugin_api")
    commits = {}
    for plugin_id, version in plugin_versions.items():
        plugin_root = root / plugin_path(plugin_id)
        plugin_root.mkdir(parents=True)
        git(plugin_root, "init", "-q")
        repository, name, description = PLUGIN_METADATA[plugin_id]
        (plugin_root / "plugin.toml").write_text(
            f"id = {json.dumps(plugin_id)}\nname = {json.dumps(name)}\n"
            f"version = {json.dumps(version)}\ndescription = {json.dumps(description)}\n"
            f"repository = {json.dumps(repository)}\n",
            encoding="utf-8",
        )
        git(plugin_root, "add", "plugin.toml")
        git(plugin_root, "commit", "-q", "-m", f"{plugin_id} {version}")
        commits[plugin_id] = git(plugin_root, "rev-parse", "HEAD")
        git(
            root,
            "update-index",
            "--add",
            "--cacheinfo",
            f"160000,{commits[plugin_id]},{plugin_path(plugin_id)}",
        )
    git(root, "commit", "-q", "-m", "eov")
    return commits


def fake_github(responses: dict[str, object]):
    """A stand-in for _github_json that answers by URL suffix."""

    def github_json(url: str, *, allow_missing: bool = False) -> object:
        for suffix, value in responses.items():
            if url.endswith(suffix):
                return value
        raise AssertionError(f"unexpected GitHub API request {url}")

    return github_json


def read_toml_text(path: Path) -> dict[str, object]:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def write_app_archive(path: Path, minimum_system_version: str) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "eov.app/Contents/Info.plist",
            plistlib.dumps({"LSMinimumSystemVersion": minimum_system_version}),
        )


class ReleaseInfrastructureTests(unittest.TestCase):
    def make_eov_manifest(
        self, root: Path, version: str = "0.4.5"
    ) -> tuple[dict[str, object], Path]:
        import tomllib

        source_dir = root / "actions-artifacts"
        staging_dir = root / "release-files"
        specs = artifact_specs("eov", None, version)
        for index, spec in enumerate(specs):
            source = source_dir / f"job-{index}" / spec.filename
            source.parent.mkdir(parents=True)
            source.write_bytes(f"artifact:{spec.filename}".encode("ascii"))
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            (source.parent / f"{spec.filename}.sha256").write_text(
                f"{digest}  {spec.filename}\n",
                encoding="ascii",
            )
        staged = stage_artifacts(source_dir, staging_dir, specs)
        manifest_path = root / "release.toml"
        manifest_path.write_text(
            render_manifest(
                version,
                EOV_REPOSITORY,
                specs,
                staged,
                {"annotations": "0.2.1", "gamepad": "0.2.2"},
            ),
            encoding="utf-8",
        )
        data = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
        validate_manifest_data(data, version, EOV_REPOSITORY, specs)
        return data, manifest_path

    def test_manifest_hashes_and_urls_come_from_staged_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            data, _ = self.make_eov_manifest(Path(temporary_directory))
            entry = data["platform"]["macos"]["arm64"]
            self.assertEqual(entry["version"], "0.4.5")
            self.assertIn("/releases/download/v0.4.5/", entry["url"])
            self.assertNotIn("/latest/", entry["url"])
            self.assertEqual(len(entry["sha256"]), 64)

    def test_duplicate_artifacts_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            spec = artifact_specs("eov", None, "0.4.5")[0]
            for directory in (root / "one", root / "two"):
                directory.mkdir()
                (directory / spec.filename).write_bytes(b"duplicate")
            with self.assertRaisesRegex(ReleaseError, "duplicate release artifact"):
                stage_artifacts(root, root / "staging", (spec,))

    def test_missing_artifacts_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            specs = artifact_specs("eov", None, "0.4.5")
            (root / specs[0].filename).parent.mkdir(parents=True, exist_ok=True)
            (root / specs[0].filename).write_bytes(b"only one artifact")
            with self.assertRaisesRegex(ReleaseError, "missing release artifacts"):
                stage_artifacts(root, root / "staging", specs)

    def test_version_validation_rejects_non_semver(self) -> None:
        with self.assertRaises(ReleaseError):
            validate_version("v0.4.5")
        with self.assertRaises(ReleaseError):
            validate_version("0.4", stable_only=True)
        self.assertEqual(validate_version("0.4.5"), "0.4.5")

    def test_historical_cask_is_immutable_and_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "eov@0.4.5.rb"
            content = cask_content(
                "eov@0.4.5",
                "0.4.5",
                "a" * 64,
                "https://github.com/eosin-platform/eov/releases/download/v0.4.5/eov-v0.4.5-macos-arm64.zip",
                "b" * 64,
                "https://github.com/eosin-platform/eov/releases/download/v0.4.5/eov-v0.4.5-macos-x86_64.zip",
                "big_sur",
            )
            self.assertTrue(write_historical(path, content))
            self.assertFalse(write_historical(path, content))
            with self.assertRaisesRegex(ReleaseError, "historical cask differs"):
                write_historical(
                    path, content.replace('version "0.4.5"', 'version "0.4.6"')
                )

    def test_readme_transform_is_bounded_and_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            data, _ = self.make_eov_manifest(Path(temporary_directory))
            original = f"""Unrelated example version 0.4.4.
{EOV_MANIFEST_START}
Release: https://github.com/eosin-platform/eov/releases/tag/v0.4.4
macOS: https://github.com/eosin-platform/eov/releases/download/v0.4.4/eov-v0.4.4-macos-arm64.zip
Install exact: brew install --cask eov@0.4.4
{EOV_MANIFEST_END}
"""
            updated = transform_readme(original, "0.4.5", data)
            self.assertIn("Unrelated example version 0.4.4", updated)
            self.assertIn(
                "/releases/download/v0.4.5/eov-v0.4.5-macos-arm64.zip", updated
            )
            self.assertIn("brew install --cask eov@0.4.5", updated)
            validate_readme_text(updated, "0.4.5", data)
            self.assertEqual(transform_readme(updated, "0.4.5", data), updated)

    def test_readme_without_markers_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            data, _ = self.make_eov_manifest(Path(temporary_directory))
            with self.assertRaisesRegex(ReleaseError, "marker block"):
                transform_readme("brew install --cask eov", "0.4.5", data)

    def test_stale_readme_artifact_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            data, _ = self.make_eov_manifest(Path(temporary_directory))
            readme = f"""{EOV_MANIFEST_START}
Download: https://github.com/eosin-platform/eov/releases/download/v0.4.4/eov-v0.4.4-linux-unknown.AppImage
Exact: brew install --cask eov@0.4.4
{EOV_MANIFEST_END}
"""
            with self.assertRaisesRegex(ReleaseError, "could not map README artifact"):
                transform_readme(readme, "0.4.5", data)

    def test_prerelease_requirements_follow_semver_rules(self) -> None:
        self.assertTrue(semver_requirement_satisfied(">=0.4.0, <0.5.0", "0.4.6"))
        self.assertFalse(semver_requirement_satisfied(">=0.4.6", "0.4.6-alpha"))
        self.assertTrue(semver_requirement_satisfied(">=0.4.6-alpha", "0.4.6-alpha.1"))

    def test_open_ended_plugin_requirements_are_capped_like_the_app(self) -> None:
        self.assertFalse(requirement_is_bounded(">=0.4.1"))
        self.assertTrue(requirement_is_bounded(">=1.0.0, <2.0.0"))
        self.assertEqual(len(bounded_requirement(">=0.4.1")), 2)
        with self.assertRaisesRegex(ReleaseError, "no lower bound"):
            bounded_requirement("*")
        # 0.5.0 was a breaking release for plugins built against 0.4.
        self.assertFalse(host_compatible(">=0.4.0", "0.5.0"))

    def test_catalog_pins_plugin_hashes_from_their_release_manifests(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            _, eov_text = generate_release_fixtures(Path(temporary_directory))
        data = tomllib.loads(eov_text)
        self.assertEqual(data["manifest"]["signature"], "minisign")
        gamepad = data["plugins"]["gamepad"]
        self.assertEqual(gamepad["release_tag"], "v1.0.1")
        self.assertEqual(gamepad["environment"], FIXTURE_ENVIRONMENT)
        linux = gamepad["platform"]["linux"]["x86_64"]
        expected = hashlib.sha256(
            b"artifact:gamepad-v1.0.1-linux-x86_64.eop"
        ).hexdigest()
        self.assertEqual(linux["sha256"], expected)
        self.assertTrue(
            linux["url"].endswith(
                "/releases/download/v1.0.1/gamepad-v1.0.1-linux-x86_64.eop"
            )
        )
        self.assertEqual(len(gamepad["platform"]["windows"]), 2)
        # Without a release manifest, the catalog keeps the version-only entry.
        self.assertNotIn("platform", data["plugins"]["annotations"])

    def test_generated_fixtures_parsed_by_the_rust_tests_are_current(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            plugin_text, eov_text = generate_release_fixtures(Path(temporary_directory))
        if os.environ.get("EOV_UPDATE_FIXTURES") == "1":
            GENERATED_PLUGIN_FIXTURE.write_text(plugin_text, encoding="utf-8")
            GENERATED_EOV_FIXTURE.write_text(eov_text, encoding="utf-8")
        hint = (
            "regenerate with: EOV_UPDATE_FIXTURES=1 "
            "python3 -m unittest test_release_infrastructure"
        )
        self.assertEqual(
            GENERATED_PLUGIN_FIXTURE.read_text(encoding="utf-8"), plugin_text, hint
        )
        self.assertEqual(
            GENERATED_EOV_FIXTURE.read_text(encoding="utf-8"), eov_text, hint
        )

    def test_plugin_release_manifests_must_be_bounded_and_compatible(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "release.toml"
            repository = PLUGIN_METADATA["gamepad"][0]
            keys_file = write_plugin_keys(Path(temporary_directory))

            def read(version: str = "1.0.1"):
                return read_plugin_release(
                    path,
                    "gamepad",
                    repository,
                    version,
                    "1.0.1",
                    source_commit=FIXTURE_SOURCE.commit,
                    plugin_api_tree=FIXTURE_SOURCE.plugin_api_tree,
                    keys_file=keys_file,
                )

            write_plugin_release_toml(path, ">=1.0.0")
            with self.assertRaisesRegex(ReleaseError, "open-ended"):
                read()
            write_plugin_release_toml(path, ">=2.0.0, <3.0.0")
            with self.assertRaisesRegex(ReleaseError, "excludes 1.0.1"):
                read()
            write_plugin_release_toml(
                path, FIXTURE_ENVIRONMENT, "https://github.com/attacker/fork"
            )
            with self.assertRaisesRegex(ReleaseError, "does not belong"):
                read()
            write_plugin_release_toml(path, FIXTURE_ENVIRONMENT)
            # Signed for 1.0.2, but its packages say 1.0.1.
            sign_plugin_release(path, version="1.0.2")
            with self.assertRaisesRegex(ReleaseError, "not version 1.0.2"):
                read("1.0.2")
            write_plugin_release_toml(path, FIXTURE_ENVIRONMENT)
            release = read()
            self.assertEqual(release.release_tag, "v1.0.1")
            self.assertEqual(release.source, FIXTURE_SOURCE)
            self.assertEqual(
                sorted(release.artifacts),
                ["platform.linux.x86_64", "platform.macos.arm64"],
            )

    def test_plugin_releases_must_be_built_from_the_pinned_sources(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "release.toml"
            repository = PLUGIN_METADATA["gamepad"][0]
            keys_file = write_plugin_keys(Path(temporary_directory))

            def read(commit: str, tree: str):
                return read_plugin_release(
                    path,
                    "gamepad",
                    repository,
                    "1.0.1",
                    "1.0.1",
                    source_commit=commit,
                    plugin_api_tree=tree,
                    keys_file=keys_file,
                )

            write_plugin_release_toml(path, FIXTURE_ENVIRONMENT)
            # Built from another commit than eov's tree pins.
            with self.assertRaisesRegex(ReleaseError, "built from commit 1+, but eov's tree pins"):
                read("4" * 40, FIXTURE_SOURCE.plugin_api_tree)
            # Built against another plugin_api than the eov commit released.
            with self.assertRaisesRegex(ReleaseError, "plugin_api tree 3+ .*this eov commit's"):
                read(FIXTURE_SOURCE.commit, "5" * 40)
            # Releases from before [source] say nothing about their plugin_api.
            write_plugin_release_toml(path, FIXTURE_ENVIRONMENT, source=None)
            with self.assertRaisesRegex(ReleaseError, r"no \[source\] table"):
                read(FIXTURE_SOURCE.commit, FIXTURE_SOURCE.plugin_api_tree)
            write_plugin_release_toml(
                path,
                FIXTURE_ENVIRONMENT,
                source=PluginSource("short", "v1.0.1", "2" * 40, "3" * 40),
            )
            with self.assertRaisesRegex(ReleaseError, "not a full git object id"):
                read(FIXTURE_SOURCE.commit, FIXTURE_SOURCE.plugin_api_tree)

    def test_plugin_releases_must_be_signed_with_a_trusted_plugin_key(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            path = root / "release.toml"
            repository = PLUGIN_METADATA["gamepad"][0]
            keys_file = write_plugin_keys(root)

            def read(keys: Path = keys_file):
                return read_plugin_release(
                    path,
                    "gamepad",
                    repository,
                    "1.0.1",
                    "1.0.1",
                    source_commit=FIXTURE_SOURCE.commit,
                    plugin_api_tree=FIXTURE_SOURCE.plugin_api_tree,
                    keys_file=keys,
                )

            write_plugin_release_toml(path, FIXTURE_ENVIRONMENT)
            self.assertEqual(read().version, "1.0.1")
            # A rotated keys file holding the old and the new key.
            rotated = root / "rotated"
            rotated.mkdir()
            self.assertEqual(read(write_plugin_keys(rotated, generate_key(), TEST_PLUGIN_KEY)).version, "1.0.1")
            for change, message in (
                (lambda: path.with_name("release.toml.minisig").unlink(), "has no release.toml.minisig"),
                (lambda: sign_plugin_release(path, key=generate_key()), "not signed by any key"),
                (lambda: sign_plugin_release(path, kind="eov"), "signed for kind 'eov'"),
                (lambda: sign_plugin_release(path, version="1.0.0"), "signed for version '1.0.0'"),
                (
                    lambda: sign_plugin_release(path, repository="https://github.com/attacker/fork"),
                    "signed for repository",
                ),
                (
                    lambda: path.write_text(path.read_text().replace("a" * 64, "b" * 64)),
                    "verification failed",
                ),
            ):
                with self.subTest(message):
                    write_plugin_release_toml(path, FIXTURE_ENVIRONMENT)
                    change()
                    with self.assertRaisesRegex(ReleaseError, message):
                        read()
            write_plugin_release_toml(path, FIXTURE_ENVIRONMENT)
            with self.assertRaisesRegex(ReleaseError, "eov-plugin-release.pub does not exist"):
                read(root / "missing" / "eov-plugin-release.pub")

    def test_gitlinks_and_plugin_api_come_from_the_release_commit(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            commits = make_eov_checkout(root, {"gamepad": "1.0.1"})
            self.assertEqual(gitlinked_plugin(root, "gamepad"), (commits["gamepad"], "1.0.1"))
            self.assertEqual(plugin_api_tree(root), git(root, "rev-parse", "HEAD:plugin_api"))
            # The version is read from the gitlinked commit, not the work tree.
            (root / "plugins/gamepad/plugin.toml").write_text('version = "9.9.9"\n')
            self.assertEqual(gitlinked_plugin(root, "gamepad")[1], "1.0.1")
            with self.assertRaisesRegex(ReleaseError, "plugins/annotations is not a submodule"):
                gitlinked_plugin(root, "annotations")

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            make_eov_checkout(root, {"gamepad": "1.0.1-rc.1"})
            with self.assertRaisesRegex(ReleaseError, "only takes stable plugin releases"):
                gitlinked_plugin(root, "gamepad")

    def test_resolution_takes_only_the_release_of_the_gitlinked_commit(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            commits = make_eov_checkout(root, {"gamepad": "1.0.1"})
            api_tree = plugin_api_tree(root)
            manifest = root / "gamepad-release.toml"
            write_plugin_release_toml(
                manifest,
                FIXTURE_ENVIRONMENT,
                source=PluginSource(commits["gamepad"], "v1.0.1", "2" * 40, api_tree),
            )
            repository = "eosin-platform/eov-gamepad-plugin"
            published = {
                "tag_name": "v1.0.1",
                "draft": False,
                "prerelease": False,
                "immutable": False,
            }
            keys_file = write_plugin_keys(root)

            def download(url: str, *, allow_missing: bool = False) -> str | None:
                served = manifest.with_name(manifest.name + url.removeprefix(
                    f"https://github.com/{repository}/releases/download/v1.0.1/release.toml"
                ))
                return served.read_text(encoding="utf-8") if served.is_file() else None

            def resolve(responses: dict[str, object]):
                with (
                    patch("release_infrastructure._github_json", side_effect=fake_github(responses)),
                    patch("release_infrastructure._download_text", side_effect=download),
                ):
                    return resolve_catalog_plugin(
                        root, "gamepad", repository, "1.0.1", api_tree, keys_file
                    )

            # Dispatched before the plugin release is published: fail rather
            # than bundle an older release.
            with self.assertRaisesRegex(ReleaseError, "no published release v1.0.1"):
                resolve({"/releases/tags/v1.0.1": None})
            # The release was cut from another commit than the gitlink.
            with self.assertRaisesRegex(ReleaseError, "points at f+, but eov's tree pins"):
                resolve(
                    {
                        "/releases/tags/v1.0.1": published,
                        "/git/ref/tags/v1.0.1": {"object": {"type": "commit", "sha": "f" * 40}},
                    }
                )
            # An annotated tag on the gitlinked commit.
            tagged = {
                "/releases/tags/v1.0.1": published,
                "/git/ref/tags/v1.0.1": {"object": {"type": "tag", "sha": "a" * 40}},
                f"/git/tags/{'a' * 40}": {
                    "object": {"type": "commit", "sha": commits["gamepad"]}
                },
            }
            release = resolve(tagged)
            self.assertEqual(release.version, "1.0.1")
            self.assertEqual(release.source.commit, commits["gamepad"])
            # Release immutability is not required (the catalog pins hashes).
            self.assertEqual(
                resolve({**tagged, "/releases/tags/v1.0.1": {**published, "immutable": True}}).version,
                "1.0.1",
            )
            # A draft is not a published release.
            with self.assertRaisesRegex(ReleaseError, "not a published stable release"):
                resolve({**tagged, "/releases/tags/v1.0.1": {**published, "draft": True}})
            # Not signed.
            manifest.with_name(manifest.name + ".minisig").unlink()
            with self.assertRaisesRegex(ReleaseError, "has no release.toml.minisig"):
                resolve(tagged)

    def test_catalog_manifest_checks_plugin_releases_against_the_checkout(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            checkout = root / "eov"
            checkout.mkdir()
            commits = make_eov_checkout(
                checkout, {"annotations": "1.0.1", "gamepad": "1.0.1", "eovae": "1.0.1"}
            )
            api_tree = plugin_api_tree(checkout)
            write_artifacts(root / "artifacts", artifact_specs("eov", None, "1.0.1"))
            for plugin_id in PLUGIN_METADATA:
                write_plugin_release_toml(
                    root / f"{plugin_id}.toml",
                    FIXTURE_ENVIRONMENT,
                    plugin_id=plugin_id,
                    source=PluginSource(commits[plugin_id], "v1.0.1", "2" * 40, api_tree),
                )
            keys_file = write_plugin_keys(root)
            runs = iter(range(100))

            def manifest(*extra: str) -> tuple[int, str]:
                run = next(runs)
                stderr = io.StringIO()
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr):
                    status = main(
                        [
                            "manifest",
                            "--kind",
                            "eov",
                            "--root",
                            str(checkout),
                            "--version",
                            "1.0.1",
                            "--repository",
                            EOV_REPOSITORY,
                            "--artifacts-dir",
                            str(root / "artifacts"),
                            "--staging-dir",
                            str(root / f"staging-{run}"),
                            "--output",
                            str(root / f"release-{run}.toml"),
                            "--plugin-keys",
                            str(keys_file),
                            *extra,
                        ]
                    )
                return status, stderr.getvalue()

            both = (
                "--plugin-version",
                "annotations=1.0.1",
                "--plugin-version",
                "gamepad=1.0.1",
                "--plugin-manifest",
                f"annotations={root / 'annotations.toml'}",
            )
            status, error = manifest(*both, "--plugin-manifest", f"gamepad={root / 'gamepad.toml'}")
            self.assertEqual((status, error), (0, ""))
            catalog = read_toml_text(root / "release-0.toml")
            self.assertIn("platform", catalog["plugins"]["gamepad"])
            self.assertNotIn("eovae", catalog["plugins"])
            # eovae, checked out at plugins/vae, joins the catalog like the others.
            status, error = manifest(
                *both,
                "--plugin-manifest",
                f"gamepad={root / 'gamepad.toml'}",
                "--plugin-version",
                "eovae=1.0.1",
                "--plugin-manifest",
                f"eovae={root / 'eovae.toml'}",
            )
            self.assertEqual((status, error), (0, ""))
            catalog = read_toml_text(root / "release-1.toml")
            eovae = catalog["plugins"]["eovae"]
            self.assertEqual(eovae["repository"], PLUGIN_METADATA["eovae"][0])
            self.assertEqual(eovae["release_tag"], "v1.0.1")
            self.assertEqual(list(eovae["platform"]["linux"]), ["x86_64"])
            self.assertEqual(list(eovae["platform"]["macos"]), ["arm64"])
            # A catalog plugin without its release.toml would skip every check.
            status, error = manifest(*both)
            self.assertEqual(status, 1)
            self.assertIn("no --plugin-manifest for gamepad", error)
            # The gamepad release was built against an older plugin_api.
            write_plugin_release_toml(
                root / "gamepad.toml",
                FIXTURE_ENVIRONMENT,
                source=PluginSource(commits["gamepad"], "v1.0.0", "2" * 40, "6" * 40),
            )
            status, error = manifest(*both, "--plugin-manifest", f"gamepad={root / 'gamepad.toml'}")
            self.assertEqual(status, 1)
            self.assertIn("this eov commit's plugin_api tree", error)

    def test_catalog_validation_rejects_tampered_plugin_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            _, eov_text = generate_release_fixtures(Path(temporary_directory))
        specs = artifact_specs("eov", None, FIXTURE_VERSION)
        for old, new, message in (
            (
                "/eov-gamepad-plugin/releases/download/v1.0.1/gamepad-v1.0.1-linux-x86_64.eop",
                "/eov-gamepad-plugin/releases/download/v0.9.0/gamepad-v1.0.1-linux-x86_64.eop",
                "not part of release",
            ),
            (
                'environment = ">=1.0.0, <2.0.0"',
                'environment = ">=1.0.0"',
                "bounded environment",
            ),
        ):
            with self.subTest(message=message):
                tampered = tomllib.loads(eov_text.replace(old, new))
                with self.assertRaisesRegex(ReleaseError, message):
                    validate_manifest_data(
                        tampered, FIXTURE_VERSION, EOV_REPOSITORY, specs
                    )

    def test_cask_removes_every_eov_state_directory(self) -> None:
        content = cask_content(
            "eov", "1.0.1", "a" * 64, "https://a", "b" * 64, "https://b", "big_sur"
        )
        for path in (
            "~/.eov",
            "~/Library/Application Support/eov",
            "~/Library/Caches/eov",
        ):
            self.assertIn(path, CASK_ZAP_PATHS)
            self.assertIn(f'"{path}",', content)

    def test_releases_have_no_intel_macos_builds(self) -> None:
        # eov since 1.1.2, the official plugins since 1.1.3 (eov#15).
        releases = [artifact_specs("eov", None, "1.1.3")] + [
            artifact_specs("plugin", plugin, "1.1.3") for plugin in PLUGIN_METADATA
        ]
        for specs in releases:
            sections = {spec.section for spec in specs}
            self.assertIn("platform.macos.arm64", sections)
            self.assertNotIn("platform.macos.x86_64", sections)
        self.assertEqual(
            artifact_specs("plugin", "eovae", "1.1.3")[0].filename,
            "eovae-v1.1.3-windows-x86_64.eop",
        )

    def test_intel_cask_template_is_unchanged(self) -> None:
        # Historical casks are immutable, so the two-architecture template
        # must keep producing exactly what the tap holds for 1.1.1 and older.
        content = cask_content(
            "eov@1.1.1", "1.1.1", "a" * 64, "https://a", "b" * 64, "https://b", "tahoe"
        )
        self.assertTrue(
            content.startswith(
                'cask "eov@1.1.1" do\n    version "1.1.1"\n\n    on_arm do\n'
                '        sha256 "' + "a" * 64 + '"\n\n        url "https://a"\n    end\n'
                '    on_intel do\n        sha256 "' + "b" * 64 + '"\n\n'
                '        url "https://b"\n    end\n\n    name "eov"\n'
            ),
            content,
        )
        self.assertIn(
            '    homepage "https://eov.sh/"\n\n    depends_on macos: :tahoe\n\n'
            '    app "eov.app"\n',
            content,
        )
        self.assertNotIn("depends_on arch", content)
        with self.assertRaisesRegex(ReleaseError, "go together"):
            cask_content("eov", "1.1.1", "a" * 64, "https://a", "b" * 64, None, "tahoe")

    def test_casks_without_an_intel_bundle_are_arm64_only(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            version = "1.1.2"
            _, manifest = self.make_eov_manifest(root, version)
            arm_zip = root / "release-files" / f"eov-v{version}-macos-arm64.zip"
            write_app_archive(arm_zip, "26.0")
            info_plist = root / "Info.plist"
            info_plist.write_bytes(plistlib.dumps({"LSMinimumSystemVersion": "11.0"}))
            tap = root / "tap"
            common = ["--version", version, "--manifest", str(manifest), "--tap-root", str(tap)]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    main(
                        ["generate-cask", *common, "--info-plist", str(info_plist),
                         "--app-archive", str(arm_zip)]
                    ),
                    0,
                )
                self.assertEqual(main(["validate-casks", *common]), 0)
            arm_url = (
                f"https://github.com/{EOV_REPOSITORY}/releases/download/"
                f"v{version}/eov-v{version}-macos-arm64.zip"
            )
            latest = tap / "Casks" / "eov.rb"
            for path in (latest, tap / "Casks" / f"eov@{version}.rb"):
                content = path.read_text(encoding="utf-8")
                self.assertNotIn("on_intel", content)
                self.assertNotIn("on_arm", content)
                self.assertNotIn("x86_64", content)
                self.assertIn(f'\n    url "{arm_url}"\n', content)
                self.assertIn(
                    "\n    depends_on arch: :arm64\n    depends_on macos: :tahoe\n",
                    content,
                )
            # validate-casks catches a tampered arm64-only cask.
            original = latest.read_text(encoding="utf-8")
            for old, new in (
                ("    depends_on arch: :arm64\n", ""),
                (arm_url, arm_url.replace("arm64.zip", "x86_64.zip")),
                ('    sha256 "', '    sha256 "0'),
            ):
                with self.subTest(old=old):
                    latest.write_text(original.replace(old, new, 1), encoding="utf-8")
                    with contextlib.redirect_stderr(io.StringIO()):
                        self.assertEqual(main(["validate-casks", *common]), 1)

    def test_cask_macos_requirement_comes_from_the_shipped_bundles(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            info_plist = root / "Info.plist"
            info_plist.write_bytes(plistlib.dumps({"LSMinimumSystemVersion": "11.0"}))
            self.assertEqual(macos_cask_symbol(info_plist), "big_sur")
            write_app_archive(root / "arm64.zip", "11.0")
            write_app_archive(root / "x86_64.zip", "12.3")
            self.assertEqual(
                macos_cask_symbol(info_plist, (root / "arm64.zip", root / "x86_64.zip")),
                "monterey",
            )
            write_app_archive(root / "tahoe.zip", "26.0")
            self.assertEqual(macos_cask_symbol(info_plist, (root / "tahoe.zip",)), "tahoe")
            write_app_archive(root / "future.zip", "99.0")
            with self.assertRaisesRegex(ReleaseError, "unsupported LSMinimumSystemVersion"):
                macos_cask_symbol(info_plist, (root / "future.zip",))


class SharedSemverTableTests(unittest.TestCase):
    """The table app/tests/semver_cross.rs checks against the Rust crate.

    Passing here means the release tooling and eov agree on which plugin
    releases a given eov version accepts.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.table = json.loads(SEMVER_TABLE.read_text(encoding="utf-8"))

    def test_requirements_parse_and_match_like_the_rust_crate(self) -> None:
        versions = self.table["versions"]
        self.assertGreater(len(self.table["cases"]), 50)
        for case in self.table["cases"]:
            requirement = case["requirement"]
            with self.subTest(requirement=requirement):
                if not case["valid"]:
                    with self.assertRaises(ReleaseError):
                        parse_requirement(requirement)
                    continue
                parse_requirement(requirement)
                matches = [
                    version
                    for version in versions
                    if semver_requirement_satisfied(requirement, version)
                ]
                self.assertEqual(matches, case["matches"])

    def test_bounded_plugin_compatibility_matches_the_app(self) -> None:
        for case in self.table["bounded_cases"]:
            with self.subTest(requirement=case["requirement"], version=case["version"]):
                self.assertEqual(
                    host_compatible(case["requirement"], case["version"]),
                    case["compatible"],
                )


if __name__ == "__main__":
    unittest.main()
