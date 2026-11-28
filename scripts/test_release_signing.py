#!/usr/bin/env python3

from __future__ import annotations

import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from release_signing import (
    SigningError,
    build_keys,
    decode_public_key,
    read_public_keys,
    decode_secret_key,
    encode_public_key,
    encode_secret_key,
    generate_key,
    key_id_hex,
    main,
    scrypt_params,
    secret_key_is_encrypted,
    sign_bytes,
    trusted_comment,
    verify_bytes,
)

# A signature produced by the reference minisign implementation (from the
# minisign-verify crate documentation), used to check format compatibility.
MINISIGN_PUBLIC_KEY = "RWQf6LRCGA9i53mlYecO4IzT51TGPpvWucNSCh1CBM0QTaLn73Y7GFO3"
MINISIGN_SIGNATURE = """untrusted comment: signature from minisign secret key
RUQf6LRCGA9i559r3g7V1qNyJDApGip8MfqcadIgT9CuhV3EMhHoN1mGTkUidF/z7SrlQgXdy8ofjb7bNJJylDOocrCo8KLzZwo=
trusted comment: timestamp:1633700835\tfile:test\tprehashed
wLMDjy9FLAuxZ3q4NlEvkgtyhrr0gtTu6KC4KBJdITbbOeAi1zBIYo0v4iTgt8jJpIidRJnp94ABQkJAgAooBQ==
"""

# Small KDF limits keep the encrypted-key tests fast.
FAST_OPSLIMIT = 524288
FAST_MEMLIMIT = 16777216

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
BUILD_KEYS = REPOSITORY_ROOT / "app/src/update/keys.rs"
RELEASE_PUBLIC_KEY = REPOSITORY_ROOT / "eov-release.pub"
PLUGIN_PUBLIC_KEYS = REPOSITORY_ROOT / "eov-plugin-release.pub"


def quietly(argv: list[str]) -> int:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return main(argv)


class ReleaseSigningTests(unittest.TestCase):
    def test_verifies_a_reference_minisign_signature(self) -> None:
        comment = verify_bytes(decode_public_key(MINISIGN_PUBLIC_KEY), b"test", MINISIGN_SIGNATURE)
        self.assertEqual(comment, "timestamp:1633700835\tfile:test\tprehashed")
        with self.assertRaises(SigningError):
            verify_bytes(decode_public_key(MINISIGN_PUBLIC_KEY), b"tampered", MINISIGN_SIGNATURE)

    def test_scrypt_parameters_match_libsodium(self) -> None:
        # minisign's defaults (libsodium *_SENSITIVE limits).
        self.assertEqual(scrypt_params(33554432, 1073741824), (1 << 20, 8, 1))
        # Interactive limits.
        self.assertEqual(scrypt_params(524288, 16777216), (1 << 14, 8, 1))
        # opslimit is clamped to at least 32768.
        self.assertEqual(scrypt_params(1, 16777216), (1 << 10, 8, 1))

    def test_unencrypted_and_encrypted_keys_round_trip(self) -> None:
        key = generate_key()
        plain = encode_secret_key(key, None)
        self.assertFalse(secret_key_is_encrypted(plain))
        self.assertEqual(decode_secret_key(plain, None).public_bytes, key.public_bytes)

        encrypted = encode_secret_key(key, b"hunter2", FAST_OPSLIMIT, FAST_MEMLIMIT)
        self.assertTrue(secret_key_is_encrypted(encrypted))
        self.assertEqual(decode_secret_key(encrypted, b"hunter2").key_id, key.key_id)
        with self.assertRaisesRegex(SigningError, "wrong password"):
            decode_secret_key(encrypted, b"wrong")
        with self.assertRaisesRegex(SigningError, "password is required"):
            decode_secret_key(encrypted, None)

    def test_signatures_bind_data_key_and_trusted_comment(self) -> None:
        key = generate_key()
        public = decode_public_key(encode_public_key(key))
        comment = trusted_comment(
            "eov", "1.0.1", "https://github.com/eosin-platform/eov", "release.toml", 1760000000
        )
        signature = sign_bytes(key, b"manifest", comment)
        self.assertEqual(verify_bytes(public, b"manifest", signature), comment)
        with self.assertRaisesRegex(SigningError, "verification failed"):
            verify_bytes(public, b"manifest!", signature)
        forged = signature.replace("version:1.0.1", "version:1.0.2")
        with self.assertRaisesRegex(SigningError, "verification failed"):
            verify_bytes(public, b"manifest", forged)
        other = decode_public_key(encode_public_key(generate_key()))
        with self.assertRaisesRegex(SigningError, "expected"):
            verify_bytes(other, b"manifest", signature)

    def test_trusted_comment_rejects_separators(self) -> None:
        with self.assertRaises(SigningError):
            trusted_comment("eov", "1.0\t", "https://x", "release.toml", 0)

    def test_command_line_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            secret = root / "release.key"
            public = root / "release.pub"
            manifest = root / "release.toml"
            manifest.write_text("[manifest]\nschema = 1\n", encoding="utf-8")
            self.assertEqual(
                main(["keygen", "--secret-key", str(secret), "--public-key", str(public), "--unencrypted"]),
                0,
            )
            if os.name == "posix":
                self.assertEqual(secret.stat().st_mode & 0o077, 0)
            with patch.dict(os.environ, {"EOV_RELEASE_SIGNING_KEY": secret.read_text()}):
                self.assertEqual(
                    main(
                        [
                            "sign",
                            "--secret-key",
                            "-",
                            "--kind",
                            "eov",
                            "--version",
                            "1.0.1",
                            "--repository",
                            "https://github.com/eosin-platform/eov",
                            str(manifest),
                        ]
                    ),
                    0,
                )
            self.assertTrue((root / "release.toml.minisig").is_file())
            self.assertEqual(main(["verify", "--public-key", str(public), str(manifest)]), 0)
            manifest.write_text("tampered", encoding="utf-8")
            self.assertEqual(main(["verify", "--public-key", str(public), str(manifest)]), 1)

    def test_eov_embeds_the_committed_release_key(self) -> None:
        committed = decode_public_key(str(RELEASE_PUBLIC_KEY))
        comment = RELEASE_PUBLIC_KEY.read_text(encoding="ascii").splitlines()[0]
        self.assertEqual(comment, f"untrusted comment: minisign public key {key_id_hex(committed.key_id)}")
        self.assertIn(committed.key_id, [key.key_id for key in build_keys(BUILD_KEYS)])

    @unittest.skipUnless(PLUGIN_PUBLIC_KEYS.is_file(), "no official plugin key yet")
    def test_the_official_plugin_keys_parse(self) -> None:
        keys = read_public_keys(PLUGIN_PUBLIC_KEYS)
        # A key of its own: the eov release key must never sign plugins.
        release_key = decode_public_key(str(RELEASE_PUBLIC_KEY))
        self.assertNotIn(release_key.key_id, [key.key_id for key in keys])

    def test_release_workflow_signs_and_checks_against_the_build_keys(self) -> None:
        """What release.yml's aggregate job does, with a throwaway key (never
        the release key): sign with the encrypted key and password from the
        environment, then require a key compiled into eov to verify it."""

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            key = generate_key()
            manifest = root / "release.toml"
            manifest.write_text("[manifest]\nschema = 1\n", encoding="utf-8")
            environment = {
                "EOV_RELEASE_SIGNING_KEY": encode_secret_key(
                    key, b"throwaway", FAST_OPSLIMIT, FAST_MEMLIMIT
                ),
                "EOV_RELEASE_SIGNING_KEY_PASSWORD": "throwaway",
            }
            with patch.dict(os.environ, environment):
                self.assertEqual(
                    quietly(
                        [
                            "sign",
                            "--secret-key",
                            "-",
                            "--kind",
                            "eov",
                            "--version",
                            "1.1.1",
                            "--repository",
                            "https://github.com/eosin-platform/eov",
                            str(manifest),
                        ]
                    ),
                    0,
                )
            keys_rs = root / "keys.rs"
            public = encode_public_key(key).splitlines()[1]
            keys_rs.write_text(
                "pub const RELEASE_KEYS: &[TrustedKey] = &[TrustedKey {\n"
                f'    name: "throwaway",\n    public_key: "{public}",\n}}];\n',
                encoding="utf-8",
            )
            # Signed by a key the build trusts: the release goes on.
            self.assertEqual(quietly(["verify", "--build-keys", str(keys_rs), str(manifest)]), 0)
            # A key eov does not trust, such as a wrong secret, stops it.
            self.assertEqual(quietly(["verify", "--build-keys", str(BUILD_KEYS), str(manifest)]), 1)
            # So does a build without keys, and a tampered manifest.
            keys_rs.write_text("pub const RELEASE_KEYS: &[TrustedKey] = &[];\n", encoding="utf-8")
            with self.assertRaisesRegex(SigningError, "embeds no release keys"):
                build_keys(keys_rs)
            self.assertEqual(quietly(["verify", "--build-keys", str(keys_rs), str(manifest)]), 1)
            keys_rs.write_text(f'public_key: "{public}"\n', encoding="utf-8")
            manifest.write_text("[manifest]\nschema = 2\n", encoding="utf-8")
            self.assertEqual(quietly(["verify", "--build-keys", str(keys_rs), str(manifest)]), 1)


if __name__ == "__main__":
    unittest.main()
