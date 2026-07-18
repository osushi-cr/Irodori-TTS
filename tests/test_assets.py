import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from irodori_tts.assets import AssetManifestError, load_inference_assets


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class LoadInferenceAssetsTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.root = Path(self.temporary_directory.name).resolve()

        files = {
            "checkpoint/model.safetensors": b"checkpoint",
            "tokenizer/tokenizer.json": b"tokenizer",
            "codec/weights.pth": b"codec",
            "watermark/44_1_khz/73999_iteration/enc_c.ckpt": b"enc",
            "watermark/44_1_khz/73999_iteration/dec_c.ckpt": b"dec",
            "watermark/44_1_khz/73999_iteration/dec_m_0.ckpt": b"message",
            "watermark/44_1_khz/73999_iteration/opt.ckpt": b"optimizer",
            "watermark/44_1_khz/73999_iteration/hparams.yaml": b"config",
        }
        for relative, contents in files.items():
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(contents)

        manifest = {
            "schema_version": 1,
            "irodori_commit": "eaf74d6a19138f743acb5b71a445fd25a57db987",
            "assets": {
                "checkpoint": {
                    "source_repo": "Aratako/Irodori-TTS-500M-v3",
                    "revision": "236c1e56591279fc24e3c1bf6609fc06e48dde28",
                    "path": "checkpoint/model.safetensors",
                    "sha256": _sha256(self.root / "checkpoint/model.safetensors"),
                },
                "text_tokenizer": {
                    "source_repo": "sbintuitions/sarashina2.2-0.5b",
                    "revision": "5fb086c49f49824cfc93f09cc4ed5cd5917bef3d",
                    "path": "tokenizer",
                    "files": {"tokenizer.json": _sha256(self.root / "tokenizer/tokenizer.json")},
                },
                "codec": {
                    "source_repo": "Aratako/Semantic-DACVAE-Japanese-32dim",
                    "revision": "47376ee24834d7a05a48ebabfe3cde29b3c5e214",
                    "path": "codec/weights.pth",
                    "sha256": _sha256(self.root / "codec/weights.pth"),
                },
                "watermark": {
                    "source_repo": "Sony/SilentCipher",
                    "revision": "a1c4d021905e0dc5b24be5f68db5fc4dba410ee1",
                    "path": "watermark/44_1_khz/73999_iteration",
                    "files": {
                        filename: _sha256(
                            self.root / "watermark/44_1_khz/73999_iteration" / filename
                        )
                        for filename in (
                            "enc_c.ckpt",
                            "dec_c.ckpt",
                            "dec_m_0.ckpt",
                            "opt.ckpt",
                        )
                    }
                    | {
                        "hparams.yaml": _sha256(
                            self.root / "watermark/44_1_khz/73999_iteration/hparams.yaml"
                        ),
                    },
                },
            },
        }
        (self.root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    def _read_manifest(self):
        return json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))

    def _write_manifest(self, manifest):
        (self.root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    def _assert_error(self, code, asset):
        with self.assertRaisesRegex(AssetManifestError, code) as raised:
            load_inference_assets(self.root)
        self.assertEqual(raised.exception.code, code)
        self.assertEqual(raised.exception.asset, asset)

    def test_load_inference_assets_returns_resolved_local_paths(self):
        assets = load_inference_assets(self.root)
        self.assertEqual(assets.checkpoint_path, self.root / "checkpoint/model.safetensors")
        self.assertEqual(assets.text_tokenizer_path, self.root / "tokenizer")
        self.assertIsNone(assets.caption_tokenizer_path)
        self.assertEqual(assets.codec_path, self.root / "codec/weights.pth")
        self.assertEqual(
            assets.watermark_path,
            self.root / "watermark/44_1_khz/73999_iteration",
        )

    def test_hash_mismatch_is_classified(self):
        (self.root / "codec/weights.pth").write_bytes(b"changed")
        self._assert_error("ASSET_HASH_MISMATCH", "codec")

    def test_missing_manifest_is_rejected(self):
        (self.root / "manifest.json").unlink()
        self._assert_error("ASSET_MANIFEST_INVALID", None)

    def test_unsupported_schema_is_rejected(self):
        manifest = self._read_manifest()
        manifest["schema_version"] = 2
        self._write_manifest(manifest)
        self._assert_error("ASSET_MANIFEST_INVALID", None)

    def test_boolean_schema_version_is_rejected(self):
        manifest = self._read_manifest()
        manifest["schema_version"] = True
        self._write_manifest(manifest)
        self._assert_error("ASSET_MANIFEST_INVALID", None)

    def test_float_schema_version_is_rejected(self):
        manifest = self._read_manifest()
        manifest["schema_version"] = 1.0
        self._write_manifest(manifest)
        self._assert_error("ASSET_MANIFEST_INVALID", None)

    def test_missing_checkpoint_is_classified(self):
        (self.root / "checkpoint/model.safetensors").unlink()
        self._assert_error("ASSET_FILE_MISSING", "checkpoint")

    def test_absolute_path_is_rejected(self):
        manifest = self._read_manifest()
        manifest["assets"]["checkpoint"]["path"] = "/tmp/model.safetensors"
        self._write_manifest(manifest)
        self._assert_error("ASSET_PATH_INVALID", "checkpoint")

    def test_parent_traversal_is_rejected(self):
        manifest = self._read_manifest()
        manifest["assets"]["checkpoint"]["path"] = "../model.safetensors"
        self._write_manifest(manifest)
        self._assert_error("ASSET_PATH_INVALID", "checkpoint")

    def test_symlink_outside_bundle_is_rejected(self):
        external_directory = tempfile.TemporaryDirectory()
        self.addCleanup(external_directory.cleanup)
        external_file = Path(external_directory.name) / "model.safetensors"
        external_file.write_bytes(b"external")
        link = self.root / "checkpoint/external.safetensors"
        link.symlink_to(external_file)

        manifest = self._read_manifest()
        manifest["assets"]["checkpoint"]["path"] = "checkpoint/external.safetensors"
        self._write_manifest(manifest)
        self._assert_error("ASSET_PATH_INVALID", "checkpoint")

    def test_declared_dangling_checkpoint_symlink_is_rejected(self):
        checkpoint = self.root / "checkpoint/model.safetensors"
        checkpoint.unlink()
        checkpoint.symlink_to(self.root / "missing-checkpoint")
        self._assert_error("ASSET_PATH_INVALID", "checkpoint")

    def test_declared_path_with_dangling_parent_symlink_is_rejected(self):
        checkpoint_directory = self.root / "checkpoint"
        (checkpoint_directory / "model.safetensors").unlink()
        checkpoint_directory.rmdir()
        checkpoint_directory.symlink_to(
            self.root / "missing-checkpoint-directory", target_is_directory=True
        )
        self._assert_error("ASSET_PATH_INVALID", "checkpoint")

    def test_declared_dangling_tokenizer_directory_symlink_is_rejected(self):
        tokenizer = self.root / "tokenizer"
        (tokenizer / "tokenizer.json").unlink()
        tokenizer.rmdir()
        tokenizer.symlink_to(self.root / "missing-tokenizer", target_is_directory=True)
        self._assert_error("ASSET_PATH_INVALID", "text_tokenizer")

    def test_undeclared_broken_symlink_is_rejected(self):
        (self.root / "tokenizer/broken.json").symlink_to(self.root / "missing-target")
        self._assert_error("ASSET_PATH_INVALID", "text_tokenizer")

    def test_undeclared_directory_symlink_outside_bundle_is_rejected(self):
        external_directory = tempfile.TemporaryDirectory()
        self.addCleanup(external_directory.cleanup)
        link = self.root / "watermark/44_1_khz/73999_iteration/external-directory"
        link.symlink_to(external_directory.name, target_is_directory=True)
        self._assert_error("ASSET_PATH_INVALID", "watermark")

    def test_missing_watermark_config_is_classified(self):
        (self.root / "watermark/44_1_khz/73999_iteration/hparams.yaml").unlink()
        self._assert_error("ASSET_FILE_MISSING", "watermark")

    def test_undeclared_tokenizer_file_is_rejected(self):
        (self.root / "tokenizer/added_tokens.json").write_bytes(b"{}")
        self._assert_error("ASSET_MANIFEST_INVALID", "text_tokenizer")

    def test_invalid_revision_is_rejected(self):
        manifest = self._read_manifest()
        manifest["assets"]["codec"]["revision"] = "a" * 39
        self._write_manifest(manifest)
        self._assert_error("ASSET_MANIFEST_INVALID", None)

    def test_invalid_source_repository_is_rejected(self):
        manifest = self._read_manifest()
        manifest["assets"]["codec"]["source_repo"] = "Aratako"
        self._write_manifest(manifest)
        self._assert_error("ASSET_MANIFEST_INVALID", None)

    def test_source_repository_with_whitespace_is_rejected(self):
        manifest = self._read_manifest()
        manifest["assets"]["codec"]["source_repo"] = "Aratako/Semantic DACVAE"
        self._write_manifest(manifest)
        self._assert_error("ASSET_MANIFEST_INVALID", None)

    def test_source_repository_with_control_character_is_rejected(self):
        manifest = self._read_manifest()
        manifest["assets"]["codec"]["source_repo"] = "Aratako/Semantic\tDACVAE"
        self._write_manifest(manifest)
        self._assert_error("ASSET_MANIFEST_INVALID", None)

    def test_caption_tokenizer_source_repository_is_validated(self):
        manifest = self._read_manifest()
        caption = dict(manifest["assets"]["text_tokenizer"])
        caption["source_repo"] = "invalid"
        manifest["assets"]["caption_tokenizer"] = caption
        self._write_manifest(manifest)
        self._assert_error("ASSET_MANIFEST_INVALID", None)

    def test_caption_tokenizer_revision_is_validated(self):
        manifest = self._read_manifest()
        caption = dict(manifest["assets"]["text_tokenizer"])
        caption["revision"] = "a" * 39
        manifest["assets"]["caption_tokenizer"] = caption
        self._write_manifest(manifest)
        self._assert_error("ASSET_MANIFEST_INVALID", None)

    def test_missing_asset_path_is_classified_as_invalid_manifest(self):
        manifest = self._read_manifest()
        del manifest["assets"]["checkpoint"]["path"]
        self._write_manifest(manifest)
        self._assert_error("ASSET_MANIFEST_INVALID", None)

    def test_wrong_asset_path_type_is_classified_as_invalid_manifest(self):
        manifest = self._read_manifest()
        manifest["assets"]["checkpoint"]["path"] = []
        self._write_manifest(manifest)
        self._assert_error("ASSET_MANIFEST_INVALID", None)

    def test_wrong_hash_type_is_classified_as_invalid_manifest(self):
        manifest = self._read_manifest()
        manifest["assets"]["checkpoint"]["sha256"] = 42
        self._write_manifest(manifest)
        self._assert_error("ASSET_MANIFEST_INVALID", None)

    def test_wrong_files_type_is_classified_as_invalid_manifest(self):
        manifest = self._read_manifest()
        manifest["assets"]["text_tokenizer"]["files"] = []
        self._write_manifest(manifest)
        self._assert_error("ASSET_MANIFEST_INVALID", "text_tokenizer")

    def test_wrong_caption_entry_type_is_classified_as_invalid_manifest(self):
        manifest = self._read_manifest()
        manifest["assets"]["caption_tokenizer"] = "invalid"
        self._write_manifest(manifest)
        self._assert_error("ASSET_MANIFEST_INVALID", None)
