import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import yaml

from irodori_tts.asset_builder import build_asset_bundle
from irodori_tts.assets import AssetManifestError, load_inference_assets

LOCK_PATH = Path(__file__).parents[1] / "configs/inference-assets-v3.lock.json"
IRODORI_COMMIT = "eaf74d6a19138f743acb5b71a445fd25a57db987"


class BuildAssetBundleTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.root = Path(self.temporary_directory.name).resolve()
        self.downloads = self.root / "downloads"
        self.downloads.mkdir()
        self.checkpoint = self.downloads / "model.safetensors"
        self.checkpoint.write_bytes(b"checkpoint")
        self.codec = self.downloads / "weights.pth"
        self.codec.write_bytes(b"codec")

    def _snapshot_download(self, *, repo_id, revision, local_dir):
        self.assertEqual(repo_id, "Sony/SilentCipher")
        self.assertEqual(revision, "a1c4d021905e0dc5b24be5f68db5fc4dba410ee1")
        source = Path(local_dir) / "44_1_khz/73999_iteration"
        source.mkdir(parents=True)
        (source / "73999_iteration").write_bytes(b"watermark")
        (source / "hparams.yaml").write_bytes(b"config")
        linked_file_target = self.downloads / "linked-file-target"
        linked_file_target.write_bytes(b"must not be copied")
        (source / "linked-file").symlink_to(linked_file_target)
        linked_directory_target = self.downloads / "linked-directory-target"
        linked_directory_target.mkdir()
        (linked_directory_target / "nested.txt").write_bytes(b"must not be copied")
        (source / "linked-directory").symlink_to(linked_directory_target, target_is_directory=True)
        ignored = Path(local_dir) / "not-requested.txt"
        ignored.write_bytes(b"ignored")
        return str(local_dir)

    def _hf_hub_download(self, *, repo_id, revision, filename):
        expected = {
            "Aratako/Irodori-TTS-500M-v3": (
                "236c1e56591279fc24e3c1bf6609fc06e48dde28",
                "model.safetensors",
                self.checkpoint,
            ),
            "Aratako/Semantic-DACVAE-Japanese-32dim": (
                "47376ee24834d7a05a48ebabfe3cde29b3c5e214",
                "weights.pth",
                self.codec,
            ),
        }
        expected_revision, expected_filename, result = expected[repo_id]
        self.assertEqual(revision, expected_revision)
        self.assertEqual(filename, expected_filename)
        return str(result)

    def test_lock_pins_checkpoint_compatible_text_tokenizer(self):
        lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
        model_config = yaml.safe_load(
            (LOCK_PATH.parent / "train_500m_v3_phase2_duration.yaml").read_text(encoding="utf-8")
        )["model"]

        self.assertEqual(
            lock["text_tokenizer"],
            {
                "source_repo": "llm-jp/llm-jp-3-150m",
                "revision": "b112feef602fff752e4dac4c30af6a2c2fa41c7a",
            },
        )
        self.assertEqual(lock["text_tokenizer"]["source_repo"], model_config["text_tokenizer_repo"])
        self.assertEqual(model_config["text_vocab_size"], 99574)

    @patch("irodori_tts.asset_builder.AutoTokenizer.from_pretrained")
    @patch("irodori_tts.asset_builder.snapshot_download")
    @patch("irodori_tts.asset_builder.hf_hub_download")
    def test_builds_bundle_verified_by_shared_resolver(
        self, mock_download, mock_snapshot, mock_tokenizer
    ):
        mock_download.side_effect = self._hf_hub_download
        mock_snapshot.side_effect = self._snapshot_download
        tokenizer = Mock()

        def save_tokenizer(output):
            output = Path(output)
            output.mkdir(parents=True)
            (output / "tokenizer.json").write_bytes(b"tokenizer")
            cache = output / ".cache/huggingface"
            cache.mkdir(parents=True)
            (cache / "metadata.json").write_bytes(b"metadata")

        tokenizer.save_pretrained.side_effect = save_tokenizer
        mock_tokenizer.return_value = tokenizer
        output = self.root / "bundle"

        manifest_path = build_asset_bundle(
            lock_path=LOCK_PATH,
            output_dir=output,
            irodori_commit=IRODORI_COMMIT,
        )

        self.assertEqual(manifest_path, output / "manifest.json")
        self.assertEqual(load_inference_assets(output).codec_path, output / "codec/weights.pth")
        mock_tokenizer.assert_called_once_with(
            "llm-jp/llm-jp-3-150m",
            revision="b112feef602fff752e4dac4c30af6a2c2fa41c7a",
            trust_remote_code=True,
        )
        tokenizer.save_pretrained.assert_called_once_with(output / "tokenizer")
        self.assertFalse((output / ".cache").exists())
        self.assertFalse((output / "tokenizer/.cache").exists())
        self.assertFalse((output / "watermark/not-requested.txt").exists())
        watermark = output / "watermark/44_1_khz/73999_iteration"
        self.assertFalse((watermark / "linked-file").exists())
        self.assertFalse((watermark / "linked-directory").exists())

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        declared = {
            manifest["assets"]["checkpoint"]["path"],
            manifest["assets"]["codec"]["path"],
        }
        for name in ("text_tokenizer", "watermark"):
            entry = manifest["assets"][name]
            declared.update(str(Path(entry["path"]) / path) for path in entry["files"])
        actual = {
            str(path.relative_to(output))
            for path in output.rglob("*")
            if path.is_file() and path != manifest_path
        }
        self.assertEqual(declared, actual)
        self.assertTrue(all(not path.is_symlink() for path in output.rglob("*")))

    @patch("irodori_tts.asset_builder.AutoTokenizer.from_pretrained")
    @patch("irodori_tts.asset_builder.snapshot_download")
    @patch("irodori_tts.asset_builder.hf_hub_download")
    def test_branch_revision_fails_before_downloads(
        self, mock_download, mock_snapshot, mock_tokenizer
    ):
        lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
        lock["checkpoint"]["revision"] = "main"
        lock_path = self.root / "invalid.lock.json"
        lock_path.write_text(json.dumps(lock), encoding="utf-8")

        with self.assertRaisesRegex(AssetManifestError, "ASSET_MANIFEST_INVALID") as raised:
            build_asset_bundle(
                lock_path=lock_path,
                output_dir=self.root / "bundle",
                irodori_commit=IRODORI_COMMIT,
            )

        self.assertEqual(raised.exception.code, "ASSET_MANIFEST_INVALID")
        mock_download.assert_not_called()
        mock_snapshot.assert_not_called()
        mock_tokenizer.assert_not_called()

    @patch("irodori_tts.asset_builder.AutoTokenizer.from_pretrained")
    @patch("irodori_tts.asset_builder.snapshot_download")
    @patch("irodori_tts.asset_builder.hf_hub_download")
    def test_symlinked_output_is_rejected_before_downloads(
        self, mock_download, mock_snapshot, mock_tokenizer
    ):
        target = self.root / "target"
        target.mkdir()
        output = self.root / "bundle"
        output.symlink_to(target, target_is_directory=True)

        with self.assertRaisesRegex(AssetManifestError, "ASSET_MANIFEST_INVALID"):
            build_asset_bundle(
                lock_path=LOCK_PATH,
                output_dir=output,
                irodori_commit=IRODORI_COMMIT,
            )

        self.assertTrue(output.is_symlink())
        self.assertEqual(list(target.iterdir()), [])
        mock_download.assert_not_called()
        mock_snapshot.assert_not_called()
        mock_tokenizer.assert_not_called()

    @patch("irodori_tts.asset_builder.AutoTokenizer.from_pretrained")
    @patch("irodori_tts.asset_builder.snapshot_download")
    @patch("irodori_tts.asset_builder.hf_hub_download")
    def test_keyboard_interrupt_removes_incomplete_output(
        self, mock_download, mock_snapshot, mock_tokenizer
    ):
        mock_download.side_effect = KeyboardInterrupt()
        output = self.root / "bundle"

        with self.assertRaises(KeyboardInterrupt):
            build_asset_bundle(
                lock_path=LOCK_PATH,
                output_dir=output,
                irodori_commit=IRODORI_COMMIT,
            )

        self.assertFalse(output.exists())
        mock_snapshot.assert_not_called()
        mock_tokenizer.assert_not_called()

    @patch("irodori_tts.asset_builder.load_inference_assets")
    @patch("irodori_tts.asset_builder.AutoTokenizer.from_pretrained")
    @patch("irodori_tts.asset_builder.snapshot_download")
    @patch("irodori_tts.asset_builder.hf_hub_download")
    def test_failed_post_write_verification_removes_published_output(
        self, mock_download, mock_snapshot, mock_tokenizer, mock_load
    ):
        mock_download.side_effect = self._hf_hub_download
        mock_snapshot.side_effect = self._snapshot_download
        tokenizer = Mock()

        def save_tokenizer(output):
            output = Path(output)
            output.mkdir(parents=True)
            (output / "tokenizer.json").write_bytes(b"tokenizer")

        tokenizer.save_pretrained.side_effect = save_tokenizer
        mock_tokenizer.return_value = tokenizer
        output = self.root / "bundle"

        def fail_verification(asset_root):
            self.assertEqual(asset_root, output)
            self.assertTrue((output / "manifest.json").is_file())
            raise AssetManifestError("ASSET_HASH_MISMATCH", "verification failed")

        mock_load.side_effect = fail_verification

        with self.assertRaisesRegex(AssetManifestError, "ASSET_HASH_MISMATCH"):
            build_asset_bundle(
                lock_path=LOCK_PATH,
                output_dir=output,
                irodori_commit=IRODORI_COMMIT,
            )

        mock_load.assert_called_once_with(output)
        self.assertFalse(output.exists())

    @patch("irodori_tts.asset_builder.AutoTokenizer.from_pretrained")
    @patch("irodori_tts.asset_builder.snapshot_download")
    @patch("irodori_tts.asset_builder.hf_hub_download")
    def test_failed_build_removes_incomplete_output(
        self, mock_download, mock_snapshot, mock_tokenizer
    ):
        mock_download.side_effect = RuntimeError("download failed")
        output = self.root / "bundle"

        with self.assertRaisesRegex(RuntimeError, "download failed"):
            build_asset_bundle(
                lock_path=LOCK_PATH,
                output_dir=output,
                irodori_commit=IRODORI_COMMIT,
            )

        self.assertFalse(output.exists())
        mock_snapshot.assert_not_called()
        mock_tokenizer.assert_not_called()


if __name__ == "__main__":
    unittest.main()
