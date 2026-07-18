from __future__ import annotations

import ast
import sys
import tempfile
import types
import unittest
from dataclasses import fields
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch

from irodori_tts.assets import AssetManifestError, InferenceAssets
from irodori_tts.codec import DACVAECodec
from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey
from irodori_tts.watermark import SilentCipherWatermarker


class RuntimeLocalAssetsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        checkpoint_path = self.root / "model.safetensors"
        checkpoint_path.write_bytes(b"checkpoint")
        text_tokenizer_path = self.root / "tokenizer"
        text_tokenizer_path.mkdir()
        codec_path = self.root / "weights.pth"
        codec_path.write_bytes(b"codec")
        watermark_path = self.root / "watermark"
        watermark_path.mkdir()
        for filename in ("enc_c.ckpt", "dec_c.ckpt", "dec_m_0.ckpt", "opt.ckpt"):
            (watermark_path / filename).write_bytes(b"watermark")
        (watermark_path / "hparams.yaml").write_text("model: test\n", encoding="utf-8")
        self.bundle = InferenceAssets(
            root=self.root,
            checkpoint_path=checkpoint_path,
            text_tokenizer_path=text_tokenizer_path,
            caption_tokenizer_path=None,
            codec_path=codec_path,
            watermark_path=watermark_path,
        )

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def _runtime_key(self, **overrides: object) -> RuntimeKey:
        values: dict[str, object] = {
            "checkpoint_path": str(self.bundle.checkpoint_path),
            "text_tokenizer_path": str(self.bundle.text_tokenizer_path),
            "codec_path": str(self.bundle.codec_path),
            "watermark_path": str(self.bundle.watermark_path),
            "model_device": "cpu",
        }
        values.update(overrides)
        return RuntimeKey(**values)

    def _parse_source(self, relative_path: str) -> tuple[str, ast.Module]:
        source = (Path(__file__).parents[1] / relative_path).read_text(encoding="utf-8")
        return source, ast.parse(source)

    def test_inference_entrypoints_use_one_explicit_asset_root_contract(self) -> None:
        required_runtime_keywords = {
            "checkpoint_path",
            "text_tokenizer_path",
            "caption_tokenizer_path",
            "codec_path",
            "watermark_path",
            "model_device",
            "model_precision",
        }
        for relative_path in ("infer.py", "gradio_app.py", "gradio_app_voicedesign.py"):
            with self.subTest(entrypoint=relative_path):
                source, tree = self._parse_source(relative_path)
                arguments = [
                    node
                    for node in ast.walk(tree)
                    if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "add_argument"
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                ]
                argument_names = {argument.args[0].value for argument in arguments}
                self.assertIn("--asset-root", argument_names)
                asset_root_arguments = [
                    argument for argument in arguments if argument.args[0].value == "--asset-root"
                ]
                self.assertEqual(len(asset_root_arguments), 1)
                self.assertTrue(
                    any(
                        keyword.arg == "required"
                        and isinstance(keyword.value, ast.Constant)
                        and keyword.value.value is True
                        for keyword in asset_root_arguments[0].keywords
                    )
                )
                self.assertNotIn("--checkpoint-repo", argument_names)
                self.assertNotIn("--hf-checkpoint", argument_names)
                self.assertNotIn("--codec-repo", argument_names)
                load_calls = [
                    node
                    for node in ast.walk(tree)
                    if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "load_inference_assets"
                ]
                self.assertEqual(len(load_calls), 1)
                runtime_calls = [
                    node
                    for node in ast.walk(tree)
                    if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "RuntimeKey"
                ]
                self.assertEqual(len(runtime_calls), 1)
                runtime_keywords = {keyword.arg for keyword in runtime_calls[0].keywords}
                self.assertTrue(required_runtime_keywords.issubset(runtime_keywords))
                self.assertNotIn("checkpoint", runtime_keywords)
                self.assertNotIn("checkpoint_repo", runtime_keywords)
                self.assertNotIn("codec_repo", runtime_keywords)
                self.assertNotIn("hf_hub_download", source)

    def test_prepare_manifest_requires_explicit_local_codec_path(self) -> None:
        source, tree = self._parse_source("prepare_manifest.py")
        arguments = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ]
        argument_names = {argument.args[0].value for argument in arguments}
        self.assertIn("--codec-path", argument_names)
        self.assertNotIn("--codec-repo", argument_names)
        codec_path_argument = next(
            argument for argument in arguments if argument.args[0].value == "--codec-path"
        )
        self.assertTrue(
            any(
                keyword.arg == "required"
                and isinstance(keyword.value, ast.Constant)
                and keyword.value.value is True
                for keyword in codec_path_argument.keywords
            )
        )
        codec_load_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "load"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "DACVAECodec"
        ]
        self.assertEqual(len(codec_load_calls), 1)
        self.assertEqual(len(codec_load_calls[0].args), 1)
        self.assertNotIn("repo_id", {keyword.arg for keyword in codec_load_calls[0].keywords})
        self.assertIn("codec.move_to", source)

    def test_runtime_key_has_locked_local_path_interface(self) -> None:
        key = self._runtime_key()

        self.assertEqual(key.checkpoint_path, str(self.bundle.checkpoint_path))
        self.assertEqual(
            [field.name for field in fields(RuntimeKey)],
            [
                "checkpoint_path",
                "text_tokenizer_path",
                "codec_path",
                "watermark_path",
                "model_device",
                "caption_tokenizer_path",
                "model_precision",
                "codec_device",
                "codec_precision",
                "codec_deterministic_encode",
                "codec_deterministic_decode",
                "compile_model",
                "compile_dynamic",
            ],
        )

    def test_runtime_key_rejects_repository_identifier(self) -> None:
        with self.assertRaisesRegex(ValueError, "local file path"):
            self._runtime_key(checkpoint_path="Aratako/Irodori-TTS-500M-v3")

    def test_watermarker_passes_explicit_checkpoint_and_config(self) -> None:
        get_model = MagicMock()
        silentcipher = types.SimpleNamespace(get_model=get_model)

        with patch.dict(sys.modules, {"silentcipher": silentcipher}):
            SilentCipherWatermarker(
                device="cpu",
                watermark_path=self.bundle.watermark_path,
            )

        get_model.assert_called_once_with(
            model_type="44.1k",
            device="cpu",
            ckpt_path=str(self.bundle.watermark_path),
            config_path=str(self.bundle.watermark_path / "hparams.yaml"),
        )

    def test_watermarker_missing_required_component_fails_closed(self) -> None:
        for filename in (
            "enc_c.ckpt",
            "dec_c.ckpt",
            "dec_m_0.ckpt",
            "opt.ckpt",
            "hparams.yaml",
        ):
            with self.subTest(filename=filename):
                missing = self.bundle.watermark_path / filename
                contents = missing.read_bytes()
                missing.unlink()
                get_model = MagicMock()
                silentcipher = types.SimpleNamespace(get_model=get_model)

                with (
                    patch.dict(sys.modules, {"silentcipher": silentcipher}),
                    self.assertRaises(AssetManifestError) as raised,
                ):
                    SilentCipherWatermarker(
                        device="cpu",
                        watermark_path=self.bundle.watermark_path,
                    )

                self.assertEqual(raised.exception.code, "WATERMARK_ASSET_INVALID")
                self.assertEqual(raised.exception.asset, "watermark")
                get_model.assert_not_called()
                missing.write_bytes(contents)

    def test_from_key_uses_only_local_loaders(self) -> None:
        model_config = {
            "text_vocab_size": 10,
            "text_tokenizer_repo": "ignored/text",
            "latent_dim": 4,
            "use_caption_condition": False,
        }
        tokenizer = MagicMock(vocab_size=10)
        codec = MagicMock(latent_dim=4)
        model = MagicMock()
        model.parameters.return_value = iter([])

        with (
            patch("huggingface_hub.hf_hub_download") as hf_download,
            patch("huggingface_hub.snapshot_download") as snapshot_download,
            patch(
                "irodori_tts.inference_runtime._load_checkpoint_for_inference",
                return_value=({}, model_config, None),
            ),
            patch(
                "irodori_tts.inference_runtime.PretrainedTextTokenizer.from_pretrained",
                return_value=tokenizer,
            ) as load_tokenizer,
            patch(
                "irodori_tts.inference_runtime.DACVAECodec.load", return_value=codec
            ) as load_codec,
            patch("irodori_tts.inference_runtime.TextToLatentRFDiT", return_value=model),
            patch("irodori_tts.inference_runtime._move_inference_module", return_value=model),
            patch("irodori_tts.inference_runtime.InferenceRuntime.__init__", return_value=None),
        ):
            InferenceRuntime.from_key(self._runtime_key())

        load_tokenizer.assert_called_once_with(
            self.bundle.text_tokenizer_path,
            add_bos=True,
            local_files_only=True,
        )
        load_codec.assert_called_once()
        self.assertEqual(load_codec.call_args.args, (self.bundle.codec_path,))
        hf_download.assert_not_called()
        snapshot_download.assert_not_called()

    def test_tokenizer_vocab_mismatch_is_classified_before_model_creation(self) -> None:
        model_config = {
            "text_vocab_size": 10,
            "text_tokenizer_repo": "ignored/text",
            "latent_dim": 4,
            "use_caption_condition": False,
        }
        tokenizer = MagicMock(vocab_size=11)

        with (
            patch(
                "irodori_tts.inference_runtime._load_checkpoint_for_inference",
                return_value=({}, model_config, None),
            ),
            patch(
                "irodori_tts.inference_runtime.PretrainedTextTokenizer.from_pretrained",
                return_value=tokenizer,
            ),
            patch("irodori_tts.inference_runtime.TextToLatentRFDiT") as model_constructor,
            self.assertRaises(AssetManifestError) as raised,
        ):
            InferenceRuntime.from_key(self._runtime_key())

        self.assertEqual(raised.exception.code, "TOKENIZER_VOCAB_MISMATCH")
        model_constructor.assert_not_called()

    def test_codec_mismatch_is_detected_before_requested_device_or_model_move(self) -> None:
        model_config = {
            "text_vocab_size": 10,
            "text_tokenizer_repo": "ignored/text",
            "latent_dim": 4,
            "use_caption_condition": False,
        }
        tokenizer = MagicMock(vocab_size=10)
        codec = MagicMock(latent_dim=5)

        with (
            patch(
                "irodori_tts.inference_runtime.resolve_runtime_device",
                side_effect=lambda value: torch.device(value),
            ),
            patch(
                "irodori_tts.inference_runtime._load_checkpoint_for_inference",
                return_value=({}, model_config, None),
            ),
            patch(
                "irodori_tts.inference_runtime.PretrainedTextTokenizer.from_pretrained",
                return_value=tokenizer,
            ),
            patch(
                "irodori_tts.inference_runtime.DACVAECodec.load", return_value=codec
            ) as load_codec,
            patch("irodori_tts.inference_runtime.TextToLatentRFDiT") as model_constructor,
            patch("irodori_tts.inference_runtime._move_inference_module") as move_model,
            self.assertRaises(AssetManifestError) as raised,
        ):
            InferenceRuntime.from_key(self._runtime_key(codec_device="cuda"))

        self.assertEqual(raised.exception.code, "CODEC_DIMENSION_MISMATCH")
        self.assertNotIn("device", load_codec.call_args.kwargs)
        self.assertNotIn("dtype", load_codec.call_args.kwargs)
        codec.move_to.assert_not_called()
        model_constructor.assert_not_called()
        move_model.assert_not_called()

    def test_codec_rejects_repo_id_without_download_or_backend_load(self) -> None:
        dacvae_load = MagicMock()
        dacvae_module = types.SimpleNamespace(DACVAE=types.SimpleNamespace(load=dacvae_load))

        with (
            patch.dict(sys.modules, {"dacvae": dacvae_module}),
            patch("huggingface_hub.hf_hub_download") as hf_download,
            patch("huggingface_hub.snapshot_download") as snapshot_download,
            self.assertRaisesRegex(ValueError, "local file path"),
        ):
            DACVAECodec.load("Aratako/Semantic-DACVAE-Japanese-32dim")

        dacvae_load.assert_not_called()
        hf_download.assert_not_called()
        snapshot_download.assert_not_called()

    def test_codec_has_no_sibling_import_fallback(self) -> None:
        codec_source = Path(DACVAECodec.load.__code__.co_filename).read_text(encoding="utf-8")

        self.assertNotIn("sys.path.insert", codec_source)
        self.assertNotIn(' / "dacvae"', codec_source)

    def test_caption_vocab_mismatch_names_explicit_local_path(self) -> None:
        caption_path = self.root / "caption-tokenizer"
        caption_path.mkdir()
        model_config = {
            "text_vocab_size": 10,
            "text_tokenizer_repo": "ignored/text",
            "latent_dim": 4,
            "use_caption_condition": True,
            "caption_vocab_size": 11,
            "caption_tokenizer_repo": "metadata/caption-repo",
        }
        text_tokenizer = MagicMock(vocab_size=10)
        caption_tokenizer = MagicMock(vocab_size=12)

        with (
            patch(
                "irodori_tts.inference_runtime._load_checkpoint_for_inference",
                return_value=({}, model_config, None),
            ),
            patch(
                "irodori_tts.inference_runtime.PretrainedTextTokenizer.from_pretrained",
                side_effect=[text_tokenizer, caption_tokenizer],
            ),
            self.assertRaises(AssetManifestError) as raised,
        ):
            InferenceRuntime.from_key(self._runtime_key(caption_tokenizer_path=str(caption_path)))

        self.assertEqual(raised.exception.code, "TOKENIZER_VOCAB_MISMATCH")
        self.assertIn(str(caption_path), str(raised.exception))
        self.assertNotIn("metadata/caption-repo", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
