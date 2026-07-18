from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SHA_RE = re.compile(r"^[0-9a-f]{40}$")
HASH_RE = re.compile(r"^[0-9a-f]{64}$")
SOURCE_REPO_RE = re.compile(r"^[^/]+/[^/]+$")


class AssetManifestError(RuntimeError):
    def __init__(self, code: str, message: str, *, asset: str | None = None) -> None:
        self.code = code
        self.asset = asset
        super().__init__(f"{code}: {message}")


@dataclass(frozen=True)
class InferenceAssets:
    root: Path
    checkpoint_path: Path
    text_tokenizer_path: Path
    caption_tokenizer_path: Path | None
    codec_path: Path
    watermark_path: Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_path(root: Path, relative: str, *, asset: str) -> Path:
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise AssetManifestError("ASSET_PATH_INVALID", relative, asset=asset)
    resolved = (root / candidate).resolve(strict=False)
    if not resolved.is_relative_to(root):
        raise AssetManifestError("ASSET_PATH_INVALID", relative, asset=asset)
    return resolved


def _require_file(root: Path, relative: str, expected_hash: str, *, asset: str) -> Path:
    path = _safe_path(root, relative, asset=asset)
    if not path.is_file():
        raise AssetManifestError("ASSET_FILE_MISSING", relative, asset=asset)
    if not HASH_RE.fullmatch(expected_hash) or _sha256(path) != expected_hash:
        raise AssetManifestError("ASSET_HASH_MISMATCH", relative, asset=asset)
    return path


def _require_directory_files(root: Path, entry: dict[str, Any], *, asset: str) -> Path:
    directory = _safe_path(root, entry["path"], asset=asset)
    if not directory.is_dir():
        raise AssetManifestError("ASSET_FILE_MISSING", entry["path"], asset=asset)
    declared = entry.get("files")
    if not isinstance(declared, dict) or not declared:
        raise AssetManifestError("ASSET_MANIFEST_INVALID", f"{asset}.files", asset=asset)
    for relative, expected_hash in declared.items():
        _require_file(directory, relative, expected_hash, asset=asset)
    actual = {str(path.relative_to(directory)) for path in directory.rglob("*") if path.is_file()}
    if actual != set(declared):
        raise AssetManifestError(
            "ASSET_MANIFEST_INVALID", f"undeclared files in {asset}", asset=asset
        )
    return directory


def load_inference_assets(asset_root: str | Path) -> InferenceAssets:
    root = Path(asset_root).resolve(strict=False)
    try:
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if manifest["schema_version"] != 1 or not SHA_RE.fullmatch(manifest["irodori_commit"]):
            raise ValueError("unsupported schema or invalid Irodori commit")
        entries = manifest["assets"]
        for name in ("checkpoint", "text_tokenizer", "codec", "watermark"):
            entry = entries[name]
            if not SOURCE_REPO_RE.fullmatch(entry["source_repo"]):
                raise ValueError(f"invalid source repository for {name}")
            if not SHA_RE.fullmatch(entry["revision"]):
                raise ValueError(f"invalid revision for {name}")
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise AssetManifestError("ASSET_MANIFEST_INVALID", str(exc)) from exc

    checkpoint = _require_file(
        root,
        entries["checkpoint"]["path"],
        entries["checkpoint"]["sha256"],
        asset="checkpoint",
    )
    tokenizer = _require_directory_files(root, entries["text_tokenizer"], asset="text_tokenizer")
    codec = _require_file(root, entries["codec"]["path"], entries["codec"]["sha256"], asset="codec")
    watermark = _require_directory_files(root, entries["watermark"], asset="watermark")
    caption = None
    if "caption_tokenizer" in entries:
        caption = _require_directory_files(
            root, entries["caption_tokenizer"], asset="caption_tokenizer"
        )
    return InferenceAssets(root, checkpoint, tokenizer, caption, codec, watermark)
