from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SHA_RE = re.compile(r"^[0-9a-f]{40}$")
HASH_RE = re.compile(r"^[0-9a-f]{64}$")
SOURCE_REPO_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")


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
    unresolved = root
    try:
        for part in candidate.parts:
            unresolved /= part
            if unresolved.is_symlink():
                target = unresolved.resolve(strict=True)
                if not target.is_relative_to(root):
                    raise AssetManifestError("ASSET_PATH_INVALID", relative, asset=asset)
        resolved = (root / candidate).resolve(strict=False)
    except AssetManifestError:
        raise
    except (OSError, RuntimeError) as exc:
        raise AssetManifestError("ASSET_PATH_INVALID", relative, asset=asset) from exc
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
    declared = entry["files"]
    actual = set()
    for path in directory.rglob("*"):
        relative = str(path.relative_to(directory))
        if path.is_symlink():
            try:
                target = path.resolve(strict=True)
            except (OSError, RuntimeError) as exc:
                raise AssetManifestError("ASSET_PATH_INVALID", relative, asset=asset) from exc
            if not target.is_relative_to(root):
                raise AssetManifestError("ASSET_PATH_INVALID", relative, asset=asset)
            if not target.is_file():
                raise AssetManifestError(
                    "ASSET_MANIFEST_INVALID", f"non-regular entry in {asset}", asset=asset
                )
            actual.add(relative)
        elif path.is_file():
            actual.add(relative)
        elif not path.is_dir():
            raise AssetManifestError(
                "ASSET_MANIFEST_INVALID", f"non-regular entry in {asset}", asset=asset
            )
    for relative, expected_hash in declared.items():
        _require_file(directory, relative, expected_hash, asset=asset)
    if actual != set(declared):
        raise AssetManifestError(
            "ASSET_MANIFEST_INVALID", f"undeclared files in {asset}", asset=asset
        )
    return directory


def _validate_provenance(entry: Any, *, asset: str) -> dict[str, Any]:
    if not isinstance(entry, dict):
        raise TypeError(f"{asset} must be an object")
    source_repo = entry["source_repo"]
    revision = entry["revision"]
    if not isinstance(source_repo, str) or not SOURCE_REPO_RE.fullmatch(source_repo):
        raise ValueError(f"invalid source repository for {asset}")
    if not isinstance(revision, str) or not SHA_RE.fullmatch(revision):
        raise ValueError(f"invalid revision for {asset}")
    return entry


def _validate_file_entry(entry: Any, *, asset: str) -> dict[str, Any]:
    validated = _validate_provenance(entry, asset=asset)
    if not isinstance(validated["path"], str) or not validated["path"]:
        raise TypeError(f"{asset}.path must be a string")
    expected_hash = validated["sha256"]
    if not isinstance(expected_hash, str) or not HASH_RE.fullmatch(expected_hash):
        raise ValueError(f"invalid hash for {asset}")
    return validated


def _validate_directory_entry(entry: Any, *, asset: str) -> dict[str, Any]:
    validated = _validate_provenance(entry, asset=asset)
    if not isinstance(validated["path"], str) or not validated["path"]:
        raise TypeError(f"{asset}.path must be a string")
    declared = validated["files"]
    if not isinstance(declared, dict) or not declared:
        raise AssetManifestError("ASSET_MANIFEST_INVALID", f"{asset}.files", asset=asset)
    for relative, expected_hash in declared.items():
        if (
            not isinstance(relative, str)
            or not relative
            or not isinstance(expected_hash, str)
            or not HASH_RE.fullmatch(expected_hash)
        ):
            raise AssetManifestError("ASSET_MANIFEST_INVALID", f"{asset}.files", asset=asset)
    return validated


def _load_manifest(root: Path) -> dict[str, dict[str, Any]]:
    try:
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise TypeError("manifest must be an object")
        irodori_commit = manifest["irodori_commit"]
        schema_version = manifest["schema_version"]
        if (
            type(schema_version) is not int
            or schema_version != 1
            or not isinstance(irodori_commit, str)
            or not SHA_RE.fullmatch(irodori_commit)
        ):
            raise ValueError("unsupported schema or invalid Irodori commit")
        entries = manifest["assets"]
        if not isinstance(entries, dict):
            raise TypeError("assets must be an object")
        entries["checkpoint"] = _validate_file_entry(entries["checkpoint"], asset="checkpoint")
        entries["text_tokenizer"] = _validate_directory_entry(
            entries["text_tokenizer"], asset="text_tokenizer"
        )
        entries["codec"] = _validate_file_entry(entries["codec"], asset="codec")
        entries["watermark"] = _validate_directory_entry(entries["watermark"], asset="watermark")
        if "caption_tokenizer" in entries:
            entries["caption_tokenizer"] = _validate_directory_entry(
                entries["caption_tokenizer"], asset="caption_tokenizer"
            )
        return entries
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise AssetManifestError("ASSET_MANIFEST_INVALID", str(exc)) from exc


def load_inference_assets(asset_root: str | Path) -> InferenceAssets:
    root = Path(asset_root).resolve(strict=False)
    entries = _load_manifest(root)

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
