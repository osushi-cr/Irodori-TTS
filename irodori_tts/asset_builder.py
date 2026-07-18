from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download, snapshot_download
from transformers import AutoTokenizer

from irodori_tts.assets import AssetManifestError, load_inference_assets

SHA_RE = re.compile(r"^[0-9a-f]{40}$")
SOURCE_REPO_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")
ASSET_NAMES = ("checkpoint", "text_tokenizer", "codec", "watermark")


def _invalid(message: str) -> AssetManifestError:
    return AssetManifestError("ASSET_MANIFEST_INVALID", message)


def _validate_relative_path(value: Any, *, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise _invalid(f"{field} must be a non-empty relative path")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise _invalid(f"invalid {field}")
    return value


def _validate_lock_entry(entry: Any, *, asset: str) -> dict[str, Any]:
    if not isinstance(entry, dict):
        raise _invalid(f"{asset} must be an object")
    source_repo = entry.get("source_repo")
    revision = entry.get("revision")
    if not isinstance(source_repo, str) or not SOURCE_REPO_RE.fullmatch(source_repo):
        raise _invalid(f"invalid source repository for {asset}")
    if not isinstance(revision, str) or not SHA_RE.fullmatch(revision):
        raise _invalid(f"invalid revision for {asset}")
    return entry


def _load_lock(lock_path: str | Path) -> dict[str, Any]:
    try:
        lock = json.loads(Path(lock_path).read_text(encoding="utf-8"))
        if not isinstance(lock, dict) or type(lock.get("schema_version")) is not int:
            raise _invalid("lock must be an object with an integer schema_version")
        if lock["schema_version"] != 1:
            raise _invalid("unsupported lock schema")
        for asset in ASSET_NAMES:
            lock[asset] = _validate_lock_entry(lock[asset], asset=asset)
        for asset in ("checkpoint", "codec"):
            filename = _validate_relative_path(
                lock[asset].get("filename"), field=f"{asset}.filename"
            )
            if len(Path(filename).parts) != 1:
                raise _invalid(f"{asset}.filename must be a filename")
        _validate_relative_path(lock["watermark"].get("source_path"), field="watermark.source_path")
        return lock
    except AssetManifestError:
        raise
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise _invalid(str(exc)) from exc


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _directory_hashes(directory: Path) -> dict[str, str]:
    files: dict[str, str] = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise _invalid(f"symlink in bundle: {path.relative_to(directory)}")
        if path.is_file():
            files[str(path.relative_to(directory))] = _sha256(path)
        elif not path.is_dir():
            raise _invalid(f"non-regular entry in bundle: {path.relative_to(directory)}")
    if not files:
        raise _invalid(f"asset directory is empty: {directory.name}")
    return files


def _ignore_watermark_entries(directory: str, names: list[str]) -> set[str]:
    root = Path(directory)
    return {name for name in names if (root / name).is_symlink()}


def _remove_huggingface_metadata(output_dir: Path) -> None:
    for cache in sorted(output_dir.rglob(".cache/huggingface"), reverse=True):
        if cache.is_dir():
            shutil.rmtree(cache)
            parent = cache.parent
            if parent.name == ".cache" and not any(parent.iterdir()):
                parent.rmdir()


def _write_manifest_atomically(output_dir: Path, manifest: dict[str, Any]) -> Path:
    manifest_path = output_dir / "manifest.json"
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=output_dir, prefix=".manifest-", suffix=".tmp", delete=False
    ) as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True)
        stream.write("\n")
        temporary_path = Path(stream.name)
    temporary_path.replace(manifest_path)
    return manifest_path


def build_asset_bundle(
    *, lock_path: str | Path, output_dir: str | Path, irodori_commit: str
) -> Path:
    lock = _load_lock(lock_path)
    if not isinstance(irodori_commit, str) or not SHA_RE.fullmatch(irodori_commit):
        raise _invalid("invalid Irodori commit")

    output = Path(output_dir)
    if output.is_symlink():
        raise _invalid(f"output directory must not be a symlink: {output}")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise _invalid(f"output directory is not empty: {output}")

    try:
        output.mkdir(parents=True, exist_ok=True)

        checkpoint = lock["checkpoint"]
        checkpoint_source = hf_hub_download(
            repo_id=checkpoint["source_repo"],
            revision=checkpoint["revision"],
            filename=checkpoint["filename"],
        )
        checkpoint_path = output / "checkpoint" / checkpoint["filename"]
        checkpoint_path.parent.mkdir(parents=True)
        shutil.copy2(checkpoint_source, checkpoint_path)

        tokenizer_entry = lock["text_tokenizer"]
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_entry["source_repo"],
            revision=tokenizer_entry["revision"],
            trust_remote_code=True,
        )
        tokenizer_path = output / "tokenizer"
        tokenizer.save_pretrained(tokenizer_path)

        codec = lock["codec"]
        codec_source = hf_hub_download(
            repo_id=codec["source_repo"],
            revision=codec["revision"],
            filename=codec["filename"],
        )
        codec_path = output / "codec" / codec["filename"]
        codec_path.parent.mkdir(parents=True)
        shutil.copy2(codec_source, codec_path)

        watermark = lock["watermark"]
        with tempfile.TemporaryDirectory(prefix="irodori-watermark-") as watermark_source:
            snapshot_download(
                repo_id=watermark["source_repo"],
                revision=watermark["revision"],
                local_dir=watermark_source,
            )
            watermark_relative = Path(watermark["source_path"])
            watermark_path = output / "watermark" / watermark_relative
            shutil.copytree(
                Path(watermark_source) / watermark_relative,
                watermark_path,
                ignore=_ignore_watermark_entries,
            )

        _remove_huggingface_metadata(output)
        manifest = {
            "schema_version": 1,
            "irodori_commit": irodori_commit,
            "assets": {
                "checkpoint": {
                    "source_repo": checkpoint["source_repo"],
                    "revision": checkpoint["revision"],
                    "path": str(checkpoint_path.relative_to(output)),
                    "sha256": _sha256(checkpoint_path),
                },
                "text_tokenizer": {
                    "source_repo": tokenizer_entry["source_repo"],
                    "revision": tokenizer_entry["revision"],
                    "path": str(tokenizer_path.relative_to(output)),
                    "files": _directory_hashes(tokenizer_path),
                },
                "codec": {
                    "source_repo": codec["source_repo"],
                    "revision": codec["revision"],
                    "path": str(codec_path.relative_to(output)),
                    "sha256": _sha256(codec_path),
                },
                "watermark": {
                    "source_repo": watermark["source_repo"],
                    "revision": watermark["revision"],
                    "path": str(watermark_path.relative_to(output)),
                    "files": _directory_hashes(watermark_path),
                },
            },
        }
        manifest_path = _write_manifest_atomically(output, manifest)
        load_inference_assets(output)
        return manifest_path
    except BaseException:
        if output.is_symlink():
            output.unlink()
        elif output.exists():
            shutil.rmtree(output)
        raise


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build and verify immutable inference assets")
    subparsers = parser.add_subparsers(dest="command", required=True)
    build = subparsers.add_parser("build")
    build.add_argument("--lock", required=True)
    build.add_argument("--output", required=True)
    build.add_argument("--irodori-commit", required=True)
    verify = subparsers.add_parser("verify")
    verify.add_argument("--asset-root", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "build":
            result = build_asset_bundle(
                lock_path=args.lock,
                output_dir=args.output,
                irodori_commit=args.irodori_commit,
            )
        else:
            result = load_inference_assets(args.asset_root).root
        print(result)
        return 0
    except AssetManifestError as exc:
        print(exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
