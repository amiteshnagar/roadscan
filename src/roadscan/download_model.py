"""Build-time external ONNX model downloader for RoadScan."""

from __future__ import annotations

import argparse
import sys
import urllib.error
import urllib.request
from pathlib import Path

from roadscan.config import REPO_ROOT, Settings

CHUNK_SIZE = 1024 * 1024  # 1 MiB streaming chunks


class ModelDownloadError(RuntimeError):
    """Raised when downloading or validating an external model artifact fails."""


def resolve_model_destination(model_path: Path, base_dir: Path | None = None) -> Path:
    """Resolve MODEL_PATH relative to the project root when not already absolute."""
    if model_path.is_absolute():
        return model_path
    root = base_dir if base_dir is not None else Path.cwd().resolve()
    return (root / model_path).resolve()


def download_model_if_needed(
    model_path: Path,
    download_url: str | None,
    *,
    base_dir: Path | None = None,
    force: bool = False,
    timeout: float = 120.0,
) -> Path:
    """Ensure a non-empty ONNX model file exists at ``model_path``.

    Skips downloading if a non-empty file is already present unless ``force=True``.
    Raises ``ModelDownloadError`` on missing configuration, HTTP/network errors,
    or empty downloads so deployment builds fail fast.
    """
    destination = resolve_model_destination(model_path, base_dir=base_dir)

    if not force and destination.is_file() and destination.stat().st_size > 0:
        return destination

    cleaned_url = (download_url or "").strip()
    if not cleaned_url:
        raise ModelDownloadError(
            f"Model file not found at '{destination}' and MODEL_DOWNLOAD_URL is not set. "
            "Provide MODEL_DOWNLOAD_URL pointing to a valid .onnx artifact or place the "
            "file at MODEL_PATH."
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    part_path = destination.with_suffix(f"{destination.suffix}.part")
    part_path.unlink(missing_ok=True)

    request = urllib.request.Request(
        cleaned_url,
        headers={"User-Agent": "RoadScan-ModelDownloader/1.0"},
        method="GET",
    )

    bytes_written = 0
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status_code = getattr(response, "status", 200)
            if status_code < 200 or status_code >= 300:
                raise ModelDownloadError(
                    f"Failed to download model from '{cleaned_url}': HTTP {status_code}"
                )
            with part_path.open("wb") as handle:
                while chunk := response.read(CHUNK_SIZE):
                    handle.write(chunk)
                    bytes_written += len(chunk)
    except urllib.error.HTTPError as exc:
        part_path.unlink(missing_ok=True)
        raise ModelDownloadError(
            f"HTTP {exc.code} while downloading model from '{cleaned_url}': {exc.reason}"
        ) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        part_path.unlink(missing_ok=True)
        raise ModelDownloadError(
            f"Network or I/O error downloading model from '{cleaned_url}': {exc}"
        ) from exc

    if bytes_written == 0 or not part_path.is_file() or part_path.stat().st_size == 0:
        part_path.unlink(missing_ok=True)
        raise ModelDownloadError(f"Downloaded model from '{cleaned_url}' is empty (0 bytes).")

    part_path.replace(destination)
    return destination


def main() -> None:
    """CLI entrypoint to download the configured ONNX model during deployment build."""
    parser = argparse.ArgumentParser(
        description="Download ONNX model from MODEL_DOWNLOAD_URL to MODEL_PATH."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if a non-empty model already exists at MODEL_PATH.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="HTTP request timeout in seconds (default: 120).",
    )
    args = parser.parse_args()

    settings = Settings()
    try:
        target = download_model_if_needed(
            model_path=settings.model_path,
            download_url=settings.model_download_url,
            base_dir=REPO_ROOT,
            force=args.force,
            timeout=args.timeout,
        )
    except ModelDownloadError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    size_mb = target.stat().st_size / (1024 * 1024)
    print(f"Model ready at '{target}' ({size_mb:.2f} MiB, version={settings.model_version})")


if __name__ == "__main__":
    main()
