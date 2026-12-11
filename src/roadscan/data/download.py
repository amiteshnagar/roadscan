"""Download and extract RDD2022 country subsets from the official Figshare archive."""

from __future__ import annotations

import argparse
import json
import struct
import time
import zipfile
import zlib
from pathlib import Path

import remotezip
import requests
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.util.retry import Retry

from roadscan.config import REPO_ROOT, ParamsConfig, load_params

CHUNK_SIZE = 8 * 1024 * 1024  # 8 MiB per HTTP range request (fits within Figshare redirect TTL)
LOCAL_HEADER_SIZE = 30
LOCAL_HEADER_SIGNATURE = b"PK\x03\x04"


def _build_session() -> requests.Session:
    """Create an HTTP session with automatic retries for transient network errors."""
    session = requests.Session()
    retries = Retry(
        total=5,
        backoff_factor=1.5,
        status_forcelist=[403, 429, 500, 502, 503, 504],
        allowed_methods=["GET", "HEAD"],
    )
    adapter = HTTPAdapter(max_retries=retries)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def _compute_crc32(file_path: Path) -> int:
    """Compute unsigned CRC32 checksum for a local file."""
    crc = 0
    with file_path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            crc = zlib.crc32(chunk, crc)
    return crc & 0xFFFFFFFF


def _fetch_range(
    session: requests.Session,
    url: str,
    start: int,
    end: int,
    max_attempts: int = 6,
) -> bytes:
    """Fetch an inclusive byte range [start, end] with retry on transient errors."""
    headers = {"Range": f"bytes={start}-{end}"}
    last_err: Exception | None = None
    for attempt in range(max_attempts):
        try:
            resp = session.get(url, headers=headers, timeout=(15, 60))
            if resp.status_code in (200, 206):
                return resp.content
            resp.raise_for_status()
        except (requests.RequestException, OSError) as exc:
            last_err = exc
            time.sleep(min(2.0**attempt, 15.0))
    raise RuntimeError(f"Failed to fetch byte range {start}-{end} from {url}") from last_err


def _download_stored_member(
    session: requests.Session,
    url: str,
    info: zipfile.ZipInfo,
    dest_path: Path,
) -> None:
    """Stream an uncompressed ZIP_STORED nested archive via resumable byte-range requests."""
    header_bytes = _fetch_range(
        session,
        url,
        info.header_offset,
        info.header_offset + LOCAL_HEADER_SIZE - 1,
    )
    if header_bytes[:4] != LOCAL_HEADER_SIGNATURE:
        raise ValueError(f"Unexpected local header signature for {info.filename}")

    name_len, extra_len = struct.unpack("<HH", header_bytes[26:30])
    data_start = info.header_offset + LOCAL_HEADER_SIZE + name_len + extra_len
    total_size = info.file_size

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    downloaded = part_path.stat().st_size if part_path.exists() else 0
    if downloaded > total_size:
        part_path.unlink()
        downloaded = 0

    mode = "ab" if downloaded > 0 else "wb"
    with (
        part_path.open(mode) as handle,
        tqdm(
            total=total_size,
            initial=downloaded,
            unit="B",
            unit_scale=True,
            desc=dest_path.name,
        ) as bar,
    ):
        while downloaded < total_size:
            end = min(downloaded + CHUNK_SIZE - 1, total_size - 1)
            chunk = _fetch_range(session, url, data_start + downloaded, data_start + end)
            expected_len = end - downloaded + 1
            if len(chunk) != expected_len:
                raise RuntimeError(
                    f"Range length mismatch for {dest_path.name}: "
                    f"expected {expected_len}, got {len(chunk)}"
                )
            handle.write(chunk)
            downloaded += len(chunk)
            bar.update(len(chunk))

    actual_crc = _compute_crc32(part_path)
    if actual_crc != info.CRC:
        part_path.unlink(missing_ok=True)
        raise ValueError(
            f"CRC mismatch for {dest_path.name}: expected {info.CRC:#x}, got {actual_crc:#x}"
        )
    part_path.replace(dest_path)


def _extract_train_subset(archive_path: Path, raw_dir: Path, subset: str) -> dict[str, int]:
    """Safely extract only the annotated train/ folder for a country subset."""
    train_prefix = f"{subset}/train/"
    alt_prefix = f"RDD2022/{subset}/train/"
    extracted_images = 0
    extracted_xmls = 0

    raw_root = raw_dir.resolve()
    with zipfile.ZipFile(archive_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            normalized = member.filename.replace("\\", "/")
            if normalized.startswith(alt_prefix):
                rel_path = normalized[len("RDD2022/") :]
            elif normalized.startswith(train_prefix):
                rel_path = normalized
            else:
                continue

            target = (raw_root / rel_path).resolve()
            if not target.is_relative_to(raw_root):
                raise ValueError(f"Unsafe zip path detected: {member.filename}")

            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists() or target.stat().st_size != member.file_size:
                with zf.open(member) as src, target.open("wb") as dst:
                    dst.write(src.read())

            suffix = target.suffix.lower()
            if suffix == ".xml":
                extracted_xmls += 1
            elif suffix in {".jpg", ".jpeg", ".png"}:
                extracted_images += 1

    return {"images": extracted_images, "xmls": extracted_xmls}


def download_subsets(params: ParamsConfig, force: bool = False) -> Path:
    """Download and extract configured RDD2022 country subsets."""
    raw_dir = REPO_ROOT / params.paths.raw_dir
    archives_dir = raw_dir / "archives"
    archives_dir.mkdir(parents=True, exist_ok=True)

    session = _build_session()
    with remotezip.RemoteZip(params.data.figshare_zip_url, session=session) as outer_zip:
        manifest_subsets: dict[str, dict[str, object]] = {}

        for subset in params.data.subsets:
            member_name = f"RDD2022/{subset}.zip"
            info = outer_zip.getinfo(member_name)
            archive_path = archives_dir / f"{subset}.zip"

            needs_download = force or not archive_path.exists()
            if not needs_download:
                same_size = archive_path.stat().st_size == info.file_size
                same_crc = same_size and (_compute_crc32(archive_path) == info.CRC)
                needs_download = not same_crc

            if needs_download:
                if info.compress_type == zipfile.ZIP_STORED:
                    _download_stored_member(
                        session=session,
                        url=params.data.figshare_zip_url,
                        info=info,
                        dest_path=archive_path,
                    )
                else:
                    with (
                        outer_zip.open(info) as src,
                        archive_path.open("wb") as dst,
                    ):
                        while block := src.read(1024 * 1024):
                            dst.write(block)

            counts = _extract_train_subset(archive_path, raw_dir, subset)
            manifest_subsets[subset] = {
                "archive": str(archive_path.relative_to(REPO_ROOT).as_posix()),
                "size_bytes": info.file_size,
                "crc32": f"{info.CRC:#010x}",
                "train_images": counts["images"],
                "train_xmls": counts["xmls"],
            }

    manifest_path = raw_dir / "download_manifest.json"
    manifest_payload = {
        "source_url": params.data.figshare_zip_url,
        "subsets": manifest_subsets,
    }
    manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
    return manifest_path


def main() -> None:
    """CLI entrypoint for downloading RDD2022 subsets."""
    parser = argparse.ArgumentParser(description="Download RDD2022 country subsets")
    parser.add_argument("--force", action="store_true", help="Re-download archives")
    args = parser.parse_args()

    params = load_params()
    manifest_path = download_subsets(params, force=args.force)
    print(f"Download manifest written to {manifest_path}")


if __name__ == "__main__":
    main()
