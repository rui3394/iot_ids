"""Download and SHA-256-verify the official HAI 23.05 dataset from GitHub LFS.

Reads each file's Git LFS pointer from `raw.githubusercontent.com/icsdataset/hai/master/hai-23.05/`
to obtain the authoritative byte size and SHA-256 digest, then streams the binary payload from
`media.githubusercontent.com` with atomic `.part` writes and resume/skip support.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
import time
import urllib.request
from pathlib import Path

RAW_BASE = "https://raw.githubusercontent.com/icsdataset/hai/master/hai-23.05"
MEDIA_BASE = "https://media.githubusercontent.com/media/icsdataset/hai/master/hai-23.05"
USER_AGENT = "T01-ZeroTrust-Engine/2.0"

HAI_2305_FILES: tuple[str, ...] = (
    "summary_label1.txt",
    "summary_label2.txt",
    "label-test1.csv",
    "label-test2.csv",
    "hai-test1.csv",
    "hai-test2.csv",
    "hai-train1.csv",
    "hai-train2.csv",
    "hai-train3.csv",
    "hai-train4.csv",
)

LFS_OID_RE = re.compile(r"oid sha256:([0-9a-f]{64})")
LFS_SIZE_RE = re.compile(r"size (\d+)")


def fetch_lfs_pointer(filename: str) -> tuple[str | None, int | None]:
    """Fetch LFS pointer metadata `(sha256, size)` if the file is stored in Git LFS."""
    req = urllib.request.Request(f"{RAW_BASE}/{filename}", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        text = resp.read(2048).decode("utf-8", errors="ignore")
    oid = LFS_OID_RE.search(text)
    size = LFS_SIZE_RE.search(text)
    return (oid.group(1) if oid else None, int(size.group(1)) if size else None)


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def download_file(filename: str, out_dir: Path, *, verify_hash: bool = True, retries: int = 3) -> Path:
    """Download one HAI 23.05 file with size + SHA-256 verification."""
    dest = out_dir / filename
    expected_sha, expected_size = fetch_lfs_pointer(filename)
    if dest.exists():
        actual_size = dest.stat().st_size
        if expected_size is None or actual_size == expected_size:
            if not verify_hash or expected_sha is None or sha256_file(dest) == expected_sha:
                print(f"[SKIP] {filename} already verified ({actual_size / (1024 * 1024):.2f} MB)", flush=True)
                return dest
        print(f"[REDO] {filename} size/hash mismatch (got {actual_size}, expected {expected_size})", flush=True)

    url = f"{MEDIA_BASE}/{filename}" if expected_sha else f"{RAW_BASE}/{filename}"
    part = out_dir / f"{filename}.part"
    for attempt in range(1, retries + 1):
        try:
            t0 = time.perf_counter()
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            h = hashlib.sha256()
            written = 0
            last_report = t0
            with urllib.request.urlopen(req, timeout=120) as resp, part.open("wb") as fh:
                total = expected_size or int(resp.headers.get("Content-Length") or 0)
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
                    h.update(chunk)
                    written += len(chunk)
                    now = time.perf_counter()
                    if now - last_report >= 5.0 and total > 0:
                        pct = 100.0 * written / total
                        mb_s = (written / (1024 * 1024)) / max(now - t0, 1e-3)
                        print(f"  [{filename}] {written / (1024 * 1024):.1f}/{total / (1024 * 1024):.1f} MB ({pct:.1f}%, {mb_s:.2f} MB/s)", flush=True)
                        last_report = now
            digest = h.hexdigest()
            if expected_size is not None and written != expected_size:
                raise IOError(f"size mismatch for {filename}: got {written}, expected {expected_size}")
            if verify_hash and expected_sha is not None and digest != expected_sha:
                raise IOError(f"sha256 mismatch for {filename}: got {digest}, expected {expected_sha}")
            part.replace(dest)
            dt = time.perf_counter() - t0
            print(f"[OK] {filename}: {written / (1024 * 1024):.2f} MB in {dt:.1f}s (sha256={digest[:12]}...)", flush=True)
            return dest
        except Exception as exc:
            print(f"[WARN] attempt {attempt}/{retries} failed for {filename}: {exc}", flush=True)
            if part.exists():
                part.unlink(missing_ok=True)
            if attempt == retries:
                raise
            time.sleep(2.0 * attempt)
    raise RuntimeError(f"unreachable: failed downloading {filename}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download official HAI 23.05 CSV files.")
    parser.add_argument("--out-dir", type=Path, default=Path("datasets/hai_23.05"), help="Target directory.")
    parser.add_argument("--files", nargs="*", default=None, help="Optional subset of filenames to download.")
    parser.add_argument("--no-hash", action="store_true", help="Skip SHA-256 verification for already-existing files.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    targets = tuple(args.files) if args.files else HAI_2305_FILES
    print(f"Downloading {len(targets)} HAI 23.05 files into {args.out_dir.resolve()} ...", flush=True)
    for name in targets:
        download_file(name, args.out_dir, verify_hash=not args.no_hash)
    print("All requested HAI 23.05 files are ready and verified.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
