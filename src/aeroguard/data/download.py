"""Download, verify and extract NASA C-MAPSS (works on any OS, including Google Colab).

    python -m aeroguard.data.download [destination]     # default: data/raw in the repository

Zenodo sometimes drops long transfers, so partial downloads are resumed. A verified archive is
never downloaded twice.
"""

import hashlib
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

URL = "https://zenodo.org/api/records/15346912/files/CMAPSSData.zip/content"
SIZE = 12_425_978
MD5 = "79a22f36e80606c69d0e9e4da5bb2b7a"
EXPECTED_FILES = tuple(
    f"{kind}_FD00{i}.txt" for kind in ("train", "test", "RUL") for i in range(1, 5)
)


def _md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _resume(archive: Path, attempts: int = 40, attempt_seconds: float = 120.0) -> None:
    """Resume until complete. Each attempt is capped in total time, not only in idle time,
    because a server that trickles data slowly would otherwise never trigger a timeout."""
    for attempt in range(1, attempts + 1):
        have = archive.stat().st_size if archive.exists() else 0
        if have >= SIZE:
            return
        print(f"attempt {attempt}: {have:,} of {SIZE:,} bytes", flush=True)
        request = urllib.request.Request(
            URL, headers={"Range": f"bytes={have}-", "User-Agent": "aeroguard"}
        )
        deadline = time.monotonic() + attempt_seconds
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                mode = "ab" if response.status == 206 else "wb"  # 200: server ignored the range
                with archive.open(mode) as handle:
                    while time.monotonic() < deadline:
                        chunk = response.read1(1 << 16)  # returns as soon as any data arrives
                        if not chunk:
                            break
                        handle.write(chunk)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as error:
            print(f"  interrupted ({error}); retrying", flush=True)
            time.sleep(3)
    raise RuntimeError(f"download incomplete after {attempts} attempts")


def download_cmapss(destination: Path | str | None = None) -> Path:
    """Return the directory holding the 12 C-MAPSS text files, downloading them if needed."""
    if destination is None:
        from aeroguard.config import ROOT

        destination = ROOT / "data" / "raw"
    destination = Path(destination)
    target = destination / "CMAPSSData"
    if all((target / name).is_file() for name in EXPECTED_FILES):
        return target

    archive = destination / "archive" / "CMAPSSData.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    _resume(archive)
    if _md5(archive) != MD5:
        archive.unlink()
        raise RuntimeError("checksum mismatch; the corrupt archive was removed, run again")

    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.namelist():
            if Path(member).name in EXPECTED_FILES or member == "readme.txt":
                (target / Path(member).name).parent.mkdir(parents=True, exist_ok=True)
                (target / Path(member).name).write_bytes(bundle.read(member))
    return target


if __name__ == "__main__":
    folder = download_cmapss(sys.argv[1] if len(sys.argv) > 1 else None)
    print(f"C-MAPSS ready in {folder}")
