"""Download Kaggle's public archive in independently resumable byte ranges."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import subprocess
import time
from zipfile import BadZipFile, ZipFile

DATA = Path(__file__).resolve().parent / "data"
URL = "https://www.kaggle.com/api/v1/datasets/download/psparks/instacart-market-basket-analysis"
CHUNK = 4 * 1024 * 1024


def fetch_range(start, end, destination):
    for attempt in range(8):
        response = subprocess.run(
            ["curl", "--http1.1", "-fsSL", "--connect-timeout", "15", "--max-time", "100",
             "--range", f"{start}-{end}", "-D", "-", "-o", str(destination), URL],
            capture_output=True, text=True)
        ranges = re.findall(r"(?im)^content-range:\s*bytes (\d+)-(\d+)/(\d+)", response.stdout)
        if response.returncode == 0 and ranges:
            a, b, size = map(int, ranges[-1])
            if (a, b) == (start, end) and destination.stat().st_size == end-start+1:
                return size
        time.sleep(min(10, 1 + attempt))
    raise RuntimeError(f"Kaggle range {start}-{end} did not validate")


def main():
    parts = DATA / "download-parts"
    archive = DATA / "instacart.zip"
    if archive.exists():
        try:
            with ZipFile(archive) as z:
                if z.testzip() is None:
                    print("Archive is present and passes CRC verification.")
                    return
        except BadZipFile:
            pass
    parts.mkdir(parents=True, exist_ok=True)
    total = fetch_range(0, 0, parts / "size-probe")
    print(f"Total bytes {total:,}", flush=True)
    offsets = list(range(0, total, CHUNK))

    def get_part(start):
        end = min(start + CHUNK, total) - 1
        dest = parts / str(start)
        if dest.exists() and dest.stat().st_size == end-start+1:
            return
        temp = dest.with_suffix(".partial")
        assert fetch_range(start, end, temp) == total
        temp.replace(dest)
        print(f"Received {start:,}–{end:,}", flush=True)

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(get_part, offsets))
    tmp = parts / "assembled.zip"
    with tmp.open("wb") as stream:
        for start in offsets:
            stream.write((parts / str(start)).read_bytes())
    with ZipFile(tmp) as z:
        if z.testzip() is not None:
            raise ValueError("Archive failed CRC verification")
    tmp.replace(archive)
    for start in offsets:
        (parts / str(start)).unlink()
    (parts / "size-probe").unlink()
    parts.rmdir()
    print("Download and CRC verification complete.", flush=True)


if __name__ == "__main__":
    main()
