"""Download the six public UCI datasets; preserve raw bytes and provenance."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from datetime import datetime, timezone
import os, hashlib, json, urllib.request, zipfile, io, time

ROOT = Path(os.environ.get("UCI_ROOT", Path(__file__).resolve().parent / "data"))
DATASETS = {
    "wine": (186, "wine+quality"),
    "bike": (275, "bike+sharing+dataset"),
    "abalone": (1, "abalone"),
    "communities": (183, "communities+and+crime"),
    "concrete": (165, "concrete+compressive+strength"),
    "seoul": (560, "seoul+bike+sharing+demand"),
}


def fetch(item):
    name, (number, slug) = item
    folder = ROOT / name
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / "original.zip"
    url = f"https://archive.ics.uci.edu/static/public/{number}/{slug}.zip"
    if not archive.exists():
        for trial in range(3):
            try:
                with urllib.request.urlopen(
                    urllib.request.Request(url, headers={"User-Agent": "Alignment-CP-research"}),
                    timeout=60,
                ) as response:
                    data = response.read()
                with zipfile.ZipFile(io.BytesIO(data)) as bundle:
                    if bundle.testzip() is not None:
                        raise zipfile.BadZipFile("Corrupt UCI data archive")
                archive.write_bytes(data)
                break
            except Exception:
                if trial == 2:
                    raise
                time.sleep(2)
    data = archive.read_bytes()
    files = []
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for member in z.infolist():
            if member.is_dir():
                continue
            destination = (folder / member.filename).resolve()
            if folder.resolve() not in destination.parents:
                raise ValueError("Unexpected archive path")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(z.read(member))
            files.append(member.filename)
    info = dict(
        dataset=name,
        uci_id=number,
        url=url,
        downloaded=datetime.now(timezone.utc).isoformat(),
        sha256=hashlib.sha256(data).hexdigest(),
        files=files,
    )
    (folder / "provenance.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        for result in pool.map(fetch, DATASETS.items()):
            print(json.dumps(result), flush=True)
