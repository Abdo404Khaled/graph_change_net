from __future__ import annotations

import argparse
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ElementTree
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from download_anphy import CHUNK, get_json, md5sum  # noqa: E402

ZENODO = "https://zenodo.org/api/records/15900394"
OPENNEURO = "https://s3.amazonaws.com/openneuro.org"
STUDY = "ds004752"
PARTS = 4
ATTEMPTS = 100

DESCRIPTION = """Download the datasets other than ANPHY-Sleep.

  dreem      Dreem Open Datasets DOD-H and DOD-O (Zenodo 15900394, MIT, 58 GB of zips)
             -> data/dreem/dodh/*.h5 and data/dreem/dodo/*.h5
  ds004752   verbal working memory, scalp and intracranial EEG (OpenNeuro, CC0, 12 GB)
             -> data/openneuro_ds004752/ds004752-download/sub-*/

Files are fetched in parallel, resume after an interruption, and are checked (MD5 for the zips,
size for the others). What is already complete is skipped.

example: python scripts/download_datasets.py dreem ds004752
"""


def fetch_range(url: str, target: Path, first: int, last: int) -> None:
    """Fetch bytes ``first`` to ``last`` of a file, resuming what ``target`` already holds.

    Parameters
    ----------
    url : str
        Address of the file.
    target : Path
        File that receives the bytes.
    first, last : int
        Inclusive byte range.

    Raises
    ------
    RuntimeError
        If the range is still incomplete after every attempt.
    """
    size = last - first + 1
    for attempt in range(ATTEMPTS):
        have = target.stat().st_size if target.exists() else 0
        if have > size:
            target.unlink()
            continue
        if have == size:
            return
        request = urllib.request.Request(url, headers={"Range": f"bytes={first + have}-{last}"})
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                if response.status != 206:
                    raise RuntimeError(f"{url} does not serve byte ranges")
                with target.open("ab") as handle:
                    while block := response.read(CHUNK):
                        handle.write(block)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            print(f"  {target.name}: {error}, attempt {attempt + 1}", flush=True)
            time.sleep(min(60, 5 * (attempt + 1)))
    raise RuntimeError(f"could not download {target.name}")


def download_dreem(dest: Path) -> None:
    """Download and unpack DOD-H and DOD-O.

    Parameters
    ----------
    dest : Path
        Folder that receives ``dodh/`` and ``dodo/``.

    Raises
    ------
    RuntimeError
        If an archive fails its checksum.
    """
    dest.mkdir(parents=True, exist_ok=True)
    entries = {entry["key"]: entry for entry in get_json(ZENODO)["files"]}
    for name in ("dodh", "dodo"):
        ready = dest / name / ".complete"
        if ready.exists():
            print(f"{name}: already present")
            continue
        entry, archive = entries[f"{name}.zip"], dest / f"{name}.zip"
        if not archive.exists():
            step = entry["size"] // PARTS
            ranges = [(k * step, entry["size"] - 1 if k == PARTS - 1 else (k + 1) * step - 1)
                      for k in range(PARTS)]
            parts = [dest / f"{name}.range{k}" for k in range(PARTS)]
            print(f"{name}: {entry['size'] / 1e9:.1f} GB in {PARTS} parts", flush=True)
            with ThreadPoolExecutor(PARTS) as pool:
                firsts, lasts = zip(*ranges)
                list(pool.map(fetch_range, [entry["links"]["self"]] * PARTS, parts, firsts, lasts))
            joined = dest / f"{name}.joining"
            with joined.open("wb") as handle:
                for part in parts:
                    with part.open("rb") as source:
                        shutil.copyfileobj(source, handle, CHUNK)
                    part.unlink()
            joined.rename(archive)
        if md5sum(archive) != entry["checksum"].removeprefix("md5:"):
            archive.unlink()
            raise RuntimeError(f"{archive.name}: wrong checksum, removed; run this again")
        print(f"{name}: checksum correct, unpacking", flush=True)
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(dest, [member for member in bundle.namelist()
                                     if not Path(member).name.startswith("._")])
        ready.write_text(f"{len(list((dest / name).glob('*.h5')))} recordings\n")
        archive.unlink()
        print(f"{name}: {ready.read_text().strip()}")


def list_openneuro() -> list[tuple[str, int]]:
    """Every raw file of ds004752.

    Returns
    -------
    list of tuple
        ``(path inside the study, size in bytes)``, without the derivatives.
    """
    files, token = [], None
    space = "{http://s3.amazonaws.com/doc/2006-03-01/}"
    while True:
        query = {"list-type": "2", "prefix": f"{STUDY}/"}
        if token:
            query["continuation-token"] = token
        with urllib.request.urlopen(f"{OPENNEURO}?{urllib.parse.urlencode(query)}",
                                    timeout=60) as response:
            page = ElementTree.parse(response).getroot()
        for item in page.iter(f"{space}Contents"):
            name = item.find(f"{space}Key").text.removeprefix(f"{STUDY}/")
            if name and not name.endswith("/") and not name.startswith("derivatives/"):
                files.append((name, int(item.find(f"{space}Size").text)))
        token = page.findtext(f"{space}NextContinuationToken")
        if not token:
            return files


def download_openneuro(dest: Path) -> None:
    """Download ds004752 without its derivatives.

    Parameters
    ----------
    dest : Path
        Folder that receives ``sub-01`` to ``sub-15`` and the study's tables.
    """
    def fetch(item: tuple[str, int]) -> None:
        """Download one file unless a complete copy exists.

        Parameters
        ----------
        item : tuple
            Path inside the study and size.
        """
        name, size = item
        target = dest / name
        if target.exists() and target.stat().st_size == size:
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".part")
        if size:
            fetch_range(f"{OPENNEURO}/{STUDY}/{urllib.parse.quote(name)}", partial, 0, size - 1)
        else:
            partial.touch()
        partial.rename(target)

    files = list_openneuro()
    print(f"{STUDY}: {len(files)} files, {sum(size for _, size in files) / 1e9:.1f} GB", flush=True)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch, files))
    print(f"{STUDY}: complete in {dest}")


def main() -> None:
    """Download the datasets named on the command line."""
    parser = argparse.ArgumentParser(description=DESCRIPTION,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datasets", nargs="+", choices=("dreem", STUDY))
    args = parser.parse_args()
    if "dreem" in args.datasets:
        download_dreem(ROOT / "data/dreem")
    if STUDY in args.datasets:
        download_openneuro(ROOT / "data/openneuro_ds004752/ds004752-download")


if __name__ == "__main__":
    main()
