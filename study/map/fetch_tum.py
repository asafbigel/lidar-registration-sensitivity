"""Download only the public sample, four ALS tiles and the GCG2016 grid."""

import argparse
import hashlib
import os
import tempfile
import time
from pathlib import Path
from urllib.request import urlopen

SAMPLE = "mls1tumcc3sec.zip"
GRID = "de_bkg_gcg2016.tif"
TILES = ("690_5335.laz", "690_5336.laz", "691_5335.laz", "691_5336.laz")
URLS = {
    SAMPLE: "https://obj-web.iosb.fraunhofer.de/content/3d-sensordaten/"
    "testdaten/tum-mls-2016/" + SAMPLE,
    GRID: "https://cdn.proj.org/" + GRID,
    **{name: "https://geodaten.bayern.de/odd_data/laser/" + name for name in TILES},
}
PINS = {
    SAMPLE: (126241056, "68cee6f8d63a750be87edd798427a90268ff198b893fbf1b46361a7e21021b96"),
    GRID: (995647, "598f18324dea7f8e72421d18add7ac6228259adf91eeb335cc9c27d98484f7ac"),
    TILES[0]: (110979201, "01602b7385aaf7324f89da6183df3dbdeffa237f85bf57dc27208b554b4fc0b3"),
    TILES[1]: (119749181, "98ab7ad7f4c5108ebf41bc62186b336c6cd8a70b82fceec57136a56c0188b566"),
    TILES[2]: (107359041, "9e14119bb0af7d5a300aa3a2a19074219b4d6d290923b4b90277c317e8b33720"),
    TILES[3]: (132681326, "63c64002fc55d8b99a49749b5a2e36d802186186a950c89779463274e3cb950d"),
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(path, name):
    size, digest = PINS[name]
    if path.stat().st_size != size or sha(path) != digest:
        raise ValueError(f"{name} differs from the pinned version. Check the provider revision.")


def download(root, name):
    path = root / name
    if path.exists():
        verify(path, name)
        return
    for attempt in range(3):
        try:
            with tempfile.NamedTemporaryFile(dir=root) as tmp:
                with urlopen(URLS[name], timeout=120) as response:
                    if not response.url.startswith("https://"):
                        raise ValueError("Unexpected redirect")
                    while block := response.read(1024 * 1024):
                        if tmp.tell() + len(block) > PINS[name][0]:
                            raise ValueError(f"Unexpected size for {name}")
                        tmp.write(block)
                tmp.flush()
                verify(Path(tmp.name), name)
                os.link(tmp.name, path)
            return
        except (OSError, EOFError) as exc:
            if attempt == 2:
                raise
            print(f"Retrying {name}: {exc}", flush=True)
            time.sleep(2**attempt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--sample-only", action="store_true")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    for key in [SAMPLE] if args.sample_only else PINS:
        print("Checking", key, flush=True)
        download(args.directory, key)
        print("Verified", key, flush=True)
