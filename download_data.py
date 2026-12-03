"""Download the NSL-KDD KDDTrain+ and KDDTest+ files into data/.

Official source: Canadian Institute for Cybersecurity, University of New Brunswick
(https://www.unb.ca/cic/datasets/nsl.html). This script uses a public GitHub mirror of the
same files for convenience; if it is unavailable, download the files manually from the
official page and place KDDTrain+.txt and KDDTest+.txt in data/.
"""
import urllib.request
from pathlib import Path

MIRROR = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/"
FILES = ["KDDTrain+.txt", "KDDTest+.txt"]
EXPECTED_ROWS = {"KDDTrain+.txt": 125973, "KDDTest+.txt": 22544}


def main():
    out = Path(__file__).resolve().parent / "data"
    out.mkdir(exist_ok=True)
    for f in FILES:
        dest = out / f
        if not dest.exists():
            print(f"Downloading {f} ...")
            urllib.request.urlretrieve(MIRROR + f, dest)
        n = sum(1 for _ in dest.open())
        status = "OK" if n == EXPECTED_ROWS[f] else f"WARNING: expected {EXPECTED_ROWS[f]}"
        print(f"{f}: {n} rows ({status})")


if __name__ == "__main__":
    main()
