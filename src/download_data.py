"""
download_data.py -- Download the SMS Spam Collection into data/ (one command, no manual steps).

Source : UCI Machine Learning Repository, dataset 228 (Almeida & Hidalgo, 2011),
         https://doi.org/10.24432/C5CC84
License: Creative Commons Attribution 4.0 International (CC BY 4.0)

Run from the repository root:
    python src/download_data.py            # tries the UCI URLs in config.DATA_URLS
    python src/download_data.py --force    # download again even if the file exists
    python src/download_data.py --url URL  # use another URL (e.g. a mirror or file://)

The script checks the result: 5,574 lines, each "ham<TAB>text" or "spam<TAB>text".
"""
import io
import os
import sys
import urllib.request
import zipfile
import config as cfg

TARGET = os.path.join(cfg.DATA_DIR, cfg.DATA_FILE)


def check(path):
    """Return (ok, message) after checking the line count and the labels."""
    with open(path, encoding="utf-8") as f:
        rows = f.read().splitlines()
    labels = {r.split("\t", 1)[0] for r in rows if r}
    if len(rows) != cfg.N_MESSAGES:
        return False, f"expected {cfg.N_MESSAGES} messages, found {len(rows)}"
    if labels != {"ham", "spam"}:
        return False, f"unexpected labels {sorted(labels)[:5]}"
    n_spam = sum(r.startswith("spam\t") for r in rows)
    return True, f"{len(rows)} messages ({n_spam} spam)"


def fetch(url):
    """Download a zip archive and return the bytes of the SMSSpamCollection member."""
    with urllib.request.urlopen(url, timeout=60) as resp:
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        name = next(n for n in z.namelist() if os.path.basename(n) == cfg.DATA_FILE)
        return z.read(name)


def main(argv):
    force = "--force" in argv
    urls = [argv[argv.index("--url") + 1]] if "--url" in argv else list(cfg.DATA_URLS)
    os.makedirs(cfg.DATA_DIR, exist_ok=True)
    if os.path.exists(TARGET) and not force:
        ok, msg = check(TARGET)
        print(f"{TARGET} already exists: {msg}" + ("" if ok else "  (use --force to replace)"))
        return 0 if ok else 1
    for url in urls:
        try:
            print(f"Downloading {url} ...")
            data = fetch(url)
        except Exception as e:                      # network error, 404, not a zip, ...
            print(f"  failed: {e}")
            continue
        part = TARGET + ".part"                     # check first, then move into place
        with open(part, "wb") as f:
            f.write(data)
        ok, msg = check(part)
        if ok:
            os.replace(part, TARGET)
            print(f"  saved {TARGET}: {msg}")
            return 0
        os.remove(part)
        print(f"  rejected: {msg}")
    print("Download failed. Get the file by hand (README.md -> 'Getting the data').")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
