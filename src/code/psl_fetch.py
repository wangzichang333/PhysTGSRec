#!/usr/bin/env python3
"""psl_fetch.py -- parallel ranged download of the NCEP/NCAR R1 pressure files.

Measured throughput on this host: one stream ~0.3-1 MB/s, 40 concurrent byte ranges
~1.9 MB/s, so the four-year, three-variable set (~4.5 GB) needs about 40 minutes.

Files go to temp/ncep_plev/<name>.<year>.nc and can be filtered afterwards with
xarray, so the download never has to be repeated.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

BASE = "https://downloads.psl.noaa.gov/Datasets/ncep.reanalysis/pressure/{n}.{y}.nc"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(ROOT, "temp", "ncep_plev")
CURL = "curl.exe" if os.name == "nt" else "curl"
VARS = ["shum", "uwnd", "vwnd"]
YEARS = [2019, 2020, 2021, 2022]
PIECE = 8 * 1024 * 1024          # 8 MB per request
NCONN = 24


def head_size(url):
    out = subprocess.run([CURL, "-s", "-I", url], capture_output=True, text=True).stdout
    for line in out.splitlines():
        if line.lower().startswith("content-length:"):
            return int(line.split(":")[1].strip())
    return None


def piece(url, start, end, dest, tries=6):
    want = end - start + 1
    for _ in range(tries):
        have = os.path.getsize(dest) if os.path.exists(dest) else 0
        if have >= want:
            return True
        subprocess.run([CURL, "-s", "-L", "--max-time", "600", "-r",
                        f"{start + have}-{end}", "-o", dest + ".t", url], capture_output=True)
        if os.path.exists(dest + ".t"):
            with open(dest, "ab") as f, open(dest + ".t", "rb") as g:
                f.write(g.read())
            os.remove(dest + ".t")
        time.sleep(1)
    return (os.path.getsize(dest) if os.path.exists(dest) else 0) >= want


def download(url, dest):
    size = head_size(url)
    if size is None:
        print("HEAD failed", url, flush=True)
        return False
    if os.path.exists(dest) and os.path.getsize(dest) == size:
        print("cached", os.path.basename(dest), flush=True)
        return True
    parts = dest + ".p"
    os.makedirs(parts, exist_ok=True)
    t0 = time.time()
    for start in range(0, size, PIECE * NCONN):
        jobs = []
        with ThreadPoolExecutor(max_workers=NCONN) as ex:
            for s in range(start, min(start + PIECE * NCONN, size), PIECE):
                e = min(s + PIECE, size) - 1
                jobs.append(ex.submit(piece, url, s, e, os.path.join(parts, f"{s:012d}")))
            oks = [j.result() for j in jobs]
        if not all(oks):
            print("  piece failure", os.path.basename(dest), flush=True)
    tmp = dest + ".stitch"
    with open(tmp, "wb") as out:
        for s in range(0, size, PIECE):
            with open(os.path.join(parts, f"{s:012d}"), "rb") as f:
                out.write(f.read())
    ok = os.path.getsize(tmp) == size
    if ok:
        os.replace(tmp, dest)
        for s in range(0, size, PIECE):
            try:
                os.remove(os.path.join(parts, f"{s:012d}"))
            except OSError:
                pass
        try:
            os.rmdir(parts)
        except OSError:
            pass
    print(("ok    " if ok else "FAIL  ") + os.path.basename(dest),
          f"{size/1e6:.0f} MB in {(time.time()-t0)/60:.1f} min", flush=True)
    return ok


def main():
    os.makedirs(OUT, exist_ok=True)
    for y in YEARS:
        for v in VARS:
            for attempt in range(3):
                if download(BASE.format(n=v, y=y), os.path.join(OUT, f"{v}.{y}.nc")):
                    break
                print("  retrying after failure", f"{v}.{y}", attempt + 1, flush=True)


if __name__ == "__main__":
    main()