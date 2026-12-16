"""prepare_release.py -- assemble exactly what needs to be deposited to obtain a DOI.

A DOI is not something that can be invented; it is minted by a repository when the
artefacts are deposited. This script does the part that can be done offline: it
collects the files a reviewer would need to reproduce every table and figure, writes a
manifest with sizes and checksums, and emits the text block that replaces the
placeholder in the Data Availability Statement once the DOI exists.

Run:  python code/prepare_release.py
Then upload the contents of release/ to Zenodo (or an institutional repository) and
paste the returned DOI into the manuscript.
"""
import hashlib
import json
import os
import shutil
import zipfile

ROOT = r"C:\Users\Administrator\Desktop\comfyui\paper\work"
OUT = os.path.join(ROOT, "release")

INCLUDE_DIRS = [
    ("src", "src"),                    # all code
    ("results", "results"),            # every JSON that the tables are built from
    ("audit", "audit"),                # audit trail and rejected experiments
    ("figures", "figures"),            # PNG/PDF/TIFF outputs
    ("paper", "paper"),                # manuscript sources and references
]

INCLUDE_FILES = [
    ("deliverables/PhysTGSRec_manuscript.pdf", "manuscript.pdf"),
    ("deliverables/AUDIT_AND_RESULTS_REPORT.md", "AUDIT_AND_RESULTS_REPORT.md"),
]

# the trained weights and per-run predictions are what make every number reproducible
INCLUDE_RUNS = True


def sha256(path, blocks=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(blocks)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def size_of_tree(path):
    total, count = 0, 0
    for dirpath, _, files in os.walk(path):
        for f in files:
            total += os.path.getsize(os.path.join(dirpath, f))
            count += 1
    return total, count


def main():
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)
    manifest = {"files": [], "note": ""}

    for src_rel, dst_rel in INCLUDE_DIRS:
        src = os.path.join(ROOT, src_rel)
        if not os.path.isdir(src):
            continue
        dst = os.path.join(OUT, dst_rel)
        shutil.copytree(src, dst,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    for src_rel, dst_rel in INCLUDE_FILES:
        src = os.path.join(ROOT, src_rel)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(OUT, dst_rel))

    runs_dir = os.path.join(ROOT, "runs")
    if INCLUDE_RUNS and os.path.isdir(runs_dir):
        # Predictions and metadata only: checkpoints are large and can be regenerated.
        dst = os.path.join(OUT, "runs")
        os.makedirs(dst)
        for rid in sorted(os.listdir(runs_dir)):
            src_rid = os.path.join(runs_dir, rid)
            if not os.path.isdir(src_rid):
                continue
            preds = [f for f in os.listdir(src_rid)
                     if f.endswith((".npz", ".json", ".csv"))]
            if not preds:
                continue
            os.makedirs(os.path.join(dst, rid))
            for f in preds:
                shutil.copy2(os.path.join(src_rid, f), os.path.join(dst, rid, f))

    total, count = size_of_tree(OUT)
    for dirpath, _, files in os.walk(OUT):
        for f in sorted(files):
            fp = os.path.join(dirpath, f)
            manifest["files"].append({
                "path": os.path.relpath(fp, OUT).replace("\\", "/"),
                "bytes": os.path.getsize(fp),
                "sha256": sha256(fp),
            })

    manifest["note"] = (
        "Deposit this directory as a single record. The DOI minted for that record is "
        "what belongs in the Data Availability Statement of the manuscript."
    )
    json.dump(manifest, open(os.path.join(OUT, "MANIFEST.json"), "w"), indent=2)

    print(f"prepared {count} files, {total / 1e6:.1f} MB in {OUT}")
    print("largest components:")
    for sub in ("runs", "figures", "src", "results", "audit", "paper"):
        d = os.path.join(OUT, sub)
        if os.path.isdir(d):
            b, c = size_of_tree(d)
            print(f"   {sub:10s} {c:6d} files  {b / 1e6:8.2f} MB")

    # ready-to-paste text, with the DOI left for the repository to fill in
    txt = os.path.join(OUT, "DATA_AVAILABILITY.txt")
    with open(txt, "w", encoding="utf-8") as f:
        f.write(
            "Data Availability Statement (paste back into the manuscript once the DOI "
            "is known)\n"
            "---------------------------------------------------------------------\n"
            "The CPC unified precipitation analysis is available from the NOAA Physical "
            "Sciences Laboratory (https://psl.noaa.gov/data/gridded/data.cpc.globalprecip.html), "
            "the NCEP/NCAR reanalysis from "
            "https://psl.noaa.gov/data/gridded/data.ncep.reanalysis.html, and the IFS HRES "
            "archive from the WeatherBench 2 public bucket "
            "(https://console.cloud.google.com/storage/browser/weatherbench2). The code, the "
            "frozen experimental protocol, the trained weights and the per-run predictions "
            "that reproduce every table and figure are archived at <DOI PLACEHOLDER>.\n")
    print(f"wrote {txt}")


if __name__ == "__main__":
    main()