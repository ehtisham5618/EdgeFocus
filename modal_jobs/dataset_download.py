"""Download UTA-RLDD (111.3 GB, 10 zip archives) into a Modal Volume.

Anonymous Google Drive downloads of these archives are frequently blocked by
Drive's "too many users have downloaded this file" quota, so the job uses
rclone with an authenticated, *read-only* Drive token. The token is supplied
by the user as the Modal secret ``edgefocus-rclone`` (variable
``RCLONE_CONF_B64`` = base64 of an rclone.conf that defines a remote named
``rldd`` with ``root_folder_id`` set to the dataset folder). See docs/DATASET.md.

Usage:
    modal run modal_jobs/dataset_download.py                 # all 5 folds
    modal run modal_jobs/dataset_download.py --folds 1,2     # subset
"""
from __future__ import annotations

import modal

VOLUME_NAME = "edgefocus-rldd"
ROOT = "/data"
ARCHIVES = [f"Fold{f}_part{p}.zip" for f in range(1, 6) for p in (1, 2)]

app = modal.App("edgefocus-dataset")
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("unzip", "curl", "ca-certificates")
    .run_commands("curl -fsSL https://rclone.org/install.sh | bash")
)


@app.function(image=image, volumes={ROOT: vol}, secrets=[modal.Secret.from_name("edgefocus-rclone")],
              timeout=8 * 3600, cpu=4, memory=8192, max_containers=10)
def fetch_one(name: str) -> str:
    import base64
    import os
    import subprocess

    marker = os.path.join(ROOT, ".done", name)
    if os.path.exists(marker):
        return f"skip {name}"
    conf = "/tmp/rclone.conf"
    with open(conf, "wb") as fh:
        fh.write(base64.b64decode(os.environ["RCLONE_CONF_B64"]))
    subprocess.run(["rclone", "copy", f"rldd:{name}", "/tmp/dl", "--config", conf,
                    "--drive-acknowledge-abuse", "--multi-thread-streams", "8",
                    "--retries", "10", "--low-level-retries", "20", "--stats", "60s",
                    "--stats-one-line"], check=True)
    raw = os.path.join(ROOT, "raw")
    os.makedirs(raw, exist_ok=True)
    # Only the videos are needed; skip OS junk such as __MACOSX.
    subprocess.run(["unzip", "-q", "-o", f"/tmp/dl/{name}", "-d", raw, "-x", "__MACOSX/*"],
                   check=True)
    os.remove(f"/tmp/dl/{name}")
    os.makedirs(os.path.dirname(marker), exist_ok=True)
    open(marker, "w").close()
    vol.commit()
    return f"done {name}"


@app.function(image=image, volumes={ROOT: vol}, timeout=600)
def inventory() -> list[str]:
    import os

    vids = []
    for d, _, files in os.walk(os.path.join(ROOT, "raw")):
        for f in files:
            if f.lower().endswith((".mov", ".mp4", ".m4v", ".avi", ".mkv")):
                vids.append(os.path.relpath(os.path.join(d, f), ROOT))
    return sorted(vids)


@app.local_entrypoint()
def main(folds: str = ""):
    names = ARCHIVES
    if folds:
        keep = {f"Fold{x.strip()}_" for x in folds.split(",")}
        names = [n for n in names if any(n.startswith(k) for k in keep)]
    for res in fetch_one.map(names, return_exceptions=True):
        print(res)
    vids = inventory.remote()
    print(f"{len(vids)} videos in volume")
    for v in vids[:12]:
        print("  ", v)
