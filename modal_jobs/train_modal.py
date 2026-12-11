"""Run windowing + training/export on Modal CPUs (no GPU is needed: the models are tiny).

Executes exactly ``training/build_windows.py`` and ``training/train.py`` from
this repository against the features stored in the volume, then writes the
results and the exported TFLite model back to the volume under ``outputs/``.

    modal run modal_jobs/train_modal.py
    modal volume get edgefocus-rldd outputs/results results --force
    modal volume get edgefocus-rldd outputs/models models --force
"""
import modal

app = modal.App("edgefocus-train")
vol = modal.Volume.from_name("edgefocus-rldd")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("tensorflow-cpu==2.19.0", "ai-edge-litert==2.4.1", "scikit-learn==1.6.1",
                 "pandas", "pyarrow", "pyyaml", "numpy<2.2")
    .add_local_dir("training", "/repo/training")
    .add_local_dir("configs", "/repo/configs")
    .add_local_python_source("edgefocus", copy=True)
)


@app.function(image=image, volumes={"/data": vol}, cpu=4.0, memory=8192, timeout=4 * 3600)
def train(stage: str = "all"):
    import os
    import shutil
    import subprocess
    import sys

    os.chdir("/repo")
    shutil.copytree("/root/edgefocus", "/repo/edgefocus", dirs_exist_ok=True)
    os.makedirs("data", exist_ok=True)
    if not os.path.exists("data/features"):
        os.symlink("/data/features", "data/features")
    if stage in ("all", "windows"):
        subprocess.run([sys.executable, "training/build_windows.py"], check=True)
        os.makedirs("/data/outputs", exist_ok=True)
        shutil.copy("data/windows.parquet", "/data/outputs/windows.parquet")
    else:
        shutil.copy("/data/outputs/windows.parquet", "data/windows.parquet")
    if stage in ("all", "train"):
        subprocess.run([sys.executable, "training/train.py"], check=True)
        shutil.copytree("results", "/data/outputs/results", dirs_exist_ok=True)
        shutil.copytree("models", "/data/outputs/models", dirs_exist_ok=True)
    vol.commit()


@app.local_entrypoint()
def main(stage: str = "all"):
    train.remote(stage)
