# Dataset: UTA Real-Life Drowsiness Dataset (UTA-RLDD)

* 60 healthy participants, 180 RGB videos (one *alert* = 0, one *low-vigilant* = 5,
  one *drowsy* = 10 per participant), about 10 minutes each, about 30 hours in total,
  recorded by the participants themselves on phones or webcams. Labels are
  self-reported (Karolinska-style), so they are noisy by design.
* Official split: five folds of 12 participants. The authors ask that one fold
  be used for testing and four for training, averaged over the five folds.
  EdgeFocus follows this protocol exactly, so no subject appears in both
  training and test.
* Size: 111.3 GB in 10 zip archives (`Fold{1..5}_part{1,2}.zip`).
* Source and citation: https://sites.google.com/view/utarldd/home.
  R. Ghoddoosian, M. Galib, V. Athitsos, "A Realistic Dataset and Baseline
  Temporal Model for Early Drowsiness Detection," CVPR Workshops, 2019.

**The dataset is not redistributed in this repository**, and neither are any
frames from it. Many participants did not consent to their images being
published (see the "Image Publishable" sheet on the dataset site).

## Pipeline

```
Drive folder ──rclone──> Modal volume (raw videos)
      └─ modal_jobs/extract_features.py  (one CPU container per video)
            MediaPipe Face Landmarker on 640-px frames @ 15 fps
            -> per-frame features (EAR, blink/jaw blendshapes, head pose, gaze, ...)
            -> data/features/fold{k}/{subject}_{label}.parquet   (features only)
      └─ training/build_windows.py
            30 s windows, 10 s hop, recomputed at 15 / 7.5 / 5 fps
            -> data/windows.parquet
      └─ training/train.py   (official 5-fold CV, model comparison, TFLite export)
```

The feature code is the same `edgefocus` package that runs on the device, so
training and deployment cannot drift apart.

## Reproducing

### 1. Download (≈ 112 GB). Choose one route

**a) Locally** with enough disk (works when Drive's download quota allows):

```bash
pip install gdown
gdown --folder https://drive.google.com/drive/folders/1d_QwgpMXnLY_FmLYXDn7TLcw0D-svXEl -O data/raw
```

If Drive reports *"Too many users have viewed or downloaded this file
recently"*, use rclone with your own Google account and a read-only scope:

```bash
rclone config create rldd drive scope=drive.readonly root_folder_id=1d_QwgpMXnLY_FmLYXDn7TLcw0D-svXEl
rclone copy rldd: data/zips --drive-acknowledge-abuse -P
```

**b) On Modal** (used for this project; avoids moving 112 GB through a laptop).
Create the rclone remote as above, then store its config as a Modal secret
**yourself**. It contains your Drive token, so only do this in your own
workspace:

```powershell
$b64=[Convert]::ToBase64String([IO.File]::ReadAllBytes("<path>\rclone.conf"))
modal secret create edgefocus-rclone "RCLONE_CONF_B64=$b64"
modal run modal_jobs/dataset_download.py
```

### 2. Extract features

```bash
modal run modal_jobs/extract_features.py           # 180 videos in parallel, CPU only
modal volume get edgefocus-rldd features data/features
```

Or locally, if the videos are on disk: `python -m training.extract_local --videos data/raw`.

### 3. Train and export

```bash
python training/build_windows.py
python training/train.py            # needs tensorflow-cpu (see requirements.txt)
python training/make_figures.py
```

If TensorFlow cannot be installed locally, `modal run modal_jobs/train_modal.py`
runs the same two scripts on a CPU container.
