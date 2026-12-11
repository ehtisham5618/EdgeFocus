"""Train, compare and export the EdgeFocus fatigue classifier.

Protocol: the official UTA-RLDD 5-fold cross-validation (12 subjects per fold,
train on 4 folds / test on the held-out fold, subject-independent), averaged
over the five folds.

Candidates (proposal Sec. 6, step 4):
  * LogReg  - multinomial logistic regression (Keras softmax layer)  -> TFLite
  * MLP     - small neural network 21-64-32-3                         -> TFLite
  * RF      - random forest (scikit-learn, reference baseline)
  * HGB     - histogram gradient boosting (scikit-learn, reference baseline)

Metrics for the TFLite-exportable models are computed from the exported
.tflite artefacts of each fold, i.e. from exactly what runs on the edge.

Outputs: results/classification/*.csv|json, models/edgefocus_fatigue.{tflite,json}
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from edgefocus.windowing import WINDOW_FEATURES  # noqa: E402

CLASSES = ["alert", "low_vigilant", "drowsy"]
SEVERITY = [0.0, 0.5, 1.0]
SEED = 42
EXPORTABLE = ("LogReg", "MLP")


# --------------------------------------------------------------------- models
def build_keras(kind: str, X_train: np.ndarray, n_classes: int):
    import keras
    from keras import layers

    keras.utils.set_random_seed(SEED)
    norm = layers.Normalization(name="standardise")
    norm.adapt(X_train)
    inp = keras.Input(shape=(X_train.shape[1],), name="window_features")
    x = norm(inp)
    reg = keras.regularizers.l2(1e-3)
    if kind == "MLP":
        x = layers.Dense(64, activation="relu", kernel_regularizer=reg)(x)
        x = layers.Dropout(0.3)(x)
        x = layers.Dense(32, activation="relu", kernel_regularizer=reg)(x)
        x = layers.Dropout(0.2)(x)
    out = layers.Dense(n_classes, activation="softmax", kernel_regularizer=reg, name="probs")(x)
    model = keras.Model(inp, out, name=f"edgefocus_{kind.lower()}")
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def fit_keras(kind, X, y, groups):
    import keras

    # Early stopping on held-out *subjects* from the training folds.
    rng = np.random.default_rng(SEED)
    subj = np.unique(groups)
    val_subj = set(rng.choice(subj, size=max(1, len(subj) // 8), replace=False))
    vm = np.array([g in val_subj for g in groups])
    model = build_keras(kind, X[~vm], len(CLASSES))
    cb = keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
    model.fit(X[~vm], y[~vm], validation_data=(X[vm], y[vm]), epochs=150, batch_size=256,
              verbose=0, callbacks=[cb])
    return model


def to_tflite(model, n_features: int, quant: str = "float32", rep: np.ndarray | None = None) -> bytes:
    import tensorflow as tf

    # Rebuild the inference graph from the trained weights as pure constants
    # (standardise -> Dense/ReLU ... -> softmax). Keras 3 layers keep state such
    # as normalisation statistics and dropout seeds in resource variables, which
    # the TFLite converter cannot always freeze (READ_VARIABLE in the graph).
    norm = model.get_layer("standardise")
    mean = np.asarray(norm.mean, np.float32).reshape(-1)
    std = np.sqrt(np.maximum(np.asarray(norm.variance, np.float32).reshape(-1), 1e-7))
    dense = [(np.asarray(l.kernel, np.float32), np.asarray(l.bias, np.float32), l.name == "probs")
             for l in model.layers if l.__class__.__name__ == "Dense"]

    @tf.function(input_signature=[tf.TensorSpec([1, n_features], tf.float32, name="window_features")])
    def serve(x):
        h = (x - tf.constant(mean)) / tf.constant(std)
        for W, b, last in dense:
            h = tf.matmul(h, tf.constant(W)) + tf.constant(b)
            h = tf.nn.softmax(h) if last else tf.nn.relu(h)
        return h

    conv = tf.lite.TFLiteConverter.from_concrete_functions([serve.get_concrete_function()])
    return _configure_and_convert(conv, quant, rep)


def _configure_and_convert(conv, quant: str, rep: np.ndarray | None) -> bytes:
    import tensorflow as tf

    if quant == "float16":
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.target_spec.supported_types = [tf.float16]
    elif quant == "dynamic_int8":
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
    elif quant == "full_int8":
        conv.optimizations = [tf.lite.Optimize.DEFAULT]

        def gen():
            for row in rep[np.random.default_rng(SEED).choice(len(rep), min(500, len(rep)), False)]:
                yield [row[None, :].astype(np.float32)]

        conv.representative_dataset = gen
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.int8
        conv.inference_output_type = tf.int8
    return conv.convert()


def tflite_predict(blob: bytes, X: np.ndarray) -> tuple[np.ndarray, float]:
    from edgefocus.classifier import FatigueClassifier

    with tempfile.TemporaryDirectory() as d:
        mp, jp = Path(d) / "m.tflite", Path(d) / "m.json"
        mp.write_bytes(blob)
        jp.write_text(json.dumps({"features": list(WINDOW_FEATURES), "classes": CLASSES,
                                  "severity": SEVERITY}))
        clf = FatigueClassifier(str(mp), str(jp))
        t0 = time.perf_counter()
        p = clf.predict_proba(X)
        ms = (time.perf_counter() - t0) * 1000 / len(X)
        del clf
    return p, ms


def fit_sklearn(kind, X, y):
    if kind == "RF":
        m = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, max_features="sqrt",
                                   class_weight="balanced", n_jobs=-1, random_state=SEED)
    else:
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                           l2_regularization=1.0, random_state=SEED)
    return m.fit(X, y)


# -------------------------------------------------------------------- metrics
def metrics(y, p) -> dict:
    pred = p.argmax(1)
    d = {"accuracy": accuracy_score(y, pred),
         "precision_macro": precision_score(y, pred, average="macro", zero_division=0),
         "recall_macro": recall_score(y, pred, average="macro", zero_division=0),
         "f1_macro": f1_score(y, pred, average="macro", zero_division=0)}
    try:
        d["roc_auc_ovr"] = roc_auc_score(y, p, multi_class="ovr", average="macro")
    except ValueError:
        d["roc_auc_ovr"] = float("nan")
    onehot = np.eye(p.shape[1])[y]
    d["pr_auc_macro"] = average_precision_score(onehot, p, average="macro")
    # Binary drowsy-vs-alert on the windows of alert (0) and drowsy (10) videos.
    m = np.isin(y, [0, 2])
    if m.any():
        yb = (y[m] == 2).astype(int)
        sb = p[m, 2] / np.clip(p[m, 0] + p[m, 2], 1e-9, None)
        pb = (sb >= 0.5).astype(int)
        d.update({"bin_accuracy": accuracy_score(yb, pb),
                  "bin_precision": precision_score(yb, pb, zero_division=0),
                  "bin_recall": recall_score(yb, pb, zero_division=0),
                  "bin_f1": f1_score(yb, pb, zero_division=0),
                  "bin_roc_auc": roc_auc_score(yb, sb),
                  "bin_pr_auc": average_precision_score(yb, sb)})
    return d


def video_level(df: pd.DataFrame, p: np.ndarray) -> dict:
    tmp = df[["video", "y"]].copy()
    for i in range(p.shape[1]):
        tmp[f"p{i}"] = p[:, i]
    g = tmp.groupby("video").mean(numeric_only=True)
    pv = g[[f"p{i}" for i in range(p.shape[1])]].to_numpy()
    yv = g["y"].astype(int).to_numpy()
    return {"video_accuracy": accuracy_score(yv, pv.argmax(1)),
            "video_f1_macro": f1_score(yv, pv.argmax(1), average="macro", zero_division=0),
            "n_videos": int(len(yv))}


def personalise(df: pd.DataFrame, feats: list[str], ref_s: float) -> tuple[pd.DataFrame, list[str]]:
    """Subject-calibrated features, mirroring the UTA-RLDD authors' protocol, which
    normalises each subject with the first third of their *alert* video.

    The windows lying entirely in the first ``ref_s`` seconds of a subject's
    alert video form that subject's baseline (mean vector, per frame rate). They
    are removed from both training and testing; every remaining window gets
    ``d_<feature> = feature - baseline``. At run time the same baseline is
    collected during the first minutes of a session (edgefocus.engine).
    """
    ref = (df["label"] == 0) & (df["t0"] + 30.0 <= ref_s)
    base = df[ref].groupby(["subject", "rate"])[feats].mean()
    base.columns = [f"b_{c}" for c in base.columns]
    out = df[~ref].merge(base, left_on=["subject", "rate"], right_index=True, how="inner")
    for c in feats:
        out[f"d_{c}"] = out[c] - out[f"b_{c}"]
    out = out.drop(columns=[f"b_{c}" for c in feats]).reset_index(drop=True)
    print(f"personal variant: {df.subject.nunique()} -> {out.subject.nunique()} subjects "
          f"(alert video needed), {ref.sum()} baseline windows held out")
    return out, feats + [f"d_{c}" for c in feats]


# ----------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", default="data/windows.parquet")
    ap.add_argument("--out", default="results/classification")
    ap.add_argument("--max-missing", type=float, default=0.5,
                    help="drop windows where the face was missing more than this fraction")
    ap.add_argument("--variant", choices=["generic", "personal"], default="generic",
                    help="personal: add deltas to a per-subject alert baseline (UTA-RLDD protocol)")
    ap.add_argument("--ref-s", type=float, default=200.0,
                    help="personal: seconds at the start of the alert video used as the baseline")
    args = ap.parse_args()
    personal = args.variant == "personal"
    out = ROOT / (args.out + ("_personal" if personal else ""))
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(ROOT / args.windows)
    n0 = len(df)
    df = df[df["face_missing_frac"] <= args.max_missing].reset_index(drop=True)
    feats = list(WINDOW_FEATURES)
    if personal:
        df, feats = personalise(df, feats, args.ref_s)
    summary = {"windows_total": n0, "windows_used": len(df),
               "subjects": int(df["subject"].nunique()), "videos": int(df["video"].nunique()),
               "folds": sorted(int(f) for f in df["fold"].unique()),
               "class_counts_15fps": df[df.rate == 15.0]["y"].value_counts().sort_index().tolist()}
    print(json.dumps(summary, indent=1))

    models = ["LogReg", "MLP", "RF", "HGB"]
    fold_rows, preds = [], {m: np.zeros((len(df), len(CLASSES))) for m in models}
    quant_rows = []
    for fold in summary["folds"]:
        tr, te = df["fold"] != fold, df["fold"] == fold
        Xtr, ytr = df.loc[tr, feats].to_numpy(np.float32), df.loc[tr, "y"].to_numpy()
        Xte = df.loc[te, feats].to_numpy(np.float32)
        for m in models:
            t0 = time.time()
            if m in EXPORTABLE:
                km = fit_keras(m, Xtr, ytr, df.loc[tr, "subject"].to_numpy())
                blob = to_tflite(km, len(feats))
                p, ms = tflite_predict(blob, Xte)
                if m == "MLP" or m == "LogReg":
                    for q in ("float32", "float16", "dynamic_int8", "full_int8"):
                        b = blob if q == "float32" else to_tflite(km, len(feats), q, Xtr)
                        pq, msq = tflite_predict(b, Xte)
                        yq = df.loc[te, "y"].to_numpy()
                        r15 = (df.loc[te, "rate"] == 15.0).to_numpy()
                        quant_rows.append({"model": m, "fold": fold, "quant": q, "size_bytes": len(b),
                                           "infer_ms": msq,
                                           "accuracy": accuracy_score(yq[r15], pq[r15].argmax(1)),
                                           "f1_macro": f1_score(yq[r15], pq[r15].argmax(1),
                                                                average="macro"),
                                           "agree_fp32": float((pq.argmax(1) == p.argmax(1)).mean())})
            else:
                sk = fit_sklearn(m, Xtr, ytr)
                p = sk.predict_proba(Xte)
                ms = float("nan")
            preds[m][te.to_numpy()] = p
            sub = df.loc[te]
            r15 = (sub["rate"] == 15.0).to_numpy()
            row = {"model": m, "fold": fold, "train_s": time.time() - t0, "infer_ms": ms,
                   **metrics(sub["y"].to_numpy()[r15], p[r15]),
                   **video_level(sub[r15], p[r15])}
            fold_rows.append(row)
            print(f"fold {fold} {m:6s} acc={row['accuracy']:.3f} f1={row['f1_macro']:.3f} "
                  f"auc={row['roc_auc_ovr']:.3f} vid={row['video_accuracy']:.3f}")

    folds_df = pd.DataFrame(fold_rows)
    folds_df.to_csv(out / "cv_per_fold.csv", index=False)
    agg = folds_df.drop(columns=["fold"]).groupby("model").agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reindex(models)
    agg.to_csv(out / "cv_summary.csv")
    pd.DataFrame(quant_rows).to_csv(out / "quantization_per_fold.csv", index=False)

    # Per-rate robustness and confusion matrices from the pooled out-of-fold predictions.
    rate_rows, cms = [], {}
    for m in models:
        for rate in sorted(df["rate"].unique(), reverse=True):
            r = (df["rate"] == rate).to_numpy()
            rate_rows.append({"model": m, "rate": rate,
                              **metrics(df["y"].to_numpy()[r], preds[m][r])})
        r15 = (df["rate"] == 15.0).to_numpy()
        cms[m] = confusion_matrix(df["y"].to_numpy()[r15], preds[m][r15].argmax(1)).tolist()
    pd.DataFrame(rate_rows).to_csv(out / "rate_robustness.csv", index=False)
    oof = df[["fold", "subject", "video", "y", "rate", "t0"]].copy()
    for m in models:
        for i, c in enumerate(CLASSES):
            oof[f"{m}_{c}"] = preds[m][:, i]
    oof.to_parquet(out / "oof_predictions.parquet", index=False)

    # Model selection: best mean macro-F1 among the TFLite-exportable candidates.
    best = max(EXPORTABLE, key=lambda m: agg.loc[m, "f1_macro_mean"])
    qdf = pd.DataFrame(quant_rows)
    qsum = qdf[qdf.model == best].groupby("quant")[["size_bytes", "infer_ms", "accuracy",
                                                     "f1_macro", "agree_fp32"]].mean()
    f32 = qsum.loc["float32", "f1_macro"]
    # Smallest artefact that loses <= 0.5 pp macro-F1 against float32; on a size
    # tie prefer the simpler format (float32 < float16 < dynamic < full int8).
    pref = {"float32": 0, "float16": 1, "dynamic_int8": 2, "full_int8": 3}
    ok = qsum[qsum["f1_macro"] >= f32 - 0.005].copy()
    ok["pref"] = [pref[i] for i in ok.index]
    quant = ok.sort_values(["size_bytes", "pref"]).index[0]
    print(f"selected {best} ({quant})")

    # Final model on all five folds.
    X, y = df[feats].to_numpy(np.float32), df["y"].to_numpy()
    km = fit_keras(best, X, y, df["subject"].to_numpy())
    blob = to_tflite(km, len(feats), quant, X)
    (ROOT / "models").mkdir(exist_ok=True)
    stem = "edgefocus_fatigue" + ("_personal" if personal else "")
    (ROOT / "models" / f"{stem}.tflite").write_bytes(blob)
    km.save(ROOT / "models" / f"{stem}_{best.lower()}.keras")
    meta = {"model": best, "quantization": quant, "features": feats, "classes": CLASSES,
            "severity": SEVERITY, "window_s": 30, "input_rates_fps": [15, 7.5, 5],
            "input_mode": "personal" if personal else "generic",
            "baseline_s": args.ref_s if personal else None,
            "size_bytes": len(blob), "trained_on": summary,
            "cv": {k: float(agg.loc[best, k]) for k in agg.columns if k.endswith("_mean")}}
    (ROOT / "models" / f"{stem}.json").write_text(json.dumps(meta, indent=2))
    json.dump({"summary": summary, "selected": best, "quantization": quant,
               "confusion_matrices_15fps": cms, "classes": CLASSES,
               "quantization_summary": qsum.reset_index().to_dict("records")},
              open(out / "selection.json", "w"), indent=2, default=float)
    print(agg[["accuracy_mean", "f1_macro_mean", "roc_auc_ovr_mean", "video_accuracy_mean",
               "bin_f1_mean"]].round(3))


if __name__ == "__main__":
    main()
