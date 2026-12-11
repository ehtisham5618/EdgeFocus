"""Figures and LaTeX-ready tables for the classification experiments.

    python training/make_figures.py
Reads results/classification/*, writes results/figures/cls_*.png|pdf.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark import plotstyle as ps  # noqa: E402

CLS = ROOT / "results" / "classification"
FIG = ROOT / "results" / "figures"
MODELS = ["LogReg", "MLP", "RF", "HGB"]
MODEL_LABEL = {"LogReg": "Logistic reg.", "MLP": "MLP", "RF": "Random forest", "HGB": "Grad. boosting"}


def fig_models(summ: pd.DataFrame, pers: pd.DataFrame | None, path: Path) -> None:
    """Generic vs subject-calibrated models: macro-F1 (3-class) and drowsy-vs-alert ROC-AUC."""
    import matplotlib.pyplot as plt

    panels = [("f1_macro", "Macro-F1 (3 classes)", 1 / 3, "chance"),
              ("bin_roc_auc", "Drowsy-vs-alert ROC-AUC", 0.5, "chance")]
    variants = [("Generic", summ, ps.SERIES[0])] + ([("Personal baseline", pers, ps.SERIES[1])]
                                                     if pers is not None else [])
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.9), sharey=False)
    x = np.arange(len(MODELS))
    w = 0.8 / len(variants)
    for ax, (col, title, chance, lab) in zip(axes, panels):
        for k, (name, df, colr) in enumerate(variants):
            ax.bar(x + (k - (len(variants) - 1) / 2) * w, [df.loc[m, f"{col}_mean"] for m in MODELS],
                   w * 0.9, yerr=[df.loc[m, f"{col}_std"] for m in MODELS], color=colr, label=name,
                   error_kw={"elinewidth": 0.6, "ecolor": ps.MUTED, "capsize": 1.2})
        ax.axhline(chance, color=ps.MUTED, lw=0.8, ls=":")
        ax.set_title(title, fontsize=7.5)
        ax.set_xticks(x, ["LR", "MLP", "RF", "GB"])
        ax.set_ylim(0, 1)
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="upper left", fontsize=6.3)
    ps.save(fig, path)


def fig_confusion(cm, classes, title, path: Path) -> None:
    import matplotlib.pyplot as plt

    cm = np.asarray(cm, dtype=float)
    norm = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(2.3, 2.0))
    ax.imshow(norm, cmap=ps.BLUES, vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if norm[i, j] > 0.55 else ps.TEXT)
    labels = [c.replace("_", "-") for c in classes]
    ax.set_xticks(range(len(classes)), labels)
    ax.set_yticks(range(len(classes)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True (self-reported)")
    ax.set_title(title, fontsize=8)
    ax.grid(False)
    ps.save(fig, path)


def fig_rates(rates: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(3.45, 1.7))
    for k, m in enumerate(MODELS):
        s = rates[rates.model == m].sort_values("rate")
        ax.plot(s.rate, s.f1_macro, marker="o", color=ps.SERIES[k], label=MODEL_LABEL[m])
    ax.set_xlabel("Input frame rate seen by the window features (fps)")
    ax.set_ylabel("Macro-F1")
    ax.set_xticks([5, 7.5, 15])
    ax.legend(ncol=4, fontsize=6.3, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              handlelength=1.2, columnspacing=0.8)
    ps.save(fig, path)


def main() -> None:
    ps.apply()
    FIG.mkdir(parents=True, exist_ok=True)
    summ = pd.read_csv(CLS / "cv_summary.csv", index_col=0)
    sel = json.loads((CLS / "selection.json").read_text())
    rates = pd.read_csv(CLS / "rate_robustness.csv")
    pfile = ROOT / "results" / "classification_personal" / "cv_summary.csv"
    pers = pd.read_csv(pfile, index_col=0) if pfile.exists() else None
    fig_models(summ, pers, FIG / "cls_models.png")
    best = sel["selected"]
    fig_confusion(sel["confusion_matrices_15fps"][best], sel["classes"],
                  f"{MODEL_LABEL[best]} (out-of-fold, 15 fps)", FIG / "cls_confusion.png")
    fig_rates(rates, FIG / "cls_rates.png")
    figs = [{"file": "cls_models.png", "caption": "Classifier comparison, UTA-RLDD 5-fold CV"},
            {"file": "cls_confusion.png", "caption": "Confusion matrix of the deployed model"},
            {"file": "cls_rates.png", "caption": "Robustness to device frame rate"}]
    fj = FIG / "figures.json"
    old = json.loads(fj.read_text()) if fj.exists() else []
    old = [f for f in old if not f["file"].startswith("cls_")]
    fj.write_text(json.dumps(old + figs, indent=1))
    cols = ["accuracy", "f1_macro", "roc_auc_ovr", "pr_auc_macro", "video_accuracy",
            "bin_precision", "bin_recall", "bin_f1", "bin_roc_auc", "infer_ms"]
    tab = pd.DataFrame({c: [f"{summ.loc[m, c + '_mean']:.3f} ± {summ.loc[m, c + '_std']:.3f}"
                            for m in MODELS] for c in cols}, index=MODELS)
    tab.to_csv(CLS / "table_models.csv")
    print(tab.to_string())
    q = pd.DataFrame(sel["quantization_summary"])
    print(q.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
