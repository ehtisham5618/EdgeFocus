"""Single source of truth: regenerate every reported number from results/.

Writes
  paper/numbers.tex     \newcommand macros used in the paper text
  paper/tab_models.tex  classification table
  paper/tab_quant.tex   quantisation table
  paper/tab_bench.tex   benchmark table
  README.md             the RESULTS / RESULTS-SUMMARY blocks

    python scripts/sync_results.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLS = ROOT / "results" / "classification"
BEN = ROOT / "results" / "benchmark"
PAPER = ROOT / "paper"
MODELS = ["LogReg", "MLP", "RF", "HGB"]
MLABEL = {"LogReg": "Logistic regression", "MLP": "MLP (21-64-32-3)", "RF": "Random forest",
          "HGB": "Gradient boosting"}
SHORT = {"LogReg": "Logistic reg.", "MLP": "MLP", "RF": "Random forest", "HGB": "Grad. boosting"}
QLABEL = {"float32": "float32", "float16": "float16", "dynamic_int8": "dynamic-range int8",
          "full_int8": "full int8"}
PROFILES = ["none", "lan", "broadband", "lte", "constrained"]
PLABEL = {"none": "local", "lan": "LAN", "broadband": "Broadband", "lte": "LTE", "constrained": "Constrained"}


def macro(name: str, value) -> str:
    return f"\\newcommand{{\\{name}}}{{{value}}}\n"


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def main() -> None:
    summ = pd.read_csv(CLS / "cv_summary.csv", index_col=0)
    sel = json.loads((CLS / "selection.json").read_text())
    rates = pd.read_csv(CLS / "rate_robustness.csv")
    q = pd.DataFrame(sel["quantization_summary"]).set_index("quant")
    best, quant = sel["selected"], sel["quantization"]
    meta = json.loads((ROOT / "models" / "edgefocus_fatigue.json").read_text())
    s = sel["summary"]

    out = ""
    out += macro("nSubjects", s["subjects"]) + macro("nVideos", s["videos"])
    out += macro("nWindows", f"{s['windows_used']:,}".replace(",", "{,}"))
    out += macro("nWindowsPerRate", f"{s['windows_used'] // 3:,}".replace(",", "{,}"))
    in_text = lambda n: n if n.startswith("MLP") else n[0].lower() + n[1:]  # noqa: E731
    out += macro("bestModel", in_text(MLABEL[best]) + (" model" if best != "MLP" else ""))
    out += macro("bestQuant", QLABEL[quant])
    out += macro("modelBytes", f"{meta['size_bytes'] / 1024:.1f}")
    for m in MODELS:
        k = m.replace("LogReg", "LR")
        for col, nm in [("accuracy", "Acc"), ("f1_macro", "Fone"), ("roc_auc_ovr", "Auc"),
                        ("video_accuracy", "Vid"), ("bin_f1", "BinFone"), ("bin_roc_auc", "BinAuc"),
                        ("bin_recall", "BinRec"), ("bin_precision", "BinPrec")]:
            out += macro(f"{nm}{k}", pct(summ.loc[m, f"{col}_mean"]))
    bk = best.replace("LogReg", "LR")
    out += macro("AccBest", pct(summ.loc[best, "accuracy_mean"]))
    out += macro("FoneBest", pct(summ.loc[best, "f1_macro_mean"]))
    out += macro("AucBest", f"{summ.loc[best, 'roc_auc_ovr_mean']:.3f}")
    out += macro("VidBest", pct(summ.loc[best, "video_accuracy_mean"]))
    out += macro("BinFoneBest", pct(summ.loc[best, "bin_f1_mean"]))
    out += macro("BinAucBest", f"{summ.loc[best, 'bin_roc_auc_mean']:.3f}")
    r = rates[rates.model == best].set_index("rate")
    out += macro("FoneBestFifteen", pct(r.loc[15.0, "f1_macro"]))
    out += macro("FoneBestFive", pct(r.loc[5.0, "f1_macro"]))
    out += macro("QuantAgree", pct(q.loc[quant, "agree_fp32"]))
    out += macro("QuantFone", pct(q.loc[quant, "f1_macro"]))
    out += macro("FloatFone", pct(q.loc["float32", "f1_macro"]))
    out += macro("FloatBytes", f"{q.loc['float32', 'size_bytes'] / 1024:.1f}")
    out += macro("QuantBytes", f"{q.loc[quant, 'size_bytes'] / 1024:.1f}")

    # Subject-calibrated ("personal") variant.
    pdir = ROOT / "results" / "classification_personal"
    prow_tex, prow_md = [], []
    if (pdir / "cv_summary.csv").exists():
        ps_ = pd.read_csv(pdir / "cv_summary.csv", index_col=0)
        psel = json.loads((pdir / "selection.json").read_text())
        pb = psel["selected"]
        out += macro("AccPers", pct(ps_.loc[pb, "accuracy_mean"]))
        out += macro("FonePers", pct(ps_.loc[pb, "f1_macro_mean"]))
        out += macro("VidPers", pct(ps_.loc[pb, "video_accuracy_mean"]))
        out += macro("BinAucPers", f"{ps_.loc[pb, 'bin_roc_auc_mean']:.3f}")
        out += macro("BinFonePers", pct(ps_.loc[pb, "bin_f1_mean"]))
        out += macro("nSubjectsPers", psel["summary"]["subjects"])
        out += macro("persModel", MLABEL[pb])
        for m in MODELS:
            g = lambda c: f"{ps_.loc[m, c + '_mean']:.3f}"  # noqa: E731
            short = {"LogReg": "Logistic reg.", "MLP": "MLP", "RF": "Random forest", "HGB": "Grad. boosting"}[m]
            prow_tex.append(f"{short} + personal{'$^\\ddagger$' if m == pb else ''} & "
                            f"{'yes' if m in ('LogReg', 'MLP') else 'no'} & {g('accuracy')} & {g('f1_macro')} & "
                            f"{g('roc_auc_ovr')} & {g('video_accuracy')} & {g('bin_f1')} & {g('bin_roc_auc')} \\\\")
            prow_md.append(f"| {MLABEL[m]} + personal baseline{' **(deployed, personal)**' if m == pb else ''} | "
                           f"{'yes' if m in ('LogReg', 'MLP') else 'no'} | {g('accuracy')} | {g('f1_macro')} | "
                           f"{g('roc_auc_ovr')} | {g('video_accuracy')} | {g('bin_f1')} | {g('bin_roc_auc')} |")
    (PAPER / "tab_models_personal.tex").write_text("\n".join(prow_tex) + "\n", encoding="utf-8")

    # ----------------------------------------------------------- tables (LaTeX)
    rows = []
    for m in MODELS:
        g = lambda c: f"{summ.loc[m, c + '_mean']:.3f}"  # noqa: E731
        sd = lambda c: f"{summ.loc[m, c + '_std']:.3f}"  # noqa: E731
        name = SHORT[m] + (r"$^\dagger$" if m == best else "")
        tfl = "yes" if m in ("LogReg", "MLP") else "no"
        rows.append(f"{name} & {tfl} & {g('accuracy')}$\\pm${sd('accuracy')} & {g('f1_macro')} & "
                    f"{g('roc_auc_ovr')} & {g('video_accuracy')} & {g('bin_f1')} & {g('bin_roc_auc')} \\\\")
    (PAPER / "tab_models.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

    def qtable(qq: pd.DataFrame, chosen: str, title: str) -> list[str]:
        rows_ = [f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\"]
        for k in ["float32", "float16", "dynamic_int8", "full_int8"]:
            rows_.append(f"\\quad {QLABEL[k]}{'$^\\dagger$' if k == chosen else ''} & "
                         f"{qq.loc[k, 'size_bytes'] / 1024:.1f} & {qq.loc[k, 'f1_macro']:.3f} & "
                         f"{100 * qq.loc[k, 'agree_fp32']:.1f} & {1000 * qq.loc[k, 'infer_ms']:.0f} \\\\")
        return rows_

    qrows = qtable(q, quant, f"Generic: {MLABEL[best]}")
    if (pdir / "selection.json").exists():
        pq = pd.DataFrame(psel["quantization_summary"]).set_index("quant")
        pquant = psel["quantization"]
        qrows += ["\\midrule"] + qtable(pq, pquant, f"Personal: {MLABEL[pb]}")
        out += macro("persQuant", QLABEL[pquant])
        out += macro("PersFloatBytes", f"{pq.loc['float32', 'size_bytes'] / 1024:.1f}")
        out += macro("PersQuantBytes", f"{pq.loc[pquant, 'size_bytes'] / 1024:.1f}")
        out += macro("PersQuantAgree", f"{100 * pq.loc[pquant, 'agree_fp32']:.2f}")
        out += macro("PersDynAgree", pct(pq.loc["dynamic_int8", "agree_fp32"]))
        out += macro("PersFullAgree", pct(pq.loc["full_int8", "agree_fp32"]))
        prs = ps_.loc["RF"]
        out += macro("VidPersRF", pct(prs["video_accuracy_mean"]))
        out += macro("BinAucPersRF", f"{prs['bin_roc_auc_mean']:.3f}")
        out += macro("FonePersRF", pct(prs["f1_macro_mean"]))
    out += macro("FullAgree", pct(q.loc["full_int8", "agree_fp32"]))
    out += macro("FullFone", pct(q.loc["full_int8", "f1_macro"]))
    (PAPER / "tab_quant.tex").write_text("\n".join(qrows) + "\n", encoding="utf-8")

    md = ["### Fatigue classifier (UTA-RLDD, subject-independent 5-fold CV, "
          f"{s['subjects']} participants / {s['videos']} videos / {s['windows_used'] // 3:,} windows per rate)", "",
          "| Model | TFLite | Accuracy | Macro-F1 | ROC-AUC (OvR) | Video acc. | Drowsy-vs-alert F1 | Drowsy-vs-alert AUC |",
          "|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        g = lambda c: f"{summ.loc[m, c + '_mean']:.3f}"  # noqa: E731
        md.append(f"| {MLABEL[m]}{' **(deployed)**' if m == best else ''} | {'yes' if m in ('LogReg', 'MLP') else 'no'} | "
                  f"{g('accuracy')} ± {summ.loc[m, 'accuracy_std']:.3f} | {g('f1_macro')} | {g('roc_auc_ovr')} | "
                  f"{g('video_accuracy')} | {g('bin_f1')} | {g('bin_roc_auc')} |")
    md += prow_md
    md += ["", "*Personal baseline:* the first 200 s of each participant's alert video (held out from train and test) "
               "serve as a per-user reference, following the UTA-RLDD authors' protocol. At run time it is collected "
               "during the first 200 s of a session.",
           "", f"Deployed artefact: `{best}` exported as **{QLABEL[quant]}** TFLite "
               f"({meta['size_bytes'] / 1024:.1f} KB, {100 * q.loc[quant, 'agree_fp32']:.1f}% prediction agreement with float32).", "",
           "![models](results/figures/cls_models.png) ![confusion](results/figures/cls_confusion.png)", ""]

    # ------------------------------------------------------------- benchmark
    summary_line = (f"**Fatigue model:** {pct(summ.loc[best, 'accuracy_mean'])}% 3-class accuracy, "
                    f"drowsy-vs-alert ROC-AUC {summ.loc[best, 'bin_roc_auc_mean']:.3f} "
                    f"(subject-independent, {s['subjects']} participants).")
    bfile = BEN / "summary.json"
    if bfile.exists():
        b = pd.DataFrame(json.loads(bfile.read_text()))
        dev = b[b.device == "pi4sim"].set_index(["mode", "profile"])
        out += macro("MainReps", int(dev["reps"].max()) if "reps" in dev else 1)
        e = dev.loc[("edge", "none")]
        out += macro("EdgePfifty", f"{e.lat_p50:.0f}") + macro("EdgePninetyfive", f"{e.lat_p95:.0f}")
        out += macro("EdgeFps", f"{e.fps:.1f}") + macro("EdgeCpu", f"{e.cpu_cores_used:.2f}")
        out += macro("EdgeRam", f"{e.rss_mb_mean:.0f}")
        out += macro("EdgeFaceMs", f"{e.breakdown.get('face_ms', 0):.0f}")
        out += macro("EdgePoseMs", f"{e.breakdown.get('pose_ms', 0) * 2:.0f}")   # pose runs on every 2nd frame
        if ("cloud-frames", "lte") in dev.index:
            out += macro("FramesEncodeMs", f"{dev.loc[('cloud-frames', 'lte')].breakdown.get('encode_ms', 0):.0f}")
        for mode, mk in [("cloud-frames", "Frames"), ("cloud-features", "Feat")]:
            for prof in PROFILES:
                if (mode, prof) in dev.index:
                    x = dev.loc[(mode, prof)]
                    pk = {"none": "Local", "lan": "Lan", "broadband": "Bb", "lte": "Lte",
                          "constrained": "Cons"}[prof]
                    out += macro(f"{mk}{pk}Pfifty", f"{x.lat_p50:.0f}")
                    out += macro(f"{mk}{pk}Fps", f"{x.fps:.1f}")
            x = dev.loc[(mode, "lte")]
            kb = x.bytes_up_per_frame / 1024
            out += macro(f"{mk}UpKB", f"{kb:.1f}" if kb >= 10 else f"{kb:.2f}")
            out += macro(f"{mk}UpMBh", f"{x.bytes_up_per_frame * 15 * 3600 / 2**20:,.0f}".replace(",", "{,}"))
            out += macro(f"{mk}Cpu", f"{x.cpu_cores_used:.2f}") + macro(f"{mk}Ram", f"{x.rss_mb_mean:.0f}")
        x = b[(b.device == "pi4-arm64") & (b["mode"] == "edge")]
        if len(x):
            out += macro("ArmPfifty", f"{x.lat_p50.iloc[0]:.0f}") + macro("ArmFps", f"{x.fps.iloc[0]:.1f}")
        sf = BEN / "sensitivity.csv"
        if sf.exists():
            s_ = pd.read_csv(sf, index_col=0)
            for cfg_, mk in [("pi4sim-low", "Low"), ("pi4sim-mid", "Mid"), ("pi4sim-high", "High"),
                             ("host-1core", "Host")]:
                if cfg_ in s_.index:
                    r_ = s_.loc[cfg_]
                    out += macro(f"{mk}Pfifty", f"{r_.p50_median:.0f}")
                    out += macro(f"{mk}Min", f"{r_.p50_min:.0f}") + macro(f"{mk}Max", f"{r_.p50_max:.0f}")
                    out += macro(f"{mk}Fps", f"{r_.fps_median:.1f}")
            out += macro("SensReps", int(s_.reps.max()))
            if "pi4sim-mid" in s_.index:
                out += macro("PiFiveEst", f"{s_.loc['pi4sim-mid'].p50_median / 2.4:.0f}")
        par = BEN / "arm64_parity.json"
        if par.exists():
            p = json.loads(par.read_text())
            out += macro("ArmFrames", p["frames"]) + macro("ArmAgree", pct(p["state_agreement"]))
            out += macro("ArmFatMae", f"{p['fatigue_mae']:.4f}" if p["fatigue_mae"] is not None else "--")
        ag = BEN / "agreement.csv"
        if ag.exists():
            a = pd.read_csv(ag).set_index(["mode", "profile"])
            if ("cloud-features", "lte") in a.index:
                out += macro("AgreeFeat", pct(a.loc[("cloud-features", "lte"), "state_agreement"]))
            if ("cloud-frames", "lte") in a.index:
                out += macro("AgreeFrames", pct(a.loc[("cloud-frames", "lte"), "state_agreement"]))
                out += macro("FramesFatMae", f"{a.loc[('cloud-frames', 'lte'), 'fatigue_mae']:.3f}")
        brows = []
        for mode, ml in [("edge", "Edge"), ("cloud-features", "Cloud-feat."), ("cloud-frames", "Cloud-frames")]:
            for prof in (["none"] if mode == "edge" else PROFILES):
                if (mode, prof) not in dev.index:
                    continue
                x = dev.loc[(mode, prof)]
                brows.append(f"{ml} & {'--' if mode == 'edge' else PLABEL[prof]} & {x.lat_p50:.0f} & {x.lat_p95:.0f} & "
                             f"{x.fps:.1f} & {x.cpu_cores_used:.2f} & {x.rss_mb_mean:.0f} & "
                             f"{x.bytes_up_per_frame / 1024:.2f} \\\\")
        (PAPER / "tab_bench.tex").write_text("\n".join(brows) + "\n", encoding="utf-8")
        reps_ = int(dev["reps"].max()) if "reps" in dev else 1
        md += [f"### Edge vs cloud (simulated Raspberry Pi 4B; medians of {reps_} interleaved repetitions "
               f"× 600 frames, closed loop, host on AC power)", "",
               "| Path | Network | p50 latency (ms) | p95 (ms) | FPS | Device CPU (cores) | Device RAM (MB) | Uplink (KB/frame) |",
               "|---|---|---|---|---|---|---|---|"]
        for mode, ml in [("edge", "Edge"), ("cloud-features", "Cloud · features"), ("cloud-frames", "Cloud · frames")]:
            for prof in (["none"] if mode == "edge" else PROFILES):
                if (mode, prof) not in dev.index:
                    continue
                x = dev.loc[(mode, prof)]
                md.append(f"| {ml} | {'—' if mode == 'edge' else PLABEL[prof]} | {x.lat_p50:.0f} | {x.lat_p95:.0f} | "
                          f"{x.fps:.1f} | {x.cpu_cores_used:.2f} | {x.rss_mb_mean:.0f} | {x.bytes_up_per_frame / 1024:.2f} |")
        md += ["", "![latency](results/figures/bench_latency.png) ![breakdown](results/figures/bench_breakdown.png)",
               "![bandwidth](results/figures/bench_bandwidth.png) ![resources](results/figures/bench_resources.png)",
               "![sensitivity](results/figures/bench_sensitivity.png)", ""]
        fr = dev.loc[("cloud-frames", "lte")]
        lan = dev.loc[("cloud-frames", "lan")]
        bb = dev.loc[("cloud-frames", "broadband")]
        summary_line = "**Key results**\n\n* " + summary_line
        summary_line += (f"\n* **Edge (simulated Pi 4):** {e.lat_p50:.0f} ms median per frame, {e.fps:.1f} FPS, "
                         f"**0 bytes** uplink.\n* **Cloud with frames:** faster only on short links "
                         f"(LAN {lan.lat_p50:.0f} ms), equal on broadband ({bb.lat_p50:.0f} ms), slower on LTE "
                         f"({fr.lat_p50:.0f} ms, {fr.fps:.1f} FPS), and uploads "
                         f"{fr.bytes_up_per_frame * 15 * 3600 / 2**30:.2f} GB/h of face video.")
        if par.exists():
            summary_line += ("\n* **Simulator caught a real deployment bug:** MediaPipe 1.2.3's aarch64 wheel needs "
                             "ARMv8.1 atomics and would crash on a Pi 4 (Cortex-A72); the aarch64 build uses 0.10.18 "
                             f"and agrees with x86 on {pct(p['state_agreement'])}% of frames.")

    (PAPER / "numbers.tex").write_text(out, encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    readme = re.sub(r"<!-- RESULTS:START -->.*<!-- RESULTS:END -->",
                    "<!-- RESULTS:START -->\n" + "\n".join(md) + "\n<!-- RESULTS:END -->", readme, flags=re.S)
    readme = re.sub(r"<!-- RESULTS-SUMMARY:START -->.*<!-- RESULTS-SUMMARY:END -->",
                    "<!-- RESULTS-SUMMARY:START -->\n" + summary_line + "\n<!-- RESULTS-SUMMARY:END -->",
                    readme, flags=re.S)
    (ROOT / "README.md").write_text(readme, encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
