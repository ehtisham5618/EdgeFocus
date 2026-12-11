"""List number macros used by the paper and report any that numbers.tex does not define.

    python scripts/check_paper_macros.py            # report
    python scripts/check_paper_macros.py --write    # also write paper/fallback.tex (\\providecommand ??)
"""
import re
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1] / "paper"
STD = set("""documentclass IEEEoverridecommandlockouts usepackage usetikzlibrary graphicspath input
begin end title author IEEEauthorblockN IEEEauthorblockA textit and maketitle cite section label ref
textbf emph item caption centering resizebox textwidth includegraphics columnwidth footnotesize
toprule midrule bottomrule setlength tabcolsep texttt quad bibliographystyle bibliography multicolumn
dagger ddagger approx times pm geq leq circ mu Delta noindent url hline small scriptsize
InputIfFileExists makeatletter makeatother newcommand inputtable""".split())


def main() -> None:
    text = (PAPER / "edgefocus_paper.tex").read_text(encoding="utf-8")
    used = sorted({m for m in re.findall(r"\\([A-Za-z]+)", text) if m not in STD and not m.startswith("IEEE")})
    nums = PAPER / "numbers.tex"
    defined = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", nums.read_text(encoding="utf-8"))) if nums.exists() else set()
    missing = [m for m in used if m not in defined and m[0].isupper() or (m in {"nSubjects", "nVideos", "nWindowsPerRate",
               "nSubjectsPers", "bestModel", "bestQuant", "persModel", "persQuant", "modelBytes"} and m not in defined)]
    print("custom macros used:", len([m for m in used if m[0].isupper() or m[0] in "nbpm"]))
    print("missing:", " ".join(missing) or "none")
    if "--write" in sys.argv:
        (PAPER / "fallback.tex").write_text("".join(f"\\providecommand{{\\{m}}}{{??}}\n" for m in missing),
                                            encoding="utf-8")


if __name__ == "__main__":
    main()
