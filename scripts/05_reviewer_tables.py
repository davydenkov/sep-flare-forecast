"""LaTeX rows of Tables B1-B3 (Appendix B) from results/reviewer/*.csv -> results/reviewer/tables_B.tex"""
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[1] / "results" / "reviewer"
NAME = {"catboost": "CatBoost", "rf": "RF", "logreg": "Logistic"}


def f(x, n=2):
    return f"{x:.{n}f}"


def rows_cv(frames, labels):
    s = pd.concat(frames)
    out = []
    for v, lab in labels:
        for m in NAME:
            a = s[(s.variant == v) & (s.model == m)]
            if a.empty:
                continue
            h = a[a.threshold_rule == "max HSS"].iloc[0]
            t = a[a.threshold_rule == "max TSS"].iloc[0]
            out.append(f"{lab} & {NAME[m]} & {f(h.ROC_AUC_mean, 3)} & {f(h.PR_AP_mean)} & {f(h.BSS_mean)} & "
                       f"{f(h.POD_mean)} & {f(h.FAR_mean)} & {f(h.HSS_mean)} & {f(t.TSS_mean)} \\\\")
            lab = ""
    return out


def rows_tt(s, labels):
    out = []
    for v, lab in labels:
        for m in NAME:
            a = s[(s.variant == v) & (s.model == m)]
            if a.empty:
                continue
            h = a[a.threshold_rule == "max HSS"].iloc[0]
            t = a[a.threshold_rule == "max TSS"].iloc[0]
            out.append(f"{lab} & {NAME[m]} & {int(h.sep_test)} & {f(h.ROC_AUC, 3)} & {f(h.PR_AP)} & {f(h.BSS)} & "
                       f"{int(h.TP)}/{int(h.FP)}/{int(h.FN)} & {f(h.POD)} & {f(h.FAR)} & {f(h.HSS)} & {f(t.TSS)} \\\\")
            lab = ""
    return out


def main():
    cme = [pd.read_csv(R / "cme_window_summary.csv")]
    if (R / "cme_cdaw_summary.csv").exists():
        cme.append(pd.read_csv(R / "cme_cdaw_summary.csv"))
    b1 = rows_cv(cme, [
        ("published: [-2 h, +8 h] around SXR peak", "$[-2,+8]$\\,h around peak"),
        ("[0, +180] min after flare onset", "$[0,+3]$\\,h after onset"),
        ("[0, +120] min after flare onset", "$[0,+2]$\\,h after onset"),
        ("CDAW: [-10, +180] min after onset + position angle, widest", "CDAW, PA check, widest"),
        ("CDAW: [-10, +180] min after onset + position angle, earliest", "CDAW, PA check, earliest"),
    ])
    b2 = rows_tt(pd.read_csv(R / "splits.csv"), [
        ("train 1997-2010 -> test 2011-2022 (published)", "1997--2010 $\\to$ 2011--2022"),
        ("train 2011-2022 -> test 1997-2010", "2011--2022 $\\to$ 1997--2010"),
        ("train cycle 23 -> test cycle 24", "cycle 23 $\\to$ cycle 24"),
        ("train cycles 24-25 -> test cycle 23", "cycles 24--25 $\\to$ cycle 23"),
    ])
    b3 = rows_tt(pd.read_csv(R / "subthreshold.csv"), [
        ("chrono; sub-threshold = non-events (published)", "non-events (as published)"),
        ("chrono; sub-threshold flares excluded from test", "excluded from the test set"),
        ("chrono; sub-threshold = events in test", "counted as events"),
    ])
    txt = "\n".join(["% Table B1"] + b1 + ["% Table B2"] + b2 + ["% Table B3"] + b3) + "\n"
    (R / "tables_B.tex").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
