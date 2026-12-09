"""Additional experiments requested by Reviewer 1 (Astrophysics, revision 1).

Steps (run all, or name them on the command line):
  cme_window   - CME association restricted to [0, +180] min (and [0, +120] min) after the flare onset
                 instead of [-2 h, +8 h] around the SXR peak                         (reviewer point 2)
  cme_cdaw     - label-blind re-association with the SOHO/LASCO CDAW catalogue: time window after the
                 flare onset plus position-angle consistency with the flare site; uses
                 data/external/cdaw/cdaw_candidates.txt (subset of CDAW UNIVERSAL_ver2/text_ver/univ_all.txt)
                                                                                       (points 2 and 3)
  suspicious   - label-blind list of questionable CME associations for manual inspection (point 3)
  splits       - other training/test partitions: reverse chronological, cycle 23 -> 24, cycles 24-25 -> 23
                                                                                       (point 6)
  subthreshold - effect of sub-threshold (1-10 pfu, SINP MSU catalogue, 2010-2022) enhancements on
                 training and on the verification scores                                (point 6)

Outputs: results/reviewer/*.csv.  Models, scores and threshold selection are those of 02_run_analysis.py.
Set MODELS=rf,logreg to skip CatBoost; N_REPEATS to change the number of CV repeats (default 5).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sepforecast import models as M  # noqa: E402

OUT = ROOT / "results" / "reviewer"
N_REP = int(os.environ.get("N_REPEATS", "5"))
KINDS = os.environ.get("MODELS", "catboost,rf,logreg").split(",")
FEATS = {"catboost": M.ALL_FEATURES, "rf": M.ALL_FEATURES, "logreg": M.BASELINE_FEATURES}
CME = M.FEATURE_GROUPS["cme"]
CDAW_FILE = ROOT / "data/external/cdaw/cdaw_candidates.txt"


def load() -> pd.DataFrame:
    d = pd.read_csv(ROOT / "data/processed/sep_m2_events_clean.csv", low_memory=False)
    for c in ("t_start", "t_peak", "t_end", "spe_onset"):
        d[c] = pd.to_datetime(d[c], utc=True, format="mixed")
    d = d.copy()
    rise = (d["t_peak"] - d["t_start"]).dt.total_seconds() / 60
    d["cme_after_onset_min"] = d["cme_delay_min"] + rise  # first C2 appearance relative to the flare onset
    return d


def cv_rows(frame: pd.DataFrame, y: np.ndarray, label: str, kinds=None, extra: dict | None = None) -> list[dict]:
    rows = []
    for kind in kinds or KINDS:
        for r in range(N_REP):
            out = M.nested_cv(frame, y, kind, FEATS[kind], seed=r)
            base = M.prob_scores(y, out["prob"])
            for s in ("TSS", "HSS"):
                rows.append({"variant": label, "model": kind, "repeat": r, "threshold_rule": f"max {s}",
                             "n": len(y), "n_sep": int(y.sum()), **(extra or {}), **base,
                             **M.contingency(y, out["yhat"][s])})
        print(label, kind, flush=True)
    return rows


def summarise(rows: list[dict], name: str, keys=("variant", "model", "threshold_rule", "n", "n_sep")) -> pd.DataFrame:
    t = pd.DataFrame(rows)
    t.to_csv(OUT / f"{name}_repeats.csv", index=False)
    num = [c for c in ("ROC_AUC", "PR_AP", "BSS", "POD", "FAR", "TSS", "HSS", "TP", "FP", "FN") if c in t]
    keys = [k for k in keys if k in t]
    s = t.groupby(keys, sort=False)[num].agg(["mean", "std"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s = s.reset_index()
    s.to_csv(OUT / f"{name}_summary.csv", index=False)
    return s


# ------------------------------------------------------------------ point 2: time window


def with_window(d: pd.DataFrame, lo: float, hi: float) -> pd.DataFrame:
    """Keep the catalogued CME only if it first appears in [lo, hi] min after the flare onset."""
    f = d.copy()
    out = ~f["cme_after_onset_min"].between(lo, hi)
    f.loc[out, CME] = np.nan
    return f


def cme_window(d: pd.DataFrame) -> None:
    y = d["y_sep"].to_numpy()
    rows = []
    stats = []
    for lo, hi in [(None, None), (0, 180), (0, 120)]:
        if lo is None:
            frame, label = d, "published: [-2 h, +8 h] around SXR peak"
        else:
            frame, label = with_window(d, lo, hi), f"[{lo}, +{hi}] min after flare onset"
        keep = frame["cme_speed_kms"].notna()
        stats.append({"variant": label, "cme_kept": int(keep.sum()), "cme_kept_sep": int((keep & (y == 1)).sum()),
                      "cme_removed_sep": int((~keep & (y == 1)).sum()),
                      "cme_removed_nonsep": int((~keep & (y == 0)).sum())})
        rows += cv_rows(frame, y, label)
    pd.DataFrame(stats).to_csv(OUT / "cme_window_counts.csv", index=False)
    d.groupby("y_sep")["cme_after_onset_min"].describe(percentiles=[.05, .25, .5, .75, .95]).to_csv(
        OUT / "cme_timing_by_class.csv")
    summarise(rows, "cme_window")


# ------------------------------------------------------------------ points 2-3: CDAW re-association


def read_cdaw(path: Path) -> pd.DataFrame:
    rows = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        p = line.split()
        if len(p) < 5 or not p[0][:4].isdigit() or "/" not in p[0]:
            continue
        try:
            t = pd.Timestamp(f"{p[0].replace('/', '-')} {p[1]}", tz="UTC")
        except ValueError:
            continue
        halo = p[2].lower() == "halo"

        def num(s: str) -> float:
            try:
                return float(s.strip("*"))
            except ValueError:
                return np.nan
        rows.append({"t_c2": t, "cpa": np.nan if halo else num(p[2]), "width": 360.0 if halo else num(p[3]),
                     "speed": num(p[4])})
    return pd.DataFrame(rows).sort_values("t_c2").reset_index(drop=True)


def flare_pa(lat: float, lon_w: float) -> tuple[float, float]:
    """Position angle (deg, counter-clockwise from solar north, east = 90) and angular distance from disc centre."""
    b, l = np.radians(lat), np.radians(lon_w)
    x, yy, z = np.cos(b) * np.sin(l), np.sin(b), np.cos(b) * np.cos(l)
    return float(np.degrees(np.arctan2(-x, yy)) % 360), float(np.degrees(np.arccos(np.clip(z, -1, 1))))


def pa_consistent(cme: pd.Series, pa: float, dist: float, tol: float = 30.0) -> bool:
    if cme["width"] >= 120 or np.isnan(cme["cpa"]):
        return True  # halo and partial-halo CMEs cover the flare site
    if dist < 30.0:
        return True  # near disc centre the projected position angle is undefined
    dpa = abs((cme["cpa"] - pa + 180) % 360 - 180)
    return dpa <= cme["width"] / 2 + tol


def reassociate(d: pd.DataFrame, cat: pd.DataFrame, lo: float = -10, hi: float = 180,
                select: str = "widest") -> pd.DataFrame:
    """Label-blind rule: CMEs first seen in C2 within [lo, hi] min of the flare onset and consistent in
    position angle with the flare site; among them the widest (then the earliest) one, or the earliest one."""
    f = d.copy()
    rec = []
    for i, r in f.iterrows():
        c = cat[(cat["t_c2"] >= r["t_start"] + pd.Timedelta(minutes=lo)) &
                (cat["t_c2"] <= r["t_start"] + pd.Timedelta(minutes=hi))]
        known = pd.notna(r["lon_w_deg_clean"]) and pd.notna(r["lat_deg_clean"])
        if known and len(c):
            pa, dist = flare_pa(r["lat_deg_clean"], r["lon_w_deg_clean"])
            c = c[[pa_consistent(x, pa, dist) for _, x in c.iterrows()]]
        if len(c):
            keys = (["width", "t_c2"], [False, True]) if select == "widest" else (["t_c2"], [True])
            best = c.sort_values(keys[0], ascending=keys[1]).iloc[0]
            v, w = best["speed"], best["width"]
            dt = (best["t_c2"] - r["t_start"]).total_seconds() / 60
        else:
            v = w = dt = np.nan
        rec.append((i, v, w, dt, len(c)))
    r = pd.DataFrame(rec, columns=["i", "v", "w", "dt", "n_cand"]).set_index("i")
    old = f[["cme_speed_kms", "cme_width_deg"]].copy()
    f["cme_speed_kms"] = r["v"].where(r["v"] > 0)
    f["cme_width_deg"] = r["w"].where(r["w"] > 0)
    f["cme_shock_proxy"] = np.log1p(f["cme_speed_kms"]) * np.log1p(f["cme_width_deg"])
    f["cme_after_onset_min_new"] = r["dt"]
    f["cme_changed"] = ~(np.isclose(old["cme_speed_kms"], f["cme_speed_kms"]) &
                         np.isclose(old["cme_width_deg"], f["cme_width_deg"]))
    return f


def cme_cdaw(d: pd.DataFrame) -> None:
    if not CDAW_FILE.exists():
        print(f"cme_cdaw skipped: {CDAW_FILE} not found", flush=True)
        return
    cat = read_cdaw(CDAW_FILE)
    y = d["y_sep"].to_numpy()
    rows, counts = cv_rows(d, y, "published association"), []
    for select in ("widest", "earliest"):
        f = reassociate(d, cat, select=select)
        cols = ["event_key", "t_start", "t_peak", "goes_class_final", "lat_deg_clean", "lon_w_deg_clean", "y_sep",
                "cme_after_onset_min", "cme_after_onset_min_new", "cme_changed"]
        g = d[["cme_speed_kms", "cme_width_deg"]].add_suffix("_old")
        pd.concat([f[cols], g, f[["cme_speed_kms", "cme_width_deg"]]], axis=1).to_csv(
            OUT / f"cme_cdaw_association_{select}.csv", index=False)
        counts.append({"select": select, "changed_all": int(f["cme_changed"].sum()),
                       "changed_sep": int((f["cme_changed"] & (y == 1)).sum()),
                       "no_cme_all": int(f["cme_speed_kms"].isna().sum()),
                       "no_cme_sep": int((f["cme_speed_kms"].isna() & (y == 1)).sum())})
        rows += cv_rows(f, y, f"CDAW: [-10, +180] min after onset + position angle, {select}")
    pd.DataFrame(counts).to_csv(OUT / "cme_cdaw_counts.csv", index=False)
    summarise(rows, "cme_cdaw")


def suspicious(d: pd.DataFrame) -> None:
    """Label-blind criteria; the SEP label is written out only to report counts afterwards."""
    t = d["cme_after_onset_min"]
    crit = {
        "cme_before_onset": t < -10,
        "cme_later_than_3h": t > 180,
        "narrow_cme_le30deg": d["cme_width_deg"] <= 30,
    }
    flag = pd.DataFrame(crit)
    s = d.loc[flag.any(axis=1), ["event_key", "t_start", "t_peak", "goes_class_final", "lat_deg_clean",
                                  "lon_w_deg_clean", "cme_speed_kms", "cme_width_deg", "cme_after_onset_min",
                                  "y_sep", "peak_pfu_10mev"]].join(flag)
    s.to_csv(OUT / "suspicious_cme_associations.csv", index=False)
    rows = [{"criterion": k, "flares": int(v.sum()), "sep": int((v & (d["y_sep"] == 1)).sum())} for k, v in crit.items()]
    rows.append({"criterion": "any", "flares": int(flag.any(axis=1).sum()),
                 "sep": int((flag.any(axis=1) & (d["y_sep"] == 1)).sum())})
    pd.DataFrame(rows).to_csv(OUT / "suspicious_counts.csv", index=False)


# ------------------------------------------------------------------ point 6: partitions


def train_test(d: pd.DataFrame, tr: np.ndarray, te: np.ndarray, label: str, y: np.ndarray | None = None,
               y_eval: np.ndarray | None = None) -> list[dict]:
    y = d["y_sep"].to_numpy() if y is None else y
    ye = y if y_eval is None else y_eval
    rows = []
    for kind in KINDS:
        dtr, ytr = d[tr], y[tr]
        probs, inner = [], []
        for seed in range(N_REP):
            probs.append(M.Model(kind, FEATS[kind], seed=seed).fit(dtr, ytr).predict_proba(d[te]))
            inner.append(M.nested_cv(dtr, ytr, kind, FEATS[kind], seed=seed, inner=False)["prob"])
        p, pin = np.mean(probs, axis=0), np.mean(inner, axis=0)
        for s in ("TSS", "HSS"):
            t = M.best_threshold(ytr, pin, s)
            yhat = (p >= t).astype(int)
            rows.append({"variant": label, "model": kind, "threshold_rule": f"max {s}", "n_train": int(tr.sum()),
                         "sep_train": int(ytr.sum()), "n_test": int(te.sum()), "sep_test": int(ye[te].sum()),
                         **M.prob_scores(ye[te], p, base_rate=ytr.mean()), **M.contingency(ye[te], yhat)})
        print(label, kind, flush=True)
    return rows


def splits(d: pd.DataFrame) -> None:
    early = (d["t_peak"] < pd.Timestamp("2011-01-01", tz="UTC")).to_numpy()
    cyc = d["cycle"].to_numpy()
    rows = []
    rows += train_test(d, early, ~early, "train 1997-2010 -> test 2011-2022 (published)")
    rows += train_test(d, ~early, early, "train 2011-2022 -> test 1997-2010")
    rows += train_test(d, cyc == 23, cyc == 24, "train cycle 23 -> test cycle 24")
    rows += train_test(d, cyc != 23, cyc == 23, "train cycles 24-25 -> test cycle 23")
    pd.DataFrame(rows).to_csv(OUT / "splits.csv", index=False)


# ------------------------------------------------------------------ point 6: sub-threshold enhancements


def sinp_jmax(d: pd.DataFrame) -> pd.Series:
    sinp = pd.read_csv(ROOT / "data/external/sinp/sinp_sep_catalog_c24_c25.csv")
    ft = pd.to_datetime(sinp["flare_t0_utc"], utc=True, errors="coerce")
    start = pd.to_datetime(sinp["start_utc"], utc=True).min() - pd.Timedelta(days=1)

    def jmax(t: pd.Timestamp) -> float:
        m = ft.notna() & ((ft - t).abs() <= pd.Timedelta(minutes=90))
        return float(sinp.loc[m, "jmax_pfu"].max()) if m.any() else np.nan
    return pd.Series([jmax(t) if t >= start else np.nan for t in d["t_peak"]], index=d.index), start


def subthreshold(d: pd.DataFrame) -> None:
    y = d["y_sep"].to_numpy()
    jm, start = sinp_jmax(d)
    sub = ((y == 0) & jm.notna()).to_numpy()  # SINP enhancement (>=~1 pfu) but not an SWPC >=10 pfu event
    late = (d["t_peak"] >= start).to_numpy()
    early = (d["t_peak"] < pd.Timestamp("2011-01-01", tz="UTC")).to_numpy()
    test = ~early
    info = {"period_start": str(start), "flares_in_sinp_period": int(late.sum()),
            "sep_in_sinp_period": int(y[late].sum()), "subthreshold_flares": int(sub.sum()),
            "subthreshold_in_test_2011_2022": int((sub & test).sum())}
    pd.Series(info).to_csv(OUT / "subthreshold_counts.csv")
    rows = []
    # (a) published chronological model, sub-threshold flares counted as false alarms / removed / counted as events
    rows += train_test(d, early, test, "chrono; sub-threshold = non-events (published)")
    rows += train_test(d, early, test & ~sub, "chrono; sub-threshold flares excluded from test")
    rows += train_test(d, early, test, "chrono; sub-threshold = events in test", y_eval=np.where(sub, 1, y))
    pd.DataFrame(rows).to_csv(OUT / "subthreshold.csv", index=False)
    # (b) cross-validation on the full sample with the sub-threshold flares removed (2010-2022 only)
    keep = ~sub
    summarise(cv_rows(d[keep].reset_index(drop=True), y[keep], "CV, sub-threshold flares removed"),
              "subthreshold_cv")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    d = load()
    steps = sys.argv[1:] or ["suspicious", "cme_window", "cme_cdaw", "splits", "subthreshold"]
    for s in steps:
        globals()[s](d)


if __name__ == "__main__":
    main()
