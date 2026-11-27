import csv
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from .native import black


def table(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        wr.writeheader()
        wr.writerows(rows)


def iv(r, price):
    F, D, k, T, call = r["F"], r["D"], r["k"], r["T"], r["cp"] == "C"
    norm = price / (F * D)

    def error(sig):
        return float(black(k, T, sig, call) - norm)

    if norm <= 0 or error(0.00001) * error(8.0) >= 0:
        return None
    return float(brentq(error, 0.00001, 8.0, xtol=1e-10))


def score_panel(panel, prices, tag):
    out = []
    for r, price in zip(panel, prices):
        row = dict(r)
        row.update(
            model=tag,
            price=float(price),
            residual=float(price - r["mid"]),
            iv_mid=iv(r, r["mid"]),
            iv_model=iv(r, price),
        )
        out.append(row)
    return out


def metrics(rows):
    p = np.array([r["price"] for r in rows])
    b = np.array([r["bid"] for r in rows])
    a = np.array([r["ask"] for r in rows])
    m = (a + b) / 2
    e = p - m
    scale = np.array([r["scale"] for r in rows])
    ivdiff = np.array(
        [
            (r["iv_mid"] - r["iv_model"]) * 100
            for r in rows
            if r["iv_mid"] is not None and r["iv_model"] is not None
        ]
    )
    near = np.maximum(np.maximum(b - p, p - a), 0)
    return {
        "n": len(rows),
        "rmse_points": float(np.sqrt(np.mean(e**2))),
        "mae_points": float(np.mean(abs(e))),
        "mean_distance_to_book_points": float(near.mean()),
        "normalized_rmse": float(np.sqrt(np.mean((e / scale) ** 2))),
        "inside_bid_ask_pct": float(100 * np.mean(near == 0)),
        "iv_rmse_vol_points": (float(np.sqrt(np.mean(ivdiff**2))) if len(ivdiff) else None),
        "iv_count": len(ivdiff),
    }


def summarize(rows):
    res = {}
    for fold in ("train", "test"):
        subset = [r for r in rows if r["test"] == (fold == "test")]
        if not subset:
            continue
        buckets = {
            "all": subset,
            "up_to_7d": [r for r in subset if r["T"] * 365 <= 7],
            "put_below_95pct_F": [r for r in subset if r["k"] <= np.log(0.95) and r["cp"] == "P"],
        }
        for series in sorted({r["series"] for r in subset}):
            buckets[series] = [r for r in subset if r["series"] == series]
        res[fold] = {key: metrics(rs) for key, rs in buckets.items() if rs}
    return res


def shape_checks(rows):
    # Convert each OTM option to the equivalent discounted call and test discrete strikes.
    violations = {"bounds": 0, "monotone_or_vertical_spread": 0, "convexity": 0}
    for s in sorted({r["series"] for r in rows}):
        slice_ = sorted((r for r in rows if r["series"] == s), key=lambda r: r["K"])
        k = np.array([r["K"] for r in slice_])
        F, D = slice_[0]["F"], slice_[0]["D"]
        call = np.array([r["price"] + (D * (F - r["K"]) if r["cp"] == "P" else 0) for r in slice_])
        violations["bounds"] += int(
            np.sum((call < np.maximum(D * (F - k), 0) - 1e-5) | (call > D * F + 1e-5))
        )
        slopes = np.diff(call) / np.diff(k)
        violations["monotone_or_vertical_spread"] += int(
            np.sum((slopes > 1e-6) | (slopes < -D - 1e-6))
        )
        violations["convexity"] += int(np.sum(np.diff(slopes) < -1e-6))
    return violations


def skews(rows):
    output = []
    for s in sorted({r["series"] for r in rows}):
        slice_ = [
            r
            for r in rows
            if r["series"] == s
            and abs(r["k"]) <= 0.025
            and r["iv_mid"] is not None
            and r["iv_model"] is not None
        ]
        if len(slice_) < 4:
            continue
        k = np.array([r["k"] for r in slice_])
        if k.min() >= 0 or k.max() <= 0:
            continue
        output.append(
            {
                "series": s,
                "n": len(k),
                "tenor_days": slice_[0]["T"] * 365,
                "market_skew": float(np.polyfit(k, [r["iv_mid"] for r in slice_], 1)[0]),
                "model_skew": float(np.polyfit(k, [r["iv_model"] for r in slice_], 1)[0]),
            }
        )
    return output
