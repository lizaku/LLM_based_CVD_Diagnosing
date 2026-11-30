"""Chance and heuristic baselines for the human-alignment PR-AUC (Sec. 4.6 / 5.6).

PR-AUC follows the paper's numbers exactly: sklearn average_precision_score on the
signed attribution scores, per note, averaged over notes (all 40 notes).

Baselines
  * Random ranker  - exact expectation of AP under a uniformly random ranking:
        E[AP] = ( H_n + (R-1)(n-H_n)/(n-1) ) / n,  H_n = harmonic number,
    n = #units, R = #relevant units. (Slightly above the prevalence R/n.)
  * Prevalence     - R/n, the asymptotic random PR-AUC the reviewer refers to.
  * Lead           - rank units by position in the note (first unit first).
Significance
  * Permutation test: shuffle each note's scores across its units (keeps ties),
    recompute mean AP, B draws; one-sided p = (1 + #{null >= obs}) / (1 + B).

Usage: python -I prauc_baselines.py --pkl NAME=PATH [--pkl ...] --budget 128 --out results.csv
"""
import argparse, ast, pickle
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score

METHODS = ["ContextCite", "Shapiq", "ProxySpex"]


def gt_of(e):
    g = e["gt"]
    return ast.literal_eval(g) if isinstance(g, str) else list(g)


def labels(e, n):
    y = np.zeros(n, int)
    y[[i for i in gt_of(e) if 0 <= i < n]] = 1
    return y


def expected_random_ap(n, R):
    if n == 1:
        return 1.0
    H = np.sum(1.0 / np.arange(1, n + 1))
    return (H + (R - 1) * (n - H) / (n - 1)) / n


def collect(d, key):
    """Per-note (scores, y) for one method key; skip notes where it is missing/NaN."""
    out = []
    for i, e in enumerate(d):
        s = e["methods"].get(key)
        if s is None:
            continue
        s = np.asarray(s, float)
        if np.isnan(s).any():
            continue
        y = labels(e, len(s))
        if 0 < y.sum() < len(y):
            out.append((i, s, y, e["ground_truth"] == "with_CVD"))
    return out


def ap_batch(s, Y):
    """AP (sklearn definition, tie-aware) for fixed scores s and a batch of label rows Y (B x n)."""
    order = np.argsort(-s, kind="stable")
    ss, Ys = s[order], Y[:, order]
    ends = np.r_[np.nonzero(np.diff(ss))[0], len(ss) - 1]   # last index of each tie group
    tp = np.cumsum(Ys, axis=1)[:, ends]
    prec = tp / (ends + 1)
    inc = np.diff(np.c_[np.zeros(len(Y)), tp], axis=1)
    return (inc * prec).sum(1) / Y.sum(1)


def perm_pvalue(items, obs, B, rng):
    """Shuffling scores across units == shuffling labels against fixed scores."""
    null = np.zeros(B)
    for _, s, y, _ in items:
        Y = np.array([rng.permutation(y) for _ in range(B)])
        null += ap_batch(s, Y)
    null /= len(items)
    return (1 + np.sum(null >= obs - 1e-12)) / (1 + B)


def summarise(model, d, key, label, B, rng):
    items = collect(d, key)
    rows = []
    for subset, keep in [("all", lambda p: True), ("CVD+", lambda p: p), ("CVD-", lambda p: not p)]:
        it = [x for x in items if keep(x[3])]
        if not it:
            continue
        ap = np.array([average_precision_score(y, s) for _, s, y, _ in it])
        rnd = np.array([expected_random_ap(len(y), y.sum()) for _, s, y, _ in it])
        prev = np.array([y.mean() for _, s, y, _ in it])
        lead = np.array([average_precision_score(y, -np.arange(len(y))) for _, s, y, _ in it])
        rows.append(dict(model=model, method=label, subset=subset, n_notes=len(it),
                         pr_auc=ap.mean(), random=rnd.mean(), prevalence=prev.mean(),
                         lead=lead.mean(), lift=ap.mean() - rnd.mean(),
                         p_perm=perm_pvalue(it, ap.mean(), B, rng)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", action="append", required=True, help="NAME=PATH")
    ap.add_argument("--budget", type=int, default=128)
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="prauc_baselines.csv")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    rows = []
    for spec in a.pkl:
        name, path = spec.split("=", 1)
        with open(path, "rb") as fh:
            d = pickle.load(fh)
        keys = [(f"{m}_{a.budget}", m) for m in METHODS]
        if "Exact-Shapley" in d[0]["methods"]:
            keys.append(("Exact-Shapley", "Exact Shapley"))
        for key, label in keys:
            rows += summarise(name, d, key, label, a.B, rng)
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
