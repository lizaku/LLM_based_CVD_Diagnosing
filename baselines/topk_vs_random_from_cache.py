"""Top-k drop vs a random-removal baseline, using only drops already stored in the pickle.

Every method/budget in `metrics.topk_probability` stores Drop_k = v(D) - v(D \\ T) for its own
top-k set T. Pooling them gives the exact drop for every *distinct* set T that some method
picked. Random removal is the mean drop over ALL C(n,k) sets; we only see a subset
("coverage"). The baseline is therefore estimated as the mean over the observed distinct sets.

Why it is conservative: a set is observed only if some estimator (incl. exact Shapley) ranked
it on top, so unobserved sets are the ones every method considered least important. Their drops
are expected to be lower, so the observed mean over-estimates the random drop and makes the
attributed-vs-random comparison harder to win. We also report the subset of notes with high
coverage, where the estimate is close to exact.

Rankings tied across the top-k cut-off are skipped: the removed set is ambiguous there, and
the same set was seen to carry different stored drops.

Usage: python -I topk_vs_random_from_cache.py --pkl NAME=PATH [...] [--k K] [--out f.csv]
       (without --k, the k with the highest mean coverage per file is used)
"""
import argparse, pickle
from math import comb
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

METHODS = ["ContextCite_128", "Shapiq_128", "ProxySpex_128", "Exact-Shapley"]


def observed_sets(e, k):
    """{frozenset T: drop} from all methods; checks that a set always has the same drop."""
    sets = {}
    tk = e["metrics"]["topk_probability"]
    for m, s in e["methods"].items():
        if m not in tk or k not in tk[m]:
            continue
        s = np.asarray(s, float)
        if np.isnan(s).any():
            continue
        srt = np.sort(s)[::-1]
        if k < len(s) and srt[k - 1] == srt[k]:   # tie across the cut-off: set is ambiguous
            continue
        T = frozenset(np.argsort(-s, kind="stable")[:k].tolist())
        sets.setdefault(T, []).append(tk[m][k])
    spread = max((max(v) - min(v) for v in sets.values()), default=0.0)
    return {T: float(np.mean(v)) for T, v in sets.items()}, spread


def per_note(d, k):
    rows = []
    for e in d:
        n = len(next(iter(e["methods"].values())))
        if k >= n:                      # removing everything: identical for any ranking
            continue
        sets, spread = observed_sets(e, k)
        if not sets:
            continue
        rnd = np.mean(list(sets.values()))
        correct = e["response"].strip().lower().startswith("yes") == (e["ground_truth"] == "with_CVD")
        row = dict(query_index=e["query_index"], label=e["ground_truth"], correct=correct, n=n,
                   coverage=len(sets) / comb(n, k), random=rnd, spread=spread)
        for m in METHODS:
            v = e["metrics"]["topk_probability"].get(m, {}).get(k)
            row[m] = np.nan if v is None else v
        rows.append(row)
    return pd.DataFrame(rows)


def summarise(df, name, k, subset):
    out = []
    for m in METHODS:
        x = df[[m, "random"]].dropna()
        if len(x) < 5:
            continue
        diff = x[m] - x["random"]
        p = wilcoxon(x[m], x["random"], alternative="greater").pvalue if (diff != 0).any() else np.nan
        out.append(dict(model=name, k=k, subset=subset, method=m, n_notes=len(x),
                        coverage=df.loc[x.index, "coverage"].mean(),
                        attributed=x[m].mean(), random=x["random"].mean(),
                        ratio=x[m].mean() / x["random"].mean(),
                        frac_notes_above=(diff > 0).mean(), p_wilcoxon=p))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", action="append", required=True)
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--min-coverage", type=float, default=0.75)
    ap.add_argument("--out", default="topk_vs_random.csv")
    a = ap.parse_args()
    res = []
    for spec in a.pkl:
        name, path = spec.split("=", 1)
        with open(path, "rb") as fh:
            d = pickle.load(fh)
        cov = {k: per_note(d, k)["coverage"].mean() for k in range(1, 6)}
        print(name, "mean coverage by k:", {k: round(c, 2) for k, c in cov.items()})
        k = a.k or max(cov, key=cov.get)
        df = per_note(d, k)
        print(f"  using k={k}; max drop disagreement for identical sets: {df.spread.max():.2e}")
        df.to_csv(a.out.replace(".csv", f"_{name.replace('/', '_')}_k{k}_notes.csv"), index=False)
        res += summarise(df, name, k, "all")
        res += summarise(df[df.label == "with_CVD"], name, k, "CVD+")
        res += summarise(df[df.label == "without_CVD"], name, k, "CVD-")
        res += summarise(df[df.correct], name, k, "correct answer")
        res += summarise(df[~df.correct], name, k, "wrong answer")
        res += summarise(df[df.coverage >= a.min_coverage], name, k, f"cov>={a.min_coverage}")
    out = pd.DataFrame(res)
    out.to_csv(a.out, index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 200):
        print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
