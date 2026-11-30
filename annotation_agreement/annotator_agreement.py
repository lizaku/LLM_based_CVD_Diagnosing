"""Inter-annotator agreement on the 40-note CVD annotation (Dataset B): diagnosis and key sentences.

Re-implementation, as one script, of the agreement analysis done interactively for the paper
(Cohen's kappa 0.69 on diagnosis; mean Dice 0.28 on key sentences). Steps:

  0. Parse the Google-Form export (wide: timestamp, name, patient id, then 3 columns per
     patient: diagnosis / key sentences / opposite-evidence sentences) into long format.
     Map free-text names to annotator IDs with --alias; drop or assign unnamed rows;
     keep the LATEST submission when an annotator answered the same note twice.
  1. Diagnosis agreement: Yes = CVD; No / Insufficient information = non-CVD.
     2x2 table, p_o, p_e, Cohen's kappa, analytic 95% CI, bootstrap 95% CI, PABAK.
  2. Key-sentence agreement per note (notes where both listed sentences; "-" = none):
     Dice, Jaccard, hit (>=1 shared sentence), exact match; micro-averaged Dice;
     Dice with +-1 tolerance; Dice without sentence 1; split by diagnosis agreement.
  3. Sensitivity: where an annotator wrote "-" but filled the opposite-evidence field,
     use that field as their key sentences.

Annotator names never leave this script: outputs use the IDs given in --alias.

Usage
  python annotator_agreement.py --csv form_responses.csv \
      --alias "A1=surname1|firstname1" --alias "A2=surname2" \
      [--drop-last 3] [--assign-row 12=A1 --assign-row 40=A1] [--out agreement_per_note.csv]
"""
import argparse, re
import numpy as np, pandas as pd


# ---------- 0. parsing -----------------------------------------------------------
def parse_sentences(x):
    """'1, 5,7' -> {1,5,7};  '-' -> set() (explicit 'none');  NaN -> None (not answered)."""
    if pd.isna(x):
        return None
    s = str(x).strip()
    if s in {"-", "–", "—", ""}:
        return set()
    return {int(n) for n in re.findall(r"\d+", s)}


def is_cvd(dx):
    return str(dx).strip().lower().startswith("yes")


def to_long(df, aliases, assign_rows):
    rows = []
    for idx, r in df.iterrows():
        if pd.isna(r.iloc[2]):
            continue
        p = int(r.iloc[2])
        base = 3 + 3 * (p - 1)
        name = str(r.iloc[1]).lower() if pd.notna(r.iloc[1]) else ""
        ann = assign_rows.get(idx)
        if ann is None:
            ann = next((a for a, pat in aliases.items() if name and re.search(pat, name)), None)
        if ann is None:
            print(f"[skip] row {idx}: annotator not matched (use --alias / --assign-row)")
            continue
        rows.append(dict(row=idx, ts=pd.to_datetime(r.iloc[0], dayfirst=True, errors="coerce"),
                         annotator=ann, note=p, dx=r.iloc[base],
                         key=parse_sentences(r.iloc[base + 1]), neg=parse_sentences(r.iloc[base + 2])))
    L = pd.DataFrame(rows)
    dups = L[L.duplicated(["annotator", "note"], keep=False)]
    if len(dups):
        print(f"[dedup] keeping latest of duplicate submissions: {sorted(set(zip(dups.annotator, dups.note)))}")
    return L.sort_values(["ts", "row"]).drop_duplicates(["annotator", "note"], keep="last")


# ---------- 1. diagnosis ---------------------------------------------------------
def kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = np.mean(a == b)
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return po, pe, (po - pe) / (1 - pe) if pe < 1 else np.nan


def diagnosis_agreement(A, B, n_boot, rng):
    po, pe, k = kappa(A, B)
    n = len(A)
    se = np.sqrt(po * (1 - po) / (n * (1 - pe) ** 2))
    boots = [kappa(A[i], B[i])[2] for i in (rng.integers(0, n, n) for _ in range(n_boot))]
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    tab = pd.crosstab(pd.Series(A, name="A1 CVD"), pd.Series(B, name="A2 CVD"), margins=True)
    print("\n== Diagnosis agreement ==\n", tab, sep="")
    print(f"p_o={po:.3f}  p_e={pe:.3f}  kappa={k:.4f}  analytic CI=[{k-1.96*se:.2f}, {k+1.96*se:.2f}]"
          f"  bootstrap CI=[{lo:.2f}, {hi:.2f}]  PABAK={2*po-1:.2f}")


# ---------- 2. key sentences -----------------------------------------------------
def overlap(A, B, tol=0):
    if tol == 0:
        i = len(A & B)
        return dict(dice=2 * i / (len(A) + len(B)), jaccard=i / len(A | B), hit=int(i > 0),
                    exact=int(A == B), inter=i)
    ma = sum(any(abs(a - b) <= tol for b in B) for a in A)
    mb = sum(any(abs(a - b) <= tol for a in A) for b in B)
    return dict(dice=(ma + mb) / (len(A) + len(B)), hit=int(ma > 0))


def sentence_agreement(W, label):
    ok = W[W.k1.map(bool) & W.k2.map(bool)]
    rows = []
    for p, r in ok.iterrows():
        o = overlap(r.k1, r.k2)
        rows.append(dict(note=p, group=r.group, **o, n1=len(r.k1), n2=len(r.k2),
                         dice_tol1=overlap(r.k1, r.k2, 1)["dice"], hit_tol1=overlap(r.k1, r.k2, 1)["hit"],
                         dice_no1=(overlap(r.k1 - {1}, r.k2 - {1})["dice"] if (r.k1 - {1}) and (r.k2 - {1}) else 0.0),
                         hit_no1=int(bool((r.k1 & r.k2) - {1}))))
    D = pd.DataFrame(rows)
    print(f"\n== Key-sentence agreement ({label}) ==  evaluable notes: {len(D)}")
    print(f"mean Dice {D.dice.mean():.2f} | micro Dice {2*D.inter.sum()/(D.n1.sum()+D.n2.sum()):.2f} "
          f"| mean Jaccard {D.jaccard.mean():.2f} | share>=1 {D.hit.mean():.0%} | exact {D.exact.sum()}/{len(D)}")
    print(f"+-1 tolerance: Dice {D.dice_tol1.mean():.2f}, hit {D.hit_tol1.mean():.0%} | "
          f"without sentence 1: Dice {D.dice_no1.mean():.2f}, hit {D.hit_no1.mean():.0%}")
    print(D.groupby("group").agg(notes=("dice", "size"), mean_dice=("dice", "mean"), share_hit=("hit", "mean")).round(2))
    return D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--alias", action="append", required=True,
                    help="ID=regex on the lower-cased name field, e.g. A1=smith|john. Exactly two IDs.")
    ap.add_argument("--assign-row", action="append", default=[], help="ROW=ID for unnamed rows")
    ap.add_argument("--drop-last", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="agreement_per_note.csv")
    a = ap.parse_args()

    aliases = dict(s.split("=", 1) for s in a.alias)
    assert len(aliases) == 2, "give exactly two annotators"
    ids = list(aliases)
    assign = {int(k): v for k, v in (s.split("=", 1) for s in a.assign_row)}
    df = pd.read_csv(a.csv)
    if a.drop_last:
        df = df.iloc[:-a.drop_last]
    L = to_long(df, aliases, assign)

    W = L.pivot(index="note", columns="annotator")
    W = W[[c for c in W.columns if c[1] in ids]].dropna(subset=[("dx", ids[0]), ("dx", ids[1])])
    c1, c2 = W[("dx", ids[0])].map(is_cvd).values, W[("dx", ids[1])].map(is_cvd).values
    print(f"notes with both annotators: {len(W)}")
    diagnosis_agreement(c1, c2, a.n_boot, np.random.default_rng(a.seed))
    if (c1 != c2).any():
        print("disagreements (note: A1, A2):", [(int(p), bool(x), bool(y)) for p, x, y in zip(W.index, c1, c2) if x != y])

    S = pd.DataFrame(index=W.index)
    S["k1"], S["k2"] = W[("key", ids[0])], W[("key", ids[1])]
    S["n1"], S["n2"] = W[("neg", ids[0])], W[("neg", ids[1])]
    S["group"] = np.where(c1 & c2, "both CVD", np.where(~c1 & ~c2, "both non-CVD", "disagree"))
    S[["k1", "k2"]] = S[["k1", "k2"]].apply(lambda col: col.map(lambda x: x if isinstance(x, set) else set()))
    D = sentence_agreement(S, "as annotated")

    # 3. sensitivity: '-' key sentences replaced by the opposite-evidence field
    T = S.copy()
    for k, n in [("k1", "n1"), ("k2", "n2")]:
        T[k] = [kk if kk else (nn if isinstance(nn, set) else set()) for kk, nn in zip(T[k], T[n])]
    sentence_agreement(T, "sensitivity: '-' replaced by opposite-evidence field")

    out = S.join(D.set_index("note")[["dice", "jaccard", "hit", "dice_tol1"]])
    fmt = lambda s: ",".join(map(str, sorted(s))) if isinstance(s, set) and s else "-"
    for c in ["k1", "k2", "n1", "n2"]:
        out[c] = out[c].map(fmt)
    out.insert(0, f"dx_{ids[1]}", W[("dx", ids[1])])
    out.insert(0, f"dx_{ids[0]}", W[("dx", ids[0])])
    out.rename(columns={"k1": f"key_{ids[0]}", "k2": f"key_{ids[1]}",
                        "n1": f"opposite_{ids[0]}", "n2": f"opposite_{ids[1]}"}).to_csv(a.out)
    print(f"\nper-note table -> {a.out}")


if __name__ == "__main__":
    main()
