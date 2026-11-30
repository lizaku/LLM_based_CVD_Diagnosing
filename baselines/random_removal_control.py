"""Random-removal control for the load-bearing test (Sec. 4.5 / 5.5). Needs the LLM -> run on HPC.

For every note and k it measures, with the SAME utility as the stored results,
    Drop_k^rand = v(D) - v(D \\ T),  T = k units drawn uniformly at random (M draws)
    Flip_k^rand = 1[ b(f(D \\ T)) != b(y_hat) ]
and the same two quantities for the attributed top-k (so flips exist for both arms).

SELF-CHECK FIRST: before any random draw, the script recomputes Drop_k for the
Exact-Shapley (paragraphs) / ContextCite_128 (sentences) top-k set and compares it with
`metrics.topk_probability` in the pickle. If the max abs difference is not ~0, your prompt
template / answer scoring differs from the original run - fix the flags, do not report.

Inputs
  --pkl      results pickle (list of dicts with query_index, response, methods, metrics)
  --units    JSON: {"<query_index>": ["unit 0 text", "unit 1 text", ...], ...}
             (the same segmentation used to produce the pickle)
  --model    HF model id or local path (microsoft/Phi-3.5-mini-instruct, google/medgemma-27b-text-it)
Example
  python -I random_removal_control.py --pkl phi_paras.pkl --units phi_paras_units.json \\
      --model microsoft/Phi-3.5-mini-instruct --ks 1 2 3 4 5 --M 20 --out phi_paras_random.csv
"""
import argparse, json, pickle
import numpy as np, pandas as pd, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_TEMPLATE = "CONTEXT:\n{context}\n\n{query}\nANSWER:"


class Scorer:
    def __init__(self, model_id, template, joiner, answer_scope, normalise, max_new_tokens):
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, device_map="auto").eval()
        self.template, self.joiner = template, joiner
        self.answer_scope, self.normalise, self.max_new = answer_scope, normalise, max_new_tokens

    def _prompt_ids(self, units, query):
        text = self.template.format(context=self.joiner.join(units), query=query)
        msgs = [{"role": "user", "content": text}]
        return self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")

    @torch.no_grad()
    def v(self, units, query, answer):
        """log p(answer | units, query) under teacher forcing."""
        p = self._prompt_ids(units, query)
        a = self.tok(answer, add_special_tokens=False, return_tensors="pt").input_ids
        if self.answer_scope == "first_token":
            a = a[:, :1]
        ids = torch.cat([p, a], 1).to(self.model.device)
        logits = self.model(ids).logits[0, p.shape[1] - 1:-1].float()
        lp = torch.log_softmax(logits, -1).gather(1, a[0].to(logits.device)[:, None]).sum().item()
        return lp / a.shape[1] if self.normalise else lp

    @torch.no_grad()
    def generate(self, units, query):
        p = self._prompt_ids(units, query).to(self.model.device)
        out = self.model.generate(p, max_new_tokens=self.max_new, do_sample=False)
        return self.tok.decode(out[0, p.shape[1]:], skip_special_tokens=True)


def b(ans):  # Yes -> CVD; No / Insufficient information -> non-CVD
    return ans.strip().lower().startswith("yes")


def drop_set(units, T):
    return [u for i, u in enumerate(units) if i not in T]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True)
    ap.add_argument("--units", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--ref-method", default=None, help="default: Exact-Shapley if present else ContextCite_128")
    ap.add_argument("--methods", nargs="+", default=["ContextCite_128", "Shapiq_128", "ProxySpex_128"])
    ap.add_argument("--ks", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--M", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--template", default=DEFAULT_TEMPLATE)
    ap.add_argument("--joiner", default="\n\n", help="'\\n\\n' for paragraphs, ' ' for sentences")
    ap.add_argument("--answer-scope", choices=["full", "first_token"], default="full")
    ap.add_argument("--normalise", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=8)
    ap.add_argument("--check-tol", type=float, default=1e-2)
    ap.add_argument("--out", default="random_removal.csv")
    a = ap.parse_args()

    with open(a.pkl, "rb") as fh:
        data = pickle.load(fh)
    with open(a.units) as fh:
        units_by_q = {int(k): v for k, v in json.load(fh).items()}
    sc = Scorer(a.model, a.template, a.joiner.encode().decode("unicode_escape"),
                a.answer_scope, a.normalise, a.max_new_tokens)
    ref = a.ref_method or ("Exact-Shapley" if "Exact-Shapley" in data[0]["methods"] else "ContextCite_128")
    rng = np.random.default_rng(a.seed)

    # 1) self-check against stored top-k drops
    diffs = []
    for e in data[:5]:
        U, q, y = units_by_q[e["query_index"]], e["query"], e["response"]
        vD = sc.v(U, q, y)
        order = np.argsort(-np.asarray(e["methods"][ref], float), kind="stable")
        for k in a.ks:
            if k in e["metrics"]["topk_probability"][ref]:
                d = vD - sc.v(drop_set(U, set(order[:k].tolist())), q, y)
                diffs.append(abs(d - e["metrics"]["topk_probability"][ref][k]))
    print(f"self-check vs stored topk_probability ({ref}): max |diff| = {max(diffs):.4g}")
    if max(diffs) > a.check_tol:
        raise SystemExit("Utility does not reproduce the stored drops - adjust --template/--answer-scope/--normalise.")

    # 2) attributed top-k vs random-k
    rows = []
    for e in data:
        qi, q, y = e["query_index"], e["query"], e["response"]
        U = units_by_q[qi]; n = len(U); vD = sc.v(U, q, y); base = b(y)
        for k in a.ks:
            if k >= n:          # removing all units: identical for every arm, uninformative
                continue
            for m in a.methods:
                s = e["methods"].get(m)
                if s is None or np.isnan(np.asarray(s, float)).any():
                    continue
                T = set(np.argsort(-np.asarray(s, float), kind="stable")[:k].tolist())
                R = drop_set(U, T)
                rows.append(dict(query_index=qi, label=e["ground_truth"], arm=m, k=k, draw=0,
                                 drop=vD - sc.v(R, q, y), flip=int(b(sc.generate(R, q)) != base)))
            for j in range(a.M):
                T = set(rng.choice(n, size=k, replace=False).tolist())
                R = drop_set(U, T)
                rows.append(dict(query_index=qi, label=e["ground_truth"], arm="Random", k=k, draw=j,
                                 drop=vD - sc.v(R, q, y), flip=int(b(sc.generate(R, q)) != base)))
        pd.DataFrame(rows).to_csv(a.out, index=False)   # checkpoint after every note

    df = pd.DataFrame(rows)
    note = df.groupby(["arm", "k", "query_index"])[["drop", "flip"]].mean().reset_index()
    print(note.groupby(["arm", "k"])[["drop", "flip"]].mean().unstack("arm").round(3))
    # paired one-sided Wilcoxon per (method, k): attributed drop > mean random drop, per note
    from scipy.stats import wilcoxon
    rnd = note[note.arm == "Random"].set_index(["k", "query_index"])["drop"]
    for m in a.methods:
        for k in a.ks:
            att = note[(note.arm == m) & (note.k == k)].set_index(["k", "query_index"])["drop"]
            idx = att.index.intersection(rnd.index)
            if len(idx) > 5:
                p = wilcoxon(att[idx], rnd[idx], alternative="greater").pvalue
                print(f"{m:16s} k={k}: attributed {att[idx].mean():.2f} vs random {rnd[idx].mean():.2f}  p={p:.3g}  (n={len(idx)})")


if __name__ == "__main__":
    main()
