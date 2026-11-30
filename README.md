# Source Attribution for LLM-Based Medical Diagnosis: analysis code

Analysis code for *Performance and Explainability of LLM-Based Medical Diagnosis: A Source Attribution Study on Clinical Notes*.

**The study:**
- **Task:** zero-shot CVD diagnosis from MIMIC-III discharge summaries with Phi-3.5-mini and MedGemma-27B.
- **Attribution methods:** ContextCite, shapiq, ProxySpex and exact Shapley values, at paragraph and sentence level.
- **Technical evaluation:** estimator fidelity, and counterfactual removal of the top-ranked units against random removal.
- **Clinical evaluation:** agreement of the attributions with the key sentences chosen by two medical specialists on 40 notes, measured by PR-AUC against chance.

The attribution runs themselves (FACILE/SHAPRAG codebase) produce the result pickles. This repo starts from those pickles and computes the paper's baselines, agreement statistics and figures.

No data is included. MIMIC-III requires credentialed access, and the annotation export contains the annotators' names.

## Layout

```
baselines/
  prauc_baselines.py            PR-AUC vs chance (Sec. 4.6 / 5.6)
  topk_vs_random_from_cache.py  top-1 removal vs random removal from stored drops (Sec. 4.5 / 5.5)
  random_removal_control.py     random-removal control with new model calls, any k (GPU / HPC)
annotation_agreement/
  annotator_agreement.py        diagnosis kappa and key-sentence overlap between the two specialists
figures/
  generate_all_figures.py       fidelity and removal figures vs query budget, plus a standalone legend
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Everything runs on a laptop CPU except `random_removal_control.py`, which loads the LLM and needs `torch`, `transformers` and a GPU.

## Input: result pickles

Each pickle (`*_paras.pkl`, `*_sents.pkl`) is a list with one record per note:

| Key | Content |
|---|---|
| `query_index`, `query`, `response` | note id, prompt, model answer ("Yes" / "No" / "Insufficient information") |
| `ground_truth` | ICD-9 label: `with_CVD` / `without_CVD` |
| `gt` | indices of the units containing the specialists' key sentences |
| `methods` | `{"ContextCite_128": array, ..., "Exact-Shapley": array}`, one score per unit |
| `metrics["topk_probability"]` | `{method: {k: drop in log-probability after removing that method's top-k}}` |

Only open pickles you produced yourself: `pickle.load` can execute code.

## Scripts

### `baselines/prauc_baselines.py`: is alignment with clinicians above chance?

- **PR-AUC:** `sklearn.average_precision_score` on the signed attributions, per note, averaged over notes. This matches the paper's 0.58–0.65.
- **Baselines:**
  - **Random:** the exact expected AP of a uniformly random ranking, `E[AP] = (H_n + (R−1)(n−H_n)/(n−1)) / n`.
  - **Prevalence:** R/n.
  - **Lead:** units ranked by their position in the note.
- **Significance:** a one-sided permutation test that shuffles scores within each note. The AP code is vectorised, handles ties, and is checked against sklearn.
- **Splits:** all notes, CVD+ and CVD−.

```bash
python -I baselines/prauc_baselines.py \
  --pkl "MedGemma-27B/para=medgemma_paras.pkl" --pkl "Phi-3.5-mini/para=phi_paras.pkl" \
  --pkl "Phi-3.5-mini/sent=phi_sents.pkl" --budget 128 --B 10000 --out prauc_baselines.csv
```

### `baselines/topk_vs_random_from_cache.py`: do the top-ranked units matter more than random ones?

This script uses only the stored drops, so it needs no model calls.
- **Observed sets:** each method's `topk_probability[k]` is the exact drop for its own top-k set. Pooling all methods and budgets gives the drop for every distinct set that some method picked.
- **Random baseline:** the mean drop over those observed sets. This is conservative: sets nobody ranked on top likely have smaller drops, so the true random drop is probably lower.
- **Ties:** rankings tied across the cut-off are skipped, because the removed set is ambiguous there.
- **Statistics:** a one-sided Wilcoxon signed-rank test over notes. Splits: CVD+/−, correct/wrong answer, and high coverage.
- **Coverage:** only k = 1 has enough coverage (60% MedGemma, 41% Phi). For k ≥ 2, use the next script.

```bash
python -I baselines/topk_vs_random_from_cache.py \
  --pkl "MedGemma-27B=medgemma_paras.pkl" --pkl "Phi-3.5-mini=phi_paras.pkl" --out topk_vs_random.csv
```

### `baselines/random_removal_control.py`: full random-removal control (HPC)

- For each note and k, it measures the log-probability drop and the decision flip for the attributed top-k set and for M random k-sets.
- **Self-check:** before any random draw, it recomputes a few stored drops and stops if they don't match. A different prompt template or scoring setup can't slip through; adjust `--template`, `--answer-scope` and `--normalise` until the check passes.
- It skips k ≥ number of units, because removing everything gives the same result for every ranking.
- It writes a checkpoint after every note.
- It also needs the segmented notes as JSON: `{"<query_index>": ["unit 0", "unit 1", ...]}`.

```bash
python -I baselines/random_removal_control.py --pkl phi_paras.pkl --units phi_paras_units.json \
  --model microsoft/Phi-3.5-mini-instruct --ks 1 2 3 4 5 --M 20 --out phi_paras_random.csv
```

### `annotation_agreement/annotator_agreement.py`: how much do the two specialists agree?

- **Parsing:** reads the Google-Form export. Name variants are mapped to IDs with `--alias`, unnamed rows are assigned with `--assign-row`, and the latest submission wins for duplicates. Names never reach the output.
- **Diagnosis:** Yes = CVD; No / Insufficient information = non-CVD. Reports the 2×2 table, p_o, p_e, Cohen's κ (analytic and bootstrap 95% CI) and PABAK.
- **Key sentences, per note:** Dice, Jaccard, hit (at least one shared sentence) and exact match. Also micro-averaged Dice, Dice with a ±1-sentence tolerance, Dice without sentence 1, and splits by whether the diagnoses agree.
- **Sensitivity check:** where an annotator wrote "−", their opposite-evidence field is used instead.

This is a single-script rewrite of the step-by-step analysis behind the paper's numbers (κ = 0.69, mean Dice 0.28). It applies the same rules, but check its output against those numbers on the real export before citing it.

```bash
python annotation_agreement/annotator_agreement.py --csv form_responses.csv \
  --alias "A1=<regex for annotator 1>" --alias "A2=<regex for annotator 2>" --drop-last 3
```

### `figures/generate_all_figures.py`: fidelity and removal figures

- **Outputs:** NDCG@5 and PR-AUC vs budget, NDCG@k at a fixed budget, R²_util, R²_Δ, LDS, Recall@k, top-k drop, interaction RR@5 and NDCG.
- **Configuration:**
  - Edit `MODEL_PATH`, `DATA_CSV`, `UTILITY_CACHE_BASE_DIR_ROOT` and `FIGURE_BASE` at the top.
  - `PLOT_FAMILIES` sets which methods are plotted; its order is also the legend order.
- **Legend:** single plots have none; one `legend.pdf` is saved for the LaTeX subfigure block. CSVs keep all methods.
- **Warning:** `GT()` currently returns `[0, 1]`, a placeholder from the 2Wiki setup. For the annotated notes, switch to the commented-out `important_paragraphs` variant before using the PR-AUC or RR plots.

## Known issues to resolve before submission

- MedGemma answers "Yes" on 10 of the 20 non-CVD notes in the attribution pickles. This contradicts the accuracy table.
- Fig. 5's PR-AUC looks trapezoidal (≈0.50), while the text reports average precision (0.58–0.65).
- MedGemma's average top-1 drop (≈0.4) comes entirely from its 10 wrong answers. On correct notes it is below 0.01.
- Ties in the attribution scores make the removed top-k set ambiguous. This may affect ProxySpex's curve in Fig. 4.
- The random-removal control for k ≥ 2 still needs `random_removal_control.py` to be run on the HPC.
