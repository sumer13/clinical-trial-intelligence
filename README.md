# Clinical Trial Intelligence: Predicting Trial Termination from Protocol Design and Eligibility Text

Phase 2/3 interventional trials from ClinicalTrials.gov, analysed with NLP and gradient boosting.
**Question:** can protocol design choices and the complexity of the eligibility criteria
(free text) predict whether a trial is completed or terminated early?

> Personal portfolio project on public data. Not client work.

## Pipeline
1. `src/fetch_trials.py` pulls records from the official ClinicalTrials.gov API v2 (completed and terminated, Phase 2/3, interventional) and flattens them to CSV.
2. `src/features.py` extracts structured features plus NLP features from the eligibility text: inclusion/exclusion item counts, lab-threshold mentions, prior-treatment rules, comorbidity exclusions, minimum age.
3. `src/train.py` compares (a) TF-IDF + logistic regression on the raw text, (b) XGBoost on design and extracted features, and (c) a blend. It evaluates all on a stratified held-out test set and writes charts and `metrics.json`.

## Reproduce
```bash
pip install -r requirements.txt
python src/fetch_trials.py --max-studies 20000 --out data/trials_raw.csv
python src/train.py --data data/trials_raw.csv --out results
```
Outputs land in `results/`: `metrics.json`, `roc_curves.png`, `feature_importance.png`, `termination_by_exclusions.png`.

## Results
_Paste your real numbers here after running (from `results/metrics.json`)._

| Model | ROC-AUC | Avg. precision |
|---|---|---|
| TF-IDF + LogReg | | |
| XGBoost (design + extracted) | | |
| Blend | | |

Add 2-3 sentences on your actual findings: which features mattered most, and how the termination rate moves with exclusion-criteria count.

## Notes and limitations
- Associations, not causal claims. Termination has many reasons (funding, enrollment, strategy) that the protocol text cannot capture.
- Class imbalance is handled with `scale_pos_weight` and `class_weight`; average precision is reported alongside AUC.
- `tests/make_test_fixture.py` creates a **synthetic** file used only to smoke-test the code. It is not real data and no reported result comes from it.

## Possible extensions
LLM-based structured extraction of eligibility criteria, SHAP explanations, and temporal validation (train on older trials, test on newer ones).
