"""Train a model that predicts trial termination from protocol design + eligibility-text features.

Usage:
    python src/train.py --data data/trials_raw.csv --out results
"""
import argparse, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from features import build_features, NUMERIC


def main(data, out, seed=42):
    os.makedirs(out, exist_ok=True)
    df = build_features(pd.read_csv(data))
    df = df.dropna(subset=["status"]).reset_index(drop=True)
    y = df["terminated"].values
    idx_tr, idx_te = train_test_split(np.arange(len(df)), test_size=0.2, stratify=y, random_state=seed)

    # Text baseline: TF-IDF on eligibility criteria
    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=5, stop_words="english")
    Xt_tr = tfidf.fit_transform(df.loc[idx_tr, "eligibility_text"].fillna(""))
    Xt_te = tfidf.transform(df.loc[idx_te, "eligibility_text"].fillna(""))
    lr = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xt_tr, y[idx_tr])
    p_text = lr.predict_proba(Xt_te)[:, 1]

    # Structured + extracted features with XGBoost
    Xn = df[NUMERIC]
    pos_w = (1 - y[idx_tr].mean()) / y[idx_tr].mean()
    xgb = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                        colsample_bytree=0.8, scale_pos_weight=pos_w, eval_metric="logloss",
                        random_state=seed).fit(Xn.iloc[idx_tr], y[idx_tr])
    p_xgb = xgb.predict_proba(Xn.iloc[idx_te])[:, 1]

    # Blend: XGBoost + text-model score as a feature (stacked using out-of-sample text probs)
    p_blend = 0.5 * p_xgb + 0.5 * p_text

    results = {}
    plt.figure(figsize=(5.5, 5))
    for name, p in [("TF-IDF + LogReg", p_text), ("XGBoost (design + extracted)", p_xgb), ("Blend", p_blend)]:
        auc, ap = roc_auc_score(y[idx_te], p), average_precision_score(y[idx_te], p)
        results[name] = {"roc_auc": round(auc, 4), "avg_precision": round(ap, 4)}
        fpr, tpr, _ = roc_curve(y[idx_te], p)
        plt.plot(fpr, tpr, label=f"{name} (AUC {auc:.2f})")
    plt.plot([0, 1], [0, 1], "k--", lw=0.8)
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title("Predicting trial termination (held-out test set)")
    plt.legend(fontsize=8); plt.tight_layout(); plt.savefig(f"{out}/roc_curves.png", dpi=150); plt.close()

    imp = pd.Series(xgb.feature_importances_, index=NUMERIC).sort_values()
    plt.figure(figsize=(6, 5)); imp.plot.barh(color="#2a6f97")
    plt.title("XGBoost feature importance"); plt.tight_layout()
    plt.savefig(f"{out}/feature_importance.png", dpi=150); plt.close()

    # Descriptive insight: termination rate vs eligibility complexity
    df["excl_bucket"] = pd.qcut(df["n_exclusion"].rank(method="first"), 5, labels=["Q1 (fewest)", "Q2", "Q3", "Q4", "Q5 (most)"])
    rate = df.groupby("excl_bucket", observed=True)["terminated"].mean() * 100
    plt.figure(figsize=(6, 4)); rate.plot.bar(color="#e07a5f", rot=0)
    plt.ylabel("% terminated"); plt.xlabel("Exclusion-criteria count quintile")
    plt.title("Termination rate by eligibility complexity"); plt.tight_layout()
    plt.savefig(f"{out}/termination_by_exclusions.png", dpi=150); plt.close()

    # Top terms associated with termination from the text model
    terms = np.array(tfidf.get_feature_names_out())
    order = np.argsort(lr.coef_[0])
    results["top_terms_terminated"] = terms[order[-15:]][::-1].tolist()
    results["top_terms_completed"] = terms[order[:15]].tolist()
    results["n_studies"] = int(len(df))
    results["termination_rate_pct"] = round(float(y.mean() * 100), 2)
    results["termination_rate_by_exclusion_quintile_pct"] = rate.round(2).to_dict()
    results["xgb_feature_importance"] = imp.round(4).to_dict()
    json.dump(results, open(f"{out}/metrics.json", "w"), indent=2)
    print(json.dumps({k: results[k] for k in ["n_studies", "termination_rate_pct", "TF-IDF + LogReg", "XGBoost (design + extracted)", "Blend"]}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/trials_raw.csv")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    main(a.data, a.out)
