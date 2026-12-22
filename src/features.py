"""Feature engineering, including NLP extraction from free-text eligibility criteria."""
import re
import numpy as np
import pandas as pd

LAB_TERMS = r"(?:creatinine|bilirubin|alt\b|ast\b|hemoglobin|platelet|neutrophil|egfr|anc\b|inr)"
PRIOR_TX = r"(?:prior (?:chemo|therapy|treatment|radiation)|previously treated|washout|within \d+ (?:days|weeks|months))"
COMORBID = r"(?:hiv|hepatitis|diabet|cardiac|myocardial|heart failure|renal|hepatic|autoimmune)"


def split_criteria(text):
    """Split eligibility text into (inclusion, exclusion) parts."""
    if not isinstance(text, str):
        return "", ""
    parts = re.split(r"exclusion criteria:?", text, maxsplit=1, flags=re.I)
    inc = re.sub(r"inclusion criteria:?", "", parts[0], flags=re.I)
    exc = parts[1] if len(parts) > 1 else ""
    return inc, exc


def count_items(s):
    return len([l for l in re.split(r"\n|\*|•|-\s", s) if len(l.strip()) > 8])


def parse_age_years(s):
    if not isinstance(s, str):
        return np.nan
    m = re.match(r"(\d+)\s*(year|month|week|day)", s, re.I)
    if not m:
        return np.nan
    n, u = int(m.group(1)), m.group(2).lower()
    return n / {"year": 1, "month": 12, "week": 52, "day": 365}[u]


def build_features(df):
    df = df.copy()
    inc_exc = df["eligibility_text"].apply(split_criteria)
    df["inc_text"] = [a for a, _ in inc_exc]
    df["exc_text"] = [b for _, b in inc_exc]
    df["n_inclusion"] = df["inc_text"].apply(count_items)
    df["n_exclusion"] = df["exc_text"].apply(count_items)
    low = df["eligibility_text"].fillna("").str.lower()
    df["n_lab_thresholds"] = low.str.count(LAB_TERMS)
    df["has_prior_tx_rule"] = low.str.contains(PRIOR_TX).astype(int)
    df["n_comorbid_exclusions"] = df["exc_text"].str.lower().str.count(COMORBID)
    df["elig_length"] = df["eligibility_text"].fillna("").str.len()
    df["min_age_years"] = df["min_age"].apply(parse_age_years)
    df["start_year"] = pd.to_datetime(df["start_date"], errors="coerce").dt.year
    df["log_enrollment"] = np.log1p(pd.to_numeric(df["enrollment"], errors="coerce"))
    df["is_phase3"] = df["phase"].fillna("").str.contains("PHASE3").astype(int)
    df["is_blinded"] = (~df["masking"].fillna("NONE").isin(["NONE"])).astype(int)
    df["is_randomized"] = (df["allocation"] == "RANDOMIZED").astype(int)
    df["is_industry"] = (df["sponsor_class"] == "INDUSTRY").astype(int)
    df["n_conditions"] = df["conditions"].fillna("").apply(lambda s: len([c for c in s.split("|") if c]))
    df["terminated"] = (df["status"] == "TERMINATED").astype(int)
    return df


NUMERIC = ["n_inclusion", "n_exclusion", "n_lab_thresholds", "has_prior_tx_rule",
           "n_comorbid_exclusions", "elig_length", "min_age_years", "start_year",
           "log_enrollment", "is_phase3", "is_blinded", "is_randomized",
           "is_industry", "n_conditions", "n_arms", "n_locations"]
