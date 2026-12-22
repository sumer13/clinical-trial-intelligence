"""Download interventional trials from the ClinicalTrials.gov API v2 and flatten to CSV.

Usage:
    python src/fetch_trials.py --max-studies 20000 --out data/trials_raw.csv
"""
import argparse
import time
import requests
import pandas as pd

API = "https://clinicaltrials.gov/api/v2/studies"


def g(d, *path, default=None):
    for p in path:
        if not isinstance(d, dict) or p not in d:
            return default
        d = d[p]
    return d


def flatten(study):
    ps = study.get("protocolSection", {})
    phases = g(ps, "designModule", "phases", default=[]) or []
    return {
        "nct_id": g(ps, "identificationModule", "nctId"),
        "title": g(ps, "identificationModule", "briefTitle"),
        "status": g(ps, "statusModule", "overallStatus"),
        "why_stopped": g(ps, "statusModule", "whyStopped"),
        "start_date": g(ps, "statusModule", "startDateStruct", "date"),
        "phase": "|".join(phases),
        "allocation": g(ps, "designModule", "designInfo", "allocation"),
        "masking": g(ps, "designModule", "designInfo", "maskingInfo", "masking"),
        "enrollment": g(ps, "designModule", "enrollmentInfo", "count"),
        "sponsor_class": g(ps, "sponsorCollaboratorsModule", "leadSponsor", "class"),
        "conditions": "|".join(g(ps, "conditionsModule", "conditions", default=[]) or []),
        "n_arms": len(g(ps, "armsInterventionsModule", "armGroups", default=[]) or []),
        "n_locations": len(g(ps, "contactsLocationsModule", "locations", default=[]) or []),
        "sex": g(ps, "eligibilityModule", "sex"),
        "min_age": g(ps, "eligibilityModule", "minimumAge"),
        "eligibility_text": g(ps, "eligibilityModule", "eligibilityCriteria"),
    }


def fetch(max_studies, phases):
    params = {
        "pageSize": 1000,
        "format": "json",
        "filter.overallStatus": "COMPLETED|TERMINATED",
        "filter.advanced": "AREA[StudyType]INTERVENTIONAL AND ("
        + " OR ".join(f"AREA[Phase]{p}" for p in phases) + ")",
    }
    rows, token = [], None
    while len(rows) < max_studies:
        if token:
            params["pageToken"] = token
        r = requests.get(API, params=params, timeout=60)
        r.raise_for_status()
        data = r.json()
        rows += [flatten(s) for s in data.get("studies", [])]
        print(f"fetched {len(rows)} studies")
        token = data.get("nextPageToken")
        if not token:
            break
        time.sleep(0.3)
    return pd.DataFrame(rows[:max_studies])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-studies", type=int, default=20000)
    ap.add_argument("--phases", nargs="+", default=["PHASE2", "PHASE3"])
    ap.add_argument("--out", default="data/trials_raw.csv")
    a = ap.parse_args()
    df = fetch(a.max_studies, a.phases)
    df.to_csv(a.out, index=False)
    print(f"saved {len(df)} rows -> {a.out}")
