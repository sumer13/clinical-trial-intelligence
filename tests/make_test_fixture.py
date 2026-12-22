"""Generate a SYNTHETIC fixture (NOT real trial data) in the same schema as fetch_trials.py.
Used only to smoke-test the pipeline code when the live API is unreachable.
Never report metrics from this file as results."""
import numpy as np, pandas as pd
rng = np.random.default_rng(0)
n = 1500
exc_n = rng.poisson(8, n)
term = (rng.random(n) < 0.12 + 0.01 * exc_n).astype(int)
def elig(k):
    inc = "Inclusion Criteria:\n" + "\n".join(f"- Adult patient with condition item {i} confirmed" for i in range(5))
    exc = "Exclusion Criteria:\n" + "\n".join(f"- Prior chemotherapy within 4 weeks or creatinine above limit item {i}" for i in range(k))
    return inc + "\n" + exc
df = pd.DataFrame({
    "nct_id": [f"NCTFAKE{i:07d}" for i in range(n)], "title": "synthetic",
    "status": np.where(term, "TERMINATED", "COMPLETED"), "why_stopped": None,
    "start_date": [f"{rng.integers(2005, 2023)}-01" for _ in range(n)],
    "phase": rng.choice(["PHASE2", "PHASE3", "PHASE2|PHASE3"], n),
    "allocation": rng.choice(["RANDOMIZED", "NON_RANDOMIZED"], n),
    "masking": rng.choice(["NONE", "DOUBLE", "QUADRUPLE"], n),
    "enrollment": rng.integers(10, 800, n), "sponsor_class": rng.choice(["INDUSTRY", "OTHER", "NIH"], n),
    "conditions": "Cancer|Diabetes", "n_arms": rng.integers(1, 4, n), "n_locations": rng.integers(1, 60, n),
    "sex": "ALL", "min_age": "18 Years", "eligibility_text": [elig(k) for k in exc_n],
})
df.to_csv("tests/test_fixture.csv", index=False)
print("wrote tests/test_fixture.csv (synthetic)")
