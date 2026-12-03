"""Three identification strategies behind one interface (ECON 5200 PS4)."""
from __future__ import annotations
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from linearmodels.iv import IV2SLS
from rdrobust import rdrobust

# your estimator for selection on observables
def adjust_effect(df, outcome, treatment, covariates=None):
  """Takes a dataframe, the outcome variable, treatment variable, and covariates if any. Runs OLS of outcome on the treatment and covariates, estimates the average treatment effect."""
  if covariates:
    controls = " + " + " + ".join(covariates)
  else:
    controls = ""
  fit = smf.ols(f"{outcome} ~ {treatment} {controls}", data=df).fit()
  return {"estimate": float(fit.params[treatment]),
          "se": float(fit.bse[treatment]),
          "n": int(fit.nobs)}
# your IV estimator (distance as the instrument)
def iv_effect(df, outcome, treatment, instrument, covariates=None):
  """Runs an IV regression of outcome on covariates and an instrument that shifts treatment without shifting the outcome. Estimates the effect for compliers."""
  if covariates:
    controls = " + " + " + ".join(covariates)
  else:
    controls = ""
  first = smf.ols(f"{treatment} ~ {instrument} {controls}", data=df).fit()
  first_F = first.tvalues[instrument]**2
  fit_2SLS = IV2SLS.from_formula(f"{outcome} ~ 1 {controls} + [{treatment} ~ {instrument}]", data=df).fit()
  return {"estimate": float(fit_2SLS.params[treatment]),
          "se": float(fit_2SLS.std_errors[treatment]),
          "n": int(fit_2SLS.nobs),
          "first_stage_F": float(first_F)}
# your fuzzy RD estimator (the eligibility cutoff)
def rd_effect(df, outcome, treatment, running, cutoff, bandwidth=None):
  """Runs a regression discontinuity of outcome on treatment, with a set cutoff. Estimates the effect of compliers at the cutoff and defaults to rdrobust's chosen bandwidth if none is set."""
  rd_fit = rdrobust(y=df[outcome], x=df[running], c=cutoff, fuzzy=df[treatment], h=bandwidth)
  return {"estimate": float(rd_fit.coef.loc["Conventional", "Coeff"]),
          "se": float(rd_fit.se.loc["Robust", "Std. Err."]),
          "bandwidth": float(rd_fit.bws.loc["h", "left"]),
          "In bandwidth N below cutoff": int(rd_fit.N_h[0]),
          "In bandwidth N above cutoff": int(rd_fit.N_h[1])}

def recovers(result, truth, k=4):
    """True when the estimate is within k standard errors of the truth."""
    return abs(result["estimate"] - truth) <= k * result["se"]

def world_observed(seed, n=5_000, effect=1.2):
    """Take-up depends only on what is observed, so adjustment should work here."""
    r = np.random.default_rng(seed)
    age, rating = r.normal(50, 15, n), r.uniform(0, 100, n)
    took = (0.03 * (age - 50) - 0.02 * (rating - 50) + r.normal(0, 1, n) > 0).astype(int)
    temp = 15 + 0.1 * rating - 0.01 * age + effect * took + r.normal(0, 1, n)
    return pd.DataFrame({"age": age, "rating": rating, "took": took, "temp": temp})

def world_iv(seed: int, n: int = 5_000, effect: float = 0.7,
             demo_shift: float = 2.5) -> pd.DataFrame:
    """The instrument is independent of skill, shifts take-up and stays out of the outcome, so 2SLS should work here."""
    r = np.random.default_rng(seed)
    skill = r.normal(0, 1, n)
    demo = (r.random(n) < 0.5).astype(int)
    pull = -0.2 + 1.2 * skill + r.normal(0, 1, n)
    drip = (pull + demo_shift * demo > 0).astype(int)
    eff = effect + 1.0 * skill
    tonnes = 3 + 0.5 * skill + eff * drip + r.normal(0, 0.5, n)
    return pd.DataFrame({"skill": skill, "demo": demo, "pull": pull, "drip": drip,
                         "effect": eff, "tonnes": tonnes})


def world_rd(seed: int, n: int = 5_000, effect: float = 2.0,
             cutoff: float = 25.0) -> pd.DataFrame:
    """Nothing but eligibility changes at the cutoff, so the fuzzy RD should work here."""
    r = np.random.default_rng(seed)
    motivation = r.normal(0, 1, n)
    prior_earnings = r.uniform(0, 60, n)
    eligible = (prior_earnings < cutoff).astype(int)
    pull = 1.2 + 0.8 * motivation + r.normal(0, 1, n)
    enrolled = (eligible * (pull > 0)).astype(int)
    eff = effect - 0.04 * prior_earnings + 0.5 * motivation
    earnings = (8 + 0.4 * prior_earnings + 1.5 * motivation
                + eff * enrolled + r.normal(0, 1, n))
    return pd.DataFrame({"motivation": motivation, "prior_earnings": prior_earnings,
                         "eligible": eligible, "pull": pull, "enrolled": enrolled,
                         "effect": eff, "earnings": earnings,
                         "below_cutoff": cutoff - prior_earnings})

if __name__ == "__main__":
    ...   # each estimator asserted against its own target, on a world where its assumption holds
    adj_hits = [recovers(adjust_effect(world_observed(s), "temp", "took", ["age", "rating"]), 1.2)
                for s in range(20)]
    assert all(adj_hits), "selection on observables fails where take-up depends only on what is observed"
    print(f"adjustment where its assumption holds: recovers 1.2 on {sum(adj_hits)} of 20 seeds")

    iv_hits = []
    demo_shift = 2.5
    for s in range(20):
        w = world_iv(s, demo_shift=demo_shift)
        comp = (w["pull"] <= 0) & (w["pull"] + demo_shift > 0)
        complier_truth = w.loc[comp, "effect"].mean()
        iv_hits.append(recovers(iv_effect(w, "tonnes", "drip", "demo"), complier_truth))
    assert all(iv_hits), "2SLS fails where the instrument's assumptions hold by construction"
    print(f"2SLS where its assumptions hold: recovers the complier effect on {sum(iv_hits)} of 20 seeds")

    rd_hits = []
    for s in range(20):
        w = world_rd(s)
        near = w["below_cutoff"].abs() < 1
        cutoff_truth = w.loc[near & (w["pull"] > 0), "effect"].mean()
        rd_hits.append(recovers(rd_effect(w, "earnings", "enrolled", "below_cutoff", 0.0), cutoff_truth))
    assert all(rd_hits), "the fuzzy RD fails where only eligibility changes at the cutoff"
    print(f"fuzzy RD where its assumptions hold: recovers the effect at the cutoff on {sum(rd_hits)} of 20 seeds")
