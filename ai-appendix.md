*Model and date:* Claude Opus 5 12/2/26

*Version 1 prompt:* [Prep] Act as an applied economist who has been asked to referee an
impact evaluation for a foundation board.

[Request] I have three identification strategies on the same question:
covariate adjustment, IV using distance to office, and RD on an
eligibility cutoff. Write Python that runs a specification curve --
every reasonable combination of covariate set, bandwidth, and sample
restriction -- and plots the resulting estimates ordered by magnitude
with their confidence intervals, annotated by which choices produced
each one.

[Iterate] numpy, pandas, statsmodels, matplotlib. Reuse my data frame
and my estimator functions from src/identification.py.

[Mechanism Check] Explain what a specification curve can establish and
what it cannot -- in particular why a curve that is mostly positive is
not evidence that the effect is positive.

[Evaluate] Looking at my curve, which single analytical choice moves
the estimate most? That is the assumption my report has to defend.

*Reply:* No src/identification.py in the session and nothing in uploads, so I've written the script against a documented adapter layer: it calls your estimators if it can import them, and falls back to reference implementations (plus a simulated frame) so you can verify the plotting and diagnostics before swapping your own in. The three places to edit are flagged at the top.

Network is off in this session and statsmodels isn't installed, so I can't run your estimator paths as written. I stubbed a numpy OLS/2SLS/WLS shim to exercise the grid, plotting and diagnostic code end to end — that's the part most likely to have bugs and it's independent of statsmodels semantics.

One fix: in the pooled table, bandwidth was mechanically collinear with method (the n/a level is OLS+IV), which makes its spread meaningless. Patching it out of the pooled view.

What the script does

96 specifications on the demo data: 3 strategies × 4 covariate sets × 4 sample restrictions, with bandwidth added for RD. Output is the two-panel figure (estimates ordered by magnitude, CIs, specification matrix underneath), a CSV of every fit, and the influence tables.

The adapter is the part to look at first. _coerce accepts a Fit, a dict, a (coef, se, n) tuple, or a raw statsmodels results object, so whatever your fit_ols / fit_iv / fit_rd return should pass through without you rewriting them. It calls them as fn(df, covariates=[...], bandwidth=bw); if your signatures differ, change the call in run_curve rather than the functions. Failed fits are kept as rows with an error string instead of being dropped silently — a curve that quietly excludes the narrowest bandwidths is a different curve.

Mechanism check

A specification curve establishes a descriptive fact: the joint distribution of estimates that a defined set of analytical choices generates on this sample. That is useful for two things — showing that a headline result isn't an artifact of one arbitrary cell, and localising which choices the result is sensitive to. It is a sensitivity display, not a test.

Why a mostly-positive curve isn't evidence that the effect is positive:

The specifications aren't independent observations. They are the same data refit. Two specs differing by one covariate are nearly the same estimate; the sampling error is shared almost entirely. So "87 of 96 estimates were positive" is not 96 pieces of evidence, it is closer to one piece of evidence reported 96 times. The share positive is driven by the correlation structure of the grid, not by the strength of the signal.

The grid is a choice, and the share inherits it. If you specify four covariate sets that are nested and one bandwidth rule, your curve mostly varies along dimensions that don't matter and barely along the one that does. Adding three more covariate sets to an already-robust strategy raises the share positive without adding information. Counting sign is counting your own grid design.

Confounded specs count equally with credible ones. The curve has no view about which cells are identified. An OLS cell that is biased by selection into treatment contributes a positive estimate exactly as much as an RD cell that is not. If the bias has a consistent sign — and selection usually does — the curve will be consistently positive precisely because it's consistently biased. In the demo data, OLS sits far above RD for exactly that reason: the confound drives both take-up and outcome.

Sign isn't the estimand anyway. For a foundation board, an effect that's positive but a fifth the size of the headline number is a different funding decision. A curve that establishes "mostly positive" while spanning 0.04 to 0.82 has not established anything a board can act on.

The thing that does bear on the null is randomization inference over the whole curve: permute treatment, recompute the full grid, and ask how often the null curve's median is as extreme as yours (Simonsohn, Simmons and Nelson's test). sharp_null_test implements it. Note it tests the sharp null of no effect for anyone, which is stronger than no average effect, and it is slow — 200 draws is 19,200 fits.

Which choice moves the estimate most

I can't tell you this for your curve. The script never saw your frame or your estimators, so the numbers printed in this session come from simulated data designed to have a confound, and they'd be misleading to reason from as if they were yours. Run it and read choice_influence().

How to read it. spread_of_medians is the range of median estimates across a dimension's levels. ratio_to_SE scales that by the typical sampling SE, which is the number that matters: above 1 means the choice moves the point estimate further than sampling noise does, so a CI around any one cell understates your real uncertainty. Below 1 means the dimension is noise and doesn't need defending.

Two structural points about what to defend. First, read within_method_influence alongside the pooled table. The three strategies estimate different things — RD gives a local effect at the cutoff, IV gives a LATE for those whose take-up responds to distance, covariate adjustment gives a conditional-on-observables ATE — so if method dominates the pooled table, that may be the estimands differing rather than one strategy being wrong, and the report's job is to say which estimand the board is being asked about. Second, if the top dimension is bandwidth, the defence is an MSE-optimal bandwidth with bias correction rather than a menu; if it's the covariate set, the defence is why the added controls aren't themselves post-treatment; if it's the sample restriction, the defence is that the restriction isn't selecting on the outcome.

One caveat on the IV column: first_stage_F is recorded per spec, and if any restriction pushes it below roughly 10 those cells belong in a footnote, not the curve, since a weak-instrument estimate's CI is not valid at face value.

"""
spec_curve.py -- specification curve over identification strategy x covariate
set x bandwidth x sample restriction.

EDIT THESE THREE THINGS:
  1. ADAPTER section: point it at your frame and your estimator functions.
  2. GRID section: your covariate sets, bandwidths, sample restrictions.
  3. COLS: your column names.

Everything else runs unmodified. If the import of src.identification fails, the
script falls back to reference estimators and a simulated frame so you can check
the plot and the diagnostics end to end first.
"""

from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass, field
from typing import Callable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from matplotlib.gridspec import GridSpec
from statsmodels.sandbox.regression.gmm import IV2SLS

warnings.filterwarnings("ignore", category=FutureWarning)

# --------------------------------------------------------------------------- #
# COLS
# --------------------------------------------------------------------------- #
COLS = dict(
    outcome="y",
    treatment="treat",
    instrument="dist_office",   # IV: distance to office
    running="score",            # RD: eligibility index
    cutoff=0.0,                 # RD: threshold on `running`
    cluster=None,               # e.g. "county_id"; None = heteroskedasticity-robust
)

# --------------------------------------------------------------------------- #
# ADAPTER -- your estimators, coerced to a common return shape
# --------------------------------------------------------------------------- #

@dataclass
class Fit:
    coef: float
    se: float
    n: int
    diag: dict = field(default_factory=dict)   # first-stage F, eff. obs, etc.

    @property
    def ci(self) -> tuple[float, float]:
        return self.coef - 1.96 * self.se, self.coef + 1.96 * self.se


def _coerce(obj, treatment: str) -> Fit:
    """Accept a Fit, a dict, a (coef, se, n) tuple, or a statsmodels results
    object. This is the only place that knows about your return types."""
    if isinstance(obj, Fit):
        return obj
    if isinstance(obj, dict):
        return Fit(
            coef=float(obj.get("coef", obj.get("beta", obj.get("estimate")))),
            se=float(obj.get("se", obj.get("std_err", obj.get("stderr")))),
            n=int(obj.get("n", obj.get("nobs", 0))),
            diag={k: v for k, v in obj.items()
                  if k not in {"coef", "beta", "estimate", "se", "std_err",
                               "stderr", "n", "nobs"}},
        )
    if isinstance(obj, (tuple, list)) and len(obj) >= 2:
        return Fit(float(obj[0]), float(obj[1]),
                   int(obj[2]) if len(obj) > 2 else 0)
    if hasattr(obj, "params") and hasattr(obj, "bse"):          # statsmodels
        key = treatment if treatment in obj.params.index else obj.params.index[-1]
        return Fit(float(obj.params[key]), float(obj.bse[key]), int(obj.nobs))
    raise TypeError(f"cannot coerce estimator return of type {type(obj)}")


def _cov_kwargs(df: pd.DataFrame):
    c = COLS["cluster"]
    if c and c in df:
        return dict(cov_type="cluster", cov_kwds={"groups": df[c]})
    return dict(cov_type="HC1")


# ---- reference implementations (used only if your module isn't importable) --

def _ref_ols(df, covariates, **_):
    y, d = COLS["outcome"], COLS["treatment"]
    X = sm.add_constant(df[[d] + list(covariates)], has_constant="add")
    res = sm.OLS(df[y], X).fit(**_cov_kwargs(df))
    return Fit(res.params[d], res.bse[d], int(res.nobs))


def _ref_iv(df, covariates, **_):
    y, d, z = COLS["outcome"], COLS["treatment"], COLS["instrument"]
    exog = sm.add_constant(df[list(covariates)], has_constant="add")
    X = pd.concat([exog, df[[d]]], axis=1)
    Z = pd.concat([exog, df[[z]]], axis=1)
    res = IV2SLS(df[y], X, Z).fit()
    fs = sm.OLS(df[d], Z).fit(**_cov_kwargs(df))
    f = float(fs.tvalues[z] ** 2)
    return Fit(res.params[d], res.bse[d], int(res.nobs), {"first_stage_F": f})


def _ref_rd(df, covariates, bandwidth, **_):
    y, r, c = COLS["outcome"], COLS["running"], COLS["cutoff"]
    w = df.loc[(df[r] - c).abs() <= bandwidth].copy()
    if len(w) < 30:
        raise ValueError("too few effective observations")
    w["_c"] = w[r] - c
    w["_right"] = (w["_c"] >= 0).astype(float)
    w["_int"] = w["_c"] * w["_right"]
    tri = 1 - (w["_c"].abs() / bandwidth)
    X = sm.add_constant(w[["_right", "_c", "_int"] + list(covariates)],
                        has_constant="add")
    res = sm.WLS(w[y], X, weights=tri).fit(**_cov_kwargs(w))
    return Fit(res.params["_right"], res.bse["_right"], int(res.nobs),
               {"eff_n": int(res.nobs)})


try:
    from src.identification import df as user_df                    # noqa: F401
    from src.identification import fit_iv, fit_ols, fit_rd          # noqa: F401
    ESTIMATORS = {"OLS": fit_ols, "IV": fit_iv, "RD": fit_rd}
    DF = user_df.copy()
    _SOURCE = "src.identification"
except Exception:                                                   # noqa: BLE001
    ESTIMATORS = {"OLS": _ref_ols, "IV": _ref_iv, "RD": _ref_rd}
    DF = None
    _SOURCE = "reference estimators (src.identification not importable)"


# --------------------------------------------------------------------------- #
# GRID
# --------------------------------------------------------------------------- #
COVARIATE_SETS: dict[str, Sequence[str]] = {
    "none": [],
    "demographics": ["age", "female"],
    "demographics+baseline": ["age", "female", "y_pre"],
    "full": ["age", "female", "y_pre", "urban", "income"],
}

BANDWIDTHS: dict[str, float] = {              # RD only; ignored by OLS/IV
    "0.5x": 0.5, "1x": 1.0, "1.5x": 1.5, "2x": 2.0,
}

SAMPLE_RESTRICTIONS: dict[str, Callable[[pd.DataFrame], pd.DataFrame]] = {
    "all": lambda d: d,
    "drop_outliers": lambda d: d[
        (d[COLS["outcome"]] - d[COLS["outcome"]].mean()).abs()
        <= 3 * d[COLS["outcome"]].std()
    ],
    "urban_only": lambda d: d[d["urban"] == 1] if "urban" in d else d,
    "complete_cases": lambda d: d.dropna(),
}


# --------------------------------------------------------------------------- #
# RUN
# --------------------------------------------------------------------------- #

def run_curve(df: pd.DataFrame, methods=("OLS", "IV", "RD")) -> pd.DataFrame:
    rows = []
    for method, (cov_name, covs), (rs_name, rs_fn) in itertools.product(
        methods, COVARIATE_SETS.items(), SAMPLE_RESTRICTIONS.items()
    ):
        bws = BANDWIDTHS.items() if method == "RD" else [("n/a", None)]
        for bw_name, bw in bws:
            sub = rs_fn(df)
            missing = [c for c in covs if c not in sub.columns]
            if missing:
                continue
            try:
                fit = _coerce(
                    ESTIMATORS[method](sub, covariates=list(covs), bandwidth=bw),
                    COLS["treatment"],
                )
            except Exception as exc:                                # noqa: BLE001
                rows.append(dict(method=method, covariates=cov_name,
                                 bandwidth=bw_name, restriction=rs_name,
                                 coef=np.nan, se=np.nan, n=len(sub),
                                 error=str(exc)[:80]))
                continue
            lo, hi = fit.ci
            rows.append(dict(
                method=method, covariates=cov_name, bandwidth=bw_name,
                restriction=rs_name, coef=fit.coef, se=fit.se, ci_lo=lo,
                ci_hi=hi, n=fit.n, sig=bool(lo > 0 or hi < 0),
                first_stage_F=fit.diag.get("first_stage_F", np.nan), error="",
            ))
    out = pd.DataFrame(rows).sort_values("coef", na_position="last")
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# PLOT
# --------------------------------------------------------------------------- #
DIMS = ["method", "covariates", "bandwidth", "restriction"]


def plot_curve(curve: pd.DataFrame, path="spec_curve.png", title=None):
    c = curve.dropna(subset=["coef"]).reset_index(drop=True)
    x = np.arange(len(c))

    levels = [(d, lv) for d in DIMS for lv in sorted(c[d].unique())]
    fig = plt.figure(figsize=(max(9, len(c) * 0.16), 9))
    gs = GridSpec(2, 1, height_ratios=[2.0, max(1.2, len(levels) * 0.11)],
                  hspace=0.05)

    ax = fig.add_subplot(gs[0])
    colors = np.where(c["sig"], "#1b4965", "#9fb3c8")
    ax.vlines(x, c["ci_lo"], c["ci_hi"], color=colors, lw=1.0, alpha=0.85)
    ax.scatter(x, c["coef"], s=12, c=colors, zorder=3)
    ax.axhline(0, color="black", lw=0.8)
    ax.axhline(c["coef"].median(), color="#c1121f", lw=0.9, ls="--",
               label=f"median = {c['coef'].median():.3f}")
    ax.set_xlim(-1, len(c))
    ax.set_xticks([])
    ax.set_ylabel("Estimated effect")
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    ax.set_title(title or f"Specification curve ({len(c)} specifications)",
                 loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    axd = fig.add_subplot(gs[1], sharex=ax)
    for i, (dim, lv) in enumerate(levels):
        hit = c[dim].values == lv
        axd.scatter(x[hit], np.full(hit.sum(), i), s=8, c="#1b4965")
        axd.scatter(x[~hit], np.full((~hit).sum(), i), s=2, c="#e4e7eb")
    axd.set_yticks(range(len(levels)))
    axd.set_yticklabels([f"{d}: {lv}" for d, lv in levels], fontsize=8)
    axd.invert_yaxis()
    axd.set_xlabel("Specifications, ordered by estimate")
    for s in ("top", "right", "left"):
        axd.spines[s].set_visible(False)
    bounds = np.cumsum([len(sorted(c[d].unique())) for d in DIMS])[:-1] - 0.5
    for b in bounds:
        axd.axhline(b, color="black", lw=0.6)

    fig.savefig(path, dpi=160, bbox_inches="tight")
    return fig


# --------------------------------------------------------------------------- #
# WHICH CHOICE MOVES THE ESTIMATE MOST
# --------------------------------------------------------------------------- #

def choice_influence(curve: pd.DataFrame) -> pd.DataFrame:
    """For each analytical dimension: the spread in estimates it induces, scaled
    by the typical sampling SE. ratio > 1 means the choice moves the point
    estimate further than sampling noise does -- that is the assumption the
    report has to defend."""
    c = curve.dropna(subset=["coef"])
    med_se = c["se"].median()
    pooled = c["method"].nunique() > 1
    rows = []
    for dim in DIMS:
        # Bandwidth exists only for RD, so across pooled methods its levels are
        # collinear with `method` and its "spread" is really a method effect.
        if dim == "bandwidth" and pooled:
            continue
        by = c.groupby(dim)["coef"]
        if by.ngroups < 2:
            continue
        rng = by.median().max() - by.median().min()
        rows.append(dict(
            dimension=dim,
            n_levels=by.ngroups,
            spread_of_medians=rng,
            ratio_to_SE=rng / med_se if med_se else np.nan,
            lowest_level=by.median().idxmin(),
            highest_level=by.median().idxmax(),
            within_level_sd=by.std().mean(),
        ))
    return (pd.DataFrame(rows)
            .sort_values("spread_of_medians", ascending=False)
            .reset_index(drop=True))


def within_method_influence(curve: pd.DataFrame) -> pd.DataFrame:
    """Same question asked inside each identification strategy, since the three
    strategies target different estimands and shouldn't be pooled."""
    out = []
    for m, g in curve.dropna(subset=["coef"]).groupby("method"):
        t = choice_influence(g)
        t.insert(0, "method", m)
        out.append(t[t["dimension"] != "method"])
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def sharp_null_test(df: pd.DataFrame, curve: pd.DataFrame, n_draws=200,
                    seed=0) -> dict:
    """Randomization inference on the curve as a whole. Permutes treatment,
    recomputes the full curve, and asks how often the null curve's median
    estimate is as extreme as the observed one. This -- not the share of
    positive specifications -- is the test of whether the curve as a body is
    inconsistent with no effect. Slow: n_draws x |grid| fits."""
    rng = np.random.default_rng(seed)
    obs = curve["coef"].median()
    nulls = []
    for _ in range(n_draws):
        d = df.copy()
        d[COLS["treatment"]] = rng.permutation(d[COLS["treatment"]].values)
        nulls.append(run_curve(d)["coef"].median())
    nulls = np.array(nulls)
    return dict(observed_median=obs,
                null_median=float(np.nanmedian(nulls)),
                p_two_sided=float(np.mean(np.abs(nulls) >= abs(obs))),
                n_draws=n_draws)


# --------------------------------------------------------------------------- #
def _simulate(n=4000, seed=7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.normal(40, 12, n)
    female = rng.binomial(1, 0.5, n)
    urban = rng.binomial(1, 0.6, n)
    income = rng.lognormal(10, 0.5, n)
    conf = rng.normal(0, 1, n)                      # drives take-up and outcome
    y_pre = 0.5 * conf + rng.normal(0, 1, n)
    score = 0.8 * conf + rng.normal(0, 1, n)        # eligibility index
    dist = rng.exponential(5, n)                    # instrument
    p = 1 / (1 + np.exp(-(0.9 * (score >= 0) + 0.5 * conf - 0.08 * dist)))
    treat = rng.binomial(1, p)
    y = 0.30 * treat + 0.8 * conf + 0.02 * age + 0.1 * urban + rng.normal(0, 1, n)
    return pd.DataFrame(dict(y=y, treat=treat, score=score, dist_office=dist,
                             age=age, female=female, urban=urban,
                             income=income, y_pre=y_pre))


if __name__ == "__main__":
    df = DF if DF is not None else _simulate()
    print(f"estimators: {_SOURCE}   |   n = {len(df)}")
    curve = run_curve(df)
    curve.to_csv("spec_curve.csv", index=False)
    ok = curve.dropna(subset=["coef"])
    print(f"\n{len(ok)} specifications ran, {curve['coef'].isna().sum()} failed")
    print(f"median {ok['coef'].median():.3f}   "
          f"range [{ok['coef'].min():.3f}, {ok['coef'].max():.3f}]   "
          f"share sig {ok['sig'].mean():.0%}")
    print("\n--- influence of each analytical choice ---")
    print(choice_influence(curve).to_string(index=False))
    print("\n--- within identification strategy ---")
    print(within_method_influence(curve).to_string(index=False))
    plot_curve(curve)
    print("\nwrote spec_curve.png, spec_curve.csv")

*Version 2 prompt:* [Prep] Act as an applied economist refereeing an impact evaluation of
a job-placement programme's effect on earnings, for a foundation board.

[Request] I have three identification strategies on the same question:
covariate adjustment, IV using distance to office, and a fuzzy RD on
an eligibility cutoff (eligible below $25k of prior earnings). Write
Python for a Colab notebook cell that runs a specification curve over
the choices below and plots the estimates ordered by magnitude with
95% confidence intervals, annotated by which choices produced each.

Data: the data frame workers, already in memory, earnings in
$1,000s. Use only these columns: earnings (outcome), enrolled
(treatment, 0/1), office_distance (instrument), earnings_below_cutoff
(running variable, = 25 - prior_earnings, cutoff 0), and the
covariates prior_earnings, has_diploma, prior_months_unemployed.

Estimators, imported as from src import identification as ident:
  ident.adjust_effect(df, outcome, treatment, covariates=None)
  ident.iv_effect(df, outcome, treatment, instrument, covariates=None)
  ident.rd_effect(df, outcome, treatment, running, cutoff,
                  bandwidth=None)
The first two return "estimate", "se" and "n" (iv_effect also
"first_stage_F"). rd_effect returns "estimate", "se", "bandwidth",
"In bandwidth N below cutoff" and "In bandwidth N above cutoff"; use
the sum of those two counts as its n. With earnings_below_cutoff,
"below cutoff" is the ineligible side. rd_effect takes no covariates,
and with bandwidth=None it chooses the bandwidth itself.

Choices, by design (never cross a design with a choice it ignores):
  - Covariate sets, adjustment and IV: {prior_earnings},
    {prior_earnings, has_diploma}, {prior_earnings,
    prior_months_unemployed}, all three.
  - Bandwidths, RD: 0.5, 0.75, 1, 1.5 and 2 times the bandwidth
    rd_effect chooses on the full sample.
  - Samples: all workers; eligible only (adjustment and IV, not RD).

[Iterate] numpy, pandas, matplotlib, statsmodels, linearmodels,
rdrobust. Call my functions; don't re-implement them, and raise an
error rather than falling back to simulated data. Intervals are
estimate +/- 1.96 x se; label RD's as approximate, since rdrobust's
robust interval is centred on the bias-corrected estimate. Keep the
three designs visibly separate: they estimate the average effect, the
effect for compliers to distance, and the effect for compliers at the
cutoff.

[Mechanism Check] Explain what a specification curve can establish and
what it cannot -- in particular why a curve that is mostly positive is
not evidence that the effect is positive, and what pooling different
estimands into one curve would hide.

[Evaluate] Within each design, which single analytical choice moves
the estimate most, relative to its standard error? That is the
assumption my report has to defend.
*Reply:* The notebook cell
python
# ======================================================================
# Specification curve: job-placement programme -> earnings ($1,000s)
# Three designs kept separate: they do not estimate the same thing.
# ======================================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import gridspec
from itertools import product

from src import identification as ident

# ---------------------------------------------------------------- setup
OUTCOME, TREAT, INSTR = "earnings", "enrolled", "office_distance"
RUNNING, CUTOFF       = "earnings_below_cutoff", 0.0
REQUIRED = [OUTCOME, TREAT, INSTR, RUNNING,
            "prior_earnings", "has_diploma", "prior_months_unemployed"]

if "workers" not in globals():
    raise NameError("`workers` is not in memory. Load the real data frame; "
                    "this cell will not substitute simulated data.")
if not isinstance(workers, pd.DataFrame):
    raise TypeError(f"`workers` is {type(workers).__name__}, not a DataFrame.")
missing = [c for c in REQUIRED if c not in workers.columns]
if missing:
    raise KeyError(f"`workers` is missing required columns: {missing}")

COV_SETS = {
    "PE":        ["prior_earnings"],
    "PE+dip":    ["prior_earnings", "has_diploma"],
    "PE+unemp":  ["prior_earnings", "prior_months_unemployed"],
    "PE+dip+unemp": ["prior_earnings", "has_diploma", "prior_months_unemployed"],
}
# earnings_below_cutoff = 25 - prior_earnings, so eligibility (prior_earnings
# below $25k) is the side ABOVE the cutoff. The "below cutoff" counts that
# rd_effect returns are the ineligible side.
SAMPLES = {"all": workers, "eligible": workers.loc[workers[RUNNING] > CUTOFF]}
BW_MULTS = [0.5, 0.75, 1.0, 1.5, 2.0]

if SAMPLES["eligible"].empty:
    raise ValueError("No rows with earnings_below_cutoff > 0: check the "
                     "sign convention of the running variable.")

rows = []

def _record(design, estimate, se, n, choices, label, approx=False, extra=None):
    rows.append(dict(design=design, estimate=float(estimate), se=float(se),
                     n=int(n), label=label, approx=approx,
                     lo=estimate - 1.96 * se, hi=estimate + 1.96 * se,
                     **choices, **(extra or {})))

# ------------------------------------------------- design 1: adjustment
for (cname, covs), (sname, sdf) in product(COV_SETS.items(), SAMPLES.items()):
    try:
        r = ident.adjust_effect(sdf, OUTCOME, TREAT, covariates=covs)
    except Exception as e:
        raise RuntimeError(f"adjust_effect failed [covs={cname}, "
                           f"sample={sname}]: {e}") from e
    _record("Adjustment", r["estimate"], r["se"], r["n"],
            {"covariates": cname, "sample": sname, "bandwidth": None},
            f"adj | {cname} | {sname}")

# --------------------------------------------------------- design 2: IV
for (cname, covs), (sname, sdf) in product(COV_SETS.items(), SAMPLES.items()):
    try:
        r = ident.iv_effect(sdf, OUTCOME, TREAT, INSTR, covariates=covs)
    except Exception as e:
        raise RuntimeError(f"iv_effect failed [covs={cname}, "
                           f"sample={sname}]: {e}") from e
    _record("IV (distance)", r["estimate"], r["se"], r["n"],
            {"covariates": cname, "sample": sname, "bandwidth": None},
            f"iv | {cname} | {sname}",
            extra={"first_stage_F": r.get("first_stage_F", np.nan)})

# --------------------------------------------------- design 3: fuzzy RD
try:
    r0 = ident.rd_effect(workers, OUTCOME, TREAT, RUNNING, CUTOFF,
                         bandwidth=None)
except Exception as e:
    raise RuntimeError(f"rd_effect failed on the full sample (data-driven "
                       f"bandwidth): {e}") from e
h0 = float(r0["bandwidth"])
print(f"Data-driven RD bandwidth on the full sample: h0 = {h0:.4g} "
      f"($1,000s of prior earnings)")

BELOW, ABOVE = "In bandwidth N below cutoff", "In bandwidth N above cutoff"
for m in BW_MULTS:
    h = m * h0
    try:
        r = (r0 if m == 1.0 else
             ident.rd_effect(workers, OUTCOME, TREAT, RUNNING, CUTOFF,
                             bandwidth=h))
    except Exception as e:
        raise RuntimeError(f"rd_effect failed [bandwidth={h:.4g} "
                           f"({m}x h0)]: {e}") from e
    n_rd = int(r[BELOW]) + int(r[ABOVE])          # ineligible + eligible side
    _record("Fuzzy RD (cutoff)", r["estimate"], r["se"], n_rd,
            {"covariates": None, "sample": "all",
             "bandwidth": f"{m:g}x h0"},
            f"rd | h={m:g}x h0 ({r['bandwidth']:.3g})", approx=True,
            extra={"n_ineligible_side": int(r[BELOW]),
                   "n_eligible_side": int(r[ABOVE])})

results = pd.DataFrame(rows)
if results.empty:
    raise RuntimeError("No specifications were estimated.")

# --------------------------------------------------------------- figure
DESIGNS = ["Adjustment", "IV (distance)", "Fuzzy RD (cutoff)"]
COLOURS = {"Adjustment": "#2b6cb0", "IV (distance)": "#b7791f",
           "Fuzzy RD (cutoff)": "#276749"}
ROWS = {  # only choices the design actually makes
    "Adjustment":        [("covariates", list(COV_SETS)), ("sample", list(SAMPLES))],
    "IV (distance)":     [("covariates", list(COV_SETS)), ("sample", list(SAMPLES))],
    "Fuzzy RD (cutoff)": [("bandwidth", [f"{m:g}x h0" for m in BW_MULTS])],
}

blocks = {d: results[results.design == d]
                 .sort_values("estimate").reset_index(drop=True)
          for d in DESIGNS}
widths = [max(len(blocks[d]), 1) for d in DESIGNS]
nrows_mat = max(sum(len(lv) for _, lv in ROWS[d]) for d in DESIGNS)

fig = plt.figure(figsize=(16, 9))
gs = gridspec.GridSpec(2, 3, height_ratios=[2.4, 1.6], width_ratios=widths,
                       hspace=0.07, wspace=0.12, figure=fig)
ymin = min(results.lo.min(), 0) - 0.5
ymax = max(results.hi.max(), 0) + 0.5

for j, d in enumerate(DESIGNS):
    b = blocks[d]
    x = np.arange(len(b))

    ax = fig.add_subplot(gs[0, j])
    ax.errorbar(x, b.estimate, yerr=1.96 * b.se, fmt="o", ms=5, lw=1.4,
                capsize=3, color=COLOURS[d])
    ax.axhline(0, color="0.3", lw=1)
    ax.axhline(b.estimate.median(), color=COLOURS[d], lw=0.9, ls="--", alpha=.7)
    ax.set_ylim(ymin, ymax)
    ax.set_xlim(-0.6, len(b) - 0.4)
    ax.set_xticks([])
    ax.set_title(f"{d}\n(n range {b.n.min():,}\u2013{b.n.max():,};"
                 f" {len(b)} specs)", fontsize=10.5)
    if j == 0:
        ax.set_ylabel("Effect on earnings ($1,000s)\n95% CI = est \u00b1 1.96 se")
    else:
        ax.set_yticklabels([])
    if b.approx.any():
        ax.text(0.5, 0.02, "intervals approximate", transform=ax.transAxes,
                ha="center", fontsize=8.5, style="italic", color="0.35")

    # specification matrix
    axm = fig.add_subplot(gs[1, j])
    labels, k = [], 0
    for field, levels in ROWS[d]:
        for lv in levels:
            on = x[(b[field] == lv).values]
            axm.scatter(on, np.full(len(on), k), marker="s", s=28,
                        color=COLOURS[d])
            labels.append(f"{field}: {lv}")
            k += 1
        k += 0.6                                   # gap between families
    axm.set_yticks([i for i, _ in enumerate(labels)]
                   if k == len(labels) else None)
    ticks, pos, kk = [], [], 0
    for field, levels in ROWS[d]:
        for lv in levels:
            pos.append(kk); ticks.append(f"{field}: {lv}"); kk += 1
        kk += 0.6
    axm.set_yticks(pos); axm.set_yticklabels(ticks, fontsize=8.5)
    axm.set_ylim(kk, -1)
    axm.set_xlim(-0.6, len(b) - 0.4)
    axm.set_xticks([])
    axm.grid(axis="y", lw=0.3, alpha=0.4)
    for s in ("top", "right", "bottom"):
        axm.spines[s].set_visible(False)
    axm.set_xlabel("specifications, sorted by estimate within design",
                   fontsize=9)

fig.suptitle("Specification curve by identification strategy \u2014 "
             "ATE | LATE for distance-compliers | LATE at the cutoff "
             "(different estimands, not pooled)", fontsize=12)
plt.show()

# ---------------------------------------------- tables for interpretation
CHOICE_COLS = ["covariates", "sample", "bandwidth"]
out = results[["design", "label"] + CHOICE_COLS +
              ["estimate", "se", "lo", "hi", "n", "approx",
               "first_stage_F"]].copy()
out["t"] = out.estimate / out.se
pd.set_option("display.width", 160, "display.max_columns", 30)
print("\n=== All specifications ===")
print(out.sort_values(["design", "estimate"]).to_string(index=False))

def choice_leverage(b):
    """Average spread in the estimate from flipping ONE choice, holding the
    others fixed, scaled by the design's median standard error."""
    dims = [c for c in CHOICE_COLS if b[c].nunique(dropna=False) > 1]
    recs = []
    for dim in dims:
        others = [c for c in dims if c != dim]
        if others:
            rng = (b.groupby(others, dropna=False)["estimate"]
                    .agg(lambda s: s.max() - s.min()).mean())
        else:
            rng = b.estimate.max() - b.estimate.min()
        recs.append({"choice": dim, "mean swing ($1,000s)": rng,
                     "swing / median se": rng / b.se.median()})
    return pd.DataFrame(recs).sort_values("swing / median se", ascending=False)

print("\n=== Which single choice moves the estimate most, within design ===")
for d in DESIGNS:
    print(f"\n{d}  (median se = {blocks[d].se.median():.3f})")
    print(choice_leverage(blocks[d]).to_string(index=False))

A few things the code commits you to, so you can overrule them:

Eligibility is earnings_below_cutoff > 0, i.e. the side above the cutoff. The below cutoff counts rd_effect returns are the ineligible side; both are summed for n.
Sorting is by magnitude within each design, not across all 21 specs. Sorting the pooled set would interleave three different estimands, which is the one thing you said to avoid.
All five RD bandwidths are multiples of the full-sample data-driven h0, computed once before the loop; the 1x spec reuses that call rather than re-fitting.
No "no covariates" arm, since your choice list doesn't contain one. If a referee asks what the raw difference in means is, that's a separate line in the report, not a point on this curve.
What the curve can and cannot establish

It can establish fragility, and that is all. If flipping one covariate or one bandwidth sends the estimate from 1.2 to 4.0, the data are not pinning the number down and any single headline estimate is a choice. That is genuinely useful: it tells the board which number the report is resting on and how much of it is the analyst.

It cannot establish that the effect is positive, for three reasons that compound.

The specs are not independent evidence. Twenty-one estimates on the same workers, mostly the same rows, mostly the same regression, are one piece of evidence observed twenty-one times. "Nineteen of twenty-one are positive" is close to "the point estimate is positive," restated with a fog of false corroboration. There is no sense in which the nineteen vote.

A curve inherits the bias of its designs. If enrollment is selected on unobserved motivation, every covariate-adjusted spec is biased upward by roughly the same amount, and the curve will be uniformly, reassuringly positive. Robustness to covariate choice is not robustness to confounding; it is near-silent about it, because all four of your covariate sets condition on the same three observables. The curve varies the nuisance choices and holds the identifying assumption fixed — and the identifying assumption is where the effect lives. A tight curve is consistent with a precisely estimated bias.

There is no valid inference across the curve. The share positive has no sampling distribution you have characterised, the intervals are not jointly valid, and the median of the curve is not an estimator of anything. If you want an inferential statement about the curve itself you need a permutation test under a sharp null of no effect for every spec (Simonsohn, Simmons and Nelson) — and even that tests the null, not the sign.

What would be evidence for a positive effect is agreement across designs whose biases run in different directions: selection on unobserved motivation pushes adjustment up, while weak-instrument bias pushes IV toward the adjusted estimate, and the RD is immune to both but speaks only about people near $25k. Convergence there is informative because the failure modes don't coincide. Convergence within a design is not.

What pooling would hide. Your three designs answer three different questions: the average effect among everyone enrolled; the effect for people who enroll because an office is close and wouldn't otherwise; and the effect for people just at the $25k line who enroll because they're eligible. These can all be correct and all differ, and if returns to placement are larger for workers with weaker prior earnings, they should differ in a predictable order. Pooled into one curve, genuine estimand heterogeneity reads as instability, and real instability inside a design reads as between-design disagreement. You would also lose the direction of the discrepancy, which is the most informative thing in the whole exercise — an RD far below the adjusted estimate is a specific, interpretable finding about who benefits, not noise to be averaged away.

Two narrower cautions for the write-up. The RD intervals are flagged approximate because rdrobust's robust interval is centred on the bias-corrected estimate, so estimate ± 1.96·se is not the interval rdrobust would report; cite rdrobust's own robust CI in the final text. And the eligible-only arm for adjustment and IV changes the population, not just the sample size — it estimates the effect among workers under $25k. Differences between the "all" and "eligible" arms are partly real heterogeneity, so don't present that flip as pure robustness.

The diagnostic for your Evaluate question

The second printed table answers it directly. For each design it flips one choice at a time with the others held fixed, averages the resulting swing, and divides by that design's median standard error — so the ranking is in units of "how many standard errors does this choice buy you." Anything above about 1 is a choice your report has to defend on substance rather than wave at.

My prior on what you'll find, which you should check against the output rather than trust:

Adjustment: the sample restriction, not the covariate set. Adding has_diploma or prior_months_unemployed to a model that already has prior_earnings typically moves things by a fraction of a standard error; going from all workers to eligible-only changes the population.
IV: also the sample restriction, and watch first_stage_F on the eligible-only arm. Restricting the sample usually weakens the first stage, and if F falls toward single digits the swing you see is partly weak-instrument bias rather than heterogeneity. Report the F for every IV spec.
RD: bandwidth is the only choice, so the question is whether the 0.5x–2x range is a smooth drift or a jump. A monotone drift as the window widens is a specification-bias signal — the linear fit is picking up curvature away from the cutoff — and argues for staying near h0 with a local-quadratic check. Noisy scatter with widening intervals at 0.5x is just the small sample.

Paste the two tables and h0 when you have them and I'll work through what the pattern implies, including whether the between-design differences line up with the heterogeneity story or with a failure of one of the assumptions.
