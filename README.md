# Econ_5200_PS4
# Econ 5200 PS4: Three Designs, One Question

Does a workforce nonprofit's job-placement programme raise participants'
earnings? Participants earn about $15,800 less than non-participants, but
the programme only serves workers who earned under $25,000. This problem
set builds a simulated world with a known truth, estimates the effect three
ways, and defends one design for the board.

## Files

- `Econ_5200_PS4.ipynb`: the full analysis, Phases 1–4
- `src/identification.py`: one estimator per design behind a shared
  interface, with tests on worlds where each design's assumption holds
- `ai-appendix.md`: the Phase 4 AI transcript (both prompt versions, raw
  output, and a line on each change)

## What I did

**Phase 1: Build the world.** Simulated 10,000 workers across 50 offices,
with hidden motivation, targeting of low earners, distance to the nearest
office, a fuzzy eligibility cutoff at $25,000 of prior earnings, and an
office-level earnings shock. The naive gap comes out negative while the
true effect is positive, because targeting outweighs motivation.

**Phase 2: Three designs.**
- *Selection on observables:* covariate-adjusted OLS, with a robustness
  value benchmarked against two observed proxies for motivation.
- *Instrumental variables:* distance to office as the instrument; first-
  stage F of 857, exclusion argued both ways.
- *Fuzzy regression discontinuity:* local linear fits at the cutoff, both
  jumps and their ratio, bandwidth sensitivity, and density and covariate
  checks.

**Phase 3: Choose and diagnose.** Chose IV for the board. Checked its
residuals, influence, and default against office-clustered standard errors,
and packaged all three estimators in `src/identification.py`, each tested
against its own target over 20 seeds.

**Phase 4: Specification curve and board memo.** Ran a specification curve
across covariate sets, sample restrictions and RD bandwidths, keeping the
three designs separate since they estimate different quantities, and wrote
a short memo for the board.

## Headline result

The IV estimate is that enrolling raises earnings by about $880, with an
office-clustered 95% interval from about zero to $1,770. It applies to
eligible workers whose enrolment depends on how far they live from an
office, and rests on distance affecting earnings only through enrolment.

## Running it

Open the notebook in Google Colab and run all cells from the top. The setup
cell installs `linearmodels`, `rdrobust` and `rddensity`. Generative AI was
used only in Phase 4, as the brief requires.
