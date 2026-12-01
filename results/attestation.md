# Attestation of two README-only numbers

Date: 2026-12-01. Method: re-executed the project's official evaluation
(`leakage_probe.evaluate.run_evaluation()` with its defaults — seeds
101–105, suspicion leads 3/7/14 days, n_perm=16, 60 units per fleet),
the exact code path `python -m leakage_probe evaluate` uses. The stored
`results/evaluation.json` is a slim serialization without per-run rows,
so these two quantities could only be attested by re-running the code.

## Reproduction check

The re-run reproduced the stored headlines exactly:

| quantity | re-run | stored |
|---|---|---|
| probe precision | 1.000000 | 1.000000 |
| probe recall | 0.733333 | 0.733333 |
| baseline precision | 0.423077 | 0.423077 |
| baseline recall | 0.488889 | 0.488889 |
| mean lead-time MAE | 1.003704 | 1.003704 |
| mean collapse | 0.031493 | 0.031493 |

The attested numbers below therefore rest on the same executed
evaluation that produced the stored results.

## Claim 1 — "~3,300 cases per fleet"

**Verdict: CONFIRMED (as an approximation).**

Definition: `n_cases` = number of cases built by `build_cases` for one
fleet = one case per (unit, grid day), grid days every 2 days from day
7 until the unit's failure day, 60 units per fleet.

Measured per run (identical across leads for a given seed, because the
scenarios are paired — the same seed produces identical machines and
sensor streams, only the suspicion time moves):

| seed | n_cases |
|---|---|
| 101 | 3,191 |
| 102 | 3,435 |
| 103 | 3,396 |
| 104 | 3,476 |
| 105 | 3,379 |

Range 3,191–3,476; mean 3,375.4. The README's "~3,300" sits inside
this range and within 2.3% of the mean. The precise statement is:
**3,191–3,476 cases per fleet (mean 3,375)**.

## Claim 2 — "Detection is perfect (30/30 family-runs) at leads 7 and 14; every miss is at lead 3"

**Verdict: CONFIRMED exactly.**

Definition: a "family-run" is one (seeded run x leaking family) pair.
There are 3 leaking families (work_orders, inspections, part_swaps) and
5 seeds per lead, so 15 family-runs per lead and 45 in total. A
family-run counts as detected when the probe flags that family in that
run (flag rule: leakage score >= 0.05, real AUC >= 0.58, z >= 2.5).

Measured:

| suspicion lead | flagged family-runs | breakdown |
|---|---|---|
| 3 days | 3/15 | work_orders 2/5, inspections 1/5, part_swaps 0/5 |
| 7 days | 15/15 | 5/5 in every family |
| 14 days | 15/15 | 5/5 in every family |

Per-run flagged counts at lead 3: [0, 1, 1, 1, 0] (seeds 101–105).
Leads 7 and 14 together: **30/30**. All 12 misses in the whole
evaluation (45 − 33 flagged) occur at lead 3. This is consistent with
the pooled recall of 0.733 (33/45).

## Files

- Attestation driver (not part of the repo): `/tmp/attest.py`
  (re-run of `run_evaluation()`; per-run values dumped to
  `/tmp/attestation_values.json`).
- No existing results file, README, or package code was modified.
