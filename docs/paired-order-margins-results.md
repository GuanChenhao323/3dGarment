# S327. Which gains survive every exchange of identical reference contours?

[Plan](paired-order-margins.md) · [Counts](../reports/paired_margin_scores.csv) · [Paired intervals](../reports/paired_margin_contrasts.csv) · [Counting algorithm](../experiments/structure/panel_permutations.py)

On the same 500 development designs, 240 had at least two reference panels with identical ordered centroid-aligned 2 mm sample arrays. One design admits 1,307,674,368,000 orders. The [full reversal](paired-target-order-results.md) can exchange different shapes as well. Here every permitted exchange leaves the assignment cost matrix unchanged.

![T2 differences for three target order interventions](../paper/paired_order.svg)

## What holds without a distribution on orders?

| Drawing and command | Rejected | Always T2 | Sometimes T2 | Never T2 | Uniform T2 (%) | Uniform complete T2 (%) |
|---|---:|---:|---:|---:|---:|---:|
| Geometry raw | 26 | 74 | 6 | 420 | 15.50 | 11.90 |
| Geometry equality | 26 | 95 | 7 | 398 | 19.80 | 12.22 |
| Geometry lookup | 26 | 102 | 7 | 391 | 21.20 | 15.01 |
| Program equality | 32 | 91 | 5 | 404 | 18.86 | 11.52 |
| Program lookup | 32 | 100 | 4 | 396 | 20.53 | 14.52 |
| Program emitted | 32 | 104 | 4 | 392 | 21.36 | 15.02 |

Even if every ambiguous image passed for raw Geometry, it could have at most 80 passes. Program with emitted instructions has at least 104. Thus every allowed order gives a net gain of at least 24 passes against raw Geometry, and at least eight against equality on the same Program drawings. The corresponding lower bound against Geometry lookup is −5. These are conservative inequalities. They do not assume that different arms attain their individual extrema simultaneously. Rejections count under never.

## Paired means

Under independent uniform permutations within each group, the T2 difference against raw Geometry was +5.86 percentage points (paired 95% interval +3.36 to +8.45). Against equality on Program drawings it was +2.50 (+0.40 to +4.70). Against lookup on Geometry drawings it was +0.16 (−2.20 to +2.52), with a complete T2 difference of +0.0083 points (−1.89 to +1.83). On the same Program drawings the T2 difference against lookup was +0.83 (−0.27 to +2.03). Even after averaging, Program had fewer complete initial matches than Geometry, a difference of −2.51 points (−4.78 to −0.30).

The data support execution over equality on this set of Program drawings. Superiority over lookup remains unresolved. The intervals use 10,000 paired image resamples, seed 327. Repeated structures can correlate outcomes. Treat these as development diagnostics, without extrapolating to independent topologies, physical fit or all possible matching algorithms.

## Exact computation

The Hungarian assignment on the raw drawing fixes the target slots. Each slot can receive any member of its group, subject to a bijection. Unused slots participate too. For each possible endpoint mapping we recompute the production edge map and apply the reference operation in the declared direction or the equality fallback. Structural failures were absent in all valid original outputs. No permutation changes the geometry, generated stitching or the structural checks. A seam predicate therefore depends on at most two slot variables.

The counter restricts the domains of adjacent variables after each assignment, removes the assigned value from every remaining domain and caches identical states. A component with unrestricted distinct choices contributes its factorial. T2 counts permutations passing every local check minus those doing so without any reference match. Complete T2 also requires equal nonzero stitch totals and a match on every seam. We compare the original outcome and transfer with the archive and replay the within-group reversal through the full production checker on applicable pilot cases. A shared permutation has the same marginal law in each arm, so the difference of arm means gives the exact mean paired contrast. It does not supply the probability that one method alone passes.

## Reproduction

Use the private validation, draw, lookup, refs and head paths and Python environment in the [paired fallback study](t2-8b-results.md#reproduction). From a fresh study directory run the pilot and full cohort. With a sealed archive only the last line is needed to check the original inputs, cases and published aggregate bytes.

```bash
C=(taskset -c 27 nice -n19 "$py" -B scripts/paired_order_margins.py "$validation" "$draw" "$lookup" "$refs" "$head")
"${C[@]}" --first
"${C[@]}"
"${C[@]}" --published
```

Plan 5212bd97, counter 250fa4d7, integration 068c0007, pilot 16455924, full 327170d31f4986e93ca99a65bea8c195a613c297a30e7e0bb69a0dbef23d6a84. Test the counter and the gather example with `python -m pytest tests/test_panel_permutations.py tests/test_order_margin_seams.py tests/test_paired_margin_tables.py` in the ML environment. Run `python scripts/plot_paired_order.py --check` for the figure.
