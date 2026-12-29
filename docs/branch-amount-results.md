# S261. Most new directed programs have feasible amounts within training ranges

[Design](branch-amount-reach.md) · [Interval test](../experiments/structure/branch_amount_reach.py) · [Counts](../reports/branch_amount_scores.csv) · [Transitions](../reports/branch_amount_transitions.csv) · [Paired comparisons](../reports/branch_amount_pairs.csv)

This is an exploratory follow-up to [S260](branch-supervision-results.md). We examined Global after observing its higher count of directed plans. The estimates below reuse the same 500 development images. Every comparison is conditional on that selection.

## How the direction benefit disappears

With separate layouts Global gained 32 directed plans and lost 12 relative to Height. Of those 32 newly correct plans, **31** admitted an assignment of amounts within the predicted refinements' training ranges. We required one common value across varying entries of each panel-pair bundle. Only **two** of the 32 passed with the original medians. Among the twelve lost directed plans, four previously passed with medians. Of 189 plans retaining direction, one gained a median pass and none lost one. Together these changes give 118 median passes for Global versus 119 for Height.

| Layout | Reader | All directions | Legal amounts | In training range | Shared in bundle | Median |
|---|---|---:|---:|---:|---:|---:|
| Own | Height | 201 | 201 | 199 | 199 | 119 |
| Own | Global | 221 | 221 | 218 | 218 | 118 |
| Own | Permuted | 204 | 204 | 202 | 202 | 120 |
| Height | Global | 214 | 214 | 212 | 212 | 119 |
| Height | Permuted | 204 | 204 | 202 | 202 | 119 |

With the original Height layout, Global gained 19 directed plans and lost six against Height. All 19 gains admitted shared amounts and one passed with the emitted medians. Changing the layout is therefore unnecessary for part of the difference in directed outcomes. A reader restricted to the training ranges can still miss an admissible amount.

## Interpretation

On independent layouts the Global minus Height direction difference was +4.0 percentage points (descriptive 95% contour bootstrap interval +1.45 to +6.59). With reference-assisted shared scales the difference was +3.8 points (+1.28 to +6.36). With actually emitted medians the difference was −0.2 points (−1.28 to +0.82). On 111 unfamiliar contours, Global had eleven shared-scale opportunities and four median successes. On 42 new graphs it had one opportunity and no success.

The interval calculation uses the independent requests to determine whether amounts exist under some consistent signed mapping. It does not establish that the image provides the information to choose them, that coordinates can realize them or that components outside the training library are covered. The [decision](../reports/branch_amount_gate.csv) supports testing a separate numerical reader.

## Reproduction

Use [S260](branch-supervision-replay.md) and the existing axis fit on the same private training inputs. Repeat a sealed full run with `--full --published`.

```bash
taskset -c 27 "${cpu[@]}" -m experiments.structure.branch_amount_reach "$star" "$paired" "$refs" "$data"
taskset -c 27 "${cpu[@]}" -m experiments.structure.branch_amount_reach "$star" "$paired" "$refs" "$data" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.branch_amount_reach "$star" "$paired" "$refs" "$data" --full
```

Protocol `142edca0`, code `b6f4795a`. Pilot and full receipts start with `e2a83b04a5ee1656` and `585653427988580f`.
