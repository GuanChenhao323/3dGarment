# Forcing the allowance reduces verification under both readings

**Keep the interval solver.** On the [predefined comparison](ease-endpoint.md) we changed only the numerical objective for predicted ease. We restored every original raw 8B drawing, held generated partners and predicted programs fixed, and used the same bounded endpoint solver. In the intervention we requested the predicted upper endpoint as an equality. We preserved the original ease labels for compilation, scoring and the own-program check. No source flags or reference amounts entered the solve.

## All 500 development inputs per policy

Arrows show the original interval solve followed by the alternative solve from the same raw coordinates. “With amount check” also requires the original verified result of the respective solve to pass the [additional check](ease-semantics-results.md) at explicit coefficient pairs. This is evaluated independently of which seams the predictor calls ease.

| Generated drawing and requests | Has predicted ease | Coordinates changed | T2 | Verified | With amount check | Joint | Cut failures |
|---|---:|---:|---:|---:|---:|---:|---:|
| Geometry with Procedure | 191 | 79 | 109 → 101 | 76 → 71 | 73 → 69 | 63 → 63 | 28 → 29 |
| Program with Procedure | 196 | 80 | 104 → 97 | 73 → 65 | 69 → 63 | 58 → 58 | 30 → 30 |
| Program with Emitted | 147 | 51 | 108 → 107 | 76 → 71 | 69 → 66 | 64 → 64 | 38 → 38 |

Geometry had 26 generation failures and ten further outputs with no match. Program had 32 and eleven respectively. No relation rejection or numerical failure occurred. We reused unchanged results and repeated geometric correspondence and evaluation for all 210 changed outputs. The 16 pilot records replayed in full. Maximum allowed movement was 10 mm in L1 per vertex from each raw output. Mean IoU and F1 changed by less than .0002 in magnitude in each comparison.

All three systems lost verified designs without a gain on the original definition. With the amount check, Geometry Procedure gained one design and lost five. Program Procedure lost six, and Program Emitted lost three, with no gains. The original joint successes stayed identical within each comparison. Thus uniformly tightening the solver target did not resolve the sensitivity of whole-garment verification.

On the same Program drawing, the emitted predictor had six more joint successes than Procedure under either execution strategy, with no losses. Five gains survived the extra amount check, with no losses (+1.0 percentage point, paired 95% interval +0.2 to +2.0 under the interval solve). Under interval execution the stricter verification counts tied at 69 with one gain and one loss. The emitted program also had eight more cut failures in aggregate and mean IoU lower by .000766. The conditional instruction comparison cannot establish a benefit over an independently trained geometry generator.

## Which seams failed?

We traced each loss of original verification at the original complete mapping. Every lost design passed its own program and retained complete, unchanged correspondence, with no cutting failure. Every new directed residual above 3 mm occurred at a stitch the solver treated as predicted ease. No failed stitch was an untreated neighbour. Vertex coupling may still affect the amount of the error.

| Arm | Verification losses | Over 3 mm | Reference equality | Reversed ease | Wrong amount |
|---|---:|---:|---:|---:|---:|
| Geometry Procedure | 5 | 5 | 4 | 0 | 1 |
| Program Procedure | 8 | 15 | 8 | 3 | 4 |
| Program Emitted | 5 | 14 | 3 | 7 | 4 |

The 18 losses and 34 seam events count observations across arms. They may repeat designs. We classified the reference type first, then the donor and finally the amount using the original reference receiver and 3 mm test. All 34 passed their own predicted relation. Only 11 of the 18 loss events failed legacy T2. This conditional audit cannot estimate the prevalence of errors on other designs. It motivates keeping a distinction between an allowed interval and a requested target when interpreting instructions. It offers no evidence that the maximum of a predicted interval should routinely be consumed.

[Full scores](../reports/ease_endpoint_scores.csv) · [Paired intervals](../reports/ease_endpoint_pairs.csv) · [Decision](../reports/ease_endpoint_decision.csv) · [Loss audit](../reports/ease_endpoint_losses.csv)

## Reproduction

Use the original private development setup after the [source audit](ease-semantics-results.md). Run each command with `--first` and then without the flag. Use `--published` on the last two to verify the aggregate files. See the [dated log](../reports/daily/2026-12-18.md) for receipts. The original 2,000-input study remains frozen.

```bash
nice -n19 "$py" -B scripts/project_ease_endpoint.py "$star" "$validation" "$addresses"
nice -n19 "$py" -B scripts/grade_ease_endpoint.py "$star" "$validation" "$addresses" "$refs"
nice -n19 "$py" -B scripts/trace_ease_losses.py "$star" "$validation" "$addresses" "$refs"
```
