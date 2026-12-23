# S100. More accurate individual ratios did not improve full recovery

[Protocol](detail-errors.md) · [Errors and paired changes](../reports/detail_errors.csv) · [Coverage](../reports/detail_coverage.csv) · [Code](../experiments/structure/detail_errors.py)

The detail model gained 74 individual hits and lost one design on balance. We stop this residual estimator before autonomous generation. The comparison supplies addresses and directions and measures agreement with training programs. It does not measure geometric validity or instruction generation.

## Coverage

Of 10,000 training designs, 8,112 went into fitting and 1,888 into the internal test. Among the latter, 1,346 had gathers. Of those, 1,218 had at least one eligible gather and 1,001 had every gather covered. There were 9,197 eligible requests across 98 address-direction combinations out of 10,257 gather requests. The other 128 gather-bearing designs had no eligible requests. Their success cannot be inferred from this table.

| Estimator | Mean absolute log error | Within 3 mm of 9,197 | All eligible of 1,218 | Every gather of 1,001 |
|---|---:|---:|---:|---:|
| Training median | .15742 | 1,348 | 18 | 15 |
| Base | .11654 | 1,591 | 28 | 24 |
| Repeat | .11738 | 1,614 | 23 | 15 |
| Coarse | .11737 | 1,595 | 24 | 18 |
| Detail | .11578 | 1,665 | 27 | 21 |
| Shift | .11985 | 1,575 | 18 | 11 |

The signed log residual of each fitting case comes from excluding that case at its address. Detail predicts this residual from the change of image response across resolutions. Its design-averaged error decreased by .000760 versus Base, with a descriptive paired 95% interval from −.002133 to +.000598 for Detail minus Base. It recovered every eligible request on 14 additional designs and lost 15 (−.08 percentage points, interval −.99 to +.74). With full coverage, it passed three fewer designs. The predeclared count test failed even though Detail had the lowest point estimate of log error.

This snapshot allows the same garment structures on both sides of the split. The scale features include boundaries and shading. The comparison with Shift cannot identify the physical cause of a change. The 3 mm test uses the receiving curve from the training record, with discrepancy equal to its length times the absolute ratio error divided by the target ratio. No solver was run. The [53 development cases](visual-stages-results.md) played no role in fitting, testing or selecting examples.

## Reproduction

Use the [S98 environment](visual-cross-results.md#reproduction) and set `bands` to the [stored derivative archive](fold-bands.md#reproduction) containing `protocol.json` and `done.json`. Omit `--published` for a fresh run. The 128-design pilot and full fit have different coefficients and separate receipts. The private predictions record training ranks, identities, addresses, direction, values, receiver lengths and all six outputs.

```bash
taskset -c 27 "${cpu[@]}" "$s/detail_errors.py" "$ft" "$star" "$paired" "$v/features" "$v/../features" "$bands" --published
```
