# Count conservation in training did not improve connection graphs

[Protocol and proof](port-balance.md) · [Scores](../reports/balance_plans.csv) · [Paired changes](../reports/balance_contrasts.csv) · [Decision](../reports/balance_decision.csv)

The image model and decoder both stayed fixed in form. We fit one new model with the tighter likelihood bound and compared it to the saved Joint fit. Both used 1,217,066 parameters, 10,000 training images and the original 18 orders. The training code checked every target against all local count constraints. Its log-space recurrence used 6,832 transitions. Both fits yielded 500 valid action streams. Each received only the original image features.

| Agreement | Joint | Balance | Gained | Lost |
|---|---:|---:|---:|---:|
| Panel count | 409 | 405 | 20 | 24 |
| Stitch count | 327 | 325 | 22 | 24 |
| Both | 325 | 324 | 22 | 23 |
| Panel multigraph | 316 | 312 | 19 | 23 |
| Signed sewn order | 301 | 299 | 17 | 19 |
| Signed contour | 177 | 180 | 17 | 14 |

The multigraph difference was −0.8 percentage points. The 95% bootstrap intervals were [−3.4, +1.8] by image and [−3.34, +1.76] by signed contour group. Both include zero. All 19 graph gains were among the original 175 count failures. The 23 losses included six designs with a previously complete geometric match. This statement characterizes the old drawings. There are no new coordinates here.

Of 42 graphs unseen during training, Balance gained none and lost two of the original six. It recovered none of the 31 outside the previous pool. Neither gate passed. Stop this loss variant. A tighter normalizer can credit several mutually supporting choices during training. It supplies no additional evidence about which choice is present. This single-seed comparison does not measure the full constrained likelihood or show that count conservation is unimportant in decoding.

## Reproduction

Use the private [Joint paths](conditional-links.md) with root set to the development run. Use a single CPU thread. The signed contour strata and graph groups are checked against the previous regional study. Use a fresh output location for a repeat. The last command verifies a completed study without refitting.

```bash
for flag in --first ""; do
    python -B scripts/train_port_balance.py "$features" "$data" "$serial" "$plain" "$paired" "$root" $flag
done
for flag in --first ""; do
    python -B scripts/decode_port_balance.py "$features" "$data" "$serial" "$plain" "$root" $flag
done
for flag in --first "" --published; do
    python -B scripts/grade_port_balance.py "$root" "$paired" "$refs" $flag
done
```
