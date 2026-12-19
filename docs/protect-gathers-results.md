# Protecting the predicted role recovers donors but seldom the intended lengths

[Plan](protect-gathers.md) · [Commands and exposure](../reports/gprotect_switches.csv) · [Independent grades](../reports/gprotect_scores.csv) · [Paired transitions](../reports/gprotect_pairs.csv) · [Contour intervals](../reports/gprotect_clusters.csv)

The [preceding result](material-stages-results.md) identified 42 matched gathers removed by the numerical decision despite at least 90% predicted probability of gathering. The present intervention acts on all 500 designs, including predicted edges that turn out to lack any reference match. It uses predictions alone, with the threshold chosen after examining the earlier development results. It is an exploratory test on the same images.

## What was restored

When Declared selected equality at a site with at least 90% predicted probability of gathering, Restore applied the model's most probable direction and conditional median factor. Protect additionally restored equality where Declared gathered despite at most 10% predicted probability of gathering. No reference was used to initiate a change. Both variants reran closure and final projection for changed requests. There were 128 new combinations of commands and design. Repeated commands within a design shared their archived solution.

| Change | Designs affected | Switched commands | Matched at Free addresses | Actual gathers | Correct donor after | True gather lengths passing after |
|---|---:|---:|---:|---:|---:|---:|
| Restore relative to Declared | 73 | 104 | 42 | 40 | 40 | 2 |
| Protect relative to Restore | 59 | 120 | 68 | 0 | 0 | 0 |

The two interventions affect 113 distinct designs. A count here concerns only changed commands. A missing original match cannot establish whether a changed role is correct.

On the same 40 true gathers there had been zero length passes before restoration. Both gains were in designs with incomplete initial Free correspondence. Only six of 184 originally complete designs were exposed, containing eight true restored gathers, and none of these eight reached the required length. At the two other matched locations the intervention lost two passes. On unchanged stitches it gained one and lost three. When Protect removed 120 low-probability gathers, all 68 with original matches were nongathers. This corrected 12 length errors and introduced none at those addresses. Changing both sets at once has a distinct effect on neighboring edges because vertices are shared.

## What independently verified

| Decision | Complete | T2 | Verified | Joint | Cut failures | Panel IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Free | 184 | 181 | 115 | 60 | 80 | .740994 | .769419 |
| Median | 184 | 179 | 116 | 61 | 82 | .741053 | .765218 |
| Declared | 181 | 216 | 120 | 56 | 82 | .735151 | .763252 |
| Restore | 185 | 211 | 120 | 56 | 83 | .736036 | .764638 |
| Protect | 185 | 212 | 120 | 60 | 82 | .736047 | .764507 |

Every arm produced valid drawings and solver outputs for 500 inputs. Restore, Protect and Declared verified the same 120 designs. Restore had four more complete matches than Declared and lost five T2 passes. **All four joint gains came from removing low-probability gathers**, with zero joint losses against Restore. This is +0.8 percentage points with a contour-group percentile interval of +0.19 to +1.69 points. Against Free, Protect gained and lost one joint success each. Among 111 training-unseen signed contours, all five arms verified seven. Joint counts were four for Free, Median and Protect, and three for Declared and Restore.

Keep Free. Protect ties Declared in verification and Free in joint success, falls short of Median in joint success, and has two more cutting failures and lower IoU and F1 than Free. The diagnostic recovered the long side on all 40 confirmed switches but did little to recover the length. The [amount intervention](restored-amounts.md) tests whether the remaining failure is due to the numerical request itself or to closure and projection.

## Reproduction

Use the private [material choice](material-choice-results.md#reproduction) inputs, including the original full fits and all 500 sealed material and stage records. New generation consumes only predictions and fitted models. The two stages below use separate output locations. Complete both drawing runs before grading.

```bash
for flag in --first ""; do
  nice -n19 "$py" -B scripts/draw_protected_gathers.py "${render[@]}" ${flag}
done
for flag in --first ""; do
  nice -n19 "$py" -B scripts/grade_protected_gathers.py "$root" "$paired" "$refs" ${flag}
done
```

Use `--published` for a complete drawing replay and to check the archived scores, regenerate the fixed-address effects and compare all aggregate tables. Use `--recompute` on the grader to repeat the independent match computation for changed outputs. The drawing receipts begin with `ca72500f` and `8a12d7e2`. The grade receipts begin with `c68e07cd` and `289240df`.
