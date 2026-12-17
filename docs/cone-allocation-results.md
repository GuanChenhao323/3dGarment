# Early ease allocation reduced independent verification

All seven arms generated and solved all 500 development inputs under the [fixed protocol](cone-allocation.md). They share the autonomous image-conditioned stitch stream and the unclosed contour vectors. Each constructs its own initial coordinates and receives the same final 10 mm vertex budget. The mean maximum motion of Interval relative to Free was 26.315 mm before projection and 26.769 mm after it. These are generation results. The [common-start repair](neutral-joint-results.md) has a different budget.

| Method | Complete initial | T2 | Verified | Full program | Joint | Cutting failures | Mean IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Separate | 184 | 181 | 115 | 61 | 60 | 80 | .7410 | .7694 |
| Equal | 186 | 229 | 96 | 42 | 41 | 93 | .7277 | .7681 |
| Categorical | 183 | 162 | 100 | 96 | 93 | 79 | .7412 | .7714 |
| Interval | 184 | 160 | 97 | 94 | 91 | 83 | .7413 | .7679 |
| Erase | 183 | 173 | 114 | 93 | 90 | 84 | .7411 | .7670 |
| Ease count | 188 | 133 | 87 | 65 | 64 | 80 | .7425 | .7718 |
| Measured | 189 | 122 | 77 | 55 | 55 | 80 | .7426 | .7747 |

[Scores](../reports/cone_scores.csv) · [Paired changes](../reports/cone_pairs.csv) · [Cluster intervals](../reports/cone_clusters.csv) · [Initial match control](../reports/cone_matching.csv) · [Decision criteria](../reports/cone_decisions.csv)

## Decisions

* Interval and Erase use identical final requests. Using the predicted ease interval during allocation gained one verification and lost 18 (−3.4 percentage points, paired design 95% interval −5.2 to −1.8, exact graph interval −5.78 to −1.15). On the 495 designs with identical initial correspondence, Interval gained none and lost 18. The only joint gain was on a design with a changed assignment. There is no support here for using the predicted cap during initial allocation.
* Compared with Ease count, Interval verified ten more garments (+2.0 points, design +0.2 to +3.8, graph −0.37 to +4.84). It also incurred three extra cutting failures and lost .00391 mean stitch F1. Joint success increased by 27 (+5.4 points, design +3.2 to +7.8, graph +2.75 to +8.58). The gain under exact topology and joint success was 12 (+2.4 points, graph +0.49 to +4.67).
* Interval had one more verification than Equal and three fewer than Categorical. It lost 18 verifications versus Separate and gained 31 joint successes. None of the six comparisons passed every adoption criterion. Keep Separate for geometry. The [protected attachment](joint-ease-results.md) already gives 115 verifications and 91 joint successes on this development sample. It uses inherited gather decisions.
* On the 111 unseen contours, Interval verified seven and recovered all seven programs. Only one also matched the exact topology. No method achieved a complete initial correspondence on any of the 34 new panel multigraphs in the historical 388-image subset. Equal still passed T2 on nine of them. T2 alone cannot establish coverage. The [full audit](full-incidence-results.md) identifies 42 novel targets across all 500 images.

## Reproduction

Use the paths from the [Joint study](joint-ease-results.md), the sealed neutral outputs and one numerical thread. Run from the repository root.

```bash
draw=(nice -n19 "$py" -B scripts/draw_cone.py "$features" "$data" "$serial" "$plain" "$root")
grade=(nice -n19 "$py" -B scripts/grade_cone.py "$root" "$paired" "$refs")
"${draw[@]}" --first
"${draw[@]}"
"${grade[@]}" --first
"${grade[@]}"
"${grade[@]}" --published
nice -n19 "$py" -B scripts/cone_decisions.py "$root" --published
```

## Structural diagnosis

On the [structural correspondence test](order-allocation-results.md), 20 designs passed only under Erase. Both solutions in all 20 satisfied their own requests and passed cutting. Neither recovered a full reference program on any admissible map. Across every map where Erase passed, five designs required a failing changed ease prediction at an equality, eight had a wrong direction, and eight had a mismatched upper bound with the correct direction. Categories can overlap. No design required a failure at an unchanged goal. The [localization](ease-loss.md) uses reference structure. Its denominator differs from the independent 18 losses above. [Counts](../reports/ease_loss.csv).

```bash
audit=(nice -n19 "$py" -B scripts/audit_ease_loss.py "$root" "$paired" "$refs")
"${audit[@]}" --first
"${audit[@]}"
"${audit[@]}" --published
```
