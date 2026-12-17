# Visual neighborhoods and the recovery of panel connections

We used the [frozen eight-neighbor comparison](profile-neighbors.md) on all 500 development designs. Each neighbor voted on the number of panels with each degree. The planner minimized local costs plus the mean absolute histogram distance to those eight training designs. All 500 direct predictions replayed exactly. All five variants produced 500 plans.

| Voting features | Correct median | Multigraph | Oriented order | Signed contour | Novel multigraph / 42 | Novel signed contour / 42 |
|---|---:|---:|---:|---:|---:|---:|
| Raw quadrants | 184 | 318 | 303 | 179 | 4 | 3 |
| Projected quadrants | 180 | 318 | 303 | 180 | 4 | 3 |
| Cells | 130 | 315 | 301 | 176 | 6 | 3 |
| Fusion | 165 | 317 | 303 | 178 | 5 | 3 |
| Shifted quadrants | 6 | 312 | 298 | 175 | 5 | 3 |

Raw quadrants recovered one graph missed by projected quadrants and lost one graph that projected quadrants recovered. The incidence difference was zero percentage points (95% paired interval −0.60 to +0.60, graph interval −0.59 to +0.60). The two methods agreed on incidence correctness for all 111 unseen contours, including all 42 novel graphs. The local objective used the same projected features throughout. This comparison only tests the image evidence entering the histogram penalty.

No neighborhood improved on the six novel graph hits of Joint. The [directly supervised head](profile-head-results.md) had eight. End the histogram penalty experiments here. The visual comparison does not establish equivalence of the two feature spaces in other uses.

[Scores](../reports/neighbor_profile_scores.csv) · [Median and weight checks](../reports/neighbor_profile_checks.csv) · [Paired contrasts](../reports/neighbor_profile_pairs.csv) · [Drawing gates](../reports/neighbor_profile_decisions.csv)

## Reproduction

Use the [direct study](profile-head-results.md) inputs with the archived raw and projected rankings from the [visual study](frozen-vision.md). Set `probe` to the raw ranking directory and `project` to the projected ranking check directory. Keep the private results on the server.

```bash
plan=(nice -n19 "$py" -B scripts/plan_neighbors.py "$features" "$data" "$serial" "$plain" "$archive/fit" "$root" "$probe" "$project")
grade=(nice -n19 "$py" -B scripts/grade_neighbors.py "$root" "$paired" "$refs")
"${plan[@]}" --first
"${plan[@]}"
"${grade[@]}" --first
"${grade[@]}"
"${grade[@]}" --published
```
