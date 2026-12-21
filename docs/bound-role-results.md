# When a better operation choice changes the wrong number

The [pair classifier](typed-pair-results.md) improved discrete role recovery. Assigning its predictions to actual generated edges lost three joint successes on one graph generator and two on the other. **Keep the original executable reader.** A subsequent diagnostic traces most of the remaining numerical errors to addresses at which the new classifier kept the old role.

## S49. Assign an operation to each stitch and project the drawing

Use the S27 Free coordinates. Each of the two comparisons holds the input image, training split, predicted graph, generated boundaries and raw coordinates fixed. Fixed modifies the operation inventory on Coupled. Count uses the S27 Local graph, which selects multiplicity before the operation list. Its 16 rejected layouts count as failures. Neither arm uses the S29 second coordinate head. All results below concern 500 development images unless a subset is specified.

At a panel pair whose operation multiset changed, sort the predicted stitches by their two panel-local indices. Use the most frequent training sequence consistent with the requested inventory. Keep the previous number at each address where the role agrees, including on completely unchanged pairs. At a changed address use the median observed at that position of the chosen sequence. Restore donor direction in the actual generated edge order. The [protocol](bind-contact-roles.md) fixes this choice before inspecting outcomes. The projection budget remains 10 mm.

![Comparing two graphs with paired intervals](../paper/bound_roles.svg)

Under cyclic correspondence we ask if the predicted sewing order admits a consistent relabeling. The numerical test applies the predicted request to the reference receiver with a 3 mm tolerance. “Also free positions” retains the unsewn edges. The independent geometric test instead assigns panels and edges by their actual shapes. An instruction list can pass one test and fail the other. A joint success requires complete geometric correspondence, correct instructions, their satisfaction by the projected geometry, independent T2, a passing cut and stable rematching.

| Outcome | Coupled | Fixed | Local | Count |
|---|---:|---:|---:|---:|
| Instructions changed / patterns changed | — | 968 / 227 | — | 944 / 221 |
| Violations corrected / introduced | 4,730 / 90 | 4,773 / 82 | 4,450 / 87 | 4,453 / 78 |
| T2 | 116 | 116 | 112 | 112 |
| Failed cuts | 67 | 67 | 71 | 72 |
| Mean panel IoU | .741835 | .742243 | .715916 | .716470 |
| Stitch F1 | .760736 | .760781 | .736403 | .733140 |
| Joint with the listed instructions on the original solution | 75 | 72 | 77 | 75 |
| Joint after projection | 75 | 72 | 77 | 75 |

There were no solver errors. The changes in verified joint success were −0.60 percentage points for Fixed (0 gained and 3 lost, paired 95% interval −1.33 to 0) and −0.40 for Count (1 gained and 3 lost, −1.21 to +0.39). The projection and attachment totals agree within each comparison. Totals alone do not establish that individual outcomes were unchanged. Neither arm achieved a joint success among the 111 unfamiliar contours using these Free drawings.

**Two unfamiliar multigraphs.** Before ordering, Count and Joint recovered the same two directed graphs among 42. Both designs generated valid addresses. One failed the signed sewing order check. The other had the correct order and operation directions, but even the best such cyclic alignment contained ten numerical errors. The original Local reader also got the order and directions right on that case. Neither drawing passed joint verification. The two examples do not show that the new classifier solved an unfamiliar design.

[Scores](../reports/bound_role_scores.csv) · [Paired results](../reports/bound_role_pairs.csv) · [Decision](../reports/bound_role_gate.csv) · [Two-design follow-up](../reports/bound_role_novel.csv). The −1 entry means that numerical distance was not computed for the control.

## S50. Which numbers are still wrong?

For each complete cyclic role match we minimize the number of remaining numerical errors over compatible cyclic alignments. Every alignment used for this minimum must get every role and direction correct. For disconnected components we optimize their matching jointly. The [diagnostic](retained-amounts.md) uses the independent reference and never changes a prediction.

| Designs with correct roles but wrong amounts | Fixed | Count |
|---|---:|---:|
| Total | 92 | 91 |
| Recoverable by correcting new numbers alone | 6 | 7 |
| Recoverable by correcting retained numbers alone | 73 | 70 |
| Either restriction could recover the design | 0 | 0 |
| Both sets of numbers must change | 13 | 14 |
| Recoverable by changing only gather ratios, regardless of source | 80 | 80 |

The last row overlaps the others. It leaves ease bounds untouched. These counts measure cyclic compatibility. They give no guarantee of stable geometric matches or a valid solution. In the one order-correct unfamiliar example all ten remaining numerical errors could be removed by correcting retained gather values alone.

**Why did the net result deteriorate?** Fixed gained 26 complete cyclic role matches. Of these, two reached numerical agreement and none passed jointly. Of 13 lost role matches, six had already passed the numerical test and three had passed jointly. Count gained 27 role matches, three numerical successes and one joint success in that group. Of the 17 lost role matches, six had passed numerically and three jointly. The predicted role changes removed a small number of already executable programs. Most newly recovered roles still had incorrect amounts.

[Restricted corrections](../reports/retained_numbers.csv) · [Role transitions](../reports/retained_transitions.csv)

## S51. Can an actual matched drawing execute the corrected list?

The [matched diagnostic](matched-amount-rescue.md) starts from geometric assignment on the original drawing. It examines only designs with complete correspondence, correct operation types and donor sides and at least one numerical error. A privileged evaluator replaces the individual numbers failing the 3 mm reference test. All other requests stay unchanged. Attachment tests the new list on the S49 solution. Reprojection uses the same raw drawing and solver. The 500-input totals retain all other successes and failures. The two rows use the same images and must not be added.

| Layout | Incomplete | Correct list | Role errors | Amount errors only | New passes by attachment | New passes after projection | Outside linear budget |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed | 320 | 88 | 45 | 47 | 1 | 13 | 34 |
| Count | 318 | 90 | 47 | 45 | 1 | 13 | 32 |

With these reference corrections, joint success would rise from 72 to 85 on Fixed and from 75 to 88 on Count. The two sets required 214 and 212 individual changes respectively. Every unresolved case with corrected numbers had residual violations and failed the 10 mm linear feasibility test. The solver can turn free straight edges, but keeps stitched edges in a restricted direction-preserving family. These counts give no impossibility result for a new drawing.

On 34 Fixed and 31 Count designs the incorrect values were exclusively retained gather ratios. Correcting those ratios recovered ten verified designs in each arm, exceeding the five-design criterion for a further numerical prediction experiment. Among the 42 unfamiliar graphs only one Count drawing had complete geometric correspondence. All ten numerical errors on that drawing were retained gather values. Correcting them still left the case outside the linear budget. The other 41 Count and all 42 Fixed drawings lacked complete assignments.

**Decision.** Keep the original deployed comparison. A new predictor should estimate ratios for retained roles and test whether the initial drawing can accommodate them. It must also keep or improve the designs whose old commands already passed. The numerical interventions here used exact reference values. They are not model predictions.

[Matched rescue counts](../reports/matched_amount_rescue.csv)

## Reproduction

Use the private server environment, S27 Free drawing archives and [S48 predictions](typed-pair-results.md#reproduction). Run the stages in order. For fresh runs call each first with `--first` and then without flags. The following commands verify existing records. S49 grading repeats the independent geometry checks on all changed outputs. The faster S50 audit rebuilds the score tables from the sealed S49 cases before computing numerical distances.

```bash
s=experiments/structure
"${cpu[@]}" "$s/bind_contact_roles.py" "${args[0]}" "$star" "$paired" --published
for stage in grade_bound_roles retained_amounts matched_amount_rescue
do
  "${cpu[@]}" "$s/$stage.py" "${args[0]}" "$star" "$paired" "$refs" --published
done
python -B -m experiments.structure.plot_bound_roles
```

| Stage | Revision | Pilot | Full |
|---|---|---|---|
| S49 prediction and projection | ad0347d9 | 4e9cb52d | ae351f17 |
| S49 independent grading | 33d706d9 | 811756c0 | fb201ecf |
| S50 cyclic numerical audit | 2713f108 | bd1a9d43 | 6cc28bd9 |
| S51 matched numerical intervention | e3d18872 | fd676fa0 | 1167fbc8 |

The receipts bind individual input hashes, archived programs, projections and outcomes to each stage. Individual records remain private.
