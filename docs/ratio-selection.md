# Does protecting the model's own seams protect the design?

The [candidate study](ratio-set-coverage.md) found two additional verified designs when the first linked alternative was used systematically. That switch also increased errors against the independent requests and against the predicted programs themselves. We now ask whether observing violations on the actual projected drawing is enough to decide when to switch.

## What the selector sees

All methods start from the same 500 Receiver drawings, including 15 rejected generations. Only 327 have alternatives. The [selector](../scripts/select_ratio_program.py) reads the frozen image model outputs, the generated geometry and the projected candidate programs. It replays the actual movement, checks the 10 mm budget and measures the residual for each candidate against its own instruction at each generated stitch address. A violation exceeds 3 mm. Roles are fixed. Requested amounts can change between programs.

Let B₀ be the set of failed predicted addresses under the original median program and Bⱼ that set for candidate j. Retain the original when no alternative is available.

* **Second** takes the first alternative.
* **Count** switches to that alternative when |B₁| ≤ |B₀|.
* **Subset** switches only when B₁ ⊆ B₀. Linked Subset was the primary comparison.
* **Mass** considers all five choices satisfying Bⱼ ⊆ B₀, including the median. For each predicted gather, let D and R be the projected donor and receiver lengths for that candidate. Sum the conditional probability at inverse ratios u with |uD − R| ≤ 3 mm. Choose the candidate with the highest sum across predicted gathers and break ties by list order. This assumes the predicted role is correct.

The [grader](../scripts/grade_selected_program.py) uses the sealed choices. It measures errors at 8,974 fixed Free addresses and independent verification using Receiver correspondences. The primary comparison additionally recomputes T2, cut checks, contour IoU and pairing F1 for changed outputs with the same independent rematching procedure. The two correspondence systems serve different purposes. A verification pass requires complete matching, direction-sensitive tolerances, T2, cutting validity and stable matching. T2 alone can pass with incomplete correspondence.

## Development results

| Choice | Switched | Own errors | New own errors | Fixed reference errors | Newly broken | Verified |
|---|---:|---:|---:|---:|---:|---:|
| Median | 0 | 112 | 0 | 999 | 0 | 111 |
| Independent Subset | 248 | 91 | 0 | 999 | 45 | 111 |
| Linked Second | 327 | 227 | 141 | 1,024 | 88 | 113 |
| Linked Count | 267 | 95 | 6 | 1,004 | 56 | 113 |
| Linked Subset | 263 | 104 | 0 | 1,003 | 55 | 113 |
| Linked Mass | 280 | 98 | 0 | 1,002 | 59 | 113 |

The [full table](../reports/ratio_selection.csv) counts each method's newly failed addresses relative to the median. Count permits a predicted error to move. Subset eliminated those new predicted errors but still repaired 51 and broke 55 independent requests. The change in reference errors per input was +0.008 with a 95% paired bootstrap interval of −0.068 to +0.084. The pre-specified criterion required retaining the two additional verifications with at most 999 independent violations. Linked Subset missed the latter condition.

[Rematching](../reports/ratio_rematch.csv) found two verification gains and no losses. Both gains were on training-seen topologies with nonmodal gathers. The 111 unseen topologies retained four verified designs. T2 gained four and lost one. Mean contour IoU fell from .700177 to .698969 (paired change −.001207, 95% interval −.001788 to −.000666). Pairing F1 changed by +.000512 (−.003566 to +.004542). After projection, 139 initial stitch matches were lost and 82 reassigned under Linked Subset, versus 46 and 18 with the median. These are correspondence changes in the evaluator, even though the generated stitching graph stayed fixed.

The [intervals](../reports/ratio_selection_pairs.csv) use 10,000 paired resamples by design with seed 1212, conditional on one model fit. The candidate lists had already been studied on this development set. We retain the original median. Self-consistency is useful for auditing a proposed program, but this selection criterion does not preserve the independent design requirements.

## Reproduction

Use the [candidate archives](ratio-set-coverage.md#reproduction) with the same variables. Use a fresh Rsel directory in the server home. The selector has no argument for reference annotations or grades.

```bash
set -e
run_both scripts/select_ratio_program.py "$F/draw" "$Balloc/draw" "$Rset/programs" "$Rsel/blind"
run_both scripts/grade_selected_program.py "$PAIR" "$REF" "$Balloc/draw" "$Balloc/grade" "$Balloc/capacity" "$Rset/programs" "$Rset/grade" "$Rsel/blind" "$Rsel/grade"
cmp "$Rsel/grade/all/selection.csv" reports/ratio_selection.csv
cmp "$Rsel/grade/all/rematch.csv" reports/ratio_rematch.csv
cmp "$Rsel/grade/all/paired.csv" reports/ratio_selection_pairs.csv
PYTHONPATH="scripts:." python -B -m pytest -q -p no:cacheprovider tests/test_select_ratio_program.py tests/test_ratio_selection_tables.py
```
