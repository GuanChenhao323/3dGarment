# Joint prediction of unstitched edge counts

## Scope

This development experiment tests whether a model can recover several missing boundary subdivisions together. It starts from the plain generator's own image-conditioned action stream, including predicted panels, stitch pairs and orientations. The two heads can change the number of consecutive free edges. They cannot introduce new stitch partners, reorder panels or change the reduced stream. Four original generation failures remain failures throughout. Reference data enter only for scoring and the two explicitly privileged diagnostics below.

## Reproduction

Follow [visual queries and free runs](visual-query.md) through the reference reachability audit and [the paired readout](pair-readout.md) through the bounded gather experiment. Use the same server environment, single-threaded CPU, home output root and frozen development manifest. The 128-training-example pilot exhausted the token limit on all 32 evaluation images, so the first eight full-model cases are an essential additional check. Run from the repository root with Bash.

```bash
set -e
for part in pilot full; do
  d="$OUT/anonymous/$part"
  a="$d/joint"
  inputs=("$FEATURES" "$d/data" "$d/fit" "$d/plain")
  base=("$PAIR" "$REF" "$d/pred" "$d/score" "$d/plain_pred")
  audit=()
  if [ "$part" = full ]; then audit=(--audit "$d/free_runs/audit/all"); fi
  python -B scripts/train_joint_runs.py "${inputs[@]}" "$a/fit"
  for flag in --first ""; do
    python -B scripts/predict_joint_runs.py "${inputs[@]}" "$d/plain_pred" "$a/fit" "$a/pred" $flag
  done
  for flag in --first ""; do
    for mode in "" --full; do
      python -B scripts/score_joint_runs.py "${base[@]}" "$d/free_runs/score" "$a/pred" "$a/score" "${audit[@]}" $flag $mode
    done
  done
  for flag in --first ""; do
    python -B scripts/select_joint_runs.py "${inputs[@]}" "$d/plain_pred" "$a/pred" "$a/select" $flag
  done
  for flag in --first ""; do
    python -B scripts/score_selected_runs.py "$PAIR" "$REF" "$a/pred" "$a/score" "$a/select" "$a/selection" $flag
  done
done
r="$d/readout"
for phase in free diagnostic; do
  opts=()
  if [ "$phase" = diagnostic ]; then opts=(--reference "$a/score"); fi
  for flag in --first ""; do
    python -B scripts/solve_joint_runs.py "${inputs[@]}" "$d/plain_pred" "$r/fit" "$a/pred" "$a/select" "$a/solve" "${opts[@]}" $flag
  done
done
for flag in --first ""; do
  for mode in "" --full; do
    python -B scripts/grade_joint_runs.py "$PAIR" "$REF" "$a/pred" "$a/score" "$r/bounded_score" "$a/solve" "$a/grade" $flag $mode
  done
done
for part in first all; do
  flag=""
  if [ "$part" = first ]; then flag=--first; fi
  python -B scripts/audit_joint_alignment.py "$PAIR" "$a/pred" "$a/grade" "$a/score" "$a/audit/$part" $flag
done
```

## Candidate recall and selection

Both 64-unit GRUs process the same sequence of frozen 288-dimensional run features. Initialization, batches, optimizer and 18 epochs match. The independent model always embeds a zero previous count. The joint model receives the preceding training count during training and the preceding proposal during beam search. We keep at most eight legal sequences, inserting the original at the end if absent. The frozen image model redraws each alternative. The two [candidate pools](../reports/joint_run_pool_500.csv) contain 3,968 parsed sequences each. Distinct topology counts are summed within designs.

| Outcome on 500 images | Independent | Joint |
|---|---:|---:|
| Exact graph anywhere in beam | 156 | 187 |
| Exact graph among first four | 148 | 176 |
| Exact graph at rank one | 129 | 130 |
| Exact graph after generator likelihood ranking | 129 | 130 |
| Any exact graph on 52 reachable multi-run failures | 8 | 38 |
| Any exact graph on 8 reachable unseen failures | 0 | 0 |

The [paired gain in candidate recall](../reports/joint_run_contrasts_500.csv) was 31 wins and zero losses, or 6.2 percentage points (95% design bootstrap interval 4.2 to 8.4). These gains span 20 reference topologies with at most four wins in one topology. Ranking by the sum of generator action log probabilities loses the one unseen success in each arm. See [all selected outcomes](../reports/joint_run_summary_500.csv).

Of 500 designs, 411 have at least one training-supported joint candidate and 294 have at least two. [Training frequency, nearest image, mean image and latent prototype](../reports/joint_run_selection_summary_500.csv) give 131, 121, 84 and 110 exact graphs. Cyclically shifting images gives 119, 78 and 81 for the three image selectors. The learned latent prototype [gains 38 and loses 9](../reports/joint_run_selection_contrasts_500.csv) against the shifted control. Training frequency still yields more exact graphs. These comparisons reuse the development set and cannot establish generalization.

## Geometry after graph recovery

We re-predict relations on changed drawings and apply the same 10 mm bounded projection, cutting checks and independent correspondence audit. For the privileged selection diagnostic, replace an incorrect original graph with the first exact joint candidate if available. This gives 58 substitutions. The following [rematched outcomes](../reports/joint_run_seam_summary_500.csv) use the program-supervised head. See also the [paired differences](../reports/joint_run_seam_contrasts_500.csv).

| Selection | Verified | Verified and exact | T2 |
|---|---:|---:|---:|
| Original | 58 | 38 | 97 |
| Joint top choice | 59 | 38 | 98 |
| Training frequency | 60 | 39 | 99 |
| Privileged selection | 66 | 64 | 96 |

Among the 58 substitutions, 41 have complete initial correspondence. Equality, measured and program policies verify the same 26. The second privileged diagnostic searches cyclic successor and partner mappings with flip consistency, then assigns independent components at minimum cost. Under the most favorable reference assignment, [25 designs fail even an isolated length bound](../reports/joint_run_alignment_summary_500.csv) and two more fail the simultaneous constraints. Of 31 feasible designs, 30 have a cut-clean minimum-radius witness. An invalid witness does not exclude another valid solution. Only four of the 17 incomplete matches are feasible. These limits concern this deformation family. The [cluster counts](../reports/joint_run_alignment_clusters_500.csv) describe concentration by reference topology. A better selector alone cannot remove the observed geometric obstruction.
