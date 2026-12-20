# Replaying the single-choice experiment

[Decision rule](heldout-choice.md) · [Source proposals](length-before-links-results.md) · [Instruction readout and archival check](seam-probability-results.md) · [Run log](../reports/daily/2026-12-20.md)

The extra planner provides errors on images outside its own training subset. The selector transfers from this 8,000-image planner to an existing planner trained on 10,000 images. Both share the frozen visual feature pipeline. This split tests transfer between those two fitted models. It neither creates a new independent test set nor matches the total training compute of the original planner. The 500 evaluation images have been examined in prior development. The separate [reserved experiment](reserved-e1.md) stays untouched.

## What is fitted

For each informative training image we subtract the within-list mean of each feature and divide by its training RMS with a floor of 0.001. For a plan with feature vector x the logit is the dot product of x and w. Minimize the sum over images of log-sum-exp over all plans minus the mean logit of the correct plans, plus half the squared Euclidean norm of w. A list with no correct plan supplies no preference. A list of only correct plans also supplies no preference. Both remain in the accounting. Index ties favor the earlier plan.

This is a form of [discriminative reranking](https://aclanthology.org/J05-1003/). The normalized score objective is related to [ListNet](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/tr-2007-40.pdf#page=4). Here only successful plans receive target mass, uniform over ties. The learned weights do not identify causal effects. For example, unchanged groups contribute a constant across the list to summed regrets. After centering, the sum over all groups and the sum over disputed groups then coincide. Repeated columns affect the effective penalty. The largest local regret can still differ across the two summaries.

In the training report, `full` counts four-entry lists and `unavailable` includes empty ones. Rank counts may overlap. In development tables the method `full` is the selector using all features. The endpoint `full` requires correct signed order, instructions, direction and numerical tolerance with the archived instruction reader. It does not require recovery of the entire discrete contour, reported separately as `exact`. No continuous drawing or simulation is scored here. Paired differences are Full minus each control in parts per million, resampling reference contour groups 10,000 times. Subsets overlap.

## Commands on the research server

Use the existing private image features, sealed four-plan lists and independent per-candidate checks. Run from the repository root. All artifacts reside under the user's home. Only aggregate tables may be published. A new fit requires new output directories. Never run these steps concurrently with the existing worker.

```bash
set -eo pipefail
umask 077
export PYTHONPATH="$PWD:$PWD/scripts:$HOME/GarmentCode"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
export TMPDIR="$(mktemp -d "$HOME/intent-check.XXXXXXXX")"
trap 'rmdir "$TMPDIR"' EXIT
v="$HOME/sim_outputs/visual_a15c70a/frozen_e127656"
f="$v/project_6eb8869/full"
paired="$HOME/sim_outputs/stitch_program_0f9e492/paired"
refs="$HOME/sim_outputs/sft/freeze_v2_len/sft.val.jsonl"
star="$HOME/sim_outputs/anonymous_e786812/boundary_projected_99f89d8a/conditional_131e9c7c"
args=("$f/features" "$f/data" "$f/fit" "$v/plain_fb1ddfe/full/fit" "$star" "$paired")
cpu=(nice -n19 "$HOME/venvs/sewable/bin/python" -B)
"${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_choice_evidence.py tests/test_list_choice.py
```

For a fresh run only, use the following sequence. The two-epoch pilot is for software checks only. The full generator checks completed file receipts on restart. Training labels are assigned once all lists are sealed. The archived development grades are joined only after the 500 selections are sealed.

```bash
for stage in fit_shadow_planner propose_shadow_lists; do
  "${cpu[@]}" "scripts/$stage.py" "${args[@]}" --small
done
"${cpu[@]}" scripts/learn_list_choice.py "${args[@]}" --small --first
"${cpu[@]}" scripts/learn_list_choice.py "${args[@]}" --small
"${cpu[@]}" scripts/fit_shadow_planner.py "${args[@]}"
for stage in propose_shadow_lists learn_list_choice apply_list_choice; do
  "${cpu[@]}" "scripts/$stage.py" "${args[@]}" --first
  "${cpu[@]}" "scripts/$stage.py" "${args[@]}"
  if [[ "$stage" == learn_list_choice ]]; then
    "${cpu[@]}" scripts/learn_list_choice.py "${args[@]}" --verify
  fi
done
"${cpu[@]}" scripts/grade_list_choice.py "$star" "$paired" "$refs" --first
"${cpu[@]}" scripts/grade_list_choice.py "$star" "$paired" "$refs"
```

On a completed run with the aggregate files in Git, use the environment above and the checks below. The selection commands compare recomputed choices to existing records. They refuse to replace different predictions.

```bash
"${cpu[@]}" scripts/learn_list_choice.py "${args[@]}" --verify
"${cpu[@]}" scripts/apply_list_choice.py "${args[@]}" --first
"${cpu[@]}" scripts/apply_list_choice.py "${args[@]}"
"${cpu[@]}" scripts/grade_list_choice.py "$star" "$paired" "$refs" --published
```
