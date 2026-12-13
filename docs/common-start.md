# Identical start and displacement budget

[Earlier comparisons](geometry-controls.md) allowed the rule to influence panel closure. Here the original image-only Plain search produces all panel vectors and stitch actions. Free closure integrates each panel independently of the rules. Every method begins at these same vertices, addresses and initial correspondences. All comparisons include the 15 generation rejections among 500 development inputs. No formal test input is used.

## Interventions

* Raw retains the independent closure. Post uses the existing equal-length projection.
* Separate uses the [signed material head](signed-feed.md) trained on local program decisions. Margin has the same predictions and uses a 2.99 mm slack target for every instruction. Separate targets zero residual on predicted gathers and 2.99 mm on equalities. These are soft objectives. All arms use the same 3 mm acceptance tolerance.
* Coupled and Measured share the joint scoring loss. Only the training labels differ. Coupled uses the declared program and Measured uses labels inferred from lengths. Threshold applies the [geometric rule](geometry-controls.md) to pre-closure lengths.
* Declared is a scoring diagnostic. It transfers reference operations to matched pairs, preserving direction, and assigns equality to unmatched predicted pairs. It uses the same projection as Separate. It does not determine any generator choice and cannot restore missing edges. It is not an optimum over all possible vertex movements.

The fixed solver constrains the L1 displacement of each vertex to at most 10 mm from its original closed position and checks the result after replay. Fixed-address errors compare the directed reference operation against the same matched pair before and after projection. Complete requires full one-to-one matching of the two stitch sets. T2 retains the original treatment of unmatched predictions. Verified additionally requires complete matching, directed success, cutting checks and stable correspondence after independent rematching. The [original protocol discussion](geometry-controls.md#why-t2-differs) explains why these criteria can disagree.

## Reproduction

Follow the [geometry control setup](geometry-controls.md#reproduction) through its independent grading step. With the same frozen inputs, set J to a fresh directory under the server home. The first command only consumes predictions. The grading command is the sole source of the Declared diagnostic.

```bash
set -e
run_both() {
  "${py[@]}" "$@" --first
  "${py[@]}" "$@"
}
run_both scripts/project_common_start.py "$H/draw" "$F/draw" "$J/blind"
run_both scripts/grade_common_start.py "$PAIR" "$REF" "$H/draw" "$F/draw" "$J/blind" "$H/grade" "$F/grade" "$G/grade" "$J/grade"
```

Run the [local material tests](paired-runs.md#reproduction) from these archives.
