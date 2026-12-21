# When does a better sewing graph improve a pattern?

On 500 development images, conditioning contact prediction on both panels existing recovered 19 more complete sewing orders than treating every absent panel as evidence against a join. Only two more designs passed both the geometric checks and the full instruction check. The earlier Coupled generator retained higher mean panel overlap and stitch F1. We keep it as the comparison method.

![Success counts at each stage](../paper/contact_programs.svg)

## Predicting panel contacts from an image

A panel may be absent because a design has no sleeve. Counting every such example as evidence that a sleeve and a bodice should be disconnected can weaken a connection prediction when both do occur. [Local](conditional-contact-images.md) learns the distribution of stitch counts for a panel pair from examples containing both panels. Unconditional includes zeros from missing operands. The two share the same image, generated panel roster, kernel and ridge penalty. Shift replaces the contact image with the next image in cyclic order and retains the roster. All methods use 10,000 training examples. Graph success requires all panels, partners and multiplicities up to renaming.

**Input correction.** The first 1,440 coordinates came from a random projection of pooled visual features. Their six blocks had no spatial interpretation. We retained that [control](../reports/contact_image_scores.csv) and [checked the ordered render hashes](contact-image-channels.md) before repeating the planned 12 by 12 grid test. Tower quadrants and the equal-weight average of the two kernels followed this discovery. The combined representation was selected for a development diagnostic after inspecting graph performance.

| Image representation | Unconditional | Local | Gained | Lost |
|---|---:|---:|---:|---:|
| Image cells | 235 | 263 | 29 | 1 |
| Visual tower quadrants | 298 | 313 | 21 | 6 |
| Mean of both kernels | 306 | 325 | 28 | 9 |

For the combined kernels the change was +3.80 percentage points (95% interval +1.56 to +6.17, 10,000 bootstrap draws over 325 signed contour groups). Local missed fewer named contacts (635 versus 853) but added more erroneous ones (391 versus 283). Shift recovered 97 graphs. Against Coupled, Local gained 52 and lost 48. On 42 graphs absent from training, it recovered three versus six for Coupled. None of the spatial methods met the [promotion rule](../reports/spatial_contact_image_gate.csv). [Scores](../reports/spatial_contact_image_scores.csv) · [Paired changes](../reports/spatial_contact_image_pairs.csv)

## Following the same designs into the solver

We [assigned actual edges and orientations](contact-image-programs.md) and used the [Partners rule](free-positions-results.md) for free edges. Coupled here includes that same rule. Local had 16 infeasible assignments and Unconditional had 12. Each failure counts as zero, including for mean fidelity. The 28 graph gains and nine losses gave exactly the same signed order gains and losses. Of the 28 gains, 16 recovered every contour position, 11 recovered all operation types, ten also recovered direction and three also recovered all numerical fields within 3 mm. Full programs gained three and lost one (+0.40 points, −0.38 to +1.24). The discrete correspondence permits cyclic relabeling. Geometric matching is a separate evaluation.

[Orders and instructions](../reports/contact_program_scores.csv) · [Graph transitions](../reports/contact_program_changes.csv) · [Intervals](../reports/contact_program_pairs.csv)

Each layout uses the same raw drawing across rules, a maximum displacement of 10 mm, and independent reference checks. We reused byte-matched predictions and computed 268 new drawings. Verified requires T2, complete correspondence, the cut and directed reference checks and stable rematching. The last count additionally requires correct and satisfied instructions. The raw row measures the unmodified drawing. A raw score of zero on the joint endpoint does not test whether a model can emit instructions.

| Layout | Rule | T2 | Verified | Verified with full program | Mean IoU | Stitch F1 |
|---|---|---:|---:|---:|---:|---:|
| Coupled | Predicted | 116 | 78 | 75 | .741835 | .760736 |
| Unconditional | Predicted | 111 | 80 | 75 | .716803 | .736054 |
| Local | Raw | 0 | 0 | 0 | .718354 | .740204 |
| Local | Equality | 98 | 67 | 36 | .714355 | .736428 |
| Local | Training mode | 106 | 85 | 65 | .715499 | .733560 |
| Local | Predicted | 112 | 82 | 77 | .715916 | .736403 |

Of the 28 recovered orders, five had complete geometric correspondence. Two passed verification with the full program, accounting for the entire net gain over Unconditional (+0.40 points, 0 to +1.05). On identical Local geometry, predicted instructions gained 12 verified full programs over the mode with no loss (+2.40 points, +1.04 to +3.97). Verification alone gained four and lost seven (−0.60 points, −3.33 to +1.32). T2 gained nine and lost three. The predicted solver corrected 4,450 initially failing matched seams and introduced 87 failures, leaving 1,978 of 9,478 over tolerance. The mode corrected 4,363 and introduced 114. A count of repaired seams cannot establish whole-garment success.

Relative to Coupled the Local predicted solution lost .025919 mean IoU and .024333 F1. In a post hoc [decomposition](../reports/contact_generation_effects.csv), the 16 rejections contributed −.022544 and −.019876. The other 484 contributed −.003375 (−.008460 to +.001297) and −.004457 (−.016647 to +.007420). Each contribution uses the original 500 denominator. Reverting only infeasible predictions to Coupled would remove the first contribution without changing verified full programs. No method verified a design on the 42 unfamiliar graphs.

[Drawings](../reports/contact_drawings.csv) · [Paired intervals](../reports/contact_drawing_pairs.csv) · [Transitions](../reports/contact_drawing_effects.csv)

## What limits the unfamiliar designs?

We allowed the evaluator to choose from all distinct graphs per image across the three feature sets, excluding Shift. Among [324 proposals for 42 images](../reports/spatial_contact_union.csv), eleven proposals on ten images matched. With the same decoder, at most eight images yielded the right order, one the correct types and none a [full program](../reports/contact_program_ceiling.csv). This bound concerns this pool and decoder only. The 42 are a training split defined by multigraph novelty. They do not establish coverage outside the source component library.

A [second reader](contact-instructions.md) predicts a vector for each panel pair indexed by sewn rank. Among 9,755 training groups with multiple nonzero operations, only two differed in numeric setting within the group. We tested a common value without assuming a shared drafting variable. Joint and independent decisions differed on 194 Local images and gave identical full-program verdicts (113/500). The original reader recovered more complete directed assignments (193 versus 169) and full programs (115 versus 113). [Reader scores](../reports/contact_request_scores.csv) · [Paired comparisons](../reports/contact_request_pairs.csv) · [Assisted results](../reports/contact_request_ceiling.csv)

[Swapping only amounts](contact-amount-cross.md) where the two readers agreed on operation and direction changed 2,234 entries in 387 designs. On 215 images with a direct panel-name and sewn-rank correspondence, it fixed 63 and harmed 44 of 4,417 stitches. Across all 500, it gained three full programs and lost five. At positions where all four candidate readers agreed on roles, transfer from Joint and frequency each produced 115 full programs. We retained the original reader. [Transfers](../reports/contact_cross_scores.csv) · [Changes](../reports/contact_cross_pairs.csv) · [Decision](../reports/contact_cross_gate.csv)

## Holding the program fixed across five layouts

The [failure paths](../reports/contact_failure_paths.csv) follow a fixed sequence of checks. For Coupled with Partners, 113 designs recovered the full program under cyclic alignment. In 78 of those the same correspondence also gave an exact contour. Of these 78, only 68 obtained complete geometric correspondence. All 68 retained the full rule under that mapping, 55 passed T2 and 54 passed verification and execution. On the other 35 with a correct cyclic program, 22 obtained complete correspondence and 21 reached the final endpoint.

We let the evaluator choose among Source, Roles, Partners, Separate and Joint drawings for each image. All preserve ranked stitches and instructions while changing free positions and regenerating coordinates. For each endpoint, a single drawing must meet all its conditions. The upper bound increased verified full programs from 75 to 77, with no recovery among the 78 initially exact programs. One additional success came from the other 35 and one from the 387 that failed the discrete program test. The latter success illustrates a difference between cyclic and geometric correspondence. Pooling cannot separate the contributions of continuous coordinates and free positions.

For Local, 82 designs had both correct instructions and exact contours. Only 70 achieved complete geometric correspondence, 57 passed T2 and 56 reached verification with execution. The next diagnostic should hold the edge addresses and instructions fixed while changing continuous placement. These observations reuse development inputs. The [reserved comparison](reserved-e1.md) evaluates separately trained generators.

## Reproduction

Start with the [environment and shell arrays](heldout-choice-replay.md#commands-on-the-research-server), the archived image features, the [S25](sewn-neighbors-results.md) and [S26](free-positions-results.md) inputs and their sealed predictions. These commands require the private research server. Keep generated cases, input features, references and proof files there. Only the aggregate tables and chart belong in Git.

```bash
s=experiments/structure
rel="$v/plain_fb1ddfe/transfer_e1629c4"
relations="$rel/full/relations"
fit="$rel/vertex_d795ce8/receiver_7aedf34/full"
vectors="$rel/vertex_d795ce8/receiver_7aedf34/inverse_4ea3e58/prefix_7cc0a1b6/address_855d7633/plan_9a7eafd1/check_78a3613/order_89582e3/assign_d5dd1276/parts_1e4b200b/blind_c33a0efc/verify_41557e29/pool_8aca902a/vectors_81af82e1/full"

twice() {
    "${cpu[@]}" "$@" --first
    "${cpu[@]}" "$@"
}
grade() {
    twice "$s/$1.py" "$star" "$paired" "$refs"
}
"${cpu[@]}" "$s/conditional_contact_images.py" "${args[0]}" "$star" "$paired"
grade evaluate_contact_images
"${cpu[@]}" "$s/spatial_contact_images.py" "${args[0]}" "$star" "$paired" "$v/features" "$v/../features"
grade evaluate_spatial_contacts
twice "$s/decode_spatial_contacts.py" "${args[@]}"
twice "$s/decode_spatial_contacts.py" "${args[@]}" --oracle
grade evaluate_contact_programs
twice "$s/draw_contact_programs.py" "${args[@]}" "$relations" "$fit" "$vectors"
grade grade_contact_drawings
"${cpu[@]}" "$s/contact_instructions.py" "${args[0]}" "$star" "$paired" "$v/features" "$v/../features"
grade evaluate_contact_instructions
grade cross_contact_amounts
"${cpu[@]}" "$s/check_contact_drawings.py" "$star" "$paired" "$refs" --published
"${cpu[@]}" "$s/trace_contact_failures.py" "$star" "$paired" "$refs" --published
python -B -m experiments.structure.plot_contact_programs
```

Use empty output stages for fresh predictions. For an existing archive, pass `--published` to each of the six grading commands instead of running twice. The geometry grader reruns continuous evaluation. The shorter check_contact_drawings command validates pilot and full receipts, checks score identities against the source files and rebuilds all aggregate geometry tables without repeating continuous grading. Each private case has an ordered rank in the same frozen cohort. The table gives Git revisions and SHA-256 prefixes of the pilot and full receipts.

| Stage | Revision | Pilot | Full |
|---|---|---|---|
| Projection | 23976266 | ab2bd7c9 | 6d3eb8b2 |
| Projection scores | 1f6fe417 | 05fc3de6 | fd918825 |
| Spatial variants | 652540d5 | ca68bf3f | 53efdedc |
| Spatial scores | 5de8f0fb | 302cd58f | 02a3dfd9 |
| Orders | 40c613d9 | af1871a8 | cce29c1a |
| Assisted orders | 40c613d9 | b25cd31c | 67d89ee2 |
| Order scores | 9abe3ece | 19274649 | 54752d05 |
| Drawings | 733210e8 | a6e1328f | e187ed0f |
| Geometry scores | 31be5052 | 6b648dfe | e2a5c956 |
| Grouped instructions | 12f559f1 | f887d517 | 03eb765b |
| Assisted instructions | 12f559f1 | 7a9f7770 | 06d9ebd9 |
| Instruction scores | c2548f11 | 982a5efc | 51de038e |
| Numeric transfer | 1850d906 | f8c6637e | b702fbc1 |
