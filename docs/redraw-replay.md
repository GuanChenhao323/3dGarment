# Reproducing the cross-generator comparisons

Use the [original private directories and twice function](typed-links-results.md#replay), then the [8B validation and lookup paths](cross-generator-results.md#replay). These commands require the 500 sealed development predictions and the original Joint control. No GPU or shared image directory is required for replay from those predictions. Use CPU inference with a single numerical thread. Start from the project root in the research environment. Keep all per-design archives under the user's private output directory.

## Structural inputs and independent scoring

The original 8B Geometry and Program models proposed independent panel graphs. After parsing the geometry, only the sorted sequence of panel boundary operations, the pair addresses and the orientation flags enter the drawing model alongside its own feature of the image. We retain an edge where two consecutive edges point to the same neighbor. A self-stitch uses two distinct edge addresses. The anonymous stream has no panel names as tokens, though sorting by predicted names imparts order information.

Use fresh output directories under the existing study root. Repeating an already sealed run is unnecessary. The drawing and grading pilots each use ranks 1–8 and 113–120. The blind drawing pilot reproduces the original Joint outputs. The grading pilot independently recomputes the Separate control scores and correspondence records. Both full runs must reproduce the pilot records.

```bash
a="$v/plain_fb1ddfe/transfer_e1629c4"
rc="$a/vertex_d795ce8/receiver_7aedf34"
pool="$rc/inverse_4ea3e58/prefix_7cc0a1b6/address_855d7633/plan_9a7eafd1/check_78a3613/order_89582e3/assign_d5dd1276/parts_1e4b200b/blind_c33a0efc/verify_41557e29/pool_8aca902a"
vec="$pool/vectors_81af82e1"
heads=("$a/full/relations" "$rc/full" "$vec/full" "$vec/signed_a9dc136e/full")
twice scripts/redraw_drafts.py "${d[@]}" "${heads[@]}" "$star" "$val"
twice scripts/grade_redraw.py "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/summarize_redraw.py "$star"
```

The primary comparison fixes the downstream network. Comparing a redrawn 8B proposal to its own native output replaces both the geometry and the instructions. The archived native Geometry score uses Procedure and Program uses emitted operations. The redraws use Separate on both proposals. Using the union of two outputs is a reference-assisted diagnostic.

## Separating neighboring panels from additional stitches

After sealing the two alternative streams, the following independent analysis uses their topology only. It does not need or open any partial redraw grades.

```bash
twice scripts/seam_multiplicity.py "$star" "$paired" "$refs"
twice scripts/plan_presence_mass.py "${d[@]}" "$star"
twice scripts/grade_presence_mass.py "$star" "$paired" "$refs"
```

Presence fitting is unchanged. The candidate logits are calculated from the Joint checkpoint. The first plan can come from the archived decoder only after objective and action replay. Shift adds the next image's active-state bonus to the current image's original logits. It never shifts the current mask or the current image's underlying scores.

## Published checks

```bash
nice -n19 "$py" -B scripts/summarize_redraw.py "$star" --published
nice -n19 "$py" -B scripts/seam_multiplicity.py "$star" "$paired" "$refs" --published
nice -n19 "$py" -B scripts/grade_presence_mass.py "$star" "$paired" "$refs" --published
"$py" -B -m pytest -q -p no:cacheprovider tests/test_published_cross_generator.py
```

The last check uses public totals only. Recomputing the underlying paired samples requires the private archives. All CSV fields for IoU, F1 and paired effects are scaled by one million. Zero success on a rejected plan counts in the full denominator.
