# S349. Earlier commands add four joint passes and thirteen cutting failures

[Design](joint-command-drawings.md) · [Scores](../reports/joint_timing_scores.csv) · [Paired changes](../reports/joint_timing_pairs.csv) · [Correspondences](../reports/joint_timing_maps.csv) · [Decision](../reports/joint_timing_gate.csv)

All arms start with the same image-generated Joint topology and predicted stitch pairs. A uses the image-conditioned operation count head and local assignment. M uses the most frequent refinement learned for each structural option. E requests equality. For Coupled the first letter selects the instruction input to the coordinate model and the second selects the instruction list for projection. Free uses the S329 coordinate model. The comparison with Free changes the coordinate model as well as the information flow.

## All 500 attempts

| Policy | Complete match | Full commands | Self pass | T2 | Complete T2 | Verified | Joint | Cut failures | IoU | Stitch F1 | Chamfer mm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AA |199|103|474|173|123|108|102|85|.742787|.768351|20.448|
| MA |194|103|265|152|114|109|98|72|.737611|.772706|17.676|
| AM |199|95|267|150|112|109|94|84|.740716|.771757|17.610|
| MM |194|95|478|153|113|108|94|75|.737378|.760067|17.788|
| AE |199|40|198|159|77|98|40|85|.739696|.770014|17.695|
| Free A |191|103|145|115|95|87|82|75|.744822|.769722|16.576|

There were no rejections or solver failures. All numbers include missing reference correspondences. The primary comparison AA versus MA varies only the commands used to draw coordinates. It gained four joint passes without a loss (+0.80 percentage points, 95% contour interval +0.19 to +1.68). T2 gained 27 and lost six. Complete T2 gained 14 and lost five. Independent verification gained six and lost seven. Thus an increase of 209 designs obeying their own instructions did not translate into more independently verified designs.

The primary comparison failed three criteria. It gained fewer than five joint passes. Cutting failures increased by 13 (18 new, five removed). Mean stitch F1 declined by .004356, exceeding the .002 margin. Mean IoU increased by .005175. We retain the previous method. [S350](chamfer-change.md) investigates the large contour distance on AA. The aggregate includes all cases.

## What changes with the initial drawing?

A and M differed on 270 designs. All 270 changed the starting drawing, and 137 changed the initial geometric transfer. Two of four additional joint passes occurred under unchanged transfer and two under changed transfer. Of the 13 net additional cutting failures, 11 were in the changed-transfer stratum. This is a retrospective partition. It does not show that rematching caused the defects. The maximum vertex displacement between alternative starting positions was 703.199 mm L1. The 10 mm budget applies to projection from each respective starting position.

On 111 unfamiliar contours, AA had seven joint passes versus six for MA and one for Free A. On 42 unfamiliar graphs all three had one. Among the 27 previously selected execution failures, AA passed jointly on 17, MA on 16 and Free A on zero by selection. A and M differed on just three of those 27. Most of the improvement on this subset is shared by both Coupled conditions.

Holding the A drawing fixed, AA gained eight joint passes and lost none against AM (+1.60 points, +0.41 to +3.11) but independently verified one fewer. Against Free A, AA gained 22 joint passes and lost two. That comparison cannot isolate command timing. All contrasts concern development images. They leave the reserved 2,000-design test unchanged.

## Reproduction

Use the [S324 paths](count-conditioned-drawings-results.md#reproduction), S329 and S345 outputs. Run each production command first without flags, then in separate runs with `--published` and `--full`. For complete numerical replay append `--full --published`. The last two commands verify stored record hashes, source links and public tables without a new geometric run.

```bash
python -m experiments.structure.draw_joint_conditions "$ft" "$data" "$serial" "$plain" "$relations" "$receiver/full" "$vectors/full" "$vectors/signed_a9dc136e/full" "$star" "$paired"
python -m experiments.structure.grade_joint_conditions "$star" "$paired" "$refs" "$(sha256sum "$star/joint_command_draw/all/done.json"|cut -d' ' -f1)"
python -m experiments.structure.verify_assignment_studies "$star" joint_draw "$(sha256sum "$star/joint_command_draw/all/done.json"|cut -d" " -f1)"
python -m experiments.structure.verify_assignment_studies "$star" joint_grade "$(sha256sum "$star/grade_joint_command_draw/all/done.json"|cut -d" " -f1)"
```

The first eight generations and grades reproduced, with receipts fb230d41 and 9499e8f1. Generation f4a4b103 yielded 457704a5. Scoring 0ec31c4f yielded e4f3fa5f. All 500 sealed predictions and grades were checked using e554ddbf. The 1,297 newly computed projections exclude reuses within and across studies.
