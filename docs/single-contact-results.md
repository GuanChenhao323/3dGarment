# S285. A single change of partner leaves most incorrect contacts unresolved

[Protocol](single-contact.md) · [Edit test](../experiments/structure/single_contact.py) · [Evaluation](../experiments/structure/grade_single_contact.py) · [Counts](../reports/single_contact.csv)

Of the 42 new multigraphs in [S284](seam-subdivision-results.md), 18 drawings have the wrong panel count. Ten already match the reference contacts when repeated stitches are counted only once. For the other 14, we asked how many admit one edit to the contact graph with the benefit of knowing the reference. The test allows any anonymous panel correspondence and ignores order, multiplicity, geometry and instructions.

| Equal panel count, incorrect contacts | Cases | Equal after dropping loops | One cross-panel edit preserving loops | Beyond one even after dropping loops |
|---|---:|---:|---:|---:|
| All development | 66 | 8 | 13 | 44 |
| Unfamiliar contour | 29 | 3 | 8 | 18 |
| Unfamiliar multigraph | 14 | 2 | 2 | 10 |

Columns are separate tests. For the 66 on all drawings, one further example admits one inter-panel edit only after dropping loops. Both one-edit cases on new graphs lacked a connection. Zero could be recovered by replacing one pair, whether one or both endpoints changed. Two others have the same graph when self joins are ignored. The remaining ten have a different loopless contact graph even after allowing a single edit.

With all self joins fixed, changing at most one cross-panel contact can recover at most 12 of the 42 graphs at this coarse resolution, including the ten already correct. This is an upper bound on graph coverage for this intervention. It does not predict an improvement on the original stitch or joint score. No change was applied at inference. The registered thresholds for either a self-join predictor or a single contact edit were both missed. The next generator should jointly propose the panel set and multiple contacts. Its benefit should be measured against the original image planner with the same downstream rules and geometry, retaining every image.

## Why the test handles panel permutations

Keep every node and one edge for each contact. For an addition or deletion, enumerate all non-loop deletions on the larger graph and check equality up to relabeling. For a replacement, delete one non-loop edge on each side and test for a common isomorphism. Marking a retained endpoint on both sides forces the same mapping to keep that endpoint. The unmarked comparison allows both to change. If a one-edit mapping existed it would occur in these enumerations. Degree and loop signatures prune impossible pairs only. Dropping all loops and repeating gives a separate test where even the locations of self joins may change.

## Replay

Use [S284](seam-subdivision-results.md#replay) and the same archive at `a4ff2798`. All original S284 scores and input bindings are checked per drawing. In the table file, `correct` always counts the original contact matches, `equal` counts additional matches after ignoring loops and `roster` denotes a different panel count.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -p no:cacheprovider -q tests/test_single_contact.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_single_contact "$star" "$paired" "$refs"
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_single_contact "$star" "$paired" "$refs" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_single_contact "$star" "$paired" "$refs" --full
sha256sum "$star/single_contact"/{first,all}/done.json
```

Pilot receipt `d88845023e88a817e4a9591db3e3e5c9799cc70ac890140b7410a98da573906a`. Full receipt `f3b1e93e8d28463780282a537a354bf4b5c897f4ab186de3aed6a85bce6b27b0`.
