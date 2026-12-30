# S352. Linked perturbations add four graph hits without improving unfamiliar coverage

[Protocol](linked-layouts.md) · [Availability](../reports/linked_layout_scores.csv) · [Paired changes](../reports/linked_layout_pairs.csv) · [Decision](../reports/linked_layout_gate.csv)

We kept the original Joint prediction and added three alternatives per image. Each alternative excluded earlier named graphs, specified by panel presence and seam multiplicities. Panel renaming can still make two of these graphs structurally equivalent. Ranked scores legal alternatives using the unmodified image model. Linked adds correlated variation estimated from the 10,000 training layouts. Permuted uses exactly the same three perturbed score vectors within each local decision, independently rearranging their proposal indices between slots. The emitted operation choices on each selected option use the original image scores throughout.

| Proposals | Graph /500 | Signed order | Exact contour | Full signed program | Exact and full | Graph /42 | Full /42 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Joint alone |347|336|211|117|79|8|0|
| Ranked |392|377|238|124|85|13|0|
| Linked |396|380|241|124|86|12|0|
| Permuted |392|376|239|122|83|13|0|

All 4,500 additional proposals compiled. The four-proposal rows count a design when at least one proposal meets that column's entire check, including a consistent mapping. Different columns may have different witnesses. The first prediction is identical across arms. The upper bounds use reference-assisted selection. No improvement to autonomous top-one accuracy follows from them.

Against Permuted, Linked gained eight graphs and lost four (+0.80 percentage points, 95% contour bootstrap interval −0.57 to +2.24). Against Ranked, it gained eleven and lost seven (+0.80 points, −0.85 to +2.49). The intervals group 325 reference contours and condition on a single sampling seed. The two methods tied on complete signed programs with one gain and one loss. The more favorable comparison on named commands (93 versus 83) uses the original slot labels and does not require the same signed cyclic order. It cannot replace the signed criterion.

Among the 116 images missed by all five S335 proposals, Linked covered 26 graphs versus 20 for Ranked and 21 for Permuted. Among the 30 unfamiliar misses this became two versus three and three. The gate required at least five net graph gains against each control without fewer hits on unfamiliar graphs. Both comparisons failed. We stop short of training a selector for the correlated lists.

## What does a four-plan list make possible?

The [contact audit](../reports/connectivity_lists.csv) traces where Ranked first misses each of the 30 unfamiliar designs excluded by all five S335 leaders. Eighteen lists had the right panel count. Nine also had the right number of distinct external panel pairs. Six contained the correct external adjacency graph, three contained the correct multigraph and two retained signed order. Thus 24 lack even the required external adjacency. Linked reached eight external graphs in these 30, two multigraphs and one signed order. Prioritize predicting the panel roster and its external contacts together.

The [dictionary intersection](../reports/contact_dictionary_lists.csv) tests whether any plan has correct signed order and whether any legal layout in the full bank can express all required median commands. On 500 designs, Linked meets both conditions on 160. Requiring [the very same proposed layout](../reports/layout_scale_lists.csv) to support the numerical commands reduces that count to 140. Its emitted instructions achieve 124. Ranked reaches 160, 142 and 124 respectively.

| Linked list, best available per test | All 500 | Unfamiliar 42 | New external 14 |
|---|---:|---:|---:|
| Signed order |380|10|2|
| Emitted roles, amounts chosen within shared training intervals |232|2|0|
| Alternative roles on generated options, same interval test |351|9|2|
| Alternative roles on generated options, fixed medians |140|1|0|
| Emitted roles and medians |124|0|0|

All three lists retained the same two signed hits as Joint among the fourteen cases with new external adjacency. None added a third. In each list the emitted roles failed on both of these, while choosing a different role vector together with a continuous value could recover both. Of the other twelve, no proposal in any list supplied the signed order. The amount-only opportunities in the full 42 were two for Linked and one each for Ranked and Permuted. This misses the five-case trigger for a new numerical reader. These checks end before drawing coordinates and cannot be read as verified garments.

## Archive checks

| Stage | Implementation | Initial eight | All 500 |
|---|---|---|---|
| Proposal generation |66e61a4c|a6a9fbee|702f32da|
| Signed and numerical checks |7b1c3f13|6c3357a2|bb2277f6|
| Nested topology |95c10f3f|0a431a5a|7f23b077|
| Training support |2c23c1ab|f77bda7c|47c48283|
| Fixed-layout interval test |cbfb5739|a29a90cf|5701d67a|

The eight initial generations reproduced. The complete generation archive passed the score and pooled-cost checks on 500 first choices and 4,500 alternatives, with zero rejections. We did not rerun all 4,500 integer searches. All 500 grades and the three subsequent diagnostic joins reproduced against the published tables.

## Reproduction

Use the [S314 paths](boundary-energy-results.md#reproduction), the [S335 reference grades](graph-proposal-votes-results.md), and the initial [S353](connectivity-levels-results.md), [S354](contact-dictionary-results.md) and [S355](layout-scale-reach-results.md) outputs. Work in the research checkout on the server. Use one CPU thread, fixed environment and the original frozen order. The fragment below is for a fresh run with the aggregate tables present. For a completed archive, the last invocation of each stage (`--full --published`) replays that stage without writing new cases. Generation is much slower than grading.

```bash
set -eo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$PWD:$PWD/scripts:$HOME/GarmentCode"
base=("$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$v/../features")
run_study() {
  local stage=$1
  shift
  python -m "experiments.structure.$stage" "$@"
  python -m "experiments.structure.$stage" "$@" --published
  python -m "experiments.structure.$stage" "$@" --full
  python -m "experiments.structure.$stage" "$@" --full --published
}
run_study linked_layouts "${base[@]}"
draw=$(sha256sum "$star/linked_layouts/all/done.json" | cut -d' ' -f1)
python -m experiments.structure.verify_linked_layouts "${base[@]}" "$draw"
run_study grade_linked_layouts "$star" "$paired" "$refs" "$draw"
grade=$(sha256sum "$star/grade_linked_layouts/all/done.json" | cut -d' ' -f1)
run_study connectivity_levels "$star" "$paired" "$refs" --receipt "$grade"
run_study contact_dictionary "$star" "$paired" "$refs" --receipt "$grade"
run_study layout_scale_reach "$star" "$paired" "$refs" "$data" --receipt "$grade"
python -m pytest -q tests/test_linked*.py tests/test_verify_linked_layouts.py
```

The generation check in b460b1af reconstructs all slot scores, permutations, legal covers, stitch partners, command refinements and unmodified costs. At each proposal it compares the selected cost with every eligible alternative from all three lists under that same objective. It cannot prove global optimality beyond the pool. Full regeneration reruns the mixed-integer searches.
