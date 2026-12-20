# Connected groups produce some missing contours but rarely their instructions

[Protocol](connected-donors.md) · [Proposal code](../scripts/generate_connected_donors.py) · [Independent evaluation](../scripts/grade_connected_donors.py) · [Counts](../reports/connected_counts.csv) · [Gains and losses](../reports/connected_changes.csv)

Two connected blocks produced the correct panel graph for three of 42 development images whose graphs were absent from training. After shifting the candidate lists to the next image, one of the 42 had a hit. We required four hits on the matched images to proceed. Neither policy met this criterion. On the 111 unseen signed contours, up to eight designs had an exact contour candidate, but none had a candidate combining that contour with the correct type and donor of every instruction.

![First discrepancies on 8B drafts and structural recall of the new lists](../paper/connected_donors.svg)

## What each entry contains

The [paired diagnostic](panel-excision-results.md) examined the two original 8B drafts. The current experiment generates a separate set of structural proposals directly from frozen image retrieval. We rank 10,000 training programs by standardized visual cosine. The first 32 are common to three lists. Intact continues to rank 64. Distance and Compatible try pairs of different sources among the first 32 and fill any remaining slots from rank 33 onward. Shift assigns the previous image's proposals to each input, including wraparound.

A donor must be connected and admit a cut across at most two distinct panel contacts with at most six crossing stitches. Both resulting components must contain at least two panels. We keep all edges, internal sewing and internal instructions of each selected component. To join two blocks we match opposite named contacts, flips and multiplicities, ordering parallel ports by the local index on each side. Distance uses the sum of source ranks. Compatible tries joins with matching operation types and directed roles first. In both, the closer source supplies the crossing commands. Within a list new additions must differ from the first 32 and all earlier additions under anonymous full cyclic equality. The same proposal can occur in both methods. Names restrict construction and play no role in the anonymous comparison.

## What changed at 64 slots?

Every number below counts images. The comparator may pick a different entry for each metric. For a role hit, all stitches must agree under one correspondence on one entry. Signed order drops free edges. Exact contour keeps every edge slot and flip, without checking coordinates. The nearest whole pattern is a single prediction. All remaining rows are reference-assisted recall.

| Images | Policy | Multigraph | Signed order | Order and roles | Exact contour | Contour and roles |
|---|---|---:|---:|---:|---:|---:|
| 500 | Nearest only | 232 | 230 | 157 | 135 | 89 |
| 500 | Intact | 402 | 383 | 277 | 316 | 240 |
| 500 | Distance | 399 | 382 | 271 | 319 | 230 |
| 500 | Compatible | 399 | 383 | 271 | 319 | 230 |
| 111 | Nearest only | 6 | 4 | 3 | 0 | 0 |
| 111 | Intact | 44 | 31 | 11 | 0 | 0 |
| 111 | Distance | 47 | 36 | 12 | 8 | 0 |
| 111 | Compatible | 47 | 36 | 12 | 7 | 0 |
| 42 | Intact | 0 | 0 | 0 | 0 | 0 |
| 42 | Distance | 3 | 3 | 0 | 2 | 0 |
| 42 | Compatible | 3 | 3 | 0 | 2 | 0 |

Across the 500, each modified list policy inserted a total of 11,095 proposals. Prioritizing agreement reduced additions with at least one conflicting interface role from 3,656 to 453. Those are conflicts between two sources. Agreement between them does not establish correctness for the input image. Both policies gained four and lost ten designs on signed order with roles relative to Intact. Both gained two and lost twelve on exact contours with roles. Candidate slots have an opportunity cost.

On the 111, both variants gained eight and lost three signed orders. Shifting dropped Distance from 36 to two signed orders and from eight to zero exact contours. This is a control for image correspondence across the full list. It cannot isolate the benefit of the spliced entries. A zero for intact exact contours follows from the split definition. The 42 are contained in the 111. Neither subset certifies novelty outside GarmentCode.

## Implication for the method

Keep the original image generator and skip the proposed selector. The combination test can create new contours, yet the structural and operation requirements often separate. A concrete next question is whether a correct sewn order already permits the right instructions when an independent reader assigns roles after assembly. Restrict this test to sealed lists, compare the same reader on intact and recombined orders and keep one bijection per candidate. If the recombined candidates still lack the necessary roles, simply collecting more internally consistent interfaces is poorly motivated.

[SewFusion](https://arxiv.org/html/2609.23548v1) trains its panel geometry stage with exposure to generated topology. That motivates checking a downstream stage on the structures the system actually produces. [GarmentWeaver](https://arxiv.org/abs/2608.30550) uses garment-dependent branches of a structured specification. Our join similarly depends on training names. It cannot demonstrate an unrestricted edge-addressed generator. No coordinates, numerical tolerances, T2 or XPBD outcomes were evaluated here.

## Reproduction

Use the [paired development environment](panel-inventory-results.md#reproduction) including the same private training archive, image features, validation reference order and the [cycle scores](shape-map-results.md#reproduction). On a fresh output tree containing the prerequisite archives, run the pilot and full generator, then the pilot and full grader. The generator's full completion digest must equal the constant in the grader. Here `twice` runs the given script with `--first` and then without it. Run only the last two commands to check an existing archive and reproduce the figure.

```bash
features="$HOME/sim_outputs/visual_a15c70a/frozen_e127656/project_6eb8869/full/features"
twice scripts/generate_connected_donors.py "$features" "$paired" "$star"
twice scripts/grade_connected_donors.py "$paired" "$refs" "$star"
nice -n19 "$py" -B scripts/grade_connected_donors.py "$paired" "$refs" "$star" --published
"$py" -B scripts/plot_connected_donors.py
```
