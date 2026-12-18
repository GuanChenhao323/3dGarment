# Sewing roles on both sides of a connection

Requiring agreement eliminated local role conflicts on 208 of 500 designs under the Program model. It added one correct graph in aggregate. Using program labels improved complete instruction recovery compared with training on measured lengths, yet the same model recovered as many full requests without enforcing agreement. The [registered screen](boundary-roles.md) stopped this variant before drawing.

![Structure and request changes under agreement](../paper/boundary_roles.svg)

## What the model selected

| Decoder | Both counts | Graph | Signed order | Full contour | Graph / 111 unseen contours | Graph / 42 novel graphs |
|---|---:|---:|---:|---:|---:|---:|
| Joint | 325 | 316 | 301 | 177 | 37 | 6 |
| Latent | 329 | 319 | 304 | 179 | 31 | 4 |
| Program Loose | 310 | 299 | 293 | 178 | 23 | 3 |
| Program | 311 | 300 | 294 | 177 | 24 | 3 |
| Measured Loose | 314 | 306 | 296 | 177 | 24 | 5 |
| Measured | 317 | 303 | 295 | 174 | 26 | 5 |

All decoders proposed a valid plan on each of the same 500 development images. The two subsets on the right refer to absence from the training set. They overlap. Both counts requires the panel and stitch counts to match. Graph compares anonymous multigraphs including loops and repeated stitches. Signed order adds the cyclic order and flip of sewn edges. Full contour also includes unsewn subdivisions. It does not compare coordinates.

Program recovered 12 graphs missed by Latent and lost 31 (−3.8 percentage points, paired 95% interval −6.4 to −1.2 by design and −6.57 to −1.35 by target contour group). Against Measured, it gained 20 and lost 23 (−0.6 points, design interval −3.2 to +2.0). Enforcing agreement on the Program model gained three graphs and lost two (+0.2 points, −0.6 to +1.0). On Measured it gained two and lost five. Intervals use 10,000 draws at seed 1212 over paired designs and separately over 325 target contour groups. They do not include variation from refitting.

[Scores](../reports/role_cover_scores.csv) · [Paired changes](../reports/role_cover_pairs.csv) · [Decision](../reports/role_cover_decision.csv)

## What the requests say

For scoring alone, identify a reference join by the two named panel edges, allowing operand reversal and ignoring stitch flip. Direction is checked separately for the operation. Test the amount on the reference receiving edge with the [existing rule](../scripts/score_rule_recovery.py). For ease the tested quantity is the limit of the allowable interval. A complete set requires every target and predicted stitch to match and all operations, directions and amounts to pass. This does not test whether generated curves can execute the requests.

| Decoder | Emitted | Addresses matched / 14,266 | Also correct type and side | Also within 3 mm | Complete addresses / 500 | Complete requests / 500 |
|---|---:|---:|---:|---:|---:|---:|
| Program Loose | 13,840 | 9,768 | 9,194 | 8,254 | 143 | 72 |
| Program | 13,803 | 9,706 | 9,159 | 8,200 | 142 | 72 |
| Measured Loose | 13,816 | 9,781 | 8,615 | 7,657 | 142 | 50 |
| Measured | 13,774 | 9,804 | 8,664 | 7,654 | 139 | 49 |

Program gained 28 complete sets and lost five against Measured (+4.6 points, paired design interval +2.4 to +6.8, grouped +1.86 to +7.66). The selected plans differed. The gain from imposing role agreement on Program itself was zero, with one new complete set and one lost. Replacing the predicted operation vector with the most frequent training vector on the same selected bundle gave 69 complete sets on Program's plans. Only two of the 111 unseen contour designs achieved full recovery with Program. The difference against Measured cannot establish better physical assembly or out-of-library generalization.

[Named address results and mode controls](../reports/role_cover_rules.csv)

## Were different connections necessary?

The Program Loose model had 1,238 conflicting endpoints out of 27,680 on 208 designs. Enforcing agreement changed the named plan on 56 designs, including 12 panel roster changes and 22 changes to one or both counts. Another 73 changed the emitted requests without changing named structure. The remaining 79 resolved disagreement by changing the panel-side labels alone. For Measured, 2,075 of 27,632 endpoints conflicted on 310 designs.

We [fixed each Loose plan](boundary-role-support.md) and checked whether it admitted any compatible labeling. Only four of the 56 Program changes and six of 86 Measured changes were forced. None of those forced changes altered a graph verdict. A cost preference among feasible alternatives explained the remaining changes. No solve reached the node limit.

In a separate privileged check, the exact reference masks and bundles were in the structural vocabulary for 495 designs. Each source could label 494 of them consistently. Requiring the harvested types and directions reduced that count to 472 for Program and 345 for Measured. Also requiring the training medians to meet the amount check left 167 and 124 respectively. On the 42 novel graphs, Program could represent 33 exact role assignments but only two also met the amount criterion. This fixed-structure test holds subdivision and orientation constant. It is not an upper bound on the more permissive address metric.

[Conflict counts](../reports/role_cover_changes.csv) · [Fixed predictions](../reports/role_space_choices.csv) · [Reference supports](../reports/role_space_targets.csv)

## How a request enters panel selection

In the previous [bundle model](typed-links-results.md), the operation probabilities disappeared when we summed the alternatives for each structural choice. Here every occupied edge carries its own role on the panel. A selected stitch must satisfy both panels. For example, if a front panel describes an edge as a gather donor, a plain link using that edge is infeasible. Its partner must select a mask with a gather receiver at the other end. This can change panel presence, stitch count, subdivision and addresses before coordinates exist. Free edges have no role.

For each potential edge, ordinary coverage equates the sum of selected masks using that edge with the number of selected bundles using it. We add four copies of that equality restricted respectively to ease donor, ease receiver, gather donor and gather receiver. The fifth equality for plain seams follows by subtraction. Each link contributes a role at each end according to its directed operand order. Sewing flip is a separate bit. A dart contributes at both positions on the same panel. The operation vector of each option was observed intact in training. A new garment can combine local vectors but cannot invent a new vector inside one option. The cut length and gather amount are not constrained in this integer problem.

We used 10,000 single-image training examples and their original 18 minibatch orders, seed 1212. All three new models used 3,095,728 trainable parameters and 12,784 output logits. Parameter counts include the trainable prediction head and exclude the frozen image features. Training covered 301,662 stitches per source. Each of the 3,050 structural choices was allocated enough logits for the larger of its two role vocabularies. Unused positions were assigned cyclically to existing classes within that choice. The class score is the log of the total exponential mass assigned to it. This shares capacity but gives some classes more terms than others. It also tells every model how many slots were allocated to each option.

| Model | Effective classes | Supervision | Decoder |
|---|---:|---|---|
| Joint | 3,050 | Masks and bundles | Ordinary coverage, original smaller model |
| Latent | 3,050 | Masks and bundles | Ordinary coverage, pooled logits |
| Program | 6,803 | Harvested roles on panels and bundles | Role agreement |
| Measured | 12,744 | Roles inferred from training cut lengths | Role agreement |

For each labeled model, Loose maximizes the same class scores with only ordinary coverage. It can contradict the roles on the selected panels. We emit the bundle operations with training median log amounts for either decoder. If the Loose optimum already agrees, it is also an optimum under role agreement. The solver uses nonnegative local regrets and excludes a high-cost class only when the feasible objective certifies that it cannot improve the result. Each integer solve has a 2,000-node limit. No reference structure, instruction or coordinate enters prediction.

## Independent check on the training procedure

We [read the named training programs again](../scripts/verify_boundary_role_training.py), using the named order of the two operands and their original indices. This bypasses the anonymous opening and closing tokens used for training. Both sources reproduced all class totals and median log amounts. The corresponding 10,000 assignments per source satisfied every row of the respective decoder matrix, including 911 extra role equations for Program and 1,049 for Measured.

The measurement stream uses a 1 mm equality threshold and a 1.1 length ratio to distinguish ease from gathering. The original reader subtracts each panel center and reconstructs the vertices before measuring. Measuring the original vertices directly changed 147 of 301,662 labels on 136 designs. All were within 1e−8 of the corresponding threshold. The round trip changed 144 plain labels to ease, two plain labels to gather and one ease label to gather. We kept the frozen extraction. This is a numerical sensitivity of the measured control. We did not estimate its effect on learning.

## Predicting requests after selecting the geometry inputs

The [delayed selection test](roles-after-structure.md) separated two effects. First, we summed the probabilities of all the roles for each local structural choice before selecting the panels and connections. This ignores role compatibility during selection. On Program, this recovered eight additional graphs over Loose without losing any, giving 307. On Measured, the net improvement was one, also reaching 307. Neither met the ten-graph criterion. The structural control Latent still reached 319. Enforcing roles only on each unchanged Loose plan preserved every feasible structural verdict and gave 73 full sets on Program and 51 on Measured. Four and six plans, respectively, could not be labeled consistently.

Second, we gave both trained readers the same image-generated Latent structures. Each reader picked its highest-scoring compatible role vectors on those fixed choices. A mode control used the most frequent training vector on each selected bundle without a panel agreement check. A shift control used another image for role scores alone, half a cohort away. We kept the same masses and amount tables as before.

| Reader on Latent | Assignment failures | Complete named requests / 500 | On 111 unseen contours | On 42 novel graphs |
|---|---:|---:|---:|---:|
| Program | 5 | 72 | 2 | 0 |
| Measured | 2 | 49 | 0 | 0 |
| Program mode | 0 | 65 | 2 | 0 |
| Program shifted | 5 | 65 | 2 | 0 |
| Measured shifted | 2 | 26 | 0 | 0 |

The five and two failed assignments count as misses. Program versus Measured gained 24 sets and lost one (+4.6 percentage points, paired 95% interval +2.8 to +6.6 by image and +2.30 to +7.25 by contour group). It gained seven and lost none against mode, gained eight and lost one against the shift control. Image evidence thus passed the [reader screen](../reports/role_pool_decision.csv) on these structures. It did not establish the same benefit on novel graphs. This is the variant taken forward to the [continuous drawing comparison](role-drawing.md).

[Structure and instruction counts](../reports/role_pool_scores.csv) · [Paired changes](../reports/role_pool_pairs.csv). In this follow-up the suffix loose denotes the fixed Loose structure with a new compatible assignment. The original Loose decoder can emit incompatible labels.

## Replay

Use the same private upstream inputs as the [length comparison](length-before-links-results.md#replay). The study writes only to the user study directory. The first seven stages are for a fresh run. On an existing run use the final verification commands. The fit stores weights and the local vocabularies. The prediction archive includes choices, roles, emitted requests and the anonymous construction stream. The three checks recompute the independent scores and fixed-structure feasibility and check all published tables. See [run receipts](../reports/daily/2026-12-19.md).

```bash
set -e
export PYTHONPATH="$PWD:$PWD/scripts:$HOME/GarmentCode"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
v="$HOME/sim_outputs/visual_a15c70a/frozen_e127656"
f="$v/project_6eb8869/full"
d=("$f/features" "$f/data" "$f/fit" "$v/plain_fb1ddfe/full/fit")
paired="$HOME/sim_outputs/stitch_program_0f9e492/paired"
refs="$HOME/sim_outputs/sft/freeze_v2_len/sft.val.jsonl"
star="$HOME/sim_outputs/anonymous_e786812/boundary_projected_99f89d8a/conditional_131e9c7c"
cpu=(nice -n19 "$HOME/venvs/sewable/bin/python" -B)
twice() {
  "${cpu[@]}" "$@" --first && "${cpu[@]}" "$@"
}
twice scripts/train_boundary_roles.py "${d[@]}" "$paired" "$star"
twice scripts/verify_boundary_role_training.py "$star" "$paired"
twice scripts/plan_boundary_roles.py "${d[@]}" "$star"
twice scripts/grade_boundary_roles.py "$star" "$paired" "$refs"
twice scripts/audit_boundary_roles.py "$star" "$paired" "$refs"
twice scripts/pool_boundary_roles.py "${d[@]}" "$star"
twice scripts/grade_role_pool.py "$star" "$paired" "$refs"
"${cpu[@]}" scripts/grade_role_pool.py "$star" "$paired" "$refs" --published
"${cpu[@]}" scripts/grade_boundary_roles.py "$star" "$paired" "$refs" --published
"${cpu[@]}" scripts/audit_boundary_roles.py "$star" "$paired" "$refs" --published
"${cpu[@]}" scripts/plot_boundary_roles.py
```
