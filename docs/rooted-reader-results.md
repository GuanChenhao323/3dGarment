# Predicting sewing operations without panel names

[Reader protocol](rooted-stitch-program.md) · [Execution protocol](rooted-solve.md) · [Stratification](rooted-strata.md)

The [assignment study](final-stitch-results.md) showed that geometrically similar panels can lead to different sewing neighborhoods. Here we use those neighborhoods to predict a command. We leave geometry and sewing partners to the original image generators. A separate reader receives the directed cycles of panel edges, stitch partners and flip bits. It receives no coordinates, image features, placement, program tokens or target labels. Names are used only to follow references in the graph. The upstream image model may encode information in the chosen topology.

![Two synthetic examples showing how a sewing neighborhood distinguishes or fails to distinguish two endpoints](../paper/rooted_reader.svg)

## A structural address for one stitch

Root the graph at an edge of a generated stitch. Start with its panel as panel zero and its edge as offset zero. Traverse that panel's oriented boundary. A free edge emits a free symbol. A sewn edge records the flip, the partner panel's number in breadth-first discovery order and the partner edge's offset on that panel. The first edge that discovers a panel sets the origin there. Continue until every reachable panel has been described. Each panel record starts with its edge count.

Repeat from the opposite endpoint. The lexicographically smaller sequence chooses an ordering of the two sides. We pool training commands in that ordering and map the selected donor back to the generated drawing. Renaming panels, reordering panels and stitches or changing cyclic origins leaves the description unchanged. Swapping operands exchanges the two traversals. Reversing a boundary is a different operation and has no such guarantee.

Two identical full sequences induce a correspondence between panels with the same discovery numbers and edges at the same offsets. The tokens guarantee that it preserves the successor, mate and flip. Conversely, a symmetry exchanging the two endpoints preserves every step of traversal. An invariant choice of one donor is impossible under such a symmetry without an additional cue. We fall back to equality. A tie does not imply that equality is the right physical operation.

### Training and backoff

On the same 10,000 training drawings as the [named table](instruction-capacity.md), we count equality, ease with either donor and gathering with either donor. At each key we predict the most frequent class and the median log multiplier for that class, using one plus the allowance for ease. Ties of the class counts use the same class priority as Procedure. The table stores a digest of the structural description and its vote. The code uses no validation outcomes to select a level.

1. Use the whole connected component if its traversal distinguishes the endpoints and the key occurred in training.
2. Otherwise, if the full endpoints were distinct, try the incident panels alone. Preserve links within them, external panel sharing, external panel sizes and flips. Omit offsets in external panels.
3. Fall back to the two cyclic sequences of sewn and free edges, a self-join bit and flip. Skip local keys that cannot select an endpoint order.
4. Return equality if no usable key remains.

The training set provided 301,662 seams. We excluded 8,623 direction ties at the full level, 21,963 at the panel level and 55,420 at the word level. The three tables held 139,812, 49,128 and 8,037 distinct keys. The local **Words** control uses only step 3 and its equality default. **Named** uses the original Procedure, which first attempts literal named addresses. The image-generated **Program** and **Geometry** drawings are fixed across these choices.

## Before solving

| Drawing | Reader | Correct operation and donor | Correct instruction | All roles on a design | All instructions on a design |
|---|---|---:|---:|---:|---:|
| Geometry | Words | 6,722 | 6,427 | 82 | 61 |
| Geometry | Rooted | 6,854 | 6,547 | 86 | 71 |
| Geometry | Named | 7,096 | 6,673 | 97 | 70 |
| Program | Words | 6,608 | 6,388 | 72 | 58 |
| Program | Rooted | 6,739 | 6,490 | 77 | 67 |
| Program | Named | 6,968 | 6,604 | 83 | 64 |

The seam denominator is 14,266 requests across 500 designs. Numerical agreement uses the original 3 mm [receiver test](rule-recovery.md). Every complete set requires a full correspondence. Of the 120 additional correct instructions over Words on Geometry, 110 came from ease, seven from equality and three from gathering. On Program, ease added 105, equality lost one and gathering lost two. **The extra connectivity helped identify ease. It did little for gather amounts.**

Full-component keys covered 3,547 of 12,452 predicted stitches on Geometry and 3,338 of 12,452 on Program. Both endpoints gave identical full traversals on 424 and 400 stitches. Among 111 targets with training-unseen signed contours, the increase over Words was 17 correct instructions on Geometry and 14 on Program. Both fell short of Named. No reader recovered a complete program on any of these designs. A familiar component can occur on an unfamiliar design. [Class counts](../reports/rooted_scores.csv) · [Fallback levels](../reports/rooted_levels.csv).

The [screen](../reports/rooted_gate.csv) required better role accuracy than Words on both drawing sources and either more complete instruction sets or more correct individual instructions than Named on at least one. Rooted passed through complete sets, despite fewer correct individual instructions on both sources.


## Which designs change?

Only 141 Geometry and 126 Program drawings matched every request without extras before solving. The median of each complete group was 14 seams. The [paired design counts](../reports/rooted_strata.csv) below measure changes in recovering **every instruction**, relative to Named. The partitions overlap.

| Within complete matches | Geometry designs | Gained / lost | Program designs | Gained / lost |
|---|---:|---:|---:|---:|
| At most 14 seams | 76 | 4 / 2 | 72 | 4 / 1 |
| More than 14 | 65 | 1 / 2 | 54 | 1 / 1 |
| Every seam used a training component key | 98 | 5 / 2 | 86 | 5 / 1 |
| At least one fallback | 43 | 0 / 2 | 40 | 0 / 1 |
| Ease present | 60 | 5 / 3 | 55 | 5 / 1 |
| No ease | 81 | 0 / 1 | 71 | 0 / 1 |
| Gather factor other than 1.1 present | 47 | 0 / 1 | 37 | 0 / 1 |
| No such gather | 94 | 5 / 3 | 89 | 5 / 1 |

All five wins on each source involved ease and full component coverage. One win on each had more than 14 requests. Against Words, nine of ten gains on Geometry and all nine gains on Program occurred above the median. Rooted recovered no complete program in either group with a nonmodal gather factor. Named recovered one in each.

The [matched-seam comparison](../reports/rooted_switches.csv) localizes the deficit against Named. On Geometry, the component and panel stages together gained 31 net correct instructions. Falling back to Words cost 77, ordinary defaults cost 76 and symmetric endpoints cost four. On Program the four differences were −5, −50, −57 and −2. The impossibility of choosing a donor on a symmetric component accounts for few observed differences. Most of the deficit occurs where the richer description cannot retrieve a training command.

## What survives execution?

We kept the original per-vertex 10 mm L1 budget, reused identical command lists on the same drawing and [solved the rest](../scripts/solve_rooted_reader.py) before [independent checking](../scripts/verify_rooted_reader.py). Each row includes all 500 prompts. Generation failed on 26 Geometry and 32 Program prompts. Another 10 and 11 had no seam match. No additional solve failed. Named is labeled `procedure` in the [execution table](../reports/rooted_execution.csv).

| Drawing | Command source | T2 | Verified | Joint | Cutting failures | Repaired / harmed seams | IoU | Stitch F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Geometry | Equal | 102 | 65 | 34 | 49 | 408 / 160 | .6785 | .6264 |
| Geometry | Named | 109 | 76 | 63 | 28 | 259 / 68 | .6802 | .6267 |
| Geometry | Rooted | 104 | 75 | 66 | 37 | 327 / 189 | .6796 | .6249 |
| Program | Equal | 96 | 59 | 32 | 50 | 347 / 143 | .6703 | .6129 |
| Program | Named | 104 | 73 | 58 | 30 | 296 / 59 | .6719 | .6097 |
| Program | Emitted | 108 | 76 | 64 | 38 | 332 / 140 | .6712 | .6105 |
| Program | Rooted | 100 | 69 | 62 | 38 | 302 / 171 | .6714 | .6085 |

Verified requires complete stable correspondence, the cutting and T2 checks, and independent directed lengths. Joint additionally requires correct instructions and satisfaction of the predictor's own commands. Repairs and harms count status changes on initially matched seams measured before and after solving at fixed addresses.

| Rooted minus Named | Gained / lost designs | Difference in percentage points | Paired 95% interval |
|---|---:|---:|---:|
| Geometry verified | 2 / 3 | −0.2 | [−1.2, 0.6] |
| Geometry joint | 5 / 2 | +0.6 | [−0.4, 1.6] |
| Program verified | 2 / 6 | −0.8 | [−2.0, 0.2] |
| Program joint | 4 / 0 | +0.8 | [0.2, 1.6] |

The [intervals](../reports/rooted_effects.csv) resample whole designs 10,000 times with seed 1212. They describe one development set after screening. The two sources use the same prompts. Both verification intervals include zero.

**Decision.** Rooted failed the prespecified comparison. The joint counts rose, but fewer drawings verified on both sources. Cutting failures increased by nine and eight. Relative to Named, Rooted repaired 68 and six more seams and damaged 121 and 112 more. Keep Named as the retrieval baseline. Connectivity helps locate ease on familiar components. These results give no evidence that it resolves unfamiliar gather amounts or preserves whole-pattern quality when names are removed. A follow-up on numerical intent needs information that can vary within a shared sewing graph.

## Reproduction

Use the same server environment and validation paths as the [8B assembly study](discordant-assembly-results.md#reproduction), with the frozen 10,000 paired training records at `$q/paired` and the earlier signed contour audit at `$q/continued_dev_9468483f/audit`. Run on a single CPU thread. All per-seam records remain in the private output tree. On a fresh study, fit the two stages then predict before invoking the grader.

```bash
twice() {
    nice -n19 "$py" -B "$@" --first
    nice -n19 "$py" -B "$@"
}
twice scripts/fit_rooted_reader.py "$q/paired" "$star"
twice scripts/predict_rooted_reader.py "$val" "$addr/inputs/generated" "$star"
twice scripts/grade_rooted_reader.py "$val" "$addr" "$refs" "$star"
twice scripts/solve_rooted_reader.py "$val" "$addr/inputs/generated" "$star"
twice scripts/verify_rooted_reader.py "$val" "$addr" "$refs" "$star"
twice scripts/rooted_strata.py "$val" "$addr" "$refs" "$star"
```

For the sealed runs, verify tables from their private records by invoking `grade_rooted_reader.py`, `verify_rooted_reader.py` and `rooted_strata.py` once each with `--published`. Regenerate the synthetic figure using `python -B scripts/plot_rooted_reader.py`. The [daily log](../reports/daily/2026-12-20.md) records the run receipts.
