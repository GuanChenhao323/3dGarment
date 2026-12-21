# Selecting seam instructions without a reference

## From a coverage bound to a prediction

The [earlier coverage test](contact-substitution-results.md) allowed the reference to select both a graph and an instruction at every seam. This [blind test](visual-seam-votes.md) fixes one image-generated Coupled plan per design, the Partners placement of free edges and the raw drawing chosen by the S29 Mode selector. The graphs, pairings and coordinates are held identical across policies, including failures. This evaluates downstream prediction and execution on the development set. Neither the 8B generator nor the reserved experiment participates.

For each stitch, start with the ordered pair of predicted panel slots and its sewing flag. At each end record the number of sewn edges and the previous and next sewn neighbor, including its flag. Skipping free edges keeps these fields unchanged when a hem segment is inserted. **Pooled** retrieves the 128 training designs most similar to the query image among those containing that key, or all if fewer exist. Similarity is the mean of the local cell and quadrant kernels from [S27](contact-image-results.md). Ties at twelve decimal places use training order.

Each training occurrence votes for every candidate instruction of the same type and donor whose induced error on its training receiver is at most 3 mm. A vote loses a factor of four per differing context field. Values are drawn from training observations and medians. We accumulate votes on contiguous intervals of sorted values, resolving ties by frequency of the exact decoded instruction and then by role and amount. A design with multiple qualifying stitches contributes multiple votes. No evaluation measurement enters this choice.

- **Exact** also requires both original edge indices before placement of free edges. This changes the retrieval set and available instructions.
- **Frequency** uses all training occurrences in the pooled key with the same context weights and no visual filtering.
- **Shift** keeps the query plan and changes just the retrieval image to the next development input in cyclic order.
- **Program** is the existing image-conditioned predictor. **Mode** uses the most frequent role for the exact address with its stored median. **Equal** requests equality throughout.

All solutions use the original 10 mm displacement budget. The scorer independently matches the drawing, verifies the design's intended relations and checks the solved contours. Joint success additionally requires the correct program and satisfaction of the emitted instructions. The raw row measures unmodified geometry. Its command fields follow the historical equality convention.

## Which reader delivers more verified designs?

![Verification counts and paired uncertainty](../paper/visual_seam_votes.svg)

**Retain Program.** Joint success with Pooled went from 84 to 85 of 500 designs, gaining four and losing three. Resampling the 325 contour groups 10,000 times gave a difference of +0.20 percentage points with a 95% interval of −0.66 to +1.07. Removing the most favorable group leaves no net gain. The mean panel IoU loss of .002067 exceeded the .002 limit. One additional cut failed. Pooled also verified one fewer drawing than Mode.

| Policy | T2 | Verified | All commands | Joint | Failed cuts | Mean panel IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw | 2 | 1 | — | — | 70 | .743840 | .761517 |
| Equal | 122 | 72 | 42 | 39 | 68 | .739277 | .759328 |
| Mode | 135 | 90 | 76 | 71 | 63 | .741228 | .760344 |
| Program | 140 | 87 | 92 | 84 | 63 | .741608 | .760849 |
| Exact | 140 | 86 | 90 | 83 | 65 | .739521 | .759732 |
| Frequency | 141 | 87 | 89 | 81 | 64 | .739726 | .757768 |
| Shift | 143 | 90 | 71 | 65 | 66 | .739466 | .758559 |
| Pooled | 143 | 89 | 91 | 85 | 64 | .739541 | .760862 |

We ran 1,400 additional solves. Identical commands reused solutions only on the same drawing. No rejections or solver failures occurred. Attaching the Pooled instructions to the Mode solution passed jointly on 83 designs. Executing them gained two and lost none. Program also gained two in net terms from execution, from 82 to 84. Shift reached the same T2 count as Pooled but 20 fewer joint successes. Against Frequency, Pooled gained five designs and lost one. These are exploratory contrasts.

## Where did the additional correct commands occur?

The generated drawings had 13,928 stitches. Independent geometric assignment matched 10,065 of the 14,266 reference stitches. Only 179 designs had complete correspondence. We compared the two command lists at every matched pair using the same reference.

| Reference type | Matched | Program correct | Pooled correct | Fixed | Newly wrong |
|---|---:|---:|---:|---:|---:|
| Equality | 8,027 | 7,857 | 7,951 | 119 | 25 |
| Ease | 738 | 416 | 451 | 70 | 35 |
| Gather | 1,300 | 249 | 210 | 56 | 95 |
| Total | 10,065 | 8,522 | 8,612 | 245 | 155 |

Of the 90 net gains, 81 occurred on designs with incomplete correspondence. Those designs cannot pass joint verification. On the other 179 designs the reader gained 59 commands and lost 50. It fixed one gather and spoiled 26. The number of matched reference gathers with the correct type dropped from 1,055 to 552 overall. Voting for the best single command may penalize roles with support spread over many values. An equality vote never has to predict a scalar.

Pooled recovered every command on 120 designs versus 113 for Program under a signed cyclic correspondence. Requiring the same correspondence to match free positions gave 74 versus 78. The independent geometric correspondence gave 91 versus 92. These are distinct tests. On the 111 unfamiliar oriented contours, Pooled passed jointly twice and Program once. Neither passed on the 42 unfamiliar panel multigraphs.

[Whole designs](../reports/visual_votes.csv) · [Paired intervals](../reports/visual_vote_pairs.csv) · [Execution changes](../reports/visual_vote_changes.csv) · [Matched commands](../reports/visual_vote_seams.csv) · [Decision](../reports/visual_vote_gate.csv)

## Reproduction

Use the six-element `args` array from the [server setup](heldout-choice-replay.md#commands-on-the-research-server) and the sealed [S27 image outputs](contact-image-results.md#reproduction), [S29 coordinate selection](placement-choice.md) and [S34 checks](compiled-allowance-results.md). S42 uses S41's training parser. It never reads the reference-selected candidates from S38–S41. Commands below verify private stages.

```bash
s=experiments/structure
PYTHONHASHSEED=93 "${cpu[@]}" "$s/visual_seam_votes.py" "${args[0]}" "${args[1]}" "$star" "$paired" "$v/features" "$v/../features" --published
"${cpu[@]}" "$s/solve_visual_seam_votes.py" "${args[0]}" "$star" "$paired" --published
"${cpu[@]}" "$s/grade_visual_seam_votes.py" "${args[0]}" "$star" "$paired" "$refs" --published
"${cpu[@]}" "$s/check_visual_seam_votes.py" "${args[0]}" "$star" "$paired" "$refs" --published
python -B -m experiments.structure.plot_visual_seam_votes
```

For a fresh run with the same inputs and empty S42 output directories, omit `--published` on the first three commands and use seed 42. The first command writes the 16 pilot and 500 full predictions. For each of the next two commands run with `--first` and then without it. The full stages must reproduce the pilot. The fourth command checks all source receipts, reruns cyclic checks and matched-seam scoring from stored correspondences and rebuilds the published tables. It can run in place of a full geometry replay when auditing the archive.

| Stage | Revision | Pilot | Full |
|---|---|---|---|
| Choice | c8253792 | 75da57e4 | a2a83046 |
| Solve | 060fefc5 | e76b6bc5 | 6b0671de |
| Grade | 125d400a | 522cfb17 | e0a05c35 |
