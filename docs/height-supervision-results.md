# S246. Operation supervision and the structure of generated drawings

[Protocol](height-supervision.md) · [Scores](../reports/supervision_scores.csv) · [Paired differences](../reports/supervision_pairs.csv) · [Decision](../reports/supervision_gate.csv) · [Replay](height-study-replay.md)

## Main comparison

The [height-based image reader](height-routing-results.md) recovered the signed sewing order on 323 of 500 images. Marginal recovered 326 using the same parameters, initial weights, image windows, optimizer and training order. Height gained 23 and lost 26 relative to Marginal. The paired difference was −0.6 percentage points (95% interval −3.36 to 2.21). Shuffled recovered 328 and Direct recovered 320. All three registered structural criteria failed. The earlier window comparison held supervision fixed. The present comparison gives no evidence that learning operations improved the layout.

## What each model learned

Every planner generated its own structure from an image. Direct used 3,050 structural logits and 1,699,764 parameters. Only after decoding did it look up the most frequent training operation vector for each selected option. Marginal trained by pooling probabilities over the 4,350 refined classes. It knew how many refinements each option had. It did not receive the true refinement for an individual example and used the same lookup at inference.

Height and Shuffled learned to choose the refinement. Shuffling complete operation vectors within each structural option changed 33,340 labels and preserved the class counts. All three refined heads had 2,035,164 parameters. After the 128-image implementation check, all full fits used 10,000 training images and 18 epochs. We kept the final checkpoint of each. The inference archive was sealed before grading. All models returned a discrete proposal on each image.

## Independent structure and command checks

Graph counts matches of the panel multigraph. Signed adds cyclic order and sewing flips. Exact adds free-edge positions in that order. All addresses and All commands use the original panel names and local stitch addresses, independently of the graph tests. A command requires the correct type and direction and at most 3 mm numerical error at the reference receiver. The 111 unfamiliar contours include the 42 new graphs. These groups are subsets of the same 500 images.

| Images | Model | Graph | Signed | Exact | All addresses | All commands |
|---:|---|---:|---:|---:|---:|---:|
| 500 | Height | 331 | 323 | 195 | 155 | 77 |
| 500 | Direct | 330 | 320 | 207 | 159 | 75 |
| 500 | Marginal | 334 | 326 | 198 | 157 | 75 |
| 500 | Shuffled | 340 | 328 | 199 | 157 | 66 |
| 111 | Height | 38 | 32 | 9 | 8 | 4 |
| 111 | Direct | 37 | 32 | 9 | 7 | 3 |
| 111 | Marginal | 39 | 33 | 8 | 9 | 4 |
| 111 | Shuffled | 40 | 34 | 10 | 7 | 1 |
| 42 | Height | 8 | 6 | 4 | 1 | 0 |
| 42 | Direct | 5 | 4 | 3 | 2 | 0 |
| 42 | Marginal | 8 | 7 | 4 | 2 | 0 |
| 42 | Shuffled | 7 | 6 | 4 | 0 | 0 |

## Image-specific commands versus retrieval

| Model | Correct on matched stitches | Accuracy | Complete programs | Lookup on the same plan |
|---|---:|---:|---:|---:|
| Height | 8535 / 10159 | 84.01% | 77 | 72 |
| Direct | 8378 / 10270 | 81.58% | 75 | 75 |
| Marginal | 8268 / 10172 | 81.28% | 75 | 75 |
| Shuffled | 8287 / 10233 | 80.98% | 66 | 75 |

On Height's own plans the lookup recovered 8,253 commands on the same 10,159 matched stitches. The image-specific reader recovered 282 more. This raised complete programs from 72 to 77. The sets of matched stitches differ across planners, so the per-stitch percentages are descriptive.

| Complete programs, Height minus control | Gained | Lost | Difference in percentage points | 95% interval |
|---|---:|---:|---:|---:|
| Direct with lookup | 8 | 6 | +0.4 | −1.19 to 2.02 |
| Marginal with lookup | 9 | 7 | +0.4 | −1.17 to 1.93 |
| Shuffled with emitted commands | 16 | 5 | +2.2 | 0.21 to 4.25 |

The paired intervals use 10,000 resamples of 325 reference contour groups, seed 1212. They are exploratory, with one fit per policy and no adjustment across comparisons. Height recovered more complete programs than Shuffled. Shuffled itself recovered 75 with lookup and 66 with its emitted commands. A comparison against corrupted supervision alone would overstate the evidence for replacing lookup. None of the models recovered a complete named program on a new graph.

The next comparison retains these exact plans and evaluates their generated geometry. Operation recovery at named addresses says little about cutting, geometric rematching or compliance after a bounded projection. The reserved 8B study uses different models and inputs.

## Receipts

SHA-256 prefixes are `5e85bdf9e56cfbb1` and `dfe98cd42d92655d` for the pilot and full fits, `a0ec37f3534adac8` and `5617c4381745c18d` for the eight and 500 predictions, and `cd04705dab8bef8d` and `cfef3f9ae65dd3b6` for their independent scores. The [report tests](../tests/test_supervision_reports.py) compare the Height rows with S243, recompute the paired differences and verify the decision from the aggregate tables.

## Where do correct instructions accumulate?

We [partitioned the frozen plans](../reports/height_named_changes.csv) after the structural comparison. On Height's own 500 layouts, 223 command lists were identical to lookup. Among the other 277, only 68 had a complete set of named stitch addresses. On those 68 images Height recovered 1,363 of 1,763 commands, compared with 1,272 for lookup. Five lists became fully correct and none were lost. The other 209 images contributed 191 of the 282 net additional correct instructions. Their missing or extra named addresses prevent complete recovery even if all their matched instructions are right.

| Support | Changed lists | Complete addresses on changed lists | Net extra correct instructions | Of these, on complete addresses | Net extra complete programs |
|---|---:|---:|---:|---:|---:|
| 500 | 277 | 68 | 282 | 91 | 5 |
| 111 unfamiliar contours | 88 | 4 | 90 | 6 | 1 |
| 42 new graphs | 38 | 1 | 45 | 0 | 0 |

There were 273 common action streams between Height and Direct. Of these, 151 had identical slots and commands. Three had different slot names. On the remaining 119 the same named layouts received different instructions. Height gained three complete programs there and lost none. On the 227 images with different action streams it gained five and lost six. The sum recovers the original paired difference of two. This grouping depends on the generated plans. It cannot identify the effect of training on a randomly assigned subset.

The geometric evaluator can match equivalent edges after renaming. Its notion of completeness differs from the one used here. For the aggregate replay, use the same server environment as above and compare standard output against the checked-in table.

```bash
set -o pipefail
taskset -c 27 "${cpu[@]}" -m experiments.structure.audit_height_addresses "$star" | cmp - reports/height_named_changes.csv
```
