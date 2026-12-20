# Choosing a sewing edit from the image

The original image planner produced five correct panel graphs on 42 development images with training-novel graphs. **Fourteen of the 37 errors had a correct graph available after at most two edits. Neither scoring method promoted any of those fourteen.** Even a selector given the answers could recover the complete set of operation types and donor directions on only one of the 42 using the proposed instructions.

![Coverage and selection on unfamiliar graphs](../paper/edit_pool.svg)

[Fixed-score protocol](visual-residual.md) · [Training protocol](learning-edit-choice.md) · [Candidate search](../experiments/structure/visual_residual.py) · [Coverage and error audit](../experiments/structure/grade_visual_residual.py)

## A balanced change and its visual prediction

Start with a generated Typed proposal. If an edge changes from free to sewn, both the panel mask and its stitching bundle have to change. A change of partner requires one bundle to release that edge and another to claim it. As in the [single-edit comparison](port-components-results.md), these coupled decisions form one indivisible edit relative to a particular training donor. We drew donors from the 64 closest training images. Two edits operating on disjoint sets of decision groups preserve all the linear coverage equations together. We checked the global budgets after combining them. Neither the donor nor the new structure supplies reference coordinates. We attached operation vectors with the original image reader.

The [forward map](exchanged-training-results.md) predicts image features from the panel graph. We subtracted this prediction from the observed features. If two edits change the prediction by vectors u and v, the change in half squared error includes their inner product. Two individually promising changes can explain the same evidence. We computed the cross term and checked selected scores against direct evaluation. The covariance for whitening came only from the 10,000 training residuals.

| Scoring rule | Changed / 500 | Two edits | Graph | Signed order | Directed roles | Full at 3 mm | Novel graph / 42 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original Typed | 0 | 0 | 308 | 296 | 199 | 113 | 5 |
| Raw image error | 363 | 219 | 147 | 139 | 98 | 68 | 2 |
| Whitened error | 243 | 116 | 275 | 262 | 175 | 109 | 2 |
| Whitened plus local regret, Single | 63 | 0 | 315 | 303 | 200 | 114 | 5 |
| Whitened plus local regret, Joint | 63 | 6 | 316 | 304 | 200 | 114 | 5 |
| Joint with shifted reconstruction query | 151 | 31 | 266 | 259 | 174 | 95 | 2 |

Every row had 500 valid discrete outputs. Joint gained 15 and lost seven panel graphs compared with Typed. The difference was +1.60 percentage points (95% interval −0.20 to +3.62, resampling 325 contour groups 10,000 times). On the 111 unfamiliar contours, graph matches rose from 29 to 31. Full programs rose from two to three. On the 42 novel graphs, Joint modified 12 proposals and recovered exactly the original five graph hits. It missed the total panel or stitch count on 36 and had wrong connections at correct totals on one. [Counts](../reports/residual_counts.csv) · [Paired changes](../reports/residual_pairs.csv)

## What could have been selected?

Each coverage column below chooses its own best candidate using the target. Candidates count edit paths including the original. Different paths may encode the same graph. A role or program hit requires a common signed mapping, including sewing order and flip. The exact contour endpoint additionally checks free-edge positions for structure, independently of these instruction tests.

| Population | Edits | Candidates | Counts | Graph | Signed order | Exact contour | Directed roles | Full |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| All 500 | ≤1 | 20,171 | 443 | 394 | 372 | 234 | 226 | 125 |
| | ≤2 | 167,584 | 483 | 447 | 419 | 263 | 243 | 131 |
| Unfamiliar 111 | ≤1 | 7,316 | 84 | 58 | 47 | 17 | 9 | 3 |
| | ≤2 | 73,748 | 100 | 74 | 59 | 21 | 10 | 3 |
| Novel 42 | ≤1 | 3,106 | 25 | 12 | 11 | 8 | 0 | 0 |
| | ≤2 | 33,710 | 34 | 19 | 16 | 10 | 1 | 0 |

Of 37 original novel misses, 23 lacked the target panel graph. In all remaining 14, the lowest Joint cost for a correct graph exceeded that of an incorrect graph. Even when given the true named graph directly, whitened image error preferred it to the original error only 17 times in 37. In the earlier experiment we compared feature differences between correct designs with matching totals. Here the competitor is a mistake actually made on the query. The score failed both screens. [Pool coverage](../reports/residual_pools.csv) · [Ranking and reference tests](../reports/residual_tests.csv) · [Decision](../reports/residual_gate.csv)

## Learning from independent training errors

We reused a [separate planner](heldout-choice-results.md) fitted on 8,000 training rows. It supplies structural logits only. Its first proposals on the remaining 2,000 training images generated 767,897 options under the same edits. The regression, covariance and retrieval used the first 8,000 only. There were 1,231 correct originals, 1,752 lists with a correct graph, 1,747 with both correct and incorrect graphs, five with only correct graphs and 248 with no correct graph. This split belongs to training. The reserved test was untouched.

We fitted conditional softmax scores over all candidates for each mixed list. Uniform target mass on the correct candidates lets each informative image contribute one loss. Planner uses change size, counts, expected counts, choice costs and probabilities. Learned adds the reconstruction scores, squared changes and neighbor votes. Shuffle permutes labels within lists. At development time we matched every candidate and its fixed scores to the original archive before choosing one. This is a transfer from the structural training planner to the Typed development planner.

| Method | Changed | Two edits | Graph | Signed order | Directed roles | Full | Novel graph |
|---|---:|---:|---:|---:|---:|---:|---:|
| Planner | 16 | 2 | 308 | 296 | 199 | 113 | 5 |
| Learned | 33 | 2 | 311 | 297 | 197 | 113 | 5 |
| Shuffle | 452 | 192 | 52 | 52 | 32 | 19 | 0 |

Learned gained four graphs and lost one versus Typed (+0.60 percentage points, paired interval −0.21 to +1.55). It gained nine and lost 14 versus fixed Joint. Of 500 development lists, 446 were mixed and one had only correct graphs. The direct indicator for keeping the first proposal had coefficient −0.180 after conversion to original feature units. Setting just this coefficient to zero at inference changed seven selections, one among the 42 novel images. Other features such as regret can still strongly favor the original. Of nine changes on the 42, none used two edits. Neither screen supports more seeds. The results concern discrete sewing and instruction recovery before generating coordinates, projection or simulation.

[Training](../experiments/structure/train_edit_choice.py) · [Blind choices](../experiments/structure/evaluate_edit_choice.py) · [Support](../reports/editchoice_train.csv) · [Counts](../reports/editchoice_counts.csv) · [Paired changes](../reports/editchoice_pairs.csv) · [Decision](../reports/editchoice_gate.csv)

## Reproduction

Use the six-element args array and CPU environment in [the shadow planner guide](heldout-choice-replay.md#commands-on-the-research-server), the sealed shadow lists, and the original [exchange fits](exchanged-training-results.md#reproduction). For a fresh workspace with these prerequisites, run the five stages in the order below, each with `--first` before the full run and omitting `--verify` and `--published`. On the archived workspace replay with

```bash
s=experiments/structure
"${cpu[@]}" "$s/visual_residual.py" "${args[@]}" --published
"${cpu[@]}" "$s/grade_visual_residual.py" "${args[@]}" "$refs" --published
"${cpu[@]}" "$s/train_edit_choice.py" "${args[@]}" --verify
"${cpu[@]}" "$s/evaluate_edit_choice.py" "${args[@]}" execute --published
"${cpu[@]}" "$s/evaluate_edit_choice.py" "${args[@]}" grade --refs "$refs" --published
```

Receipt prefixes in this order are `6fa54d96`, `cadff30d`, `34a7b5b2`, `321ad2ed` and `51140bf0`. Only the two grading calls read the independent development declarations. Rebuild the chart from aggregate counts with `python -B -m experiments.structure.plot_edit_pool`.
