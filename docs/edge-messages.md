# Does a shared instruction help draw two compatible edges?

We use the [Joint planner](boundary-bundles.md) to predict which panels appear, how many edges they have and which edges are sewn. We freeze this planner for the three drawing models. A validation image provides its own structure and coordinates. Reference panel names, edge counts, connections, coordinates and instructions are unavailable to the models. The planner chooses identities and local structures from training vocabularies. This limitation matters when interpreting coverage. A new combination of local parts can represent a previously unseen graph, but a completely new local mask cannot be selected.

## The message at a stitch

Each boundary edge receives a projected image feature, the predicted panel identity, two indices counting from the ends of its boundary sequence and the directed stitch port with its flip. A residual network aggregates the preceding edge, the following edge and its sewing partner. An unsewn edge uses itself in the partner position. The first block predicts one instruction per pair in the order used by the output pattern.

For a seam between A and B we predict a role and an amount. The role is equality, ease on A or B, or gathering on A or B. For ease with allowance c the amount is log(1 + c). For a gather ratio r it is log r. At the two ports we deliver the same amount and reverse the donor designation. The message uses a hard class and its selected value. It excludes the other logits. We detach it before drawing so a coordinate loss cannot directly tune the numerical instruction as a latent channel. Geometry gradients still update shared edge features. A second residual block draws both contours with the messages. The drawing model predicts continuous coordinates, curve parameters, curve type and placement. Its output uses anonymous panel names.

The same code predicts an instruction and supplies it to a separate geometric solver after drawing. Neural conditioning alone gives no guarantee that the curves satisfy the instruction.

## Matched training

The three runs share initialization, model dimensions, minibatch order, image inputs, panel vocabulary and coordinate losses. AdamW uses a cosine decay from 0.003 to 0.0003 over 18 epochs on 10,000 training designs. Every epoch processes 301,662 stitches. Training uses the training patterns' local structure and pairings. No target instruction enters either forward pass.

| Model | Training supervision for the seam head | Message sent during drawing |
| --- | --- | --- |
| Plain | None | Constant equality at every sewn edge |
| Measured | Class and amount inferred from training geometry | Predicted class and selected value |
| Program | Class and amount recorded from drafting operations | Predicted class and selected value |

Measured uses the archived [conversion](../scripts/prepare_anonymous.py). A length difference within 1 mm maps to equality, and a ratio at least 1.1 maps a larger difference to gathering. Program supervision can specify ease even when the observed pair has equal lengths. Plain allocates the same head but skips its losses and predictions in the drawing input. This keeps parameter allocation and training steps equal. The number of supervised outputs differs by design.

## What would count as evidence?

The development cohort has 388 images at ranks 113–500. We report all designs including rejections, all 76 previously unseen cyclic structures and all 34 new panel multigraphs. Held-out structures in this cohort do not establish novelty outside a component library. The reserved 2,000-design test is separate.

The primary comparison is Program with its predicted instructions against Plain with equality. To test the value of procedural labels compare against Measured executing its own instructions. To test the value of learning the reader, compare against Plain with the five-role anonymous table. Keep all three drawings and apply six policies to each.

| Policy | Information available during execution |
| --- | --- |
| Raw | No adjustment |
| Equal | Same-length request at every predicted pair |
| Anonymous | Full five-role lookup from training on the generated address stream |
| Measured | Instructions from the Measured model on this image |
| Program | Instructions from the Program model on this image |
| Declared | Reference transfer at matched pairs and equality elsewhere, diagnostic only |

Predicted pairings and operand order must agree exactly before exchanging instructions. Each intervention starts at the original drawing with the same 10 mm vertex budget. The [independent checker](paired8-results.md) scores against reference declarations, then matches the solved drawings again. A T2 pass can coexist with missed stitches. Verification additionally checks complete correspondence, cutting, direction and rematching. Joint success further requires the whole requested program to match within tolerance and the output to satisfy its own requests. An unexecuted raw drawing has no program and its joint count is undefined for interpretation. We report IoU and stitch F1 alongside these outcomes. Paired intervals resample whole inputs.

## Reproduction

Use the same environment, paths, training images, reference list and B directory as the [Joint run](boundary-bundles.md#reproduction). Complete its five-role reader before the new experiment. The first training run is an integration check on 128 designs over two epochs. The first eight images with the resulting weights have a separate output directory. The main replay uses only the full training weights.

```bash
set -euo pipefail
train=(nice -n 19 python -B scripts/train_edge_messages.py "${Roots[@]}" "$Pair" "$B/fit" "$B/messages")
draw=(nice -n 19 python -B scripts/draw_edge_messages.py "${Roots[@]}" "$B")
score=(nice -n 19 python -B scripts/grade_edge_messages.py "$Pair" "$Ref" "$B")
"${train[@]}" --first
"${draw[@]}" "$B/messages_smoke" --first --smoke
"${score[@]}" "$B/messages_smoke" "$B/messages_smoke_scores" --first
"${train[@]}"
"${draw[@]}" "$B/messages_draw" --first
"${score[@]}" "$B/messages_draw" "$B/messages_scores" --first
"${draw[@]}" "$B/messages_draw"
"${score[@]}" "$B/messages_draw" "$B/messages_scores"
python -B -m pytest -q -p no:cacheprovider tests/test_edge_messages.py
```

## Results on the 388 development images

All models used the same predicted plan. Complete correspondence depends on the drawing because the checker matches panels geometrically. Verified includes correspondence, orientation, cutting and rematching checks. Joint also requires matching the independent declarations and satisfying the requested instructions. All counts retain the full denominator.

| Drawing and solver input | Complete | T2 | Verified | Joint | IoU | Stitch F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain, unmodified | 142 | 0 | 0 | — | .7495 | .7805 |
| Plain, equality | 142 | 59 | 38 | 20 | .7449 | .7797 |
| Plain, five-role lookup | 142 | 67 | 47 | 43 | .7460 | .7788 |
| Measured, own instructions | 147 | 40 | 22 | 17 | .7429 | .7762 |
| Program, equality | 146 | 60 | 40 | 25 | .7452 | .7752 |
| Program, five-role lookup | 146 | 69 | 49 | 45 | .7444 | .7759 |
| Program, own instructions | 146 | 71 | 49 | 44 | .7464 | .7710 |
| Program, reference diagnostic | 146 | 87 | 63 | 63 | .7478 | .7773 |

The [scores](../reports/bundles_messages_scores.csv) and [paired differences](../reports/bundles_messages_pairs.csv) give 30 gains and 18 losses in T2 against Plain with equality, a difference of 3.09 percentage points with a paired interval of −0.26 to 6.70. Verification gained 24 and lost 13, with an interval of −0.26 to 5.93 points. On identical Program drawings, switching from lookup to the model's instructions gained two verified designs and lost two. On the 76 unseen structures Program verified one design. It had no complete correspondence on the 34 new graphs, so changing solver instructions alone cannot recover these cases under this protocol.

For the [drawing intervention](message-edits.md), removing the messages at inference while keeping Program instructions for solving reduced verification from 49 to 40. All nine discordant designs favored the active model. Training with the same supervision but constant drawing messages (Auxiliary) yielded 47 verified, both with its own instructions and with Program instructions. Against Auxiliary with its own instructions Program gained 13 and lost 11. This leaves the benefit of sending messages during training unresolved. See the [intervention scores](../reports/bundles_message_controls_scores.csv) and [paired controls](../reports/bundles_message_controls_pairs.csv). These development comparisons are separate from the [reserved 8B endpoint](reserved-e1.md).
