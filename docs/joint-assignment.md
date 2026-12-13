# Must an opening choose its orientation before its partner is known?

The [per-panel count study](panel-counts.md) found only nine of 62 new sewing orders when the causal model received the correct positions of all openings, closures, free edges and panel boundaries. Here we first hold those classes fixed and let the model see the entire class sequence. We then return to predicted positions, including all generation failures.

All results use the same 500 development images. The training inventory covers 389 reference graphs. Of the other 111, 62 have a new oriented sewing order even when free edges are ignored. These groups describe the observed training sample. They do not identify designs outside a drafting library. This is a single-seed exploratory study with repeated comparisons on this split.

## A global assignment with two matched readouts

An image and a class sequence define two ordered lists of locations, openings and closures. A valid pair has its opening earlier than its closure. We erase previous pointer values and both bits at each opening, then recompute the indices and live counts. We test that two streams with different assignments and the same classes yield identical network inputs and predictions. The training encoder and compiler must exactly round-trip all 10,000 streams, including joins within a panel.

Two 64-unit LSTMs scan the sequence in opposite directions. The four possible attributes combine endpoint record order and the orientation flip. Neither bit designates a gather donor. For opening i, closure j and attribute h, the model computes a scaled dot product d(i,j,h) of two 24-dimensional projections. The joint logit adds an opening-specific term b(i,h). The separate logit adds the same opening term to the mean of the four dot products, so the preferred attribute is independent of the chosen closure. Both arms have 396,220 parameters and receive the same image and class context. The opening representation can attend to later information through the backward recurrence in both arms.

For each possible pair we marginalize over the four attributes by log-sum-exp. Training averages the opening-to-closure and closure-to-opening cross-entropies and adds the attribute loss on the target pair. At inference we take the best attribute for each legal pair, maximize the total score by one-to-one assignment and re-encode the chosen partners as live pointers. The method optimizes a joint assignment at inference. The training loss uses local conditional normalization. Neither arm reads reference coordinates or program labels during inference.

## How much information is in correct edge classes?

We disclose position classes from the reference only after sealing the blind outputs. Whole-design success below is the [oriented order](../reports/joint_assignment_500.csv). With the reference classes, the observed exact graph counts coincide with oriented matches. Partner accuracy in the final column uses the specified opening and closure positions, without requiring a correct flip.

| Model | All 500 | Unseen graph 111 | New order 62 | Correct partners / 14,266 |
|---|---:|---:|---:|---:|
| Causal decoder | 371 | 36 | 9 | 12,635 |
| Separate | 466 | 89 | 42 | 14,264 |
| Joint | 466 | 91 | 46 | 14,264 |

Compared to the causal decoder, joint assignment gained 101 designs and lost six (difference +19.0 percentage points, paired design bootstrap interval 15.4 to 22.6). This comparison changes both access to future classes and the architecture. The matched comparison between joint and separate gained ten and lost ten (0.0 points, −1.8 to 1.8). Within the 62 new orders, the joint model gained five and lost one relative to separate (two-sided exact paired p = 0.219). Differences between the two matched models remain uncertain. See [paired contrasts](../reports/joint_assignment_paired_500.csv) and [position-level metrics](../reports/joint_assignment_known_500.csv).

A post hoc [image shift](../reports/joint_assignment_shift_500.csv) gives each model the previous image in validation order, wrapping at 500. Aligned inference reproduced every archived output. Joint assignment still recovered 438 of 500 orders and 36 of the 62 new orders under the shift. The separate model recovered 388 and 24. Thus a substantial fraction of assignments can be recovered despite mismatched images. Correct positions supply the number, arrangement and class of every edge, which is a strong information advantage.

## Reassignment on the model's own positions

We retained the greedy and mean-selected [prefix paths](prefix-beam.md), stripped their addresses and opening attributes, and reassigned them with the same trained models. Each group has two failures. Within each source, occupied positions and panel degrees are identical by construction. These are the blind results.

| Source | Assignment | Oriented / 500 | Exact / 500 | Unseen oriented / 111 | New order / 62 |
|---|---|---:|---:|---:|---:|
| Greedy | Original | 263 | 166 | 10 | 0 |
| Greedy | Separate | 268 | 169 | 11 | 0 |
| Greedy | Joint | 263 | 166 | 10 | 0 |
| Mean | Original | 271 | 178 | 14 | 1 |
| Mean | Separate | 274 | 179 | 15 | 1 |
| Mean | Joint | 270 | 176 | 14 | 1 |

On greedy paths separate assignment gained five oriented matches and lost none (two-sided exact paired p = 0.0625). Joint assignment gained two and lost two. On mean paths separate gained four and lost one, while joint gained two and lost three. The reference-conditioned effect did not transfer to comparable gains on generated inputs.

## Does deferring assignment help propose better positions?

We trained a matched pair of 382,737-parameter causal models with identical input images, action counts, batch order and initialization. Dense generates full actions. Classes predicts canonical opening and closure tokens and leaves addresses and orientation to the global stage. Neither stream omits free edges. Both use the same grammar and 320-step budget. We applied the same global networks to both streams. The original dense output is an additional baseline without the cost of reassignment. The historical prefix generator is a separate model.

| Decision | Stream | Assignment | Valid | Correct degrees | Oriented | Occupancy | Exact |
|---|---|---|---:|---:|---:|---:|---:|
| Greedy | Dense | Original | 490 | 269 | 256 | 177 | 169 |
| Greedy | Dense | Joint | 490 | 269 | 256 | 177 | 167 |
| Greedy | Classes | Joint | 499 | 252 | 240 | 155 | 149 |
| Mean | Dense | Original | 485 | 280 | 267 | 192 | 183 |
| Mean | Dense | Joint | 485 | 280 | 267 | 192 | 182 |
| Mean | Classes | Joint | 493 | 274 | 263 | 172 | 165 |
| Mean | Dense | Separate | 485 | 280 | 270 | 192 | 184 |
| Mean | Classes | Separate | 493 | 274 | 267 | 172 | 168 |

Occupancy compares the multiset of cyclic binary sewn-edge masks. For mean selection with joint assignment, deferral gained 11 exact matches and lost 28 (−3.4 points, −5.8 to −1.0). Among the 111 unseen graphs oriented matches increased from seven to 11 and exact matches fell from one to zero. Among 62 new orders the oriented count fell from one to zero. Inspecting any completed path in a beam of eight gave an exact ceiling of 269 for dense with joint assignment and 246 for classes with joint assignment. These retrospective ceilings allow reference queries. See [all decisions](../reports/position_stream_500.csv) and [paired contrasts](../reports/position_stream_paired_500.csv).

## Did the blind improvements survive redrawing?

We took both reassignments on the frozen greedy source through the [independent receiver and vertex solver](receiver.md), keeping the 10 mm motion budget, independent correspondence, cutting and rematching checks. We replayed initial coordinates and instructions against the archived model on every successful original stream. We reused the original outputs for identical actions. Changed inputs are redrawn because the coordinate head consumes the complete action sequence. This comparison includes the resulting coordinate changes.

| Assignment | Complete before projection | T2 | Verified | Exact and verified | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|
| Original | 167 | 158 | 102 | 70 | .720220 | .705931 |
| Separate | 166 | 160 | 101 | 70 | .720965 | .709538 |
| Joint | 166 | 160 | 101 | 70 | .719539 | .708028 |

All three rows use predicted independent ratios. Verified counts under equality, fixed 1.10 and predicted amounts were 79/102/102 for original and 78/101/101 for either reassignment. The [full drawing scores](../reports/joint_assignment_drawings_500.csv) and [paired contrasts](../reports/joint_assignment_drawings_paired_500.csv) include both failed paths. Each reassignment lost the same previously verified design and gained none. Neither assignment update warrants replacing the greedy baseline.

In the single discordant verification case, both methods changed one flip, with no change of closure address or endpoint order. Initial matching dropped from 34 to 25 seams after redrawing. Post-solve stitch F1 fell from 1 to .735294, while T2 passed on both drawings. Neither drawing matched the exact reference topology. This example illustrates why an orientation decision and its effect on drawing and correspondence must be measured together. It does not show that changing any flip would have that effect.

We [tested the ambiguity of rule labels and amounts at fixed topology](assignment-intent.md) separately. Edge positions can constrain partner choice tightly while leaving room for different gather requests.

## Reproduction

Use the projected image setup in [the transfer study](reachable-vertex.md), `P` from [prefix search](prefix-beam.md#reproduction), `D` from [the panel study](panel-counts.md#reproduction) and `Rcv` from [the receiver study](receiver.md#reproduction). Run under the private server home directory. The assignment networks trained on 301,662 seams per epoch. The two proposal networks used 843,748 events per epoch. Each model used 18 epochs, 10,000 designs, seed 1212, AdamW and the archived batch orders. The development data never selected an epoch. The recorded device was an A800 with PyTorch 2.5.1+cu121. Select an available device before using the CUDA training commands. Prediction, verification and scoring used CPU. Preserve the first eight samples in each output directory for the replay checks.

```bash
set -e
J="$Q/global_assignment"
base=("${args[@]:0:4}")
export CUBLAS_WORKSPACE_CONFIG=:4096:8
for part in small full; do
  flags=()
  if [[ "$part" == small ]]; then flags=(--small); fi
  "${py[@]}" scripts/train_joint_assignment.py "${base[@]}" "$J/$part/net" --cuda "${flags[@]}"
  "${py[@]}" scripts/train_position_stream.py "${base[@]}" "$J/$part/stream" --cuda "${flags[@]}"
  s="$J/$part"
  passes=(--first)
  if [[ "$part" == full ]]; then passes+=(""); fi
  for flag in "${passes[@]}"; do
    "${py[@]}" scripts/predict_joint_assignment.py "${base[@]}" "$s/net" "$P/draw" "$s/blind" $flag
    "${py[@]}" scripts/predict_position_stream.py "${base[@]}" "$s/net" "$s/stream" "$s/generated" $flag
  done
  for flag in "${passes[@]}"; do
    "${py[@]}" scripts/score_joint_assignment.py "${base[@]}" "$s/net" "$P/draw" "$s/blind" "$PAIR" "$REF" "$D/order" "$D/audit" "$s/grade" $flag
    "${py[@]}" scripts/score_position_stream.py "$PAIR" "$REF" "$s/generated" "$D/order" "$s/structure" $flag
  done
done
s="$J/full"
"${py[@]}" scripts/shift_joint_assignment.py "${base[@]}" "$s/net" "$PAIR" "$REF" "$D/order" "$s/grade" "$s/shift"
for flag in --first ""; do
  "${py[@]}" scripts/verify_joint_assignment.py draw "${args[@]}" "$Rcv/full/fit" "$s/blind" "$Rcv/full/draw" "$s/vertices" $flag
done
for flag in --first ""; do
  "${py[@]}" scripts/verify_joint_assignment.py grade "$PAIR" "$REF" "$s/vertices" "$s/grade" "$Rcv/full/grade" "$s/verified" $flag
done
```

In the private verification records, the legacy grader slots `prefix`, `sum`, `mean` hold original, separate and joint assignments respectively. The protocol stores this mapping and the aggregate tables use the actual assignment names. Each case index refers to one development input in frozen order. Only grouped results are distributed.

The following check locates the discordant case privately and compares all opening attributes against the original.

```bash
PYTHONPATH="scripts:${PYTHONPATH:-}" "${py[@]}" - "$s/blind" "$s/grade" "$s/verified" <<'PY'
from pathlib import Path
from draw_port_stream import checked
from grade_stitch_vertex import sealed
from train_joint_assignment import labels
import sys
pred,top,grade=map(Path,sys.argv[1:])
pf,tf,gf=[sealed(d,"all") for d in (pred,top,grade)]
for i in range(1,501):
 r=checked(grade,gf,i)
 if len({v["independent"]["verified"] for v in r["scores"].values()})==1:continue
 actions=checked(pred,pf,i)["prefix"]
 t=checked(top,tf,i)["prefix"]
 print("novel",r["unseen"])
 for slot,m in (("prefix","original"),("sum","separate"),("mean","joint")):
    a,b=labels(actions["original"]),labels(actions[m])
    d=r["scores"][slot]["independent"]
    print(m,"partner,side,flip changes",int((a[:,0]!=b[:,0]).sum()),int((a[:,2]//2!=b[:,2]//2).sum()),int((a[:,2]%2!=b[:,2]%2).sum()),"oriented",t[m]["oriented"],"exact",t[m]["exact"],"raw matched",r["scores"][slot]["raw"]["matched"],[(k,d[k]) for k in ("verified","complete","over","t2","iou_ppm","f1_ppm")])
PY
```
