# At which panel does the search lose the target?

We replayed the [external transfer](external-fronts.md) with the same model and images and recorded every top-eight decision. The final action sequences and their scores reproduce all archived beams. We also traced the first 112 images of the 500-image internal development split, in archive order. The internal examples provide a descriptive control. Their panel counts, topology distribution and image statistics differ from the external series.

## Following the target without constraining search

At each action we retain the identities of the parent and the selected event, including paths later pruned. We reconstruct a tree of all prefixes actually retained at some step. We erase the direction and flip of each seam opener after search. For a candidate starting panel we try every cyclic starting edge, preserving traversal direction. Every later closure must address the correct live seam. The second panel must come from the same reference, on the same path and with a different panel identity. We require the appropriate separator after each panel, including end of sequence after the second if the reference has two panels.

This comparison allows all permutations through the first two panels. It preserves self-joins, multiple seams between the same panels and free subdivisions. Unresolved openings need not have the correct eventual partner yet. A two-panel prefix can match even when the two panels are unrelated. Each checked target has at most 128 stitches in total and at most 320 events, so any permutation fits the address and length limits. The detector checks prefix existence, never the number of equivalent witnesses.

| Stage, out of 112 | Internal | Original external | Filtered external |
|---|---:|---:|---:|
| First panel edges | 111 | 33 | 33 |
| First panel with separator | 110 | 16 | 16 |
| Through second panel edges | 105 | 0 | 0 |
| Through second separator | 105 | 0 | 0 |
| Two-panel prefix in a completed candidate | 92 | 0 | 0 |
| Exact unsigned graph in a completed candidate | 62 | 0 | 0 |
| Any completed candidate | 107 | 112 | 112 |

The 16 external first-panel matches in both arms all come from the dress series. The final row is a separate completion count. The five internal searches with no complete plan remain in the denominator. [Full search table](../reports/external_search.csv).

## A reference path under the model

In a separate diagnostic, we provide reference events to the decoder in the archived internal order or alphabetical external panel order. We start each external cycle at source edge zero. At each required opening we take the most probable of the four direction and flip combinations, then feed the actual choice back into the model. This constructs one valid unsigned witness. It is a greedy choice without a guarantee of maximal sequence likelihood. The ordinary search mask permits all steps for every witness. We use the original log softmax before masking, and average negative log probability across actions within each design.

The internal reference costs 0.153 nats per action on average. External costs are 4.557 and 4.772 with original and filtered input. The selected predictions cost 0.049, 0.096 and 0.062 respectively, conditional on completing a plan. A witness scores higher than the selected path in 14 of the 107 completed internal cases and neither external arm has such a case. The model ranks the final stop first among legal actions on 112 internal and 32 external targets per arm when supplied these prefixes. Changing only the stop decision would leave the early panel failures in place. The ordered score cannot exclude a better alternative serialization. In the CSV, costs use millionths of a nat and mean lengths and stop ranks use thousandths.

## Does training contain matching starts?

We index the first two panels in the 10,000 training action sequences. We then repeat with every ordered pair of different panels from the same training example moved to the front. All live pointers are recomputed. We keep the training start edge fixed. Enumerating the relative cyclic shifts on the reference side suffices for these comparisons. An opening that leads beyond the prefix identifies an available seam, without specifying its later partner. Matching both panels requires the same transition after the second, including whether the sequence ends.

| External coverage | Native | Reordered |
|---|---:|---:|
| Designs with some first panel / 112 | 80 | 112 |
| Designs with some two-panel prefix / 112 | 64 | 96 |
| Designs with an attached pair / 112 | 64 | 96 |
| Individual panel roles / 736 | 416 | 640 |
| Designs covering every panel separately / 112 | 32 | 64 |
| Distinct contacts / 992 | 112 | 400 |
| Designs covering every contact separately / 112 | 0 | 0 |

A contact is an unordered pair of different panels joined by at least one seam. Matching a contact still checks all its actual seam pointers through the two panels. Distinct contacts can use different training witnesses. The three-panel sleeveless jacket family accounts for all 16 remaining misses at the second separator. This inventory suggests a direct trial of training order and also exposes its limits. A learned decoder may compose unseen combinations, so this is an inventory of witnessed local structures, not an upper bound on generative performance. [Training inventory](../reports/external_inventory.csv).

## Matched intervention

We train two copies of the image-conditioned action model from the same initialization on CPU. One uses native order. For each design, the intervention samples one ordered pair uniformly among distinct joined panels in both directions and places it first, retaining the order of all remaining panels. Examples without cross-panel seams keep the original sequence. A per-design random bit sets the phase of the alternation between original and modified orders. The intervention uses each order for nine epochs. We check directed joins, flips, edge indices, sequence lengths and native state features before training. The action sequences differ for 9,333 designs. Both arms use seed 1212, the same image descriptors, length-bucketed minibatches, 843,748 events and 313 optimizer steps per epoch for 18 epochs. This is a matched retraining test. We compare against its own control even if the older checkpoint behaves similarly.

We seal the two width-eight searches before consulting any target. The primary comparison is survival of both panels on the original external images, followed by complete candidates, panel count, exact unsigned topology and internal cost. Filtered images use the same weights. These are exploratory structural measures. Geometry, sewing intent and drape require additional evaluation.

## Measured effect of the intervention

![Survival of a compatible reference path in the paired training runs](../paper/contact_order.svg)

Both fits started with the same parameter digest, and each took 5,634 updates over 15,187,464 action observations. Last-epoch training loss was 0.1401 for native and 0.4309 for alternating order. The intervention changes the target distribution as well as the exposure to different starts. These losses cannot distinguish lack of capacity from insufficient optimization.

| Metric out of 112 | Internal native → contact | Original native → contact | Filtered native → contact |
|---|---:|---:|---:|
| First panel edges | 112 → 112 | 32 → 96 | 16 → 96 |
| First separator | 111 → 110 | 16 → 18 | 0 → 53 |
| Second separator | 106 → 105 | 0 → 0 | 0 → 0 |
| Any completed plan | 107 → 105 | 112 → 109 | 112 → 59 |
| Two-panel prefix in completed plan | 88 → 76 | 0 → 0 | 0 → 0 |
| Correct count in beam | 92 → 82 | 0 → 0 | 0 → 0 |
| Exact graph in beam | 60 → 52 | 0 → 0 | 0 → 0 |
| Exact selected graph | 43 → 38 | 0 → 0 | 0 → 0 |

The original external arm gains 64 edge prefixes, then only two compatible first separators. The filtered arm gains 53 first separators but loses 53 completed outputs. These totals refer to different events. Of the 53 filtered cases with a compatible first separator, 24 have no completed output and 29 have at least one, which need not descend from that prefix. On the internal control, two designs gain an exact candidate and ten lose one. Both external conditions fail the primary test at the second panel. The expanded inventory does not by itself improve full structural generation. We retain the existing generator as the baseline. No claim about independent drafting relations follows from this intervention.

[Scores by family](../reports/contact_order_scores.csv) and [paired gains and losses](../reports/contact_order_moves.csv) use one vote per design. A completed candidate must terminate within the action budget. The two ordered-prefix stages require an actual boundary transition. The count and full-graph checks use completed candidates only, scoring missing candidates as zero. In the figure, the fifth row requires a compatible first and second panel in a completed candidate. The two internal native columns in the replay and retraining studies describe different checkpoints. The filtered and original external columns reuse the same designs.

## Relation to prior work

[GarmentDiffusion](https://ijcai.org/proceedings/2025/163) already shuffles panels while preserving their internal edge order for pattern completion. We treat order augmentation as a diagnostic. Our question here is whether bringing an actual joined pair to the front helps an autoregressive decoder retain an executable sequence of live seam addresses. [Learning Sewing Patterns via Latent Flow Matching of Implicit Fields](https://arxiv.org/abs/2601.17740) represents boundaries and seam endpoints as fields and predicts connections after extracting segments. [AutoSew](https://arxiv.org/abs/2602.22052) predicts correspondence from given contours. Both motivate separating tests of panel proposal and partner prediction. A method supplied the correct contours would need its own input condition. Neither an order experiment nor a count of correct partners evaluates the intended amount of ease or gathering.

## Replay

Use the [external archives and arguments](external-fronts.md#replay). PAIR is the matching paired training and internal development root from [connected panels](connected-panels.md#replay). Use W under the server home. All individual traces, supervision and weights stay there. The earlier generation pilot is independent of this replay. These commands assume the paired external prediction and corrected grading archives already exist.

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=""
both () {
  "${py[@]}" "$@" --first
  "${py[@]}" "$@"
}
both scripts/audit_external_search.py "${args[@]:0:4}" "$A/full/fit" "$PAIR" "$P" "$E/original" "$E/foreground" "$E/original_grade" "$W/search"
both scripts/index_panel_starts.py "${args[1]}" "$PAIR" "$W/search" "$W/index"
both scripts/train_contact_order.py "${args[@]:0:4}" "$W/fit"
inputs=("${args[@]:0:4}" "$W/fit" "$E/original" "$E/foreground")
"${py[@]}" scripts/predict_contact_order.py "${inputs[@]}" "$W/smoke" --first --small
"${py[@]}" scripts/grade_contact_order.py "$W/search" "$W/smoke" "$W/smoke_grade" --first
both scripts/predict_contact_order.py "${inputs[@]}" "$W/blind"
both scripts/grade_contact_order.py "$W/search" "$W/blind" "$W/grade"
"${py[@]}" - "$W/grade" <<'PY'
import json, sys
from collections import Counter
from pathlib import Path
folder = Path(sys.argv[1])
for arm in ("original", "foreground"):
    items = [json.loads((folder / f"{arm}_{i:03d}.json").read_bytes())["contact"] for i in range(1, 113)]
    print(arm, Counter((x["panel1"], x["completed"]) for x in items))
PY
python -B scripts/plot_contact_order.py
python -B -m pytest -q -p no:cacheprovider tests/test_external_search_tables.py tests/test_contact_order_tables.py
```

The inventory pilot uses 128 training examples. The training pilot uses 128 examples for two epochs. Search and grading pilots use eight internal and seven examples from each external condition. The first pilot outputs are replayed exactly in the full passes with the respective weights. The training and inventory pilots use smaller inputs and their results stay separate.
