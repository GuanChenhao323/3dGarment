# Predicting sewn order before unstitched edges

A generated contour can contain the right stitches in the right order and still split its free boundary incorrectly. We tested whether removing every FREE action from causal prediction helps the model recover the ordered sewing graph. The [joint free-run experiment](joint-free-runs.md) revised existing runs. Here every sewn edge and every panel terminator has a slot for zero to five preceding unstitched edges. A whole run can appear or disappear.

## Controls

* **Dense** generates every edge and panel terminator.
* **Refilled** removes all FREE actions from the dense prediction and predicts gaps anew. It must preserve sewn order and direction whenever reconstruction succeeds.
* **Ports** learns the shorter causal sequence directly, then uses exactly the same gap network as refilled.
* **Prefix** is the archived [residual count control](remaining-counts.md#count-intervention). It is an external reference with different training. The matched comparison is ports against refilled.

Each causal model has 382,737 parameters. We use the same cell features, initialization seed, mini-batch membership, 313 optimizer steps per epoch and 18 epochs on 10,000 designs. Dense has 843,748 targets per epoch and ports has 712,764. Their per-event training losses are on different tasks. Both reconstruction arms also pay for a bidirectional model trained on factored reference sequences. It sees predicted sewing actions at inference. This introduces exposure to unseen combinations of actions.

Factoring and expanding every training stream must recover it exactly. Among 109,440 training panels, 642 have no stitches and 698 have just one sewn edge. The terminal slot lets the model represent an isolated panel. If the independent slot maxima leave fewer than three edges, we enumerate the feasible assignments on that panel and maximize the sum of logits. This requires at most three slots. We never supply the correct panel size. An unfinished stream or one exceeding 320 actions after expansion is a failure.

We seal image-only predictions before independent scoring. For the [nested tests](stitch-vertex.md) we reconstruct panel sizes and paired edge addresses directly from the actions. Oriented agreement ignores unstitched edges. Collapsed agreement also requires the locations of the free runs. Exact agreement also requires their lengths in edge counts. These tests do not assess coordinates, seam lengths or cut validity. The 111 unseen designs have exact structures absent from the training inventory. This split cannot establish coverage beyond the original component library.

## Reproduction

Use the shell variables from the [count experiment](remaining-counts.md#reproduction) and its full blind prefix predictions. Keep the outputs under the server home directory. The pilot uses two epochs on 128 training designs. On eight validation inputs both newly trained causal models reached the limit on all eight. We retained those failures and separately tested reconstruction on completed streams.

```bash
set -e
root="$j/ports"
for part in pilot full; do
  flag=()
  if [[ "$part" == pilot ]]; then flag=(--small); fi
  "${py[@]}" scripts/train_port_stream.py "${base[@]}" "$root/fit/$part" "${flag[@]}"
  "${py[@]}" scripts/predict_port_stream.py "${base[@]}" "$root/fit/$part" "$root/pred/$part"
  "${py[@]}" scripts/score_port_stream.py "$PAIR" "$REF" "$d/plain_pred" "$dest/decode/full/blind" "$root/pred/$part" "$root/score/$part"
done
```

## Development results

| Plan | Valid / 500 | Both counts | Oriented | Collapsed | Exact | Unseen oriented / 111 | Unseen exact / 111 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prefix | 500 | 247 | 232 | 230 | 133 | 12 | 0 |
| Dense | 490 | 232 | 221 | 220 | 137 | 7 | 0 |
| Refilled | 490 | 232 | 221 | 219 | 131 | 7 | 0 |
| Ports | 492 | 252 | 238 | 236 | 142 | 10 | 1 |

All eight ports failures and ten dense failures reached the action limit. Refilling introduced no overflow. See [support breakdown](../reports/port_stream_500.csv) and [paired differences](../reports/port_stream_paired_500.csv).

At fixed gap decoder, ports gained 31 oriented matches and lost 14, a 3.4 percentage point increase (95% paired design bootstrap interval 0.8 to 6.0). Exact agreement rose by 2.2 points (17 gains and six losses, interval 0.4 to 4.0). Refilling alone lost six exact matches on net. The difference against unmodified dense generation was only +1.0 point (−1.4 to +3.4) and against prefix was +1.8 points (−1.0 to +4.6). These exploratory intervals use 10,000 resamples and one training seed, with no adjustment for multiple comparisons.

On unseen designs the oriented gain over refilled was three designs (seven gains, four losses) and ports fell two short of prefix. The single exact match came from the 48 designs with a known collapsed graph and a new subdivision. None of the 49 designs with new collapsed structure or 14 with new simple panel graphs matched exactly. The single gain satisfies the screening criterion for drawing these plans. It is weak evidence for generalization. Keep all controls and test correspondence on generated coordinates before advancing any replacement.
