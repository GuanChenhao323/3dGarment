# Learning directed stitch operations on a frozen image generator

The [plain serial model](vertex-reachability.md) learned to generate anonymous panels, curves and paired edges from images. It received no relation targets during training. Freeze its weights and train a small head that predicts one executable operation for each predicted stitch. All heads use the same underlying image and action features. Validation replays the archived free predictions, including four length-limit failures. Training uses teacher-forced actions, so the head can still face a train–test gap in edge states and stitch pairing.

## Model

Read the 96-dimensional fused representation at both referenced edges. Recover the opening and closing actions from the compiled stitch addresses and verify both lookups. For each pair of states $a,b$, evaluate the same 192 → 64 → 5 network with a SiLU activation on both concatenations $[a,b]$ and $[b,a]$. Average the equality logits. Each order supplies two more class logits (ease and gather) and their log amounts. Swapping **fixed** states swaps both directed choices while preserving equality. Regenerating a sequence in another order can change the states.

Train each of the 12,677-parameter heads with AdamW, learning rate 0.003, weight decay 0.01, gradient norm cap 1 and seed 1212. Replay the archived batch order for 18 epochs on 10,000 training designs with 301,662 stitches. The loss is 0.4 times five-way cross entropy plus a smooth L1 penalty with transition 0.05 on the selected log amount. Equality contributes zero regression loss. Average over all stitches in the batch.

* **program** uses program declarations in the loss.
* **measured** uses labels derived from the training curves.
* **opener** uses declarations and zeros the closing state. The retained state still has contextual information.

Equality, a second frozen program network applied to the plain predictions (cross), and matched reference declarations (declared) provide controls. Only the last receives privileged information at inference. Type and direction scores count matches at the original addresses without checking the amount. Solver evaluation checks actual length residuals against independent reference operations. The full rematch pass also measures changed correspondences, fidelity and T2.

## Reproduction

Prepare the [anonymous study](anonymous-pattern-study.md), the plain control and the [shared-length evaluation](shared-lengths.md) first. Keep features, checkpoints and per-design traces in the server home directory. Use the same single-thread CPU environment as the parent study.

```bash
for part in pilot full; do
  d="$OUT/anonymous/$part"
  r="$d/readout"
  python -B scripts/train_pair_readout.py "$FEATURES" "$d/data" "$d/fit" "$d/plain" "$r/fit"
  python -B scripts/predict_pair_readout.py "$FEATURES" "$d/data" "$d/fit" "$d/plain" "$d/plain_pred" "$r/fit" "$r/pred"
done
for flag in --first ""; do
  for mode in "" --full; do
    python -B scripts/score_pair_readout.py "$PAIR" "$REF" "$d/pred" "$d/score" "$d/plain_pred" "$d/plain_score" "$d/shared_length/plain" "$r/pred" "$r/score" $flag $mode
  done
done
```

The [prediction counts](../reports/pair_readout_predictions_500.csv) cover 13,498 generated stitches on 496 valid designs in each arm. Counts alone do not measure correctness. Compare all 500 inputs, retaining rejected outputs as failures. This is a development experiment.
