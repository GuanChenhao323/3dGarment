# S225. Does the paired loss distinguish images that a single reader still confuses?

The [S224 training objective](paired-role-training.md) can prefer the correct assignment of two role vectors even when one image favors the other image's vector. [Winoground](https://arxiv.org/abs/2204.03162) studies two images and two captions with shared vocabulary. [Anudeep and Poddar](https://arxiv.org/html/2611.30538v1) distinguish the summed assignment score from individual comparisons in image and text retrieval. We use the distinction to diagnose the garment loss. Here the candidates are directed gather vectors at identical generated stitch addresses, with a third choice at every address and independent predictions on all stitches. The comparison supplies reference vectors only in scoring.

## Fixed readout

Run after full S224 grading. Keep the registered S224 decision unchanged. From the 67 repeated S223 streams take all unordered pairs with two compatible orders and different reference gather roles at one or more positions. Retain the original Free-based maps. The [previous exchange](plan-matched-exchange-results.md) established that exactly 20 streams have such pairs. Report excluded pairs and distinguish repeated pairs from independent evidence. Use the original log probabilities and the three S224 logit arrays with argmax reproduced against the saved commands.

Let u and v be the two mean logit advantages of own versus swapped reference vectors on the differing positions as in S224. Report four nested events per pair, counting ties as failures.

1. **Assignment** requires u + v > 0.
2. **Individual** requires both u > 0 and v > 0.
3. **Disputed** additionally requires correct argmax roles for both images on every differing position.
4. **Complete** additionally requires correctness on all shared positions in both images. Check this against the two S224 directed outcomes. Record any ties that make the strict comparison differ from the argmax rule.

Report both pooled counts and rates giving equal weight to each of the 20 generated plans. Compare Paired with Independent and Original by paired gains, losses and 95% intervals from resampling the 20 plans uniformly 10,000 times with seed 1212. These are descriptive and reuse development data. No held-out result is implied.

## Use of the diagnosis

If the S224 deployment criterion fails, locate the largest mean drop across the four successive tests for Paired including the initial assignment failures. Break ties in favor of the earlier failure. An assignment failure limits the role score itself. Loss at Individual calls for testing absolute single-image evidence before any further paired training. Loss at Disputed implicates the other roles or aggregation across several positions. Loss at Complete implicates the shared context outside the contrastive objective. Do not increase the pair weight or change the registered model on the basis of these selected examples.
