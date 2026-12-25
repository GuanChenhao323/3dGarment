# S229. Learn amounts on directed panel pairs without a construction trace

The [S228 diagnostic](gather-call-bound-results.md) favored separate values within a component join. At inference we see neither the call nor its origin. Test one discrete distribution for each ordered pair of panels in a generated pattern. Group only the gathers in that direction. No new draw, address permutation, projected geometry, target adjacency, panel name or constructor identifier is permitted. Use the same 500 development images, Joint first plans, Separate features and Original donor roles as [S224](paired-role-training.md). Freeze all other outputs. This is a conditional readout experiment.

## Matched estimators

Keep the 129 bins of removed fraction from Separate. For each donor, project the 1,440 image features through 16 SiLU units. Concatenate with the 64 frozen directional hidden features. Use a 32-unit SiLU layer and a zero-initialized 129-output layer to correct the frozen amount logits. Train two equal-size models.

- Edge treats each gather as a separate group.
- Panel averages hidden features and frozen logits within each ordered panel pair before applying the correction. The image feature is common to the design. Broadcast the distribution to each member.

Use only training gathers with their labelled directions. Keep a separate cross entropy against each original two-bin target, average over requests in a design, then over designs containing gathers. Preserve disagreements within a group. Train on 10,000 designs with seed 1212, batch size 64 designs containing gathers, 12 epochs of AdamW, learning rate 0.003 with cosine decay to 0.0003, weight decay 0.01, gradient clipping at 1. Require exact replay of two epochs on the first 128 designs. Evaluate final weights. In addition to Original, Edge and Panel, score Edge after pooling its corrected logits by panel at inference (Post). Decode all with the same posterior median and cap as Separate. Use the model's own roles for grouping. Verify all frozen decisions and seal predictions before scoring.

## Evaluation

Use the S217 3 mm check and original order correspondence. Require all amounts and directions to pass for a design to count. Preserve all incompatible plans as failures. Report all 500, the 296 separated, 111 unfamiliar and 42 novel cases. For each comparison on separated designs report gains and losses against Original, and for Panel also against Edge and Post. Give paired 95% intervals by resampling generated action streams with replacement, 10,000 draws at seed 1212. Report emitted requests in multi-member groups and how many whole directed designs can admit one ratio per inferred group, even with perfect numerical evidence. On the 70 separated designs with all directions correct, count correct amounts among the 374 requests and average request error per design. Include a separate breakdown for singletons and shared requests. Do not select on seam averages.

Retain Panel for further geometric evaluation only with at least five additional complete separated programs over Original, more than either Edge or Post, and no drop in the full count. Treat a paired interval crossing zero as inconclusive for generalization. If the grouping approximation itself excludes more than 10% of the 70 directed programs, prioritize resolving boundaries within a pair. Otherwise if the gate fails, stop pooling experiments on this representation. A low passing rate even for Edge motivates inspecting information available at prediction time.
