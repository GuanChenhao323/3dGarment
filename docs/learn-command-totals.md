# S321. Can the image predict the total numbers of gathers and ease commands?

S320 found that a decoder with access to only two true counts recovered 81 additional type sets. Train a garment-level count model. Unlike S218, the classes cover both counts and we condition on a generated panel layout. This is development on 500 reused images. Do not inspect the reserved test.

## Training

Use the S314 training images and verified refinements on 10,000 designs. Each panel or panel-pair slot selects one structural option. Encode all non-default options by a multi-hot vector. Enumerate feasible pairs of counts by summing the choices of whole command vectors for active bundles. Subtract the minimum attainable value in each dimension before indexing the class. The class vocabulary is the sorted union of these feasible residual pairs on training layouts. Minima may come from different paths. Only allow jointly attainable pairs. Targets come from the training programs. Train with ground-truth structural options and apply to generated ones.

Predict scores from two 128-unit linear layers in parallel for standardized S314 image features and layout, each with layer normalization and GELU. Concatenate, apply dropout 0.2 and a linear output. Use masked cross entropy. Compare Aligned against Layout with image features zeroed in training and inference. Match initialization, order, optimizer and number of steps. Use the S314 batches, AdamW at 0.003 with weight decay 0.01, cosine schedule to 0.0003, gradient clipping at one and 18 epochs. Keep final weights. First train on 128 for two epochs and verify deterministic replay.

## Sealed inference and decision

Keep the S314 Joint geometry addresses, pairings and flip bits. S320 logits fix the best path within each count and the final direction and amount. Choose the largest learned score over feasible in-vocabulary counts, breaking ties lexicographically. If none, retain Type and report the fallback. Also shift the aligned model's visual input by 250 positions modulo 500, keeping the generated plan and logits fixed. Layout and Shift still see image information indirectly. Pilot eight then freeze all predictions before reading evaluation references.

Reuse the S320 groups, metrics, paired contour intervals and controls. Primary contrast is Aligned versus Type on signed type agreement across all 500. Also compare Layout with Type, Aligned with Layout, Shift and Emitted. Adopt Aligned for further command work only for at least five net type gains over Type with no loss of directed or full sets and no type loss on the 42, also satisfying the S320 gate against Emitted. Attribute incremental benefits to the visual input only if Aligned strictly beats Layout and Shift on types. This does not qualify any model for drawing. If it fails, keep the original reader and assess the evidence on geometry and independent checks before investing in more discrete heads.
