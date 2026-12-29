# S254. Training the image planner on compatible upper and lower plans

This development experiment tests if a generator can combine familiar local decisions into unfamiliar sewing graphs. [Earlier exchanges](exchanged-training.md) estimated an additive visual displacement from the graph. Here the inputs come directly from the two parents at the corresponding positions. We do not render the mixed garments. The channels of a pretrained vision tower can depend on distant parts of the image, and panel placement is only a proxy for image position.

## Training-only intervention

Use the [Height training split and architecture](height-routing.md), all 10,000 paired examples and the same 18 epochs, initialization, optimizer and batch indices. Before training, assign each panel mask and each bundle of directed joins to its existing Height window. The first two windows belong to the upper part. Group examples by the named panel and edge indices at which the bundle and the panel fall on different sides. A group can exchange its lower decisions without leaving an unpaired boundary edge. Test both products by recompiling their complete action streams, including flips and pointer bounds. Exchange all typed decisions, preserving the marginal frequency of every class. This establishes structural validity only.

Use a single complementary pairing, seed 1254, up to eight random pairing rounds per interface among the remaining examples. Require the upper and lower named panel-presence and stitch-count vectors each to differ. Keep otherwise eligible pairs whether or not the joint graph has occurred elsewhere. Record the number of novel named graphs and after sealing predictions check training exposure by named graph on the development cases. No validation target participates in augmentation. Unpaired rows retain all original inputs. First test 128 training rows with two epochs. If fewer than 500 of 10,000 rows can be mixed, stop before a full fit.

## Arms

Replace the examples in epochs 2, 5, 8, 11, 14 and 17 only. Aligned exchanges the bottom two quadrants of the vision descriptor and the bottom six rows of the 12 by 12 cell grid along with the lower plan. Static exchanges exactly the same targets with unchanged vision. Marginal uses the same mixed images and structural targets as Aligned, marginalizes the typed scores within a structural decision at training and retrieves operations by training frequency. Compare also to the original unaugmented Height fit. No extra batches, reference layouts or target coordinates at inference. Use the original constrained decoder and numerical medians. The method tests layout and role selection. It cannot supply arbitrary continuous amounts.

## Decision

Seal eight generated layouts, reproduce those, then seal all 500 before independent evaluation. Check predicted stitch count, graph, cyclic order with flips, free positions, stitch addresses and 3 mm command recovery on 500, 111 unfamiliar contours and 42 new graphs. Keep rejections. Use the S243 grader, paired transitions and signed contour group resampling. Report novel graph recovery separately for graphs replicated by synthetic training under the original panel names. These exposure flags cannot detect all isomorphisms.

Advance Aligned to coordinate generation if it gains at least three signed orders on the 42 over Height, beats Static there, loses no more than five signed orders and two complete named programs over 500 against Height and is at least level with Marginal on complete named programs. A structural pass is a reason to draw, not a claim about sewability. If the gate fails, localize differences to counts, incidence, order or address and command recovery before considering another fit. The reserved test stays closed.
