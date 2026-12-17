# Does a design description disambiguate the connections before drawing?

[Count balance](port-balance-results.md) recovered no extra novel graph. The [GCD-MM description study](amount-text.md) varied text only for a local gather amount after all connections were fixed. Test optional descriptions at the point where the image generator selects the panels and the stitches themselves.

Use only the already joined, sealed training-vocabulary unigram and bigram vectors. On the project split the cache contains 7,556 nonzero rows out of 10,000 training images and 337 of ranks 113–500 in development. Put zero vectors at ranks 1–112, which were outside the text cache, and at the 51 unencoded rows in 113–500. Do not join more data. The official GCD-MM split and this split differ. The descriptions may reflect program attributes. This is a separate multimodal input condition. It cannot justify an image-only or independent human description claim.

## Matched learning conditions

Extend Joint's 1,440 inputs with the 2,048 text components. Each nonempty text has unit norm. Multiply it by half the square root of the image width, giving it roughly a quarter of the squared norm of a standardized image. Initialize the added weights to zero and copy the original image initialization. Use independent group cross entropy, the original exact decoder, training order, 18 epochs, optimizer, clipping, seed 1212 and original visual features.

1. Caption trains with aligned descriptions and reads the corresponding optional description at inference.
2. Shuffled uses the identical expanded model and aligned descriptions at inference. Rotate only the nonempty training descriptions by half their number.
3. Shift uses the Caption weights and rotates only the nonempty validation descriptions by half their number at inference. Require identical logits and actions on missing descriptions.
4. Joint is the archived unexpanded image model. It has fewer parameters. Verify its costs against the same features and its scores against the archived study. Shuffled is the equal-capacity training control.

Pilot both training variants on the first 128 images for two epochs using the existing training-only pilot vocabulary. Use ranks 1–8 and 113–120 to test inference with and without text. Require exact replay before completing the 500 plans, saving logits and actions before reading evaluation references. Run sequentially on a single CPU thread. No reserved inputs. Do not drop failed decodes.

## Decision

Primary comparison is panel multigraph agreement across all 500 designs. Advance Caption to the same drawing, relation and verification pipeline if it exceeds all three controls on this measure, preserves or improves signed sewn order and exact signed contour versus Joint and does not lose incidence on the 42 novel graphs. Check coverage separately if it gains at least three graphs versus Joint on the 42, including two hits among the 31 outside the earlier pool, and exceeds both text controls on the 42. Otherwise stop this variant.

Report panel and seam counts, signed sewn order and contour, paired losses, gains and 95% intervals by image and original signed contour. Also report the 111, 42 and 31 historical strata, the 337 with text, 51 missing from the joined group, and 112 unqueried. Do not treat a drop under an incompatible description alone as a benefit of adding text. These are reused development ranks with one training seed.
