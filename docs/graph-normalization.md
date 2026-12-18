# Normalize training over complete named graphs

The [single-exchange diagnostic](port-exchanges.md) recovered only 36/181 through a proper in-menu change. The vocabulary can express the named target on 176/181 misses. Try supervising whole plans. This test changes training alone. It uses the idea of comparing to a finite solution cache from [Mulamba et al., IJCAI 2021](https://www.ijcai.org/proceedings/2021/390). Here labels are observed designs, independent garments need not be inferior solutions, and no true cost vector is given. [SewFusion](https://arxiv.org/abs/2609.23548) treats topology and panel geometry separately. Our test concerns discrete structure before coordinate generation.

## Fixed before fitting

Use Joint's original 10k training examples, frozen image features, menus, model, seed 1212, batch order, AdamW schedule, gradient clipping and 18 epochs. Reuse its archived predictions as the base and check their scores. Retain its sum of 277 local fine categorical losses. Pool the same logits by log-sum-exp within each local class, presence at panel groups and multiplicity at link groups. Add one auxiliary loss with coefficient one.

- Local uses the sum of independent categorical losses on these pooled logits.
- Cache scores a named graph by adding the selected pooled logits. Use a single categorical loss over distinct named graph vectors seen in training. Count each vector once in the normalizer and keep the original frequency of examples in the outer average. This is a surrogate for graphs. Pooled scores include combinations with incompatible addresses. They do not compute the partition function over exact covers.

The two normalizers differ in whether unseen combinations enter the competition during learning. Loss magnitudes are free to differ. Save the loss terms separately. The cache is never a restriction at inference. Decode the original fine scores using the same port equalities, token constraints and node limit. No menus or targets for individual evaluation examples are provided at prediction time.

## Decision

Pilot on 128 training rows for two epochs and 16 development cases before the respective full runs. Check all 500 original Joint actions from frozen logits. Seal both new image-only predictions before grading. Count failures as zero. Primary outcome is anonymous multigraph recovery, secondary outcomes are counts, signed order and exact contour, on all 500, 111 unseen contours and 42 unseen graphs. Report paired gains and losses with design and contour-group bootstrap intervals, seed 1212. Report how often a named graph outside the cache is emitted.

Advance Cache to drawing if it beats both Joint and Local by at least five graphs on all 500 without losing exact contours against Joint, or by at least three novel graphs against both with no overall graph loss against Joint. Advance Local separately if it meets the same thresholds against Joint and is strictly better than Cache on the qualifying graph measure. Otherwise retain Joint. These are exploratory screening thresholds. This does not test library independence, instruction prediction or 3D quality.
