# Does pooling the four image regions hide evidence for the sewing graph?

The [prior planner](conditional-links.md) compresses four spatial regions of one frozen render together from 10,240 to 1,440 numbers with a fixed Gaussian matrix. Reweighting the resulting [model scores](choice-separation-results.md) failed to select any of twelve new graph opportunities. Test whether changing only how evidence reaches the structural planner changes its blind choices. This exploratory comparison uses the existing 10,000 training and 500 development images and the archived first Joint planner. Keep the reserved cohort sealed.

## Frozen comparison

Use the original cached 4 by 2,560 quadrant means, the same ordering, training-only per-position standardization and clipping to five standard deviations. Compare three inputs of width 1,440.

* Mixed reuses the original whole-image Gaussian projection, original fit and blind Joint plans.
* Local gives each region 360 channels with the same 2,560 by 360 Gaussian map for all four positions, using seed 1213.
* Principal replaces that shared map by the first 360 principal directions of the stacked standardized training regions. Center on the pooled training mean. Fix each direction's sign at its largest absolute loading. No fitting to development features or labels.

Standardize every output channel again using the training split, floor its standard deviation at .01 and clip at five. For both new inputs train the original Slots model from seed 1212 on the same structural labels and epoch orders using the original optimizer and dropout. Share the 3,050-option vocabulary and exact-cover decoder. Keep the draw and grade stages separate. Test preprocessing and fitting on 128 training designs over two epochs before the 10,000-design 18-epoch fits. Pilot blind decoding and evaluation at ranks 1–8 and 113–120, and require identical replays within the full results. Never assign the reference counts or partners to the generator.

## Decision

The primary comparison is Principal versus Mixed on correct anonymous panel multigraphs. Compare Local against Mixed to isolate spatial separation plus sharing and Principal against Local to isolate variance-based selection. Report both counts, cyclic order with flips and signed contour matches alongside the graph. Include every failure. Use 10,000 paired design and signed-contour cluster resamples seeded 1212. Show the original 111 unseen contours and all 42 new panel graphs. On those 42 also measure recovery outside the union of nine previous whole proposals and on the 12 opportunities that were only attainable with the second local choices. These splits only label sealed results.

Advance Principal to continuous drawing and explicit rule verification if graph recovery beats both controls overall, both lower 95% endpoints against Mixed exceed zero, signed contour recovery does not decrease against Mixed and at least as many of the 42 novel graphs are recovered. A second route for a coverage-specific investigation requires at least three more novel graphs than Mixed, two novel recoveries outside the nine-proposal union and at most five lost signed contours in aggregate across the 500. If neither route passes, keep the existing control and distinguish loss of correct options from incorrect ranking before further solver changes. Graph recovery alone cannot establish a benefit of executable instructions.
