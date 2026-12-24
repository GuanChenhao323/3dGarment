# S134 • Robustness of the garment-level veto comparison

Freeze before reading S133 aggregates. Reuse the target contour keys from S126. No retraining, new thresholds or changes to the promotion criterion. Compute paired differences on all 500 inputs, treating images with unchanged outputs as ties. Contrast Soft with Keep, Weak and Within. Include signed verification, signed Joint, conventional verification and Joint, complete correspondence, T2, cutting failures avoided, nonmodal hits, stitch F1 and IoU. Positive always favors Soft. Preserve the scores' stored precision.

For each metric resample entire exact contour groups and entire groups after collapsing free runs, separately. Use 10,000 replicates and seed 1212 with a common draw across quantities. Divide by the number of sampled images. Report the mean difference and 2.5th and 97.5th percentiles, plus numbers of positive and negative groups, in the original units (proportions, hits per design or mean metric differences). This captures sensitivity to repeated targets on this development split. It cannot correct for historical model selection. No significance claim.

For each intervention record the conservative interval [sum of rescues' lower bounds minus sum of new exclusions' upper bounds, sum of rescues' upper bounds minus sum of new exclusions' lower bounds]. Those separate extrema need not occur together. Compute the change for the original 301 compatible signed orders. The other cases contribute zero difference because the fixed plan cannot change eligibility. Compare the sign of this actual closure change with the original per-address screen. Keep the garment results primary.

Use `python -B experiments/structure/cluster_soft_veto.py "$star"`. Add `--published` for replay.
