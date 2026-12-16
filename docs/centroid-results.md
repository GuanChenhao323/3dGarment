# How much can one ill-conditioned panel affect its batch?

We froze the two heads after one epoch of [curve training](curve-assignment-training.md). For each batch in the next epoch we differentiated the full training objective twice, changing the predicted center only when it lay outside the panel box. The [protocol](centroid-control.md) fixed a 0.001 mm tolerance. All 10,000 training ranks occurred once. No target panel triggered the intervention. The first four batches replayed exactly.

| Fixed head | Excursions / 109,440 panels | Share of diagonal distance | Affected batches / 313 | Angle above 60° | Angle above 90° | Norm over 10× guarded |
|---|---:|---:|---:|---:|---:|---:|
| Shape | 94 | 9.39% | 63 | 29 | 10 | 17 |
| Graph | 91 | 9.64% | 60 | 24 | 16 | 10 |

An excursion affects fewer than one in a thousand panels but occurs in about one batch in five. For Shape, 9.27% of all batches have cosine below 0.5. For Graph, the proportion is 7.67%. Both exceed the 5% criterion for the [matched comparison](bounded-centers.md). This observation concerns gradients at fixed weights, before optimizer updates. A change in direction need not improve the eventual garment.

Over this check the maximum absolute coordinate after centering was 59.66 m for Shape and 107.84 m for Graph. The corresponding maximum boundary spans were 3.37 m and 3.33 m. Replacing the center only for excursions brought the maxima to 2.52 m and 2.39 m. These extremes concern training predictions. The public [table](../reports/centroid_probe.csv) gives aggregate distances in micrometres. The [failure replay](curve-precision.md) describes a different set of weights.

Follow the [reproduction instructions](../paper/reproduction.md#incidence-compatible-curve-training). The [bounded trainer](../scripts/train_bounded_centers.py) checks the fixed checkpoint, the order hash, the four pilot and 313 full batch records, and the aggregate gate. Run it first with `--first` and then without, passing the same eight arguments as the original curve trainer.

## From a fixed checkpoint to matched training runs

The [training trajectories](../reports/curve_training.csv) track the largest absolute coordinate after centering and the mean diagonal contour distance across the 313 batches of each epoch. For Graph they also record the mean excess and number of designs whose assignment excess passed the numerical threshold. Shape does not evaluate that term. Empty cells mark unmeasured quantities. Each run processes 109,440 panel presentations per epoch. Counts accumulate across epochs.

| Head | Center | Largest coordinate magnitude in m | Peak epoch mean distance in mm | Final epoch mean distance in mm | Uses of fallback |
|---|---|---:|---:|---:|---:|
| Shape | Area | 4,434.346 | 43.464 | 18.543 | — |
| Shape | Guarded | 2.560 | 18.323 | 17.457 | 1,379 |
| Graph | Area | 7,922.125 | 79.147 | 18.865 | — |
| Graph | Guarded | 2.618 | 18.327 | 17.452 | 1,353 |

The guarded distance is calculated about a different center for the flagged panels. The numerical trajectories alone cannot rank the final weights. The [decision](bounded-centers.md) uses the same image inputs, independent reference matching and cutting checks across runs.

![Training contour distance by epoch](../paper/curve_training.svg)

To verify the table, use the same private root and Python environment as the original fits. Run `nice -n18 "$py" -B scripts/compare_curve_training.py "$root" --published` to check the two plans, order hashes, helper scripts, final weights and public CSV. Rebuild the figure with `python -B scripts/plot_curve_training.py`.
