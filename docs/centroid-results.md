# How much can one ill-conditioned panel affect its batch?

We froze the two heads after one epoch of [curve training](curve-assignment-training.md). For each batch in the next epoch we differentiated the full training objective twice, changing the predicted center only when it lay outside the panel box. The [protocol](centroid-control.md) fixed a 0.001 mm tolerance. All 10,000 training ranks occurred once. No target panel triggered the intervention. The first four batches replayed exactly.

| Fixed head | Excursions / 109,440 panels | Share of diagonal distance | Affected batches / 313 | Angle above 60° | Angle above 90° | Norm over 10× guarded |
|---|---:|---:|---:|---:|---:|---:|
| Shape | 94 | 9.39% | 63 | 29 | 10 | 17 |
| Graph | 91 | 9.64% | 60 | 24 | 16 | 10 |

An excursion affects fewer than one in a thousand panels but occurs in about one batch in five. For Shape, 9.27% of all batches have cosine below 0.5. For Graph, the proportion is 7.67%. Both exceed the 5% criterion for the [matched comparison](bounded-centers.md). This observation concerns gradients at fixed weights, before optimizer updates. A change in direction need not improve the eventual garment.

Over this check the maximum absolute coordinate after centering was 59.66 m for Shape and 107.84 m for Graph. The corresponding maximum boundary spans were 3.37 m and 3.33 m. Replacing the center only for excursions brought the maxima to 2.52 m and 2.39 m. These extremes concern training predictions. The public [table](../reports/centroid_probe.csv) gives aggregate distances in micrometres. The [failure replay](curve-precision.md) describes a different set of weights.

Follow the [reproduction instructions](../paper/reproduction.md#incidence-compatible-curve-training). The [bounded trainer](../scripts/train_bounded_centers.py) checks the fixed checkpoint, the order hash, the four pilot and 313 full batch records, and the aggregate gate. Run it first with `--first` and then without, passing the same eight arguments as the original curve trainer.
