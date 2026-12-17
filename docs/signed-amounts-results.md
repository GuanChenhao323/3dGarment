# Keeping observed operation vectors changes the coverage limit

Using one median log amount per position left [all 21 initial family failures](signed-options-results.md) without a recoverable whole program, even under a perfect choice of type vector. With the same predicted structure, 15 have support when each bundle can draw its complete numerical vector from a training instance. This [diagnostic](signed-amounts.md) uses reference choices and exact signed maps. It measures what the model could express.

| Cases | Choice of type vector | Median | Up to 15 per position | One training occurrence per bundle or median | Independent observed values or median |
| --- | --- | ---: | ---: | ---: | ---: |
| 177 exact | Frozen Typed | 70 | 91 | 118 | 118 |
| | Any compatible | 76 | 117 | 157 | 157 |
| 49 misses | Frozen Typed | 9 | 15 | 27 | 27 |
| | Any compatible | 9 | 23 | 43 | 43 |
| 21 family errors | Frozen Typed | 0 | 0 | 0 | 0 |
| | Any compatible | 0 | 7 | 15 | 15 |

In the 49 cases the change in type **and** numerical support raised the ceiling from 9 to 43. Changing types alone added zero, while expanding amounts at fixed types added 18. The combination supplied 16 more cases beyond numerical expansion alone. Within the 21, eight designs covered by training occurrences were unavailable with the quantile catalog. No design in the full exact subset needed independent recombination of values within a bundle to gain support over the training-occurrence option. This comparison still permits different bundles on the same garment to use different training examples.

The results do not establish that the required choices are visible in an image. A [blind image experiment](bundle-neighbors.md) tests whether choosing a complete request vector is practical. Its independent correspondence baseline retains the full 500-image denominator.

[Numbers](../reports/signed_amounts.csv) · [Decision](../reports/signed_amount_decision.csv)

## Replay

Use the [existing private paths](typed-links-results.md#replay) after [signed option recovery](signed-options-results.md#replay). The archive rebuilds all training log medians from the same 10,000 examples and checks them before the comparison.

```bash
twice scripts/signed_amounts.py "$f/data" "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/signed_amounts.py "$f/data" "$star" "$paired" "$refs" --published
```
