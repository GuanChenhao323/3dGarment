# The retrieved candidate set excludes most of the recoverable family errors

We [replayed training occurrence selection](neighbor-support.md) and checked every saved choice on all 177 exact contours. The selector had the original Typed vector and complete observed values from the 25 nearest training images sharing the local bundle option. We asked whether **any** selection from these candidates could recover the reference requests. One signed map must support every bundle. Each entry counts whole designs before execution.

| Subset | All vectors and medians | Observations and Typed fallback | Top 25 | Shifted top 25 | Blind choice |
| --- | ---: | ---: | ---: | ---: | ---: |
| All exact, 177 | 157 | 157 | 102 | 99 | 70 |
| Misses, 49 | 43 | 43 | 18 | 15 | 8 |
| Other exact, 128 | 114 | 114 | 84 | 84 | 62 |
| Panel conflicts, 45 | 39 | 39 | 16 | 13 | 7 |
| Family errors, 21 | 15 | 15 | 4 | 0 | 0 |

On the 21 family failures, six lacked whole-program coverage in the full training inventory. Removing medians other than the Typed fallback excluded no further designs. Limiting each generated bundle to the nearest examples excluded eleven. The selection rule missed all four remaining opportunities. Changing only ranking can therefore recover at most four of these 21 with these images and candidates.

Across the 177 exact structures, 14 designs had support in the aligned pool alone and 11 in the shifted pool alone. The aligned shortlist covered 102, only three more than the shifted shortlist. With type vectors fixed, coverage was 86 versus 85. These counts concern the accuracy of retrieved choices, conditional on a generated structure. They cannot establish that a single image fundamentally lacks the relevant evidence.

The [decision](../reports/bundle_pool_decision.csv) stops work on reranking this pool. A future test needs evidence that can distinguish local amounts before shortlisting candidates. In particular, any comparison using an additional measurement must supply it equally across arms and label the change in input. The original image-only comparison remains intact.

[Coverage](../reports/bundle_pool.csv) · [Blind results](bundle-neighbors-results.md)

## Replay

Use the [private paths](typed-links-results.md#replay) with the sealed blind predictions, labels and [numerical support study](signed-amounts-results.md).

```bash
twice scripts/neighbor_support.py "${d[@]}" "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/neighbor_support.py "${d[@]}" "$star" "$paired" "$refs" --published
```
