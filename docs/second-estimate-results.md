# A second estimate helps Program but misses the transfer criterion

[Protocol](second-estimate.md) · [Scores](../reports/advice_scores.csv) · [Paired changes](../reports/advice_pairs.csv) · [Decision](../reports/advice_gate.csv)

We used the same 500 images and two coordinate sets from the [partial projection experiment](partial-projection-results.md). Cut chose Minimum on drawings with unmet requests that also failed a generated structural, edge or cutting check. Advice additionally chose Minimum when it introduced fewer violations of initially satisfied requests from a second predictor. Program used Procedure, trained on declarations. Geometry already used Procedure as its primary predictor and used Length, trained on measured lengths, as its second predictor. The two comparisons change both the generator and the pair of predictors. Neither selector read reference geometry.

| Source and policy | Switched | Cut failures | Stitch F1 | Standard net | Directed repairs | New directed failures | Directed net | Excess reduction, mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Program projected | 0 | 38 | .610480 | 192 | 328 | 136 | 192 | 6,136 |
| Program Cut | 37 | 12 | .611242 | 188 | 321 | 133 | 188 | 5,802 |
| Program Advice | 107 | 12 | .614844 | 257 | 309 | 45 | 264 | 5,023 |
| Geometry projected | 0 | 28 | .626655 | 191 | 275 | 53 | 222 | 1,207 |
| Geometry Cut | 27 | 15 | .627789 | 180 | 263 | 52 | 211 | 1,167 |
| Geometry Advice | 39 | 16 | .627826 | 180 | 263 | 52 | 211 | 837 |

All comparisons retain 32 Program and 26 Geometry rejections. Program Advice raised T2 from 108 to 109. All policies retained 76 Verified, 64 Joint and 156 own passes on Program and 109 T2, 76 Verified, 63 Joint and 165 own passes on Geometry.

On Program, Advice chose Minimum for 70 additional drawings beyond Cut. Directed harm fell on 24 and rose on none. Net directed repairs increased by .152 per image [.070, .248] against Cut. Against full projection the increase was .144 [.058, .240] and stitch F1 increased by .004364 [.001110, .007911]. Advice retained 81.9% of total excess reduction. There was no increase in the number of independently verified drawings.

On Geometry the 12 extra switches produced zero net increase in directed repairs or reduction of directed harms, one extra cutting failure, and 330 mm less excess reduction. Geometry Advice retained only 69.3% of total progress. The registered criterion required at least 75% on both generators. Cut alone also missed its required Program harm reduction. **Neither selector qualifies.** Check where continuous progress was discarded within the switched drawings. Keep both generators and their different information sources visible.

## Replay

After S184 and S185, use the [same private inputs](partial-projection-results.md). Omit `--published` only for a new archive. Reproduce the first eight cases and all 500 before grading.

```bash
"${cpu[@]}" -m experiments.structure.second_estimate "$val" "$addr" "$star" --published
"${cpu[@]}" -m experiments.structure.grade_second_estimate "$star" --published
```

Selection 2f6cab93 and assessment 6c1abf52 produced these respective receipts.

```text
bf87d35a4369c6ff7ee99f2dc3feb970771c1cb2a4d4590be4e805cfed4634f5
629921a0cf7051a5af0762df46943470f7f18b6542ab3d368dff91956d8f72bc
```
