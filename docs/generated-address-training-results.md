# Additional generated addresses did not improve directed roles

[Protocol](generated-address-training.md) · [Counts](../reports/slotaug_counts.csv) · [Paired effects](../reports/slotaug_pairs.csv) · [Decision](../reports/slotaug_gate.csv)

All tables used 301,662 training stitches. The two augmented tables added the same 30,357 directed labels from the earliest order-compatible proposals on 1,345 training holdouts, omitting 2,536 ambiguous stitches. Supplied indexed those extra votes by the original slots. Generated used the generated slots with the donor remapped. The original tables reproduced the previously sealed predictions. Each cell below counts complete directed roles or complete programs among the first Joint proposals on all 500 development images.

| Reader | Original roles / full | Supplied roles / full | Generated roles / full |
|---|---:|---:|---:|
| Named | 158 / 100 | 157 / 101 | 157 / 102 |
| Ordinal | 168 / 110 | 167 / 110 | 167 / 111 |

The primary Named comparison gained two directed assignments and lost two (95% grouped interval −0.81 to +0.80 percentage points). The extra full hit reflected three gains and two losses. Ordinal changed no whole-design role outcomes between augmentation arms and gained one full hit. On the 111 unfamiliar contours Generated lost one full hit relative to Original for each reader. Neither reader passed. Close this single-extra-vote intervention. These results do not establish what a jointly trained predictor would do with generated structure.

Run `experiments/structure/augment_sewn.py ROOT PAIRED predict`, followed by `grade --refs REFERENCES` in place of `predict`. Start each with `--first` and repeat without that flag. Use `--published` to replay completed archives. Use the same private inputs as [Joint](sewn-address-development-results.md). Revision fc290f69, prediction f338eefe, grade cf3e6e2a.
