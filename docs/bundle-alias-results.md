# Some training bundles have the same decision across different local states

[Protocol](bundle-alias.md) · [Discovery and check](../scripts/bundle_alias.py) · [Held counts](../reports/opalias_scores.csv)

A training-only screen of 9,083 pairs with at least 32 common designs identified 153 links over 103 distinct local options. Each link had a one-to-one mapping of entire observed operation vectors, matching transitions between constant and varying instructions, and matching centers when the numerical state varied. At least two states had eight observations each. The 153 links had between two and five states. The local dictionary and its ranges were already fixed using all 10,000 training examples, while the links and their label mappings were discovered on the first 8,000 only. The check is conditional on this dictionary.

| Last 2,000 training ranks | Covered designs | Tested link occurrences | State and value agree | With second endpoint rotated | Rotated inside the same state pair |
|---|---:|---:|---:|---:|---:|
| All | 1,185 | 7,751 | 7,727 | 1,553 | 2,988 |
| Varying | 984 | 4,908 | 4,892 | 60 | 153 |
| Unseen combination | 588 | 3,967 | 3,945 | 809 | 1,518 |
| Unseen combination, varying | 519 | 2,523 | 2,508 | 37 | 81 |

On 1,178 of the 1,185 covered designs every tested link held. All 24 missed occurrences failed the discrete label mapping. On the 4,908 varying occurrences agreement fell from 99.67% to 3.12% when rotating one endpoint within the observed label pair. Each design can contribute several dependent comparisons. Singleton rotations leave a value intact. Unseen here refers to the 705 held designs whose set of occupied seam options did not occur among the discovery ranks. It differs from graph novelty in the 500 development images.

The finding describes repetition within this program distribution. It offers no assurance that tied prediction helps on autonomous plans or that an edit should propagate. The [blind intervention](tied-bundles.md) measures whether the same image evidence gives more complete requests under a shared state. Use the [Typed paths](typed-links-results.md#replay) with the existing interval archive. Run `twice scripts/bundle_alias.py "$star" "${d[1]}"` or a single full invocation with `--published`. The 128-row software check had no pair meeting the support threshold. Synthetic tests cover acceptance, rejection, rotations and unseen states. Full receipt edf84527.
