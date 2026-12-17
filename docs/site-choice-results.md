# Resolving disputed gathers from initial lengths

On [500 generated plans](site-choice.md), the two readers disagreed on 770 joins across 196 designs. Only 371 disagreements had an independent geometric match. Of those, 213 were reference gathers. Nearest missed 115 and added 56 spurious gathers. This gives 171 errors versus 206 for Typed, 165 for Separate and 158 for always taking the proposed gather. The other 399 disputes have no independent counterpart. No method earns credit there.

| Initial goals | Exclusions | Removed / introduced vs NoEase | Above 3 mm | Complete without exclusions | Initial cut failures |
| --- | ---: | ---: | ---: | ---: | ---: |
| NoEase | 466 | 0 / 0 | 1,341 | 141 | 89 |
| Separate | 407 | 180 / 121 | 1,251 | 146 | 83 |
| Always gather on dispute | 456 | 50 / 40 | 1,374 | 140 | 88 |
| Always equal on dispute | 449 | 44 / 27 | 1,258 | 142 | 85 |
| Nearest | 443 | 67 / 44 | 1,294 | 142 | 84 |
| Bisector | 423 | 67 / 24 | 1,371 | 142 | 87 |

Every drawing was generated. The frozen Free assignment matched 10,138 joins, leaving 3,854 predictions and 4,128 reference joins unmatched. Only 181 designs had full correspondence. The exclusion count uses matched joins. A complete design may escape all exclusions and still fail the coupled solve. Initial cuts precede final projection.

Bisector prevented more extreme discrepancies than NoEase, yet increased the number above 3 mm by 30. Both candidates failed the registered test against Separate. Neither proceeds to final execution. Separate can also differ on jointly detected gathers, so its 59-exclusion advantage over NoEase cannot be attributed solely to site detection.

[Site calls](../reports/site_detection.csv) · [Screen](../reports/site_screen.csv) · [Decision](../reports/site_gate.csv)

Run scripts/site_choice.py with the four original model arguments and private root, then scripts/grade_site_choice.py with root, paired and reference paths. Run each on --first then all, and use --published on the second to verify the reports. The private seals are 714a5c8004eb694c004bd102ce609a25a8f2dc5129c3b4858f5d55bfc3f13319 and ed70b054e8bdd52a39ecbb611a4e7090d4bd8448ebc6f3aedd6795a5febda0b3.
