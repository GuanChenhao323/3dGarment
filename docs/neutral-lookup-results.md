# Two simple controls reproduce most of the signed verification gains

[Protocol](neutral-lookup.md) · [Scores](../reports/neutral_lookup_scores.csv) · [Design intervals](../reports/neutral_lookup_pairs.csv) · [Structure intervals](../reports/neutral_lookup_clusters.csv) · [Overlap](../reports/neutral_lookup_overlap.csv) · [Decision](../reports/neutral_lookup_gate.csv)

All 500 neutral drawings and all 10,138 initially matched seam pairs were identical across arms. Each method generated valid output for all inputs. We projected the same partners with the same 10 mm allowance. Local reads a training table of local structural contexts. Fixed takes Late's predicted gather sites and donors and sets the ratio to 1.10. Late uses predicted ratios. All three use the same source of attached ease on non-gathers. Equal10 uses equality throughout.

| Commands | Signed verified | Signed Joint | T2 | Cut failures | Full rule recovery | Self-compliant | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Equal10 | 64 | 35 | 101 | 76 | 41 | 128 | .740744 | .768760 |
| Local | 85 | 71 | 122 | 75 | 92 | 133 | .740739 | .766492 |
| Fixed | 84 | 71 | 122 | 75 | 93 | 135 | .741261 | .771644 |
| Late | 85 | 72 | 123 | 73 | 95 | 157 | .742812 | .768804 |

Late gained one verification over Local and lost one. The difference was zero percentage points (95% structure interval −0.54 to +0.59). Against Fixed it gained one and lost none (+0.20 points, 0 to +0.63). The gain of one signed Joint success over either control also had a zero lower endpoint. Mean stitch F1 was .002840 lower than Fixed. **Neither prespecified comparison passed.**

Each control reproduced 21 of the 22 Late gains over equality. Local additionally retained the one equality success lost by Late. Late satisfied its own declarations on 24 more designs than Local. This did not yield more verified garments overall. On the 338 designs requiring gathers, Late verified 22, Local and Fixed 21 each. None verified any of the 111 unfamiliar contours. Among 2,463 reference gathers with ratios other than 1.10, instruction hits were 159 with Late, 57 with Local and 30 with Fixed. Instruction hits alone say nothing about whether those same seams passed after projection.

## Reproduction

Use the [private inputs](redraw-replay.md) and the original training data directory. Run `python -B -m experiments.structure.neutral_lookup "${d[1]}" "$star" --published` then `python -B -m experiments.structure.grade_neutral_lookup "$star" "$paired" "$refs" --published`. The prediction archive required 585 new solves. Code `2b7682f4` and `81611660`. Full prediction receipt `0a53b6eba4bae0cbddd9cec000829a19c8f8a015af25e0aaae5084966bc085a6`. Full grade receipt `6507d64d715c9fd5958a340b7dcd762bb73ff322cdbabed1a285accefd1842e8`.
