# Preserving other seams and checking the exported edit

## What protects neighboring stitches?

The [additional controls](edit-neighbors.md) keep the same first predicted gather, side, measured amount, 5% change and 10 mm vertex budget. Read retains the other predicted instructions. Visible reconstructs them with rounded proportions and a threshold for ease. Single constrains only the target. Proportional keeps the current ratio on every other pair without rounding or guessing its type. All policies start from the same generated and already projected parent.

| Policy | Target hits | Hits without harm or cut failure | Whole geometry | Other stitches harmed | Designs with harm |
|---|---:|---:|---:|---:|---:|
| Read | 48 | 43 | 14 | 18 | 14 |
| Visible | 52 | 18 | 5 | 189 | 84 |
| Single | 52 | 17 | 7 | 96 | 74 |
| Proportional | 51 | 40 | 12 | 51 | 29 |

The denominator is the same 134 stable targets in all rows. Harm counts failures of previously passing neighboring reference seams at the original addresses. A hit requires rematching the target. Whole geometry additionally requires complete and stable correspondence, no cut defect and all directed relations passing. It excludes T2.

For whole geometry, Read gained seven designs and lost none against Single (+5.22 percentage points, paired 95% interval +1.49 to +8.96). Against Proportional, Read gained two and lost none (+1.49 points, 0 to +3.73). The [selection criterion](edit-neighbors.md) requires positive lower endpoints against both controls. **Keep Proportional.** The difference between the two geometry baselines shows how much depends on the choice of reconstruction.

A narrower secondary observation concerns collateral harm. Read reduced the number of designs with at least one harmed neighbor from 29 to 14 against Proportional. It prevented harm on 25 designs and introduced harm on ten (−11.19 points, −19.40 to −2.99). This comes with three fewer target hits. The interval for target hits without harm or a cut defect spans zero (+2.24 points, −2.24 to +6.72). The same 388 development images informed the choice of controls.

In the 26 cases selected for complete stable parents, correct amounts and a target newly requiring motion, all four controls hit the target. Read preserved all other initially passing matched stitches. Proportional harmed one stitch in one design. Single harmed 24 stitches in 18 designs. A rounded reconstruction harmed 43 stitches in 16 designs. These are conditional results.

[Policy scores](../reports/edit_neighbors_scores.csv) · [paired comparisons](../reports/edit_neighbors_pairs.csv)

## What survives two conversions?

We separately followed the [original five policies](edit-readback-results.md) through the [frozen transfer check](edit-transfer.md). Each row starts from 134 stable targets. We skipped changed target addresses and cut failures before conversion. Each attempted drawing went through a DXF export and reread of layer 14 as well as independent triangulation of the solved pattern at 25 mm. A retained hit passes the 3 mm reference check on the curve and both conversions. The last column restricts these hits to designs already passing the whole geometry check. The two conversions recheck only the edited target.

| Policy | Changed match | Further cut failures | Converted | Target hits before screening | Retained hits | Also whole geometry |
|---|---:|---:|---:|---:|---:|---:|
| Repeat | 2 | 20 | 112 | 13 | 10 | 0 |
| Stored | 3 | 20 | 111 | 51 | 47 | 13 |
| Read | 3 | 20 | 111 | 48 | 44 | 14 |
| Visible | 2 | 22 | 110 | 52 | 47 | 5 |
| Default | 6 | 21 | 107 | 46 | 41 | 13 |

There were 551 attempted policy outputs, with repeated use of the same designs. All DXF round trips and 547 rest meshes passed the respective validity checks. No valid conversion changed the threshold decision. Four Stored hits and four Read hits had already been excluded by cutting. The difference of four gains and one loss between Stored and Read survived both conversions. Among 46 targets requiring motion, Stored retained 39 and Read 40. The earlier single-design CPU dynamics study remains the only dynamic comparison here.

## Why did four meshes fail?

All four failures were on one design. The mesh checker reported a boundary segment without exactly one incident triangle at both 25 and 10 mm. The [supplementary check](../scripts/check_edit_crossings.py) found two interior intersections of straight and Bézier edges in each affected panel. It projects control points onto the line normal, solves the resulting polynomial numerically and checks a sign change and an interior position on both finite segments. It excludes tangencies and endpoints. It does not test every possible curve pair.

The original T1 check flattens curves with a 0.1 mm tolerance and simplifies the loop with 1 mm minimum point spacing. Before simplification the polygon also had two crossings in each failed output. After simplification it had zero. This explains why these shapes reached triangulation. The independent DXF comparison tests fidelity to the compiled pattern and can preserve a geometric defect. None of the four outputs had a passing target, so excluding them would leave retained hit counts unchanged. Keep the original T1 results and disclose this limitation.

[Transfer counts](../reports/edit_transfer_scores.csv) · [crossing audit](../reports/edit_crossings.csv) · [reproduction](../paper/reproduction.md#additional-edit-controls-and-downstream-checks)
