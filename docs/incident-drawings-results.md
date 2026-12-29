# S287. Two additional joint passes, tied with the weighting control

[Protocol](incident-drawings.md) · [Replay](incident-replay.md) · [Autonomous grades](../reports/tuple_drawing_scores.csv) · [Paired changes](../reports/tuple_drawing_pairs.csv) · [Decomposition](../reports/tuple_drawing_steps.csv) · [Decision](../reports/tuple_drawing_gate.csv)

The [S286 planners](incident-training-results.md) generated their own structures and instructions from the same 500 images. The same frozen Free drawer realized each plan. Every plan, drawing and projection returned an output. All changes were within the original 10 mm budget about the corresponding raw drawing. The final independent comparison retains all 500 designs. The full program column uses initial geometric assignment. It can therefore disagree with the named test of S286.

| Planner | Complete match | Full program | T2 | T2 with complete match | Cut failures | Verified | Joint | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Height | 189 | 96 | 111 | 89 | 73 | 83 | 78 | .7445 | .7693 |
| Repeat | 185 | 93 | 115 | 93 | 72 | 86 | 80 | .7435 | .7657 |
| Address | 182 | 98 | 109 | 86 | 68 | 79 | 77 | .7443 | .7644 |
| Incident | 191 | 98 | 116 | 90 | 71 | 84 | 80 | .7438 | .7721 |

All four untreated drawings scored zero T2 passes across their 500 images. Relative to Height, Incident gained eleven and lost six T2 passes after executing its own instructions. Of the five net gains, only one remains when requiring complete matching. Joint successes gained five and lost three (+0.40 percentage points, 95% interval −0.65 to +1.55). On the 281 unchanged action streams one gain and one loss canceled. On the other 219 there were four gains and two losses. Those differences can reflect both coordinates and instructions. Repeat also passed 80, with four gains and four losses for Incident against Repeat. The downstream interval criterion failed.

## Keeping the Incident drawing fixed

| Policy | Matched errors above 3 mm | Fixed | Introduced | T2 | Complete T2 | Verified | Full program | Joint | Cut failures |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw | 6,758 | 0 | 0 | 0 | 0 | 0 | — | — | 78 |
| Equality | 2,251 | 4,610 | 103 | 101 | 72 | 69 | 40 | 36 | 75 |
| Training mode | 2,237 | 4,623 | 102 | 115 | 91 | 90 | 94 | 77 | 73 |
| Predicted | 2,144 | 4,700 | 86 | 116 | 90 | 84 | 98 | 80 | 71 |

Predicted gained 44 joint passes against equality without any loss (+8.80 points, +4.51 to +14.31). This includes correctness of the command itself. Independent verification alone gained 21 and lost six (+3.00 points, −0.79 to +8.28). Relative to training mode, Predicted gained four and lost one jointly (+0.60 points, −0.40 to +2.03), but gained four and lost ten on verification (−1.20 points, −3.13 to +0.37). Fewer length errors in aggregate can coexist with more designs missing at least one required check.

After executing its own program Incident lost 497 initial stitch matches and reassigned 262 during rematching. These counts refer to stitch identities. They are distinct from the net change in the number of completely matched drawings, from 191 to 196. The 151 drawings satisfying every issued command also include drawings lacking the target program or correspondence. Only 80 passed jointly.

## Generalization

On 111 unfamiliar contours, Incident achieved eight complete geometric matches and four fully correct programs. It passed T2 three times, all on incomplete assignments. Across 42 unfamiliar graphs only two had a complete geometric assignment, and no drawing met every issued request. All four planners had zero joint passes in both subsets under their predicted instructions. The outcomes concern the original Free coordinate model. They do not replace tests of other coordinate generators.

Code at `4085b958`. Drawing pilot `83ef1a7fbbfc186676f0ec60f4d9fe0a502f73e9b964ecb50224feb03f0d654b`, full `7b195c42a7640d783ba4c3163f489b355e6db6b3a8e8a9dc70a7689a3d63832c`. Grade pilot `c009f11cd18ce9215c07fb73814821f70a0c5668c068ed64a0c213e523a17017`, full `a196370ab43eea756f90daa8202e61c5eb5122b4316a31a538cb281b8b51ce30`.
