# Does the final drawing still contain the requested seam?

[Target correspondence protocol](final-stitch-targets.md) · [Final request counts](../reports/final_requests.csv) · [Design totals](../reports/final_designs.csv) · [Paired intervals](../reports/final_request_pairs.csv)

A solver can move a few panel vertices and change the globally optimal assignment of panels to the reference. We examine two questions on the original 500 development designs. Did a generated stitch continue to satisfy the **same** ordered target after projection? Did **any** stitch in the final drawing supply that target? The second question concerns what the final output contains. The first concerns stability through an edit. We keep the independent evaluator and the original whole-design results fixed.

## Can a tied assignment stand for the same sewing program?

The [previous exchange](shared-targets-results.md) changed only gather multipliers on Program drawings. The comparison of the training lookup (P) with the same-donor exchange (X) identified 200 equality requests that switched local pass because correspondence changed despite passing the directed length test. They came from 56 designs. We reran the panel matcher on the losing projection for each event, then constrained the two incident panels to retain their initial matches.

| Cost to keep the incident panel assignments | Switches | Ordered match restored | Same generated stitch still maps to equality under normal assignment | Original target supplied anywhere |
|---|---:|---:|---:|---:|
| Tied within 1e−8 mm | 41 | 41 | 33 | 33 |
| Positive cost above that tolerance | 158 | 157 | 102 | 97 |
| No change of panel assignment | 1 | 0 | 0 | 0 |
| Total | 200 | 198 | 135 | 130 |

The last two columns describe different checks. Their equal totals among ties do not establish that they contain the same cases. In all 130 recovered cases the predicted instruction was equality and the length difference was at most 3 mm. These counts do not award credit to the original stitch.

To test a substitution we mark the ordered edges of the original reference seam and those now assigned to the same generated stitch. In the reference graph each edge has a unique successor on its directed panel boundary and at most one stitch partner. A mapping of marked edges fixes the mapping of successors and partners recursively. A conflict in either direction rules out a bijection. Every edge in the connected component is reached this way, so a conflict-free traversal proves the required rooted isomorphism. Reversing the order around a panel is outside this test.

**None of the 41 ties on 16 designs preserved directed sewing adjacency under that test.** Across all 200 switches, two preserved it. They also preserved the stored flip, operation and donor but differed in numerical parameters. A cost tie therefore cannot justify treating a different reference panel as interchangeable in these cases. This conclusion concerns assignments at the displaced stitches on the selected examples. It does not rule out all alternative mappings, mirror symmetries or other conventions for tracing a boundary. [Protocol](ordered-seam-symmetry.md) · [Counts](../reports/ordered_symmetry.csv) · [Code](../scripts/ordered_symmetry.py).

## Following every target in the development set

![Paired differences using the initial and final correspondence criteria](../paper/final_requests.svg)

The original local pass requires a stable ordered edge correspondence, correct instruction including donor and numerical tolerance, and satisfaction of both the generated and transferred operations. The final-only count uses the same instruction and length tests after independent rematching without the stability requirement. The final assignment has no access to the instruction scores. Each target and predicted stitch can contribute at most once.

| Generator and operation source | Tracked | Previously unmatched target | Same stitch, reversed target order | Different stitch | Final | Mean final F1 |
|---|---:|---:|---:|---:|---:|---:|
| Geometry Procedure (G) | 6,071 | 48 | 187 | 54 | 6,360 | .5225 |
| Geometry Equal (H) | 5,733 | 57 | 175 | 95 | 6,060 | .4919 |
| Program Emitted (E) | 5,840 | 75 | 219 | 53 | 6,187 | .5129 |
| Program Procedure (P) | 5,950 | 41 | 173 | 74 | 6,238 | .5129 |
| Program Equal (Q) | 5,645 | 63 | 214 | 67 | 5,989 | .4865 |
| Program exchange (X) | 5,953 | 53 | 189 | 88 | 6,283 | .5158 |

Every count uses all 14,266 target requests including rejections. A reversed target order here means that the two reference endpoints changed places in the match, not a change in the pattern's sewing flip. Order switches occurred only on equalities. Mean F1 averages twice the number of locally correct targets divided by requested plus predicted stitches within each design. It penalizes extra and missing stitches. It is distinct from ordinary stitch F1, which checks connectivity alone. No method recovered all targets on any additional design with the final-only rule. For example, E covered all targets in 69 designs under both definitions, with extra stitches in five. This diagnostic does not test cutting, reversal flags or T2.

- E versus G lost 231 tracked passes and 173 final passes. The latter comprised 920 gains and 1,093 losses, or −1.21 percentage points (95% interval −3.05 to 0.59). On the intersection of final matches E lost 53 net. Targets matched by only one generator contributed the other 120. The [earlier decomposition](shared-targets-results.md) conditioned on *initial* matches.
- E versus P lost 110 tracked passes and 51 final passes. On the latter the interval was −1.01 to 0.26 points. Their mean final F1 differed by only 0.0093 percentage points. On ease both definitions gave E 185 and P 265. On nonmodal gathers E recovered 31 final targets versus P's 13, out of 2,463.
- E versus Q gained 195 tracked passes and 198 final passes (+1.39 points, 0.76 to 2.04). X versus P gained three tracked passes and 45 final passes (+0.32 points, −0.01 to 0.67). Relaxing identity affects the size of the exchange result. It leaves the direction of the pooled contrasts unchanged.

Intervals resample 500 whole designs 10,000 times with seed 1212. They describe a repeatedly inspected development set. **Decision.** Keep both views and retain the strict original verifier. Coverage accounts for the larger part of the net gap between independent generators. Where matches exist, test whether the sewing neighborhood can predict the command [without named addresses](rooted-stitch-program.md).

## Reproduction

Use the private input paths and single-thread CPU environment in the [assembly instructions](discordant-assembly-results.md#reproduction) and the [sealed exchange and rematching studies](shared-targets-results.md#reproduction). No new inference or solver run is required.

```bash
for name in ordered_symmetry final_requests; do
    cmd=(nice -n19 "$py" -B "scripts/$name.py" "$val" "$addr" "$refs" "$star")
    "${cmd[@]}" --first
    "${cmd[@]}"
done
```

For an existing installation run each command once with `--published` instead of the pilot and full sequence. The [daily log](../reports/daily/2026-12-20.md) records the receipts.
