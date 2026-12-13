# What changes when a free drawing carries a seam program?

All eight arms use the original image search on the same 500 development designs, with no new fragments. All 15 generation rejections remain in the denominator. No ground-truth geometry, correspondence or rule is supplied at prediction. The first three controls and Threshold use the same free vector head. The code checks that the input chords and unclosed lengths are unchanged. Rule-dependent closure can move vertices before the final solve. The 10 mm L1 bound applies from each arm's closed drawing, so the total movement from the original vectors is not bounded by 10 mm.

* Raw closes each panel independently. Post adds an equal-length solve to Raw.
* Equal requests equal arc lengths during closure and in the final solve. Threshold reads the two unclosed lengths. With a difference over 1 mm and a longer-to-shorter ratio of at least 1.10, it assigns the longer side as donor and clips the ratio at 3. The denominator is floored at 0.1 mm. Otherwise it requests equality.
* Prior uses the existing role and amount predictor. [Separate, Coupled and Measured](signed-feed.md) predict signed fabric removal. Only Coupled and Measured isolate the label source with matching training settings. The geometric controls require no additional rule head.

## Paired results

T2 checks every generated seam, including an equality default for unmatched seams. It requires at least one match here. Complete requires a nonempty bijection of predicted and target stitches at the initial match. Verified requires T2 plus complete, direction-sensitive agreement within 3 mm, cut checks and stable correspondence under independent rematching. Exact also requires the target contour graph. IoU and pairing F1 include zero for rejected images.

| Method | Complete | T2 | T2 and complete | Verified | Exact and verified | IoU | Pair F1 | Errors on 8,983 fixed seams |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw | 180 | 0 | 0 | 0 | 0 | .7065 | .7115 | 5,838 |
| Post | 180 | 103 | 65 | 63 | 38 | .7022 | .7158 | 1,909 |
| Equal | 183 | 242 | 95 | 92 | 56 | .6885 | .7134 | 1,095 |
| Threshold | 178 | 43 | 27 | 27 | 17 | .7062 | .7093 | 2,323 |
| Prior | 181 | 171 | 111 | 110 | 77 | .7011 | .7122 | 1,039 |
| Separate | 183 | 179 | 113 | 111 | 78 | .7012 | .7127 | 978 |
| Coupled | 181 | 177 | 111 | 110 | 77 | .7009 | .7128 | 986 |
| Measured | 180 | 171 | 107 | 106 | 73 | .7023 | .7123 | 1,027 |

[All strata](../reports/geometry_controls_500.csv) and [paired differences](../reports/geometry_controls_pairs.csv) use the same design indices. Fixed seams retain Prior's addresses and include partial matches. Separate gains 25 verified designs and loses six against Equal, a difference of 3.8 percentage points (95% paired bootstrap interval 1.8 to 6.0). On the 111 training-unseen topologies both pass the same four. On 303 nonmodal designs Separate verifies one and Equal verifies zero. Mean IoU improves by .0127 and pairing F1 changes by −.00074 (interval −.00899 to .00744). Coupled gains five verifications and loses one against Measured (two-sided sign test p = .219), while mean IoU falls by .00149. These development comparisons cover one fit per method. They do not establish a general advantage of program supervision.

## Why T2 differs

Separate loses 63 T2 passes against Equal (34 gains and 97 losses), or −12.6 percentage points (interval −17.0 to −8.2). There are 66 versus 147 T2 passes without complete correspondence, and 113 versus 95 with complete correspondence. These two differences sum to the original −63. Group membership can change with closure.

The exploratory [paired replay](../reports/geometry_t2_attribution.csv) reconstructed each original T2 verdict. On 176 designs complete for both, T2 gains 26 and loses eight with Separate. On 295 valid designs incomplete for both, it gains eight and loses 86. Seven designs are complete only under Equal and seven only under Separate. The remaining 15 are rejected. The [matching code](../sewable/eval/sewability.py) assigns equality to unmatched predicted seams. Separate has 247 designs passing all matched seam checks, of which 68 fail on unmatched defaults. Equal has 245 and three respectively. In 48 of the 97 losses, Separate passes all matched seam checks and violates at least one unmatched default. This identifies a scoring mechanism while leaving missing or wrong connections unresolved.

The [T2 checker](../sewable/check/t2_seams.py) can swap reversed gather sides with a warning. The independent directed check preserves the reference donor. Separate has 246 designs meeting the directed matched tolerance versus 247 meeting the checker's matched conditions. Both counts are 245 for Equal. None of these matched-only counts establishes success on a garment.

## Export and rest boundaries

We exported every verified drawing in each arm and reloaded the layer 14 sew lines from metric DXF. We checked DXF structure independently with ezdxf and measured the actual boundary vertices of Triangle meshes at 25 and 10 mm. All checks use each drawing's own verified reference addresses. A pass requires successful processing, no audit or mesh issues, no change from the expected discretized decisions and no directed residual over 3 mm. The [export table](../reports/geometry_control_exports.csv) reports counts out of 500 as well as the conditional denominator. The original eight-case pilot had no verified inputs. The full run exercised every eligible drawing.

Separate retained 111 verified drawings through all three operations, with 1,926 seams per representation. Equal retained 91 of 92 and Post retained 45 of 63. DXF conversion alone pushed 24 Post seams across the threshold on 18 designs. Neither mesh resolution produced additional failed designs beyond those already lost in DXF. Prior, Coupled, Measured and Threshold retained all their initial passes. The conditional subsets differ. These are rest-length measurements before XPBD dynamics. They provide no evidence of successful draping, contact or physical manufacture.

## Reproduction

Use the [signed feed archives](signed-feed.md#reproduction) and set G to a fresh directory under the server home. Keep cases and intermediate files private. The attribution replay was added after observing the T2 reversal.

```bash
set -e
for flag in --first ""; do
  "${py[@]}" scripts/draw_geometry_controls.py "${args[@]}" "$Rcv/full/fit" "$H/full" "$P" "$H/draw" "$F/draw" "$G/draw" $flag
done
for flag in --first ""; do
  "${py[@]}" scripts/grade_geometry_controls.py "$PAIR" "$REF" "$G/draw" "$H/draw" "$H/grade" "$F/draw" "$F/grade" "$G/grade" --workers 4 $flag
done
for flag in --first ""; do
  "${py[@]}" scripts/check_control_exports.py "$G/draw" "$H/draw" "$H/grade" "$F/draw" "$F/grade" "$G/grade" "$G/exports" $flag
  "${py[@]}" scripts/audit_control_t2.py "$G/draw" "$H/draw" "$H/grade" "$F/draw" "$F/grade" "$G/grade" "$G/attribution" $flag
done
python -B -m unittest tests.test_geometry_controls
```
