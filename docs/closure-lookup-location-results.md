# Simple requests recover nearly all the placement gains

[Plan](closure-lookup-location.md) · [Counts and intervals](../reports/closure_lookup_location.csv) · [Decision](../reports/closure_lookup_location_gate.csv) · [Replay](closure-lookup-replay.md)

We replaced only the requests used in the two construction passes on 500 image-generated Joint plans. All methods use the original partner predictions and Free vectors. Local takes sites, donors and amounts from a training table. Fixed uses the neural sites and donors and one ratio of 1.10. Every arm treats other seams as equal. These numbers are for the drawing **before** the final projection. The same Free-selected signed correspondence and the same reference checks apply to every method.

| Construction | Within 10 mm | Within 20 mm | Within 40 mm | No RMS condition | Unfamiliar at 20 mm | Novel graph at 20 mm |
|---|---:|---:|---:|---:|---:|---:|
| Equal | 16 | 38 | 87 | 117 | 1/111 | 0/42 |
| Local | 25 | 58 | 107 | 136 | 0/111 | 0/42 |
| Fixed | 25 | 59 | 106 | 136 | 1/111 | 0/42 |
| Predicted | 25 | 60 | 108 | 138 | 1/111 | 0/42 |

A pass requires all reference residuals within 3 mm, passing cuts and the indicated RMS limit over sewn endpoints after a separate rigid alignment per panel. Every column includes failures to generate a compatible order. Neither new control rejected a drawing. The original 199 incompatible designs still fail.

Against Equal, Predicted gained 23 passes and lost one at 20 mm. Each stronger control independently recovered 22 of those 23 wins. Local also lost one design shared by Predicted and Equal. That case accounts for the difference on unfamiliar contours. Neither stronger control rescued the one regression against Equal. At 10 mm the successful design sets coincided for Predicted, Local and Fixed.

| Predicted minus control at 20 mm | Wins | Losses | Difference (points) | 95% by image | 95% by signed order |
|---|---:|---:|---:|---:|---:|
| Local | 2 | 0 | +0.40 | 0 to 1.00 | 0 to 1.05 |
| Fixed | 1 | 0 | +0.20 | 0 to 0.60 | 0 to 0.67 |

The prespecified criterion failed. The lower endpoints are zero with either unit of resampling. Only 151 Local and 198 Fixed command sequences were identical to Predicted. The similarity of aggregate passes therefore warrants checking the ability of the targets and generated drawings to distinguish amounts. The comparison does not show that 1.10 is correct in general.

## Evidence trail

Code fadc22a3 replayed all original Predicted and Equal drawings exactly. The full blind archive digest was `35a3a84c3416875d6ff7cfed43f20e3ab4b47bb8b63c1e58efb071b593f0f8a8`. The eight-image grading digest was `64e19ae60985a7cb20ff4c7092fc5c6ea837b9488fa30a89cf30963b279bf65a` and the full digest was `d91401ac510df6beef279e0ef39afce08108c7469c19dcf8f88f5575e7b8d4f8`. All private rows and public report digests were checked.
