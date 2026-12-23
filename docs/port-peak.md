# S69. Change the displacement field

If neither fixed-direction S68 variant passes, reuse the [earlier minimum-motion solver](assignment-ease.md) on the same 500 development images. See [context](sewing-relations-context.md). This extends an earlier check on seven selected inputs. Reuse the S65 Complete acceptance mask separately for each arm. Declined edits remain raw. On accepted cases solve afresh for every vertex and nonrotating edge length, minimizing first the peak L1 motion then total L1 motion within 0.00001 mm of that optimum. No larger than 10 mm. Keep generated coordinates as origin, existing curve types, stitches and commands. Do not query a reference.

* Uniform uses a 2.99 mm allowance on each seam.
* Reserve spends at most 0.99 mm on predicted ease and 2.99 mm on everything else. The distinction is relevant for short ease seams. Equality is identical under both.

Use the existing degeneracy and cut guard. Keep Complete and report fallback for failure to find or certify a replacement. Use the two-step solution even if it is different from the archived solution at the same peak. Record vertex movement and any increases, including on equality. Seal pilot and then all predictions before joining independent references and rescoring new drawings. Reuse identical solutions across variants.

Retain the S68 endpoints, including T2 at least 102, verification at least 76, joint at least 68, mean panel IoU and stitch F1 each within .002 of raw. Inspect grouped gains and losses relative to Complete, raw and matched equality including identical attached commands. Prefer Reserve if both pass and it retains at least the joint and verification counts of Uniform. Otherwise prefer the eligible variant with more joint then more verified. If neither passes, end this solver comparison. Focus next on generation failures before projection, especially novel structures. A positive development comparison still needs independent validation.
