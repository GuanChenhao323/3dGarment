# Does the 15-design partner margin require a new stitch graph?

The [contact bound](gather-loss.md) gives 67 nonmodal inputs with every required position occupied on at least one 8B drawing. Only 52 initially have all partners correct. All fifteen extra cases lie outside the 220 failures shared at the incident-graph level. Before changing a generator, test how many apparent mistakes are sensitive to panel assignment. Prior [matching sensitivity](paired-contour-results.md) concerned other generators and selections.

Inspect every drawing with the right occupied positions among these 67 inputs. Compare the original independent shape assignment to two reference-assisted controls on the unchanged predictions.

* Restrict to like-named panels and rematch each panel's edges by the original cost. Report coverage of the sewn panels, how often the named map covers all panels bijectively, and the excess total panel Chamfer over the independent optimum for bijective maps. Mark a numerical tie within 0.000001 mm and a small gap up to 1 mm total separately. Also count nontrivial panel permutations and those consisting only of exchanges of two panels. Do not infer side or symmetry from a panel name alone.
* Match by literal panel name and edge index, without using shape. Check that all mapped indices exist. This is only an address replay.

Report complete correspondence with and without the per-stitch flip in each condition. Compare the original 52 and additional 15 as separate groups. Preserve the registered metric. If most of the 15 recover by changing only the panel matching while keeping the edge cost, do not use their reference-derived partner corrections to train a rewirer. Check the original contour and full-pair agreement first. This is a diagnostic using a shared naming convention and independent targets.
