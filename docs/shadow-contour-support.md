# S78. Where did correct contours disappear?

After the [S77 comparison](contact-preference-results.md), freeze a diagnostic on the existing 500 development inputs. No selection changes. Read S74 assemblies, S77 retained indices, S77 predictions and S77 scores only after checking their receipts. Use the independent reference graph and cyclic contour. Count the first obstacle in this order.

1. No proposed graph is correct.
2. The graph is present but no proposed contour matches.
3. An exact contour was present but anonymous graph merging discarded it.
4. The retained representative is exact but Local chose another graph.
5. Local recovered the exact contour.

Also count how often a graph gain or loss changes exact contour recovery. Verify whether the incumbent and Local can disagree on contour correctness while both select the correct graph. Check that no retained list contains two correct graphs. For a hypothetical perfect choice of graph on the same representatives, report the number of exact contours available. The reference is privileged for diagnosis only.

On unfamiliar graphs, if discarded contours outnumber choice failures, address merging first. If more targets lack an exact contour in the original candidate lists than remain exact after merging, prioritize the generator and how it represents boundary order. Otherwise investigate discrimination between distinct assemblies. This audit says nothing about alternative layouts lost before S74, including the earlier choice of one layout per named graph.
