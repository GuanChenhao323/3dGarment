# Which active hints can stay?

[Forcing first-pass choices](masked-hint-support.md) reduced directed compatibility on the 42 unfamiliar panel multigraphs from 39 with only predicted absences locked to 16 with active structure locked. The following decomposition is exploratory. Keep the same ranks, predictions, solver, medians and definitions. Do not change the predictor.

1. Keep all visible absences in every cell. Repeat the search with visible nonempty panel masks alone, then nonempty structural links alone, then nonempty links with their operations. Other active choices are free. Holding links requires the incident panels and sewing positions, without specifying their other edges.
2. At each level, partition designs passing Empty into neither family alone prevents a solution and both together pass, each family individually passes but their conjunction fails, panel locks alone prevent a solution, link locks alone prevent a solution, and both single-family tests fail. Count each design once. Repeat with and without operation locks. Cross-check nesting and compilation. If there is a strict difference in the novel directed count, prefer the less restrictive family as *context* in a future strategy. No claim of better prediction follows. If both are restrictive, keep both revisable.

Compare to the earlier four settings by their pinned per-design archives. Report unresolved cases and the number of designs rescued from the joint lock by releasing one family at a time. Never use these targets to select a family separately for an image.
