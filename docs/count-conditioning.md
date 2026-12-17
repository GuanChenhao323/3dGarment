# Can exact totals rescue the panel graph?

On the 42 [new target multigraphs](full-incidence-results.md), replay the Joint objective and grant it just two privileged integers, the true number of panels and stitches. Keep the local mask and link vocabularies, image costs and exact cover constraints fixed. If the original optimum satisfies the requested totals retain it. Otherwise solve the same integer program with two additional equalities. Include all infeasibility and search limits in the denominator.

Compare to Joint and to the same totals cyclically shifted by 21 places in ascending eligible rank. Run the first four eligible designs before replaying 42. Check structural outcomes only. Exact counts in this diagnostic are not an input to the generator during independent evaluation. No assignment, curve or reference relationship is provided to the optimizer. The planner still has to choose each local mask and every stitch.

If at least half of the 36 graph misses become hits and oriented recovery improves, test learning the missing totals from the image. Otherwise inspect which degree profiles and orderings remain inaccessible or low scoring. Even on success, the four exact graphs with failed geometry motivate a separate geometry investigation.
