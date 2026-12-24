# Where the neutral gather gain stops

[Protocol](gather-opportunity.md) · [Counts](../reports/gather_opportunity.csv) · [Paired outcomes](../reports/gather_opportunity_cross.csv) · [Decision](../reports/gather_opportunity_gate.csv)

The 500 development drawings represent 325 target contour structures. Count a structure once per row when at least one design qualifies. The same structure can occur in multiple rows and can have designs both with and without gathers.

|Stage on the original 10 mm route|Designs|Structures|
|---|---:|---:|
|Reference calls for gathers|338|247|
|Complete initial pairing among these|81|33|
|Also preserves sewn order and flips|78|31|
|Also fails equality|78|31|
|Passes with predicted gathers|22|4|
|Passes with transferred reference gathers|34|10|
|Passes with all transferred declarations|34|10|

Only 31/247 structures ever reached the signed comparison. Among the 95 gather-bearing examples with unseen target contours only one reached it, and all three gather treatments failed there. None of the 40 gather-bearing designs with novel panel multigraphs reached it. The most successful structure alone contributed 11/22 gains. On all 22 gains equality failed at least one directed gather test and **every incorrect length** was on a gather. This does not exclude simultaneous non-length failures. The one regression among all 500 occurred outside the gather-bearing group.

Giving the solver the correct gather commands retained all 22 passes and recovered 12 of the 56 misses. The first command mismatch on these 12 was the amount beyond 3 mm in nine and the set of sites in three. Adding declared ease changed zero outcomes. Of the 44 unresolved designs, two failed cutting and 42 failed length checks after passing cutting. These are ordered failure counts. A failed projection does not prove the drawing infeasible.

Both decisions point away from tuning a gather predictor in isolation. Initial correspondence falls below half of the required structures. Transferred gathers recover at least one miss in only 8/29 structures with misses. Prioritize the generated drawing and correspondence, then test what prevents a feasible projection on the matched subset. All reference transfers are privileged diagnostics. No new generator or held-out claim follows from this analysis.

Run `python -m experiments.structure.gather_opportunity ROOT PAIRED REFS --published` with the private archives. Source `91570c80`. First eight digest `761c18846ace1500c7f0cdb21284870c36e6c9e1c32a02d0282c551ab78f6f2e`. All 500 digest `e875419ce7f4d97abf615b60160b2ca04a68590fb8542d3a67ed4b4a05ccb713`.
