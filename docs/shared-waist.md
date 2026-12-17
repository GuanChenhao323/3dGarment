# One support height per sewn vertex

A retrospective inspection of the [assisted transfer](hem-bridge-transfer.md)
found five gaps over 3 mm on each of the three generated drawings.
Every such pair touched the supported waist. Their initial placement gives
different heights to the two material copies of each sewn node, up to
40 mm apart. The unilateral lower bounds allow equality at or above the
higher copy, but may bias the resulting gaps. Meanwhile all terminal
nonlocal crossings involve triangles whose initial vertices lie below
960 mm.

To test the support artifact, project the vector of waist support heights
onto equality within each virtual sewn node by taking the arithmetic mean.
Blend the support levels from the originals to these means over the first
200 substeps to avoid an impulsive change. Retain individual levels for
singletons. The mean support height across material vertices is conserved.
Keep the waist fixture, temporary inseam guide, mean body, rest geometry,
sewing constraints and budget otherwise unchanged. Apply exactly the same
rule to each drawing. Confirm identity of support for the level reference
and reuse its trajectory. Pilot Post, then run all three generated variants.

Compare final count of gaps above 3 mm, split by contact with the fixture,
and maximum gap. Record independent inside tests, nonlocal intersections,
cloth versus body triangle intersections, strain, static and threading.
Reproduce the prior counts before attributing any change to support.
If the threshold violations go away but crossings remain, treat closure
and collision as separate failures. The probe cannot establish the effect
of predicted sewing relations on physical fit.
