# A1 real cut-geometry failure classification

81 garments, 161 failing blocks.
Short consecutive segments (<0.01mm, checker calls these duplicates): 164; proper self-crossings: 0.
All 81 recorded T3-failing garments are flagged by short/duplicate consecutive points, not proper crossing detection. This does not certify absence of touching contacts or collinear overlaps, which that check does not count.
The prior statement duplicate points or self-intersections described the check category; this inventory resolves the observed cause category. A compiler fix needs separate approval and evidence on pre/post-offset/decimation/export stages; no tolerance changed.
