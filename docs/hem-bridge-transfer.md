# Inseams from the free hem cycle

The [waist experiment](waist-clearance.md) triggered the specified transfer
on layout 2 only, with the mean body and continuous vertical support.
All three generated arms already failed the registered inseam detector
in that layout. Their eligibility under that rule stays zero. This is a
separate engineering follow-up on a known failure, not a replacement score.

Reconstruct both free hems from the original mesh. Of the two direct
stitch bridges closing each ring, choose the one whose midpoint is closer
to the sagittal plane in the original placement. Follow the unique seam
containing this bridge and take side from the entire ring. Reject ambiguous
or missing bridges. Before simulation require exact equality of selected
vertex IDs and target x coordinates with the original guide on all three
references and the six previously routable generated cases. On the known
failure, keep all other settings, including 400 substeps of routing,
the initial height of each individual upper free vertex as its lower bound
and the same mean avatar. Generated waist heights span roughly 40 mm.
Do not flatten the waistband or substitute reference placement.

Pilot Post and then include Separate and Edit. Reuse the archived reference
trajectory. Report the same independent checks at frames 40, 60 and 239.
Also check cloth versus body triangle pairs with CGAL, because an edge can
cross a body even when its endpoints are outside. Keep this stronger
condition separate from the registered vertex test. The static flag records
whether the solver reached the criterion at least once. Measure displacement
over the last available nine frames separately. These are selected cases
with an imposed waist support. They cannot establish autonomous draping
or an advantage on unseen inputs.
