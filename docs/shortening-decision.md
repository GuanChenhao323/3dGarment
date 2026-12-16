# Choosing an amount by expected shortening

## Decision fixed before grading

On the same 500 development images as [simultaneous closure](simultaneous-closure.md), keep every generated Free vector, pair and Separate role. Retain all generation failures. The only decision here is how much fabric to gather on an already predicted donor. Use the archived [image distribution](signed-feed.md) conditional on that direction. Never supply reference roles or ratios to a decoder. Use no new training or tuning. This is a development decision and leaves the reserved set sealed.

Let D and R be the generated donor and receiver arc lengths **before** scaling or closure. For any two inverse ratios u and v from the same 129 atoms, compatibility at 3 mm requires some lengths x,y with both |u x − y| and |v x − y| at most 3. If u and v differ, their greatest feasible lengths are

    x = 6 / |u − v|
    y = min(u,v) x + 3.

The [fractional shortening bound](simultaneous-results.md) is max(0, 1 − min(x/D, y/R)). Use zero for identical ratios. This loss gives no credit for shrinking the input drawing to relax its tolerance. Both lengths in the denominator are frozen. It ignores closure and allows unlimited extension. It charges for ambiguity that forces a large change even under those permissive assumptions.

Restrict all three policies to the *same atoms*. Median replays Separate exactly. Window maximizes the probability of D |u − v| ≤ 3. Shortening minimizes the expected bound above. Here v is the unknown declaration and u is the action. Break ties within 1e−12 by proximity to the median index, then lower index. This discrete window differs from the midpoint window on a different backbone in [inverse gather](inverse-gather.md).

Run the same simultaneous decoder and final solver in each arm. Seal each design before scoring. Replay an eight-design pilot before expanding. Use the 8,983 archived, fixed matched addresses for independent checks. Count own failures, fixed and newly broken references, lower bounds over 10% at final lengths, and design failures on previously complete assignments. Score the direct decision at unclosed lengths on correctly directed nonmodal reference gathers, tracking both error and shortening. Report the 111 unseen targets separately. Bootstrap paired differences by resampling whole designs 10,000 times with seed 1212. These intervals are descriptive.

Advance Shortening to independent whole-garment rematching only if it strictly reduces both total pinned errors and conflicts over 10% versus Median, with no drop in nonmodal direct hits, no additional rejects or self failures and no increase in the number of formerly complete designs with any pinned error. Window is a control. If this gate fails, do not pursue more decision rules on these frozen probabilities. Test which design failures would survive even a perfect amount readout. Keep the effects of direction, correspondence and missing contours distinct.
