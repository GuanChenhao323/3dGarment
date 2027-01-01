# S464. Do recipients of one predicted gather question respond to the same design edit?

The [one-question study](one-gather-results.md) transferred a current ratio. Current agreement need not survive editing. GarmentCode allows a coefficient for a sequence or a list of coefficients for its parts in the [interface implementation](https://github.com/maria-korosteleva/GarmentCode/blob/d449629979028123a5c4dc9e732a2ec19b7fce31/pygarment/garmentcode/interface.py). We compare the frozen recipient lists to actual responses under the [December program interventions](gather-groups.md). Those interventions previously used a reference seam as the seed and supplied correct addresses. Here the seed and recipients are chosen on predicted layouts before receiving the reference.

## Scope

Use the 111 unfamiliar contours within the original 500 development images. Verify all ranks against the paired manifest, every directed gather and the original snapshot. Retain the 37 designs without a candidate parameter. Reuse all 165 archived changes, with no new program executions. A unit is an edit, and several edits can belong to one garment. Separate declared ratios (absolute change over 1e−6) and observed donor to receiver arc-length ratios (over 1e−5). Only the original gather addresses enter the response set. This does not measure how every garment edge changes.

## A question fixed before the intervention

One query per design, as sealed in S462. A query is active for an edit only when the proposed address and donor match a reference gather and that gather responds on the endpoint in question. Report coverage against all responding edits, the number of distinct responding designs and the number for which a response can be evaluated. The respondent does not choose a new query for each edit. When active, predict the remaining responding addresses using Single, Tied and All exactly as frozen. Compare ordered donor and receiver addresses. Penalize an extra prediction even if that address is absent on the reference. Also compute how many peers the entire predicted variable gather set could cover. Separate omissions from extra predictions. Inactive queries count as missed opportunities, never successful edits.

## Decision

An exact response requires no missing and no extra peers. Count exact edits and designs with at least one exact active edit, any spurious peer and any missed peer. Report both all active edits and those with at least one actual peer. Require at least ten independent designs with an active physical query, at least half the active multi-seam physical edits exactly recovered and no spurious physical recipient to recommend a policy for editing. Never infer causal identity from the static score alone. This diagnostic does not change the S463 drawing decision. Pilot the first eight archived designs before the 111 and replay both. No additional data downloads or GPU jobs.
