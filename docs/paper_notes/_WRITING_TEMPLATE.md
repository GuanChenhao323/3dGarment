# Cross-paper writing template (SIGGRAPH / CVPR garment-pattern papers, 2021–2026)

Derived from 21 notes (GarmentCode, GCD, D2GC, K&L21, DGA, DressCode, ChatGarment, AIpparel, GarmentX, DressAnyone, TailorCoPilot, GarmentoPIA, EASE, PerfectTailor, SeamCorr, PatternGSL, NGL, SewingLDM, GarmentGPT, GarmentDiffusion; dense-rep set pending).

## A. Abstract (7–9 sentences; SIGGRAPH style = no numbers except the headline one)
S1  context: the artifact and why it matters, ONE sentence ("Sewing patterns, the essential blueprints…, act as a crucial bridge between design concepts and producible garments" D2GC; "Garment fit and comfort depend critically on ease" EASE — open on the QUANTITY when the paper is about a property).
S2  two prior camps, one limit each, in ONE sentence (PatternGSL: "Template-free methods capture surface geometry but lack explicit sewing structure…; while programmatic systems are simulation-ready but constrained by predefined templates." GarmentGPT: "either … or …").
S3  the root cause, NAMED ("This reveals a fundamental representation gap…" PatternGSL; "both operating in raw data space" GarmentGPT; "ease is a byproduct … rather than an explicit design variable" EASE).
S4  "We present X, a [representation] that …" — the object presented is a REPRESENTATION, not a model (GarmentCode, PatternGSL, EASE, GarmentX, GarmentImage all do this).
S5  what the representation buys, as a contrast pair ("preserves the physical rigor of pattern-based models while removing template dependence" PatternGSL; "decoupling the specification of … from …" EASE; "ensuring that the decoded sewing patterns always form valid, simulation-ready garments while allowing for intuitive modifications" GarmentX).
S6  the algorithm that produces it (VLM + solver), with the pre-emptive clause ("without optimization-based refinement or manual cleanup" PatternGSL; "the construction of pattern geometry is handled by garment programs" GarmentCode).
S7  the enabling asset (data / harvesting) ("the first large-scale image-to-GSL paired dataset" PatternGSL; AIpparel S4).
S8  what it enables (capabilities list; EASE: "three capabilities that are unavailable without …").
S9  evidence by axis ("improved pattern accuracy…, explicit sewing-structure recovery, reliable cloth simulation, and pattern-level editing" PatternGSL) + physical validation clause (DGA: "digital and physical garments").

## B. Introduction (6–7 paragraphs + contributions)
P1  background + importance, ending with the hard property ("sewing patterns require centimeter-level precision" D2GC; "strict geometric tolerances required for industrial manufacturing" TailorCoPilot). First sentence = the artifact & its role.
P2  prior camp A (template / programmatic): credit → limit ("Nonetheless, GarmentCode's expressiveness is rooted in hand-crafted garment programs…, which constrain the space of admissible topologies" PatternGSL; GarmentX admits "generates the closest valid parameter set").
P3  prior camp B (free-form / direct prediction): credit → limit with a quantified symptom + figure reference ("As a result, these methods frequently generate oversimplified patterns with flawed geometry or stitches, potentially leading to draping failures (Figure 2)" D2GC). Our numbers: AIpparel #Stitch 77.2 %, GarmentDiffusion stitch F1 0.55, PatternGSL no-repair 95.3 % with "seam and topology inconsistencies", SeamCorr RLE 18 %.
P4  root cause + why the usual metric hides it ("These observations reveal a persistent representation gap" PatternGSL → desiderata list). Here: the rules (seam equality, mirror, dart, ease) are never represented; SSR is the only validity metric and it is defined differently everywhere.
P5  key insight, stated as an observation + an analogy to a mature domain ("Our observation is that a JSON file resembles natural language" ChatGarment; "Our work is inspired by a paradigm shift seen in other domains, most notably…" GarmentGPT; GarmentCode "translate some of the tools of traditional CAD DSL"). Here: parametric CAD solved the same dilemma with constrained sketches (SketchGraphs/Vitruvion/Autodesk).
P6  our method: "Representation-wise, … Algorithm-wise, …" (PatternGSL), one sentence per component with its purpose clause (SewingLDM), include harvesting ("labels need no manual annotation").
P7  what it enables + headline results ("Beyond reconstruction, … enables direct and intuitive pattern editing" PatternGSL), then "In summary, our contributions are:" 4 bullets: representation / algorithm+solver / data / validation (PatternGSL's exact 4-way split).

## C. Related work
- 3–5 run-in or numbered groups; each opens with a one-sentence definition of the area, groups works, and CLOSES with one positioning sentence naming our system ("Unlike…", "In contrast, …", "Our work builds on …, but …"). GarmentCode and TailorCoPilot do this in every subsection.
- EASE trick: apply ONE criterion to every group (here: "constraints are implicit / enforced by program / enforced post hoc — never a first-class, solvable object of generation").
- Group plan: (1) pattern representations & generators (template vs free-form vs dense); (2) validity, sewability and physical validation (DGA, Dress Anyone, EASE, K&L21 constraints, TailorCoPilot validator, SSR definitions); (3) constrained sketches in CAD (SketchGraphs, Vitruvion, Autodesk constraint gen, CAD-Coder); (4) pattern editing (PerfectTailor, Sensitive Couture, TailorCoPilot, ChatGarment edits, PatternGSL JSON edits); (5) pattern-to-3D pipelines & simulation (GCD Warp, C-IPC, Liu placement, SeamCorr).

## D. Method
- Opens with a Design-Goal / overview paragraph: goal sentence + "A garment pattern is naturally discrete-continuous…" (PatternGSL 3.1) + figure reference + preview in the order of subsections.
- Representation introduced by attribution + definition + why ("Following Korosteleva and Lee, we define a panel as …" GarmentCode; "A naive approach … scales poorly … We instead represent …" SeamCorr).
- Formula: motivate (one sentence naming the failure of the naive choice) → "To this end," → equation → "where …" (GarmentCode Eq.1; DressAnyone Eq.10: "optimization on each panel are done independently and can lead to mismatch … To ensure the pieces can be sewn together … we introduce …").
- Design choices justified by (a) a quantified comparison ("100× fewer tokens" AIpparel), (b) precedent ("Inspired by PolyGen"), (c) practitioner consultation (PerfectTailor), (d) an explicit hedge ("chosen for their simplicity … better solutions are likely to exist" GarmentCode).
- Named properties list (PatternGSL 3.5: Canonical topology / Geometric precision / Token efficiency / Editability, each with one quantified sentence).
- Explicit scope-narrowing sentence ("stitch type, multiplicity … are deferred to future work" SeamCorr).

## E. Evaluation
- Opens with an enumerated plan "(1) … (5)" (PatternGSL, NGL).
- Quote the validity definition verbatim and pre-register it (GCD's 1.5 % / 0.04 cm / 2400 frames; D2GC's SSR definition; PatternGSL's raw / no-repair / after-repair triple).
- Report reliability before and after any repair step (PatternGSL 100 / 95.31 / 99.2).
- Expert study format: 30 professional pattern-makers, Agreement + Aesthetic (D2GC); expert-rated sewability 1–5 with two blinded raters, ICC (TailorCoPilot).
- Physical validation sentence (DressAnyone skeleton 8; DGA "digital and physical").

## F. Vocabulary to reuse
"sewable by construction", "simulation-ready", "template-free", "first-class target for generative modeling" (PatternGSL — avoid copying verbatim), "validity by construction", "centimeter-level precision", "strict geometric tolerances", "structured prior", "deterministic", "edit = change + re-solve" (ours), "harvested" (ours), "admissible topologies".

## G. Logic-chain audit checklist (apply after each section)
1. Does every "However" follow a credit sentence?  2. Is the root cause stated before the insight?  3. Does the insight explain why BOTH camps fail?  4. Does each method component answer one named challenge?  5. Does each contribution bullet map to one method component and one evaluation axis?  6. Are all numbers sourced?  7. No forward reference to a concept not yet defined.
