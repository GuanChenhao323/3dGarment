# PerfectTailor — writing-structure analysis

Status: FULL (short 7-page CG&A paper; abstract, intro, related work, method, system, conclusion read via ar5iv). Verbatim quotes are fragments truncated at ~110 chars by the fetch tool; "…" marks truncation, [para] marks close paraphrase. Internal study only.

## 0. Metadata
- Title: PerfectTailor: Scale-Preserving 2D Pattern Adjustment Driven by 3D Garment Editing
- Authors: Anran Qi (first), Takeo Igarashi (last) — The University of Tokyo
- Venue: IEEE Computer Graphics and Applications 44(4):126–132, 2024 (also presented at GMP 2025); arXiv:2312.08386 [cs.GR]
- One-liner: when a user edits a draped garment in 3D, update the *existing* 2D pattern by re-flattening with a stored per-triangle intrinsic scale matrix (so designed-in local scaling such as cuff ribs survives) plus an as-similar-as-possible boundary-tangent constraint (so straight industry edges stay straight).

## 1. Abstract — sentence by sentence
- S1 [problem statement, first person] "We address the problem of modifying a given well-designed 2D sewing pattern to accommodate garment edits in the 3D space."
- S2 [what prior work does] "Existing methods usually adjust the sewing pattern by applying uniform flattening to the 3D garment."
- S3 [two named flaws of that approach] "The problems are twofold: first, it ignores local scaling of the 2D sewing pattern such as shrinking ribs…" [para: …second, it disregards industry design conventions].
- S4 [we present X, mechanism] "To address those problems, we present a pattern adjustment method that considers the non-uniform local…" [para: …scaling via an intrinsic scale matrix].
- S5 [secondary mechanism, conditional] "In addition, we preserve the original boundary shape by an as-similar-as-possible geometric constraint when desirable."
- S6 [system + evidence] "We build a prototype with a set of commonly used alteration operations and showcase the capability…" [para: …through several examples].

Logic chain: problem (keep a *well-designed* pattern valid under 3D edits) → prior = uniform flattening → two flaws (local scale, industry conventions) → fix 1 (scale matrix) → fix 2 (boundary constraint) → prototype + examples. Note the one-to-one mapping: flaw 1 ↔ fix 1, flaw 2 ↔ fix 2; no numbers in the abstract.

## 2. Introduction — paragraph by paragraph
Three paragraphs, no contributions list (CG&A magazine style).
- P1 — first sentence: "Current garment alternation design is mostly centered around 2D sewing pattern space which involves…". Content: alteration today is done in 2D pattern space; it needs specialized skill and time — "In practice, achieving the correct pattern adjustment not only necessitates specialized expertise in garment…" [para: …but also understanding of design features already embedded in the garment]. Function: background + importance (cost of expertise). Transition to P2: "To speed up".
- P2 — first sentence: "To speed up the design process and reduce the required expertise, researchers have proposed many…" [para: tools to edit in 3D and update the pattern automatically, assuming an existing pattern]. Content: these tools uniformly flatten; "This is suboptimal for the following two reasons." — "Firstly, it is grounded in the hypothesis that the local sizes of both 2D and 3D triangles…" [para: …are equal, which fails where fabric is designed to stretch/shrink]; secondly "This neglects the implicit rules and conventions in the industry's design practices, such as straight edges,…". Function: prior approach + its limit, with the limit decomposed into two explicitly numbered reasons. Transition to P3: "Unlike previous work".
- P3 — first sentence: "Unlike previous work, we propose a pattern adjustment method specifically for synchronizing…" [para: a well-designed pattern with 3D edits]. Content: "Our method considers the non-uniform local scaling of the 2D sewing pattern and respects the implicit rules…"; adds boundary-preserving constraint; "we develop a set of commonly-used editing operations to support garment alteration, such as scaling…". Function: our method + what it enables (implicit contributions). Transition: none; followed by figure and RELATED WORK.

Intro logic chain: 2D alteration is expert-only → 3D-edit tools exist but uniformly flatten → two numbered reasons it fails → "Unlike previous work" we keep local scale + conventions → operations set. The intro is essentially the abstract expanded 3×; the two "reasons" in P2 are the paper's whole motivation.

## 3. Related work
Two subsections.
1. *Garment Design.* Opens: "Various computational garment design techniques offer tools to automate the adjustment of underlying 2D patterns." Groups (implicit): interactive 3D editing with pattern update (Sensitive Couture); automatic pattern generation from 3D shapes (Pietroni et al.; Wolff et al.); physics-based pattern optimization (Bartle et al.). Positioning: "Our method bypasses physical simulation by taking a purely geometric approach, which is faster and more stable." then "Combining our method with theirs can be an interesting future work." (contrast softened into future work).
2. *Surface Flattening.* Opens: "Surface flattening (i.e., parametrization) methods take a surface with disk topology and aim to optimize its 2D mapping." Groups: geometry-based (angle-based, ARAP, local/global) vs physics-based (elastic energy). Positioning: "Different from the aforementioned works which flatten the 3D surface from scratch, we focus on flattening…" [para: …starting from an existing design and preserving its intent].

Pattern: each subsection = one generic opener defining the area → 2–3 groups → one "Different from / Our method bypasses" sentence. Compact, 16 references total.

## 4. Method
- Overview: "Our key observation is the uniform flattening of the garment surface will dissipate the embedded initial…" [para: design] / "To this end, we propose to memorize the local scale matrix between the 2D pattern and the 3D drape of the initial…" [para: design and reuse it]. References Figure 3 (computation flow). Order previewed = order executed: motivate → define per-triangle scale matrix (Eq. 1–2) → apply 3D edit, project triangles → solve new 2D triangles with stored matrix (Eq. 3–4) → stitch triangles into a continuous panel via ARAP + boundary constraint (Eq. 5) → designer-feedback adjustment.
- Subsections: METHOD (single section); then SYSTEM OVERVIEW and IMPLEMENTATION → User Interface; Editing Operations.
- Definition introduced by attribution + naming: "Motivated by Bartle et al.,1 we aim at modelling the initially embedded local scaling as an intrinsic scale matrix…" — per triangle M = t·T⁻¹ with t the 2D projection of the 3D triangle and T the aligned 2D pattern triangle.
- Formula motivated-then-stated: motivation = independently updated triangles do not form a continuous mesh; lead-in "We define final the quadratic error function as." [Eq. 5 in words: Σ over edges ‖new edge vector − target edge vector‖² + w·Σ fixed-center-vertex position penalties + w·Σ boundary-tangent deviation penalties; both weights 1000].
- Design choice justified by *practitioner consultation*, not by ablation: "After extensive deliberations with professional garment designers, we decided to preserve the original pattern shape," … "maintaining the integrity of the initial pattern when the user edit will affect the entire sewing panel equally." and in the system section "after thorough discussions with the designers, we opt to update the whole sewing panel…". The constraint is "an as-similar-as-possible constraint to preserve the discrete tangent of boundary vertices".
- Symmetry handled at the system level: "Our system incorporates the left-right symmetry in garment design literature, i.e., the user only needs to edit…" [para: one side; the other mirrors].

## 5. Evaluation design
- No metrics, no quantitative tables, no baselines run, no dataset, no formal user study. Evidence = qualitative alteration examples (nine figures) + informal designer consultation. Operations demonstrated: Scale (along/perpendicular to skeleton; scale by seam-line), Cut (sketch2cut, one or both sides, re-triangulate), Shorten (iso-line cut at dragged distance), Extend (extrude faces sharing normals, push out of body collision), Tighten/Loosen (over-sketch silhouette). No definition of validity or "simulation success"; the method is purely geometric and never simulates.
- Conclusion states limitations: operations not exhaustive; folds and darts missing; combining with physics-based methods (Bartle) is future work.

## 6. Numbers and claims worth citing
- Fixed-vertex and boundary-tangent weights = 1000 (Method, Eq. 5).
- 16 references; nine figures; a "shorten" example applied four times (Fig.).
- "Our method bypasses physical simulation by taking a purely geometric approach, which is faster and more stable." (Related Work) — unquantified speed/stability claim.
- Two stated flaws of uniform flattening: ignoring local scaling (ribs), and neglecting "implicit rules and conventions in the industry's design practices, such as straight edges" (Intro P2).
- Core claim to attribute: pattern adjustment should preserve *embedded design intent* (scale) rather than re-flatten from scratch (Related Work, Surface Flattening).
- Published IEEE CG&A 44(4), 2024, pp. 126–132; prior arXiv Dec 2023.

## 7. Relevance to OUR idea
- Enforcement at generation time: seam-length equality — not explicit; continuity is enforced *within* a panel (Eq. 5 edge terms), and seams between panels are not discussed as constraints. Symmetry — yes, by UI mirroring, not by constraint. Darts — explicitly absent ("folds and darts" future work). Ease — handled implicitly through the stored scale matrix (a designed-in stretch ratio), never as a user-facing number.
- Validity/sewability/manufacturing: the paper's manufacturability notion is *industry conventions* — straight edges, preserved boundary shape — captured via boundary-tangent preservation. No CAD export, no seam allowances, no simulation check.
- Editing: edits are 3D gestures; the pattern update is a per-edit re-solve of a quadratic problem — conceptually the same "edit = re-solve" loop as ours, but with a continuous mesh energy instead of a discrete constraint graph.
- Supports our gap statement: "This neglects the implicit rules and conventions in the industry's design practices, such as straight edges,…" — evidence that *conventions are rules a geometric method must encode*, which we can cite when motivating a constraint vocabulary (straightness, equal seam length, symmetry, dart closure). Also the admission that choices rest on "extensive deliberations with professional garment designers" rather than formal rules — our harvested constraint library can be positioned as making such rules explicit and checkable.
- Threatens novelty: minimal; the only overlap is "preserve the designer's pattern intent under edits". Their intent is continuous (scale matrix); ours is symbolic (constraints).

## 8. Reusable sentence skeletons
1. "We address the problem of modifying a given well-designed [artifact] to accommodate [edits] in [other space]."
2. "Existing methods usually [do X] by applying [generic operation]. The problems are twofold: first, it ignores [A]; second, it disregards [B]."
3. "This is suboptimal for the following two reasons. Firstly, it is grounded in the hypothesis that [assumption]. Secondly, this neglects the implicit rules and conventions in [industry] practice, such as [example]."
4. "Unlike previous work, we propose a [method] specifically for [task], which considers [A] and respects [B]."
5. "Our key observation is [that generic operation] will dissipate the embedded [intent]. To this end, we propose to memorize [quantity] and [reuse it]."
6. "After extensive deliberations with professional [practitioners], we decided to [design choice] when [condition]."
7. "Different from the aforementioned works which [do X] from scratch, we focus on [doing X] starting from an existing [design]."
8. "Our method bypasses [simulation] by taking a purely [geometric] approach, which is faster and more stable; combining the two is interesting future work."
