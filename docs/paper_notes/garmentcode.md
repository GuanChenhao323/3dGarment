# GarmentCode — writing-structure analysis (FULL)

## 0. Metadata
- Title: GarmentCode: Programming Parametric Sewing Patterns
- Authors: Maria Korosteleva (first), Olga Sorkine-Hornung (last); ETH Zurich
- Venue: ACM TOG 42(6) / SIGGRAPH Asia 2023; DOI 10.1145/3618351; arXiv 2306.03642 (v2, https://arxiv.org/abs/2306.03642)
- One line: first DSL for sewing patterns — Python library applying OOP (components, interfaces, abstract stitches) so garments are hierarchical, parametric, interchangeable, and remain valid patterns; demonstrated through a GUI configurator.
- Source used: arXiv HTML v2 (full text).

## 1. Abstract — sentence by sentence
- S1 [context: importance, two audiences] "Garment modeling is an essential task of the global apparel industry and a core part of digital human modeling."
- S2 [why the representation matters: validity → simulation + fabrication] "Realistic representation of garments with valid sewing patterns is key to their accurate digital simulation and eventual fabrication."
- S3 [gap: no tools bridge high-level goals and low-level geometry; three concrete examples] "However, little-to-no computational tools provide support for bridging the gap between high-level construction goals and low-level editing of pattern geometry, e.g., combining or switching garment elements, semantic editing, or design exploration that maintains the validity of a sewing pattern."
- S4 [we present X = first DSL; key idea = OOP applied to garments] "We suggest the first DSL for garment modeling – GarmentCode – that applies principles of object-oriented programming to garment construction and allows designing sewing patterns in a hierarchical, component-oriented manner."
- S5 [what the paradigm buys: three advantages] "The programming-based paradigm naturally provides unique advantages of component abstraction, algorithmic manipulation, and free-form design parametrization."
- S6 [secondary contribution: automation of low-level tasks, one example] "We additionally support the construction process by automating typical low-level tasks like placing a dart at a desired location."
- S7 [system/prototype: who manipulates what, what is handled automatically] "In our prototype garment configurator, users can manipulate meaningful design parameters and body measurements, while the construction of pattern geometry is handled by garment programs implemented with GarmentCode."
- S8 [what it enables] "Our configurator enables the free exploration of rich design spaces and the creation of garments using interchangeable, parameterized components."
- S9 [evidence: showcase, not metrics] "We showcase our approach by producing a variety of garment designs and retargeting them to different body shapes using our configurator."
- S10 [availability] library + configurator on GitHub.

Logic chain: industry+graphics importance → valid patterns needed for sim & fabrication → no tool bridges high-level intent and low-level validity-preserving edits → first DSL, OOP principles → abstraction/algorithmic/parametrization advantages + low-level helpers → configurator separates user parameters from geometry construction → rich, interchangeable design spaces → showcase (variety + retargeting) → code released.

Note: the abstract has NO quantitative result; evidence is "showcase". Typical SIGGRAPH systems-paper abstract.

## 2. Introduction — paragraph by paragraph
P1 — "“Instead of making people want what we made, we will make what they want”."
- Opens with a motto, then the socio-economic framing: fast fashion vs. made-to-measure, dead stock, climate; made-to-order services (Amazon t-shirts, Unspun jeans) are a middle ground but limited to pre-defined designs; production tools (Clo3D) do not support parametric garments; research tools either ignore sewing patterns or lack complexity, "see Tab. 1".
- Function: background + importance + prior approach (commercial and research) and its limits, compressed into ONE long paragraph; ends by pointing at a comparison table.
- Transition into P2: "To facilitate the development of personalized clothing designs, we propose GarmentCode, ..."

P2 — "To facilitate the development of personalized clothing designs, we propose GarmentCode, a domain-specific language (DSL) for sewing pattern construction, adapting the principles of object-oriented programming to naturally allow parameterization and algorithmic support while efficiently handling the design complexity."
- Three enumerated ideas: "First," hierarchical representation (panel → composed components with operators); "Second," stitches extended to semantic component interfaces → interchangeability → modularity (points to Sec. 5.2); "Third," advanced features (gathers, darts) missing from existing datasets. Ends with "An example of a garment program is given in Fig. 11."
- Function: our method + key insights, structured First/Second/Third.
- Transition: "Our conceptual framework enables the definition of rich parametric design spaces, which we demonstrate in our garment configurator."

P3 — "Our conceptual framework enables the definition of rich parametric design spaces, which we demonstrate in our garment configurator."
- What the configurator does (tops → evening gowns from few components; body-measurement adjustment); "A key advantage ... is the automatic maintenance of a valid sewing pattern and the inherent interchangeability of components"; second advantage: intuitive, physically meaningful parameters.
- Function: what it enables (validity-by-construction claim lives here).
- Transition: "Limited versions of such configurators can be shared with end customers ..."

P4 — "Limited versions of such configurators can be shared with end customers to let them adjust designs within the limits acceptable for fabrication or to dress custom virtual avatars in video games and metaverses."
- Applications: end-customer configurators, designer starting points, parametric templates for synthetic datasets (which "currently often suffer from limited variety and simplistic designs").
- Function: applications / broader impact.
- Transition: none; P5 is a one-liner.

P5 — "Our implementation of GarmentCode and configurator is publicly available on GitHub."

Contributions list: none as bullets; contributions are the First/Second/Third of P2 plus Tab. 1 (feature comparison: Definition / Tools / Modular construction / Continuous / Categorical / Dependent parameters vs. Clo3D and Korosteleva & Lee 2021).

Intro logic chain: personalization motto → fast-fashion problem → made-to-order services limited → tools don't support parametric garments (Tab. 1) → GarmentCode = DSL + OOP (hierarchy, interfaces/stitches, advanced features) → configurator keeps patterns valid, components interchangeable → applications (customers, designers, dataset templates) → code.

## 3. Related work
Subsections: 2.1 Garment modeling · 2.2 Garment modeling at scale · 2.3 Garment retargeting · 2.4 Procedural modeling and CAD DSL.

- 2.1 opens: "Industry-grade tools for garment modeling, such as Clo3D (2022), rely on artists manually drawing and adjusting sewing pattern shapes." Groups: industry CAD (limited parameterization: only one parameterized bodice, fixed modular configurator); 3D-edit-then-readjust/infer pattern; sketch → 3D; image/3D capture → pattern. Closing: "However, all these methods focus on producing a single garment. GarmentCode offers an alternative perspective ... a design toolkit for parametric sewing patterns" and "Working in the space of sewing patterns ensures controllable and fabrication-plausible garment designs at each stage of the construction process."
- 2.2 opens: "The rise of deep learning sparked an interest in data-driven techniques ... creating a unique demand to generate garment designs at scale". Groups: combinatorial 3D component assembly (implausible 3D, no patterns) vs. sampling parametric templates (continuous parameters only; K&L 2021 lacks discrete params/dependencies). Closing: "GarmentCode combines continuous and discrete approaches to design variation into one framework ..."
- 2.3 opens: "The process of retargeting a garment from one body shape to another is usually performed manually ..." Groups: optimization-based; data-driven (displacement maps / implicit). Closing: "Unlike the approaches mentioned above, GarmentCode embeds the retargeting capability already at the sewing pattern modeling stage"; then acknowledges case-study works on programmable patterns and ends "Our work contributes towards a unified framework for creating such designs."
- 2.4 opens: "Coding shapes like programs is not a novel idea." Groups: solid CAD DSLs (FeatureScript, OpenSCAD); procedural buildings/cities/plants/furniture; knitting. Closing: "GarmentCode aims to fill the gap in the procedural generation of sewing pattern designs. We “translate” some of the tools of traditional CAD DSL to the garment domain ... At the same time, we introduce component abstraction, tools for component stitching, and 2D-3D coupling, unique to garments."

Pattern: every subsection ends with a 1–3 sentence positioning statement naming GarmentCode explicitly.

## 4. Method (Sec. 3 "Architecture")
- Overview (3.1) first two sentences: "Approaching sewing pattern modeling with a programming-based paradigm, especially when built upon the basis of existing general-purpose programming languages like Python, immediately provides a number of benefits, such as performing auxiliary computations (examples in Sec. 3.6.3 and A), free-form parametrization of geometry, and leveraging existing libraries built by the community. None of these benefits are available in existing design representations, be it visual (CLO Virtual Fashion, 2022) or text-based parametric approaches (Korosteleva and Lee, 2021)." Then "However, specifying pattern geometry as a program without ... garment-specific ... is tedious" → "Hence, the goal of GarmentCode is ...". References Fig. 3 (architecture overview). Previews types: Edge, EdgeSequence, Component, Panel, Interface; then tools; then serialization. Closes: "Below we describe the elements that comprise our architectural approach in detail."
- Subsections: 3.2 Building blocks (3.2.1 Component, 3.2.2 Panel, 3.2.3 Edges, 3.2.4 Edge sequences) · 3.3 Stitches (3.3.1 Interface, 3.3.2 Stitching rule, 3.3.3 Flattening stitch representation) · 3.4 Serialization · 3.5 Parameterization format · 3.6 Helpers (3.6.1 Typical edge sequences, 3.6.2 Defining curve edges, 3.6.3 Projection operators, 3.6.4 Smart copy, 3.6.5 Panel normal, 3.6.6 Placement support). Then Sec. 4 Application: Garment configurator, 4.1 Example construction process.
- Definition introduction (attribution + definition + why): "Following the work of Korosteleva and Lee (2021), GarmentCode defines a panel as a closed piecewise smooth curve represented as a sequence of directed edges organized in a loop, as well as 6D placement parameters (rotation and translation)."
- Formula motivated-then-stated (3.6.3): motivation "Oftentimes when there is a need to connect two panels together, we wish the interface on one panel to be in stylistic or functional correspondence with the geometry of the other, e.g. when connecting a sleeve panel with a bodice panel." → encapsulation argument → "Both types support the use of curves ... and hence are formulated as optimization problems." → Eq. (1) argmin over t1,t2 of ||(e1(t1) − e2(t2)) − proj_vec||² s.t. 0≤t≤1, followed by "where e1, e2 are the edges of the target corner, ...".
- Design choice justified (edges, 3.2.3): "This set is flexible and representative enough to model a variety of panel geometries, while ensuring smoothness and computational feasibility." Also the local edge coordinate system: "Such relative representation is invariant to edge translation and rotation, and preserves the curvature with uniform scaling, allowing to perform these operations on all types of edges only though vertex manipulation." Honest hedge in 3.6: "the presented algorithms, when needed, were chosen for their simplicity while providing reasonable quality, however, better or more efficient solutions are likely to exist."

## 5. Evaluation design (Sec. 5)
Qualitative only, four demonstrations:
- 5.1 Element parameterization: one sleeve component → many silhouettes (Fig. 6).
- 5.2 Handling complexity: compound skirt component built from existing skirts in "just 50 lines of code".
- 5.3 Body retargeting: SMPL body samples, measurements acquired manually; Fig. 7; fit preserved by semantic parameterization.
- 5.4 Reproducing a real-world pattern: MoodFabrics "Birch dress"; lists discrepancies due to architecture (no inner loops/diamond darts, no fold lines, no multi-layer stitching) vs. design choices.
No metrics, no baselines beyond Tab. 1 feature matrix, no user study, no simulation-success statistic. Validity is asserted, not measured: "Most of the style parameters are defined to depend on body measurements or each other (e.g., collar width is bound between neck width and shoulder size), which additionally enables body retargeting and ensures pattern validity." (Sec. 4)

## 6. Numbers and claims worth citing
- First DSL for garment modeling (Abstract S4).
- Edge types supported: straight, circular arc, quadratic and cubic Bézier (3.2.3).
- Stitch flattening assumption: "each edge participates in no more than one stitch" (3.3.3) — one-to-one stitching limitation.
- Non-matching interface lengths (gathers) handled by representing edge lengths as fractions of total interface length (3.3.3).
- Compound skirt component = 50 lines of code (5.2).
- Component library: skirts (flare, godet, pencil, gather, compound), bodice (fitted/loose), pants, sleeves w/ cuffs, collars (Sec. 4).
- Limitations (Sec. 6): no internal loops/holes, no sewn-on elements (pockets), limited sharp folds/pleats, no multi-layer, explicit vertex coordinates "may be an obstacle for industry adoption"; fabrication vs. simulation patterns differ (merging fragmented panels).
- Serialization to K&L 2021 JSON format compatible with their draping pipeline (3.4).

## 7. Relevance to OUR idea
- Enforcement at generation time: validity comes from the PROGRAM, not from a solver. Seam-length equality is handled procedurally: darts are projected "such that the side with a dart is the same length as the back side" (4.1); gathers are allowed via fraction-based flattening. Symmetry via mirror operator ("Smart copy"). Ease/fit via parameters dependent on body measurements. There is no explicit constraint graph; constraints are hand-coded into each component class.
- Validity/sewability: asserted ("automatic maintenance of a valid sewing pattern"; "produce valid sewing patterns for each instance, which can be passed on to a physics-based simulator or adapted for fabrication", Sec. 6), never measured.
- Editing = changing parameters and re-executing the program; no free-form geometry editing.
- CAD export: JSON flat pattern; acknowledges fabrication vs. simulation discrepancies.
- Supports our gap: "little-to-no computational tools provide support for bridging the gap between high-level construction goals and low-level editing of pattern geometry" (Abstract) and "Pairing programming-based parametric construction with a visual tool for specifying panel and edge geometry could be an interesting avenue for future work." (Sec. 6) — exactly our sketch+constraint direction.
- Threatens novelty: "Working in the space of sewing patterns ensures controllable and fabrication-plausible garment designs at each stage of the construction process." (2.1) — they already claim sewability-by-construction within the DSL's design space; we must argue our novelty is sewability for FREE-FORM/VLM-proposed geometry outside the hand-coded component library, and that constraints become explicit, solvable objects rather than code.

## 8. Reusable sentence skeletons
1. "[Task] is an essential task of [industry] and a core part of [research field]."
2. "However, little-to-no computational tools provide support for bridging the gap between [high-level goal] and [low-level operation], e.g., [ex1], [ex2], or [ex3] that maintains [property]."
3. "We suggest the first [kind of tool] for [domain] – [Name] – that applies principles of [borrowed paradigm] to [domain task] and allows [doing X] in a [adjective], [adjective] manner."
4. "First, [Name] embodies [representation]. Second, [Name] extends [mechanism] to allow [capability]. Third, our method supports [feature], currently missing in [prior works]."
5. "A key advantage of [our system] is the automatic maintenance of [validity property] and the inherent [interchangeability/editability], enabling [benefit] without having to worry about [low-level constraints] or [expert knowledge]."
6. "However, all these methods focus on producing [a single instance]. [Name] offers an alternative perspective on [task], offering [toolkit] for [parametric X]."
7. "Unlike the approaches mentioned above, [Name] embeds [capability] already at the [earlier] stage, which both reduces [manual effort] and allows for [controllable results]."
8. "We “translate” some of the tools of [mature domain] to the [our] domain, e.g., [analogy 1], [analogy 2]. At the same time, we introduce [X], [Y], and [Z], unique to [our domain]."
