# Graphical abstract: GWO–DE parameter control via DTW/DDTW

Graphical abstract in English for the Biomimetics manuscript
`overleaf/gwo_de_dtw_paper/mdpi_gwo_de_dtw.tex`. It is not inserted in the manuscript; upload it separately at submission.

## Files

| File | Content |
| --- | --- |
| `gwo_de_dtw_graphical_abstract.py` | Single source scene. It writes both exports. |
| `gwo-de-dtw-graphical-abstract.drawio` | Editable draw.io diagram, one page, 1100 × 560 units, white background, local Arial font. |
| `gwo-de-dtw-graphical-abstract.png` | Raster export, 2200 × 1120 px (scale 2 of 1100 × 560), RGB, white background. |

Regenerate from the repository root (Python, Matplotlib and Pillow, no network access):

```bash
PYTHONDONTWRITEBYTECODE=1 python figuras/gwo-de-dtw-graphical-abstract/gwo_de_dtw_graphical_abstract.py
# options: [OUT_DIR] [--scale S] [--png-only]
```

## Provenance and rendering

- **Own work.** The figure is our own diagram, built from the manuscript abstract and Section 4, *Proposed Approach* (`sections/04_proposed_approach/proposed_approach.tex`). It does not adapt or reproduce a figure from another publication, and it has no external icons or logos.
- **One scene, two exports.** draw.io is not installed locally, and no browser renderer was used. So the script defines the geometry once (boxes, text, polylines). It emits draw.io XML through the skill generator `D` (`skills/figuras-academicas/scripts/dgen.py`) and draws the same coordinates with Matplotlib for the PNG. Two `D` defaults are overridden in the saved XML: the tinted page background becomes white, and the web-font source becomes local `Arial`.
- **The PNG is not a draw.io export.** Small rendering differences are possible if the `.drawio` file is opened in draw.io, for example arrowhead size, dash pattern or text metrics. Nobody has inspected the file in draw.io yet.
- **Schematic curves.** The best-so-far trajectory, the window, the reference shapes, the alignment links and the slider positions are illustrations. None of them is data from a run or an experiment, and the axes carry no numbers.

## Chart choice

Two families are combined. The top band is a process/feedback flow (left to right, plus an explicit return loop), because the question is how the controller turns the fitness history into operator parameters. The lower strip has two short qualitative callouts: the evidence fits in two sentences per problem, so a chart or table would add no clarity. An alternative is a method-only abstract with the top band alone, if the journal or the authors prefer not to state results in the visual.

## Content traced to the manuscript

| Element | Manuscript basis |
| --- | --- |
| Shared population; GWO and DE compete per individual; the better candidate replaces it | Sec. 4.1 |
| Best-so-far curve → recent window | Abstract; Sec. 4 intro |
| DTW/DDTW distances to progress (ramp) and plateau (constant) references | Abstract; Sec. 4 intro; ramp and constant references in Sec. 3 (DTW formulation) |
| Joint profile *a* (GWO), *F*, *CR* (DE); binary switch or continuous interpolation | Sec. 4.2, 4.4 |
| Feedback to both operators in subsequent generations; training-free | Sec. 4.1; abstract ("training-free controller") |
| MKP: 27 instances, DDTW; Binary-Complex outperformed fixed exploration in the adjusted global comparison; no advantage established over fixed exploitation | Abstract |
| Synthetic green-hydrogen microgrid: all four adaptive policies matched the fixed-exploration LCOE in every seed (31 seeds); DTW and DDTW gave identical final objectives | Abstract |

The figure deliberately leaves out these claims: global superiority, a learned model, any isolated effect of elastic alignment, and DTW/DDTW equivalence outside the HRES2 scenario.

## Suggested caption

The best-so-far fitness history of a hybrid GWO–DE, in which both operators compete for each individual of one shared population, is used as feedback. Its recent window is compared through DTW or DDTW with progress and plateau references, and the distances update the joint parameter profile (*a* for GWO, *F* and *CR* for DE) in the following generations. Curves are schematic. On 27 MKP instances (DDTW), Binary-Complex outperformed fixed exploration in the adjusted comparison, and no advantage over fixed exploitation was established. In one synthetic green-hydrogen microgrid, all four adaptive policies matched the fixed-exploration cost in all 31 seeds.

## Checks performed

- Structural: the XML parses; it has 1 page, 151 vertices and 33 edges, with no dangling edges. The background is `#FFFFFF`, every font is `Arial`, and there are no `http` or web-font references. The text contains no "Graphical Abstract" heading and no logo.
- Raster: 2200 × 1120 RGB, white corners. Two consecutive runs produced byte-identical `.png` and `.drawio` files (SHA-256).
- Text fit: a Matplotlib extent check found 0 of the text boxes overflowing their boxes or the canvas.
- Visual: the PNG was inspected at 2200 × 1120, and a scratch preview at 1100 × 560 (not delivered). Fixes made after inspection: the "recent window" label overflowed and the window was widened; alignment links in panel 3 were too short or hidden and were redrawn; the slider labels were crowded ("CR DE"); small labels were raised to 11–11.5 px; the accent bars in the callouts were inset so they no longer cross the rounded corners; the label under "31/31" was moved up.

## Pending

- Open the `.drawio` file in draw.io and confirm it matches the PNG visually (not done; no draw.io executable).
- The authors should confirm that they want results in the visual, and check the guidelines on the journal site (not consulted here).
- The callouts follow the current abstract. If the abstract changes, update them.
