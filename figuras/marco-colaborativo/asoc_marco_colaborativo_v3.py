"""ASOC collaborative framework (Diagrama_flujo.png) without the CEC2022 domain. Labels in English."""
import argparse
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[2] / "SKILLS" / "diagramas-drawio-onebyte" / "scripts"
sys.path.insert(0, str(SCRIPTS))
from dgen import AMBER, AMBER_T, BLUE, D, FONT, GREEN, GREEN_T, INK, NAVY, TINT_B, TINT_C  # noqa: E402

CYAN_S = "#18A9CC"
DECISION = (f"rhombus;whiteSpace=wrap;html=1;fillColor={AMBER_T};strokeColor={AMBER};strokeWidth=3;"
            f"{FONT}fontColor={INK};fontSize=23;fontStyle=1;align=center;verticalAlign=middle;")
START = f"ellipse;html=1;fillColor={GREEN_T};strokeColor={GREEN};strokeWidth=3;"


def generate(out):
    d = D("ASOC-MarcoColaborativo-v3", "Collaborative framework · version 3")
    d.text(40, 20, 420, 40, "PROBLEM DOMAINS", size=24, color=NAVY, bold=True)
    d.text(540, 20, 520, 40, "DTW", size=24, color=NAVY, bold=True)
    d.text(40, 560, 520, 40, "METAHEURISTICS", size=24, color=NAVY, bold=True)
    d.P("base")

    # Problem domains (CEC2022 removed).
    mkp = d.box(40, 90, 380, 110, title="MKP", icons=[("tag:MKP:#1E4FD0", 64, 36)], fill=TINT_B, stroke=BLUE)
    hres = d.box(40, 250, 380, 110, title="HRES2-H2", icons=[("tag:H2:#1E4FD0", 48, 36)], fill=TINT_B, stroke=BLUE)

    # DTW monitor.
    dist = d.box(540, 80, 420, 150, title="D1 = DTW(X, R)<br>D2 = DTW(X, C)<br>Delta = D1 − D2",
                 icons=[("tag:DTW:#0B2252", 64, 36)], fill="#FFFFFF", stroke=BLUE, sw=3)
    thr = d.box(1040, 80, 420, 150, title="Adaptive Thresholds<br>&amp; Patience Filter",
                icons=[("tag:θ:#B26A00", 48, 36)], fill=AMBER_T, stroke=AMBER)
    streak = d.box(1580, 80, 420, 150, title="Patience Streak Counter",
                   icons=[("tag:S:#B26A00", 48, 36)], fill=AMBER_T, stroke=AMBER)
    ramp = d.box(540, 300, 420, 130, title="Ideal Ramp R<br>Constant Plateau C",
                 icons=[("tag:R:#0E6E86", 48, 36)], fill=TINT_C, stroke=CYAN_S)
    window = d.box(1040, 300, 420, 130, title="Sliding Window",
                   icons=[("tag:X:#0E6E86", 48, 36)], fill=TINT_C, stroke=CYAN_S)
    stag = d.vertex(1640, 290, 300, 170, "Stagnation<br>Confirmed?", DECISION)

    # Metaheuristics.
    start = d.vertex(40, 837, 56, 56, "", START)
    domain = d.box(150, 650, 360, 100, title="Problem Domain", icons=[("tag:P:#0B2252", 48, 36)], fill="#FFFFFF", stroke=BLUE)
    pop = d.box(150, 815, 360, 100, title="Population Pool", icons=[("tag:Pop:#1E4FD0", 56, 36)], fill=TINT_B, stroke=BLUE)
    traj = d.box(150, 980, 360, 100, title="Trajectory Pool", icons=[("tag:Tr:#1E4FD0", 48, 36)], fill=TINT_B, stroke=BLUE)
    init = d.box(590, 650, 360, 100, title="Generate Initial Solutions", fill="#FFFFFF", stroke=BLUE)
    first = d.box(590, 900, 360, 100, title="First MH", icons=[("tag:MH:#0B2252", 56, 36)], fill="#FFFFFF", stroke=BLUE)
    evaluate = d.box(1030, 650, 340, 100, title="Evaluate Solutions", icons=[("tag:f:#0B2252", 48, 36)], fill="#FFFFFF", stroke=BLUE, sw=3)
    new = d.box(1030, 900, 340, 100, title="Generate New Solutions", fill="#FFFFFF", stroke=BLUE)
    term = d.vertex(1410, 615, 280, 170, "Termination<br>Criterion", DECISION)
    best = d.box(1880, 650, 260, 100, title="Return Best Solution", fill=GREEN_T, stroke=GREEN, sw=3)
    elite = d.box(1430, 900, 240, 100, title="Inject Elite Solution", fill="#FFFFFF", stroke=BLUE)
    switch = d.box(1700, 900, 180, 100, title="Switch MH", fill=GREEN_T, stroke=GREEN, sw=3)

    # Domains feed the problem definition (dashed, as in the source).
    d.edge(mkp, domain, dashed=True, ex=1, ey=0.5, nx=0.5, ny=0, pts=[(470, 145), (470, 620), (330, 620)])
    d.edge(hres, domain, dashed=True, ex=1, ey=0.5, nx=0.5, ny=0, pts=[(470, 305), (470, 620), (330, 620)])

    # Start branches into the problem domain and the two solver pools.
    for target, cy in ((domain, 700), (pop, 865), (traj, 1030)):
        d.edge(start, target, ex=1, ey=0.5, nx=0, ny=0.5, pts=[(122, 865), (122, cy)])
    d.edge(domain, init, straight=True, ex=1, ey=0.5, nx=0, ny=0.5)
    d.edge(pop, first, ex=1, ey=0.5, nx=0, ny=0.5, pts=[(550, 865), (550, 950)])
    d.edge(traj, first, ex=1, ey=0.5, nx=0, ny=0.5, pts=[(550, 1030), (550, 950)])
    d.edge(first, init, straight=True, ex=0.5, ey=0, nx=0.5, ny=1)
    d.edge(init, evaluate, straight=True, ex=1, ey=0.5, nx=0, ny=0.5)
    d.edge(evaluate, term, straight=True, ex=1, ey=0.5, nx=0, ny=0.5)
    d.edge(term, best, ex=1, ey=0.5, nx=0, ny=0.5)

    # Evaluated fitness and a "No" termination both continue into the sliding window.
    d.edge(evaluate, window, ex=0.5, ey=0, nx=0.5, ny=1, pts=[(1200, 560), (1250, 560)])
    d.edge(term, window, ex=0.5, ey=0, nx=0.5, ny=1, pts=[(1550, 560), (1250, 560)])

    # DTW monitor pipeline.
    d.edge(window, ramp, straight=True, ex=0, ey=0.5, nx=1, ny=0.5)
    d.edge(ramp, dist, straight=True, ex=0.5, ey=0, nx=0.5, ny=1)
    d.edge(dist, thr, straight=True, ex=1, ey=0.5, nx=0, ny=0.5)
    d.edge(thr, streak, straight=True, ex=1, ey=0.5, nx=0, ny=0.5)
    d.edge(streak, stag, straight=True, ex=0.5, ey=1, nx=0.5, ny=0)

    # Stagnation decision.
    d.edge(stag, switch, ex=0.5, ey=1, nx=0.5, ny=0, pts=[(1790, 560)])
    d.edge(stag, new, ex=1, ey=0.5, nx=0.5, ny=1, pts=[(2180, 375), (2180, 1100), (1200, 1100)])

    # Decision labels as text, next to each exit, so crossing edges do not stack them.
    for x, y, word in ((1700, 652, "Yes"), (1562, 572, "No"), (1802, 470, "Yes"), (1950, 330, "No")):
        d.text(x, y, 60, 30, word, size=21, color=INK, bold=True)
    d.edge(switch, elite, straight=True, ex=0, ey=0.5, nx=1, ny=0.5)
    d.edge(elite, new, straight=True, ex=0, ey=0.5, nx=1, ny=0.5)
    d.edge(new, evaluate, straight=True, ex=0.5, ey=0, nx=0.5, ny=1)
    d.save(out)


if __name__ == "__main__":
    if "OUT" in globals():
        generate(OUT)
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("output", nargs="?", default="figuras/marco-colaborativo")
        generate(parser.parse_args().output)
