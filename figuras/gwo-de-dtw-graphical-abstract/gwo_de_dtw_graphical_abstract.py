"""Graphical abstract for the GWO-DE / DTW Biomimetics manuscript.

One scene of vector primitives is emitted twice: as editable draw.io XML through
the skill generator `D`, and as a PNG drawn with Matplotlib from the same
coordinates, because no draw.io renderer is available locally. Curves are
schematic shapes, not data from any run.

Usage: python gwo_de_dtw_graphical_abstract.py [OUT_DIR] [--scale S]
"""
import argparse
import html
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
SCRIPTS = Path(__file__).resolve().parents[2] / "skills" / "figuras-academicas" / "scripts"
sys.path.insert(0, str(SCRIPTS))
from dgen import FONT as DGEN_FONT, D  # noqa: E402

NAME = "gwo-de-dtw-graphical-abstract"
W, H = 1100, 560
FONT = "Arial"

INK, MUTED, LINE = "#1B2A41", "#56657E", "#3D4F6B"
CARD, CARD_LINE, TRACK = "#F6F8FB", "#CBD5E3", "#E2E7EF"
GWO, GWO_T = "#2F6DB5", "#E4EEF9"
DE, DE_T = "#16846B", "#E1F3EE"
CTRL, CTRL_T = "#D46A13", "#FCEBD9"
PROG, PLAT = "#16846B", "#7A8597"


class Scene:
    """Ordered vector primitives; vertices draw first, then edges (draw.io order)."""

    def __init__(self):
        self.vertices, self.edges = [], []

    def rect(self, x, y, w, h, fill="none", stroke="none", sw=1.0, r=0, dashed=False, ellipse=False):
        self.vertices.append(dict(kind="rect", geo=(x, y, w, h), fill=fill, stroke=stroke, sw=sw, r=r,
                                  dashed=dashed, ellipse=ellipse))

    def dot(self, cx, cy, d, fill, stroke="none", sw=1.0):
        self.rect(cx - d / 2, cy - d / 2, d, d, fill, stroke, sw, ellipse=True)

    def text(self, x, y, w, h, lines, size=12, color=INK, bold=False, align="left", valign="middle"):
        lines = [lines] if isinstance(lines, str) else list(lines)
        self.vertices.append(dict(kind="text", geo=(x, y, w, h), lines=lines, size=size, color=color,
                                  bold=bold, align=align, valign=valign))

    def line(self, pts, color=LINE, sw=2.0, arrow=False, dashed=False):
        self.edges.append(dict(pts=[tuple(p) for p in pts], color=color, sw=sw, arrow=arrow, dashed=dashed))


# --------------------------------------------------------------------------- scene

def badge(s, x, y, n, color):
    s.dot(x + 11, y + 11, 22, color)
    s.text(x, y, 22, 22, str(n), size=12, color="#FFFFFF", bold=True, align="center")


def stage(s, x, y, w, h, n, title, color, size=14):
    s.rect(x, y, w, h, CARD, CARD_LINE, 1.2, r=12)
    badge(s, x + 12, y + 12, n, color)
    s.text(x + 42, y + 10, w - 50, 26, title, size=size, bold=True)


def build():
    s = Scene()
    s.rect(0, 0, W, H, "#FFFFFF")  # white canvas, also visible inside draw.io

    s.text(20, 10, 1060, 30, "Best-so-far fitness history as feedback for hybrid GWO–DE parameter control",
           size=19, bold=True)

    top, sh = 78, 212           # stage cards
    bot = top + sh
    lane = 332                  # feedback route

    # Controller container around stages 2-4.
    cx0, cx1 = 298, 1084
    s.rect(cx0, 50, cx1 - cx0, bot + 12 - 50, "none", CTRL, 1.4, r=16, dashed=True)
    s.text(cx0 + 16, 54, 300, 20, "TRAINING-FREE CONTROLLER", size=11, color=CTRL, bold=True)

    # 1 - shared population, GWO and DE compete for each individual.
    x1, w1 = 20, 256
    stage(s, x1, top, w1, sh, 1, "Shared population", INK)
    ty = top + 50
    s.rect(x1 + 14, ty, w1 - 28, 40, "#FFFFFF", CARD_LINE, 1.0, r=20)
    cy = ty + 20
    xs = [x1 + 32 + 24 * k for k in range(9)]
    hi = 4
    for k, xc in enumerate(xs):
        if k != hi:
            s.dot(xc, cy, 15, "#B9C5D6")
    s.dot(xs[hi], cy, 24, INK, "#FFFFFF", 2.0)
    s.text(xs[hi] - 12, cy - 12, 24, 24, "i", size=13, color="#FFFFFF", bold=True, align="center")

    chip_y, chip_h, chip_w = bot - 54, 40, 100
    gx, dx = x1 + 18, x1 + w1 - 18 - chip_w
    s.rect(gx, chip_y, chip_w, chip_h, GWO_T, GWO, 1.6, r=8)
    s.text(gx, chip_y + 3, chip_w, 18, "GWO", size=13, color=GWO, bold=True, align="center")
    s.text(gx, chip_y + 20, chip_w, 16, "leaders α β δ", size=11.5, color=MUTED, align="center")
    s.rect(dx, chip_y, chip_w, chip_h, DE_T, DE, 1.6, r=8)
    s.text(dx, chip_y + 3, chip_w, 18, "DE", size=13, color=DE, bold=True, align="center")
    s.text(dx, chip_y + 20, chip_w, 16, "rand/1/bin", size=11.5, color=MUTED, align="center")
    s.text(xs[hi] - 44, chip_y - 36, 88, 30, ["compete for", "individual i"], size=11.5, color=MUTED,
           align="center")
    s.line([(gx + chip_w / 2, chip_y), (xs[hi] - 8, cy + 14)], GWO, 2.0, arrow=True)
    s.line([(dx + chip_w / 2, chip_y), (xs[hi] + 8, cy + 14)], DE, 2.0, arrow=True)

    # 2 - best-so-far curve and its recent window.
    x2, w2 = 310, 212
    stage(s, x2, top, w2, sh, 2, "Best-so-far trajectory", INK)
    ox, oy = x2 + 18, bot - 30
    s.text(x2 + 26, top + 44, 150, 16, "fitness", size=11.5, color=MUTED)
    s.text(x2 + w2 - 116, oy + 4, 100, 16, "generation", size=11.5, color=MUTED, align="right")
    wx0, wx1 = x2 + 104, x2 + w2 - 14
    s.rect(wx0, top + 56, wx1 - wx0, oy - 4 - (top + 56), CTRL_T, CTRL, 1.2, r=6, dashed=True)
    s.text(wx0, top + 58, wx1 - wx0, 16, "recent window", size=11.5, color=CTRL, bold=True, align="center")
    s.line([(ox, oy), (x2 + w2 - 10, oy)], LINE, 1.4, arrow=True)
    s.line([(ox, oy), (ox, top + 46)], LINE, 1.4, arrow=True)
    steps = [(0, 0), (14, 0), (14, 26), (28, 26), (28, 46), (44, 46), (44, 62), (64, 62), (64, 74), (90, 74),
             (90, 82), (120, 82), (120, 86), (150, 86), (150, 88), (176, 88)]
    s.line([(ox + 4 + a, oy - 12 - b) for a, b in steps], INK, 2.4)

    # 3 - DTW/DDTW distances to progress and plateau references.
    x3, w3 = 556, 270
    stage(s, x3, top, w3, sh, 3, "DTW / DDTW distances", INK)
    px0, px1 = x3 + 14, x3 + 178

    def panel(y0, ref_pts, curve_y, label, color, warp):
        s.rect(px0, y0, px1 - px0, 70, "#FFFFFF", CARD_LINE, 1.0, r=8)
        n = len(warp)
        xsp = [px0 + 14 + k * (px1 - px0 - 28) / (n - 1) for k in range(n)]
        curve = [(xq, curve_y(k / (n - 1))) for k, xq in enumerate(xsp)]
        ref = [(xq, ref_pts(k / (n - 1))) for k, xq in enumerate(xsp)]
        for k, j in enumerate(warp):  # schematic elastic alignment links
            s.line([curve[k], ref[j]], "#A3AFC2", 1.0)
        s.line(ref, color, 2.2, dashed=True)
        s.line(curve, CTRL, 2.6)
        s.text(px1 + 10, y0 + 8, x3 + w3 - px1 - 18, 54, label, size=11.5, color=color, bold=True)

    p1, p2 = top + 46, top + 128
    panel(p1, lambda t: p1 + 62 - 32 * t, lambda t: p1 + 20 - 7 * t ** 0.5, ["Progress", "reference"], PROG,
          [0, 0, 1, 3, 4, 6, 7, 8, 8])
    panel(p2, lambda t: p2 + 28, lambda t: p2 + 46 - 8 * t ** 0.5, ["Plateau", "reference"], PLAT,
          list(range(9)))

    # 4 - joint parameter profile.
    x4, w4 = 860, 212
    stage(s, x4, top, w4, sh, 4, "Joint parameter profile", INK, size=13)
    tx0, tx1 = x4 + 86, x4 + w4 - 16
    s.text(tx0, top + 46, 60, 16, "exploit", size=11.5, color=MUTED)
    s.text(tx1 - 60, top + 46, 60, 16, "explore", size=11.5, color=MUTED, align="right")
    pos = tx0 + 0.7 * (tx1 - tx0)
    rows = [("a", "GWO", GWO), ("F", "DE", DE), ("CR", "DE", DE)]
    ys = [top + 82 + 34 * k for k in range(3)]
    s.line([(pos, ys[0] - 12), (pos, ys[-1] + 12)], CTRL, 1.2, dashed=True)
    for (sym, op, col), yr in zip(rows, ys):
        s.text(x4 + 14, yr - 10, 30, 20, sym, size=14, color=col, bold=True)
        s.text(x4 + 46, yr - 9, 36, 18, op, size=11, color=MUTED)
        s.rect(tx0, yr - 3, tx1 - tx0, 6, TRACK, "none", r=3)
        s.rect(tx0, yr - 3, pos - tx0, 6, CTRL_T, CTRL, 0.8, r=3)
        s.dot(pos, yr, 14, CTRL, "#FFFFFF", 1.6)
    s.text(x4 + 10, bot - 40, w4 - 20, 30, ["binary switch or", "continuous interpolation"], size=11.5,
           color=MUTED, align="center")

    # Forward arrows between stages.
    my = top + sh / 2
    for a, b in ((x1 + w1, x2), (x2 + w2, x3), (x3 + w3, x4)):
        s.line([(a + 3, my), (b - 2, my)], LINE, 2.6, arrow=True)

    # Feedback from the profile back to both operators of the shared population.
    fx = x4 + w4 / 2
    for tx in (gx + chip_w / 2, dx + chip_w / 2):
        s.line([(fx, bot), (fx, lane), (tx, lane), (tx, chip_y + chip_h)], CTRL, 3.2, arrow=True)
    s.text(320, lane + 6, 520, 18, "feedback: a → GWO,  F and CR → DE  for the next generations",
           size=12.5, color=CTRL, bold=True, align="center")

    # Lower strip: two empirical callouts.
    sy, shh = 378, 156

    def callout(x, w, big, big_col, under, title, bullets):
        s.rect(x, sy, w, shh, "#FFFFFF", CARD_LINE, 1.2, r=12)
        s.rect(x + 12, sy + 22, 5, shh - 44, big_col, "none", r=2.5)
        s.text(x + 22, sy + 30, 128, 52, big, size=40, color=big_col, bold=True, align="center")
        s.text(x + 22, sy + 88, 128, 36, under, size=11.5, color=MUTED, align="center", valign="top")
        tx = x + 164
        s.text(tx, sy + 16, w - 176, 22, title, size=14.5, bold=True)
        by = sy + 50
        for col, lines in bullets:
            hh = 18 * len(lines)
            s.dot(tx + 6, by + 9, 9, col)
            s.text(tx + 18, by, w - 196, hh, lines, size=12.5, color=INK)
            by += hh + 14

    callout(20, 522, "27", GWO, ["binary MKP", "instances · DDTW"], "Multidimensional knapsack (MKP)",
            [(DE, ["Binary-Complex outperformed fixed exploration", "in the adjusted global comparison"]),
             (PLAT, ["No advantage established over", "fixed exploitation"])])
    callout(558, 522, "31/31", DE, ["seeds"], "Synthetic green-hydrogen microgrid",
            [(DE, ["All four adaptive policies matched the", "fixed-exploration cost in every seed"]),
             (PLAT, ["DTW and DDTW gave identical", "final objectives"])])
    return s


# --------------------------------------------------------------------------- draw.io

def to_drawio(s, out_path):
    d = D(NAME, "GWO-DE DTW graphical abstract")
    d.P("base")
    font = f"fontFamily={FONT};"
    for v in s.vertices:
        x, y, w, h = v["geo"]
        if v["kind"] == "rect":
            dash = "dashed=1;dashPattern=6 4;" if v["dashed"] else ""
            shape = "ellipse;" if v["ellipse"] else (
                f"rounded=1;arcSize={2 * v['r']};absoluteArcSize=1;" if v["r"] else "rounded=0;")
            st = (f"{shape}html=1;whiteSpace=wrap;fillColor={v['fill']};strokeColor={v['stroke']};"
                  f"strokeWidth={v['sw']};{dash}")
            d.vertex(x, y, w, h, "", st)
        else:
            value = "<br>".join(html.escape(t) for t in v["lines"])
            st = (f"text;html=1;whiteSpace=nowrap;{font}fontSize={v['size']};fontColor={v['color']};"
                  f"align={v['align']};verticalAlign={v['valign']};spacing=0;fontStyle={1 if v['bold'] else 0};"
                  "strokeColor=none;fillColor=none;")
            d.vertex(x, y, w, h, value, st)
    pin = "rounded=0;fillColor=none;strokeColor=none;html=1;"
    for e in s.edges:
        (ax, ay), (bx, by) = e["pts"][0], e["pts"][-1]
        src = d.vertex(ax - 1, ay - 1, 2, 2, "", pin)
        tgt = d.vertex(bx - 1, by - 1, 2, 2, "", pin)
        d.edge(src, tgt, color=e["color"], sw=e["sw"], arrow=e["arrow"], dashed=e["dashed"], straight=True,
               pts=e["pts"][1:-1] or None)
    with tempfile.TemporaryDirectory() as tmp:
        d.save(tmp)
        xml = (Path(tmp) / f"{NAME}.drawio").read_text(encoding="utf-8")
    # Generator defaults: white page instead of its tinted one, local font instead of a web-font source.
    xml = xml.replace('background="#F4F7FB"', 'background="#FFFFFF"')
    xml = xml.replace(html.escape(DGEN_FONT, quote=True), f"fontFamily={FONT};")
    out_path.write_text(xml, encoding="utf-8")


# --------------------------------------------------------------------------- PNG

def to_png(s, out_path, scale):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse, FancyBboxPatch, PathPatch, Polygon, Rectangle
    from matplotlib.path import Path as MPath

    pt = 0.72  # one scene unit is 1/100 inch
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100 * scale)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    z = 1
    for v in s.vertices:
        x, y, w, h = v["geo"]
        z += 1
        if v["kind"] == "rect":
            kw = dict(facecolor=v["fill"], edgecolor=v["stroke"], linewidth=v["sw"] * pt, zorder=z,
                      linestyle=(0, (4, 3)) if v["dashed"] else "solid")
            if v["stroke"] == "none":
                kw["linewidth"] = 0
            if v["ellipse"]:
                p = Ellipse((x + w / 2, y + h / 2), w, h, **kw)
            elif v["r"]:
                p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={min(v['r'], w / 2, h / 2)}",
                                   **kw)
            else:
                p = Rectangle((x, y), w, h, **kw)
            ax.add_patch(p)
        else:
            hx = {"left": x, "center": x + w / 2, "right": x + w}[v["align"]]
            top = v["valign"] == "top"
            ax.text(hx, y if top else y + h / 2, "\n".join(v["lines"]), fontsize=v["size"] * pt,
                    color=v["color"], fontfamily=FONT, fontweight="bold" if v["bold"] else "normal",
                    ha=v["align"], va="top" if top else "center", linespacing=1.25, zorder=z)
    for e in s.edges:
        z += 1
        pts = list(e["pts"])
        lw = e["sw"] * pt
        if e["arrow"]:
            (ax_, ay_), (bx, by) = pts[-2], pts[-1]
            seg = ((bx - ax_) ** 2 + (by - ay_) ** 2) ** 0.5
            hl = max(9.0, 3.4 * e["sw"])
            ux, uy = (bx - ax_) / seg, (by - ay_) / seg
            base = (bx - ux * hl, by - uy * hl)
            hw = hl * 0.45
            ax.add_patch(Polygon([(bx, by), (base[0] - uy * hw, base[1] + ux * hw),
                                  (base[0] + uy * hw, base[1] - ux * hw)], closed=True,
                                 facecolor=e["color"], edgecolor=e["color"], linewidth=0.5, zorder=z + 0.5))
            pts[-1] = (bx - ux * hl * 0.6, by - uy * hl * 0.6)
        verts, codes = [pts[0]], [MPath.MOVETO]
        for k in range(1, len(pts) - 1):  # rounded corners, as draw.io rounded=1
            (px, py), (qx, qy), (rx, ry) = pts[k - 1], pts[k], pts[k + 1]
            l1 = ((qx - px) ** 2 + (qy - py) ** 2) ** 0.5
            l2 = ((rx - qx) ** 2 + (ry - qy) ** 2) ** 0.5
            r = min(10.0, l1 / 2, l2 / 2)
            a = (qx - (qx - px) / l1 * r, qy - (qy - py) / l1 * r)
            b = (qx + (rx - qx) / l2 * r, qy + (ry - qy) / l2 * r)
            verts += [a, (qx, qy), b]
            codes += [MPath.LINETO, MPath.CURVE3, MPath.CURVE3]
        verts.append(pts[-1])
        codes.append(MPath.LINETO)
        ax.add_patch(PathPatch(MPath(verts, codes), facecolor="none", edgecolor=e["color"], linewidth=lw,
                               linestyle=(0, (4, 2.5)) if e["dashed"] else "solid", capstyle="butt",
                               joinstyle="round", zorder=z))
    fig.savefig(out_path, dpi=100 * scale, facecolor="#FFFFFF", metadata={"Software": None})
    plt.close(fig)
    from PIL import Image
    with Image.open(out_path) as im:
        rgb = im.convert("RGB")
    rgb.save(out_path, optimize=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--png-only", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    scene = build()
    if not args.png_only:
        to_drawio(scene, out / f"{NAME}.drawio")
    to_png(scene, out / f"{NAME}.png", args.scale)


if __name__ == "__main__":
    main()
