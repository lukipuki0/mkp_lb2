"""Render ASOC-MarcoColaborativo-v3.drawio to PNG with the draw.io viewer (same as the other figures).

Run with the isolated environment that already holds Playwright and viewer-static.min.js:
    resultados/diagram-render/carta-gantt/.venv/Scripts/python.exe figuras/marco-colaborativo/render.py
"""
import html
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VIEWER = ROOT / "resultados" / "diagram-render" / "carta-gantt" / "viewer-static.min.js"
SRC = HERE / "page-full.drawio"
# The Playwright in that environment expects a newer Chromium; reuse the one already installed.
CHROMIUM = next((Path.home() / "AppData/Local/ms-playwright").glob("chromium_headless_shell-*/chrome-headless-shell-win64/chrome-headless-shell.exe"), None)
DST = HERE / "ASOC-MarcoColaborativo-v3.png"

# White page background, like the other exported figures.
cfg = {"xml": SRC.read_text(encoding="utf-8").replace('background="#F4F7FB"', 'background="#FFFFFF"'), "toolbar": "", "nav": False, "lightbox": False, "border": 0, "resize": False}
page = HERE / "render.html"
page.write_text(
    '<!doctype html><meta charset="utf-8"><style>body{margin:0;background:#FFFFFF}</style>'
    f'<div id="d" class="mxgraph" data-mxgraph="{html.escape(json.dumps(cfg), quote=True)}"></div>'
    f'<script src="{VIEWER.as_uri()}"></script>',
    encoding="utf-8",
)
with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=str(CHROMIUM) if CHROMIUM else None)
    pg = browser.new_page(viewport={"width": 2400, "height": 1400}, device_scale_factor=2)
    pg.goto(page.as_uri())
    pg.wait_for_selector("#d svg")
    pg.wait_for_timeout(1500)
    pg.locator("#d svg").first.screenshot(path=str(DST))
    browser.close()
page.unlink()
print("rendered", DST)
