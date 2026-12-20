"""Generate and render the Gantt from its existing editable source."""
from pathlib import Path
import html
import json
import os
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
WORK = ROOT / 'resultados/diagram-render/carta-gantt'
sys.path.insert(0, str(ROOT / 'SKILLS/diagramas-drawio-onebyte/scripts'))
from dgen import D
from playwright.sync_api import sync_playwright
from PIL import Image


def main():
    source = ET.parse(HERE / 'CartaGantt-dos-semestres-preview.xml')
    d = D('CartaGantt-dos-semestres-preview', 'Carta Gantt')
    d.P('p1', 'Cronograma completo')
    for cell in source.findall('.//mxCell[@vertex="1"]'):
        if cell.attrib['id'] == 'title':
            continue
        geo = cell.find('mxGeometry')
        style = cell.attrib['style']
        # Double the original layout, preserving all relative dates and durations.
        for old, new in [('fontSize=11;', 'fontSize=22;'), ('fontSize=10;', 'fontSize=20;')]:
            style = style.replace(old, new)
        style = style.replace('spacingLeft=6;', 'spacingLeft=12;')
        d.vertex(*(float(geo.attrib[k]) * 2 for k in ('x', 'y', 'width', 'height')),
                 cell.attrib.get('value', ''), style)
    d.save(HERE)
    page_source = HERE / 'page-full.drawio'
    tree = ET.parse(page_source)
    model = tree.find('.//mxGraphModel')
    model.set('pageWidth', '1800')
    model.set('pageHeight', '2400')
    model.set('background', '#FFFFFF')
    tree.write(page_source, encoding='utf-8', xml_declaration=True)
    # Keep the canonical editable and its render identical.
    (HERE / 'CartaGantt-dos-semestres-preview.drawio').write_bytes(page_source.read_bytes())
    cfg = {'xml': page_source.read_text(encoding='utf-8'), 'toolbar': '',
           'nav': False, 'lightbox': False, 'border': 0, 'resize': False}
    render_page = WORK / 'render.html'
    render_page.write_text('<!doctype html><meta charset="utf-8">'
        '<style>body{margin:0;background:white}</style>'
        '<div id="d" class="mxgraph" data-mxgraph="' + html.escape(json.dumps(cfg), quote=True) + '"></div>'
        '<script src="' + (WORK / 'viewer-static.min.js').as_uri() + '"></script>', encoding='utf-8')
    os.environ['PLAYWRIGHT_BROWSERS_PATH'] = str(WORK / 'browsers')
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={'width': 1800, 'height': 1700}, device_scale_factor=2)
        page.goto(render_page.as_uri())
        page.wait_for_selector('#d svg')
        page.locator('#d svg').first.screenshot(path=str(HERE / 'CartaGantt-dos-semestres-preview.png'))
        browser.close()
    with Image.open(HERE / 'CartaGantt-dos-semestres-preview.png') as image:
        image.convert('RGB').save(HERE / 'CartaGantt-dos-semestres-preview.pdf', 'PDF', resolution=192)
        print('Rendered:', image.size)
    print('Editable, PNG and PDF:', HERE)


if __name__ == '__main__':
    main()
