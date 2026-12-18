"""Render slides.html to a PDF and one PNG per slide (1920x1080)."""
import sys, pathlib
from playwright.sync_api import sync_playwright
here = pathlib.Path(__file__).resolve().parent
pdf_out = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else here / "Group10_slides.pdf"
png_dir = here / "png"; png_dir.mkdir(exist_ok=True)
with sync_playwright() as p:
    b = p.chromium.launch(channel="msedge")
    pg = b.new_page(viewport={"width": 1920, "height": 1080})
    pg.goto((here / "slides.html").as_uri()); pg.wait_for_load_state("networkidle")
    pg.evaluate("document.fonts.ready")
    for i, el in enumerate(pg.query_selector_all(".slide"), 1):
        el.screenshot(path=str(png_dir / f"slide{i:02d}.png"))
    pg.emulate_media(media="print")
    pg.pdf(path=str(pdf_out), width="1920px", height="1080px", print_background=True,
           margin={"top": "0", "right": "0", "bottom": "0", "left": "0"})
    b.close()
print("ok", pdf_out)
