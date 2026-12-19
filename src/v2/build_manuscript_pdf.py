"""Render report/v2_manuscript.md to report/v2_manuscript.pdf with pandoc and headless Chrome/Edge.

Relative evidence links are rewritten to the shared GitHub branch so they still resolve from the PDF.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

REPO = "https://github.com/ChiJiun/taipei-mrt-crowd-forecast/blob/main/"
BROWSERS = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            "google-chrome", "chromium", "msedge"]

CSS = """
@page { size: A4; margin: 22mm 20mm 22mm 20mm;
  @bottom-center { content: counter(page); } }
html { font-size: 10.5pt; }
body { font-family: "Noto Serif TC", "PMingLiU", "MingLiU", serif; line-height: 1.75; color: #111;
  text-align: justify; max-width: none; margin: 0; padding: 0; }
h1, h2, h3, h4, header .subtitle, header .date, table, figcaption { font-family: "Noto Sans TC", "Microsoft JhengHei", sans-serif; }
header { text-align: center; margin-bottom: 1.6em; }
h1.title { font-size: 19pt; margin: 0 0 .3em; line-height: 1.4; }
header .subtitle { font-size: 11pt; color: #444; margin: 0; }
header .author { font-family: "Noto Sans TC", "Microsoft JhengHei", sans-serif; font-size: 10.5pt; margin: .4em 0 0; }
header .date { font-size: 10pt; color: #666; margin-top: .3em; }
h2 { font-size: 13.5pt; margin: 1.5em 0 .5em; border-bottom: 1px solid #bbb; padding-bottom: .15em;
  page-break-after: avoid; }
h3 { font-size: 11.5pt; margin: 1.2em 0 .4em; page-break-after: avoid; }
h4 { font-size: 10.5pt; margin: 1em 0 .3em; page-break-after: avoid; }
figure { margin: 1em auto; text-align: center; page-break-inside: avoid; }
figure img { width: 100%; max-width: 15.5cm; }
figcaption, table caption { font-size: 9pt; color: #333; line-height: 1.5; text-align: center; }
figcaption { margin-top: .3em; }
table caption { caption-side: top; margin-bottom: .3em; font-family: "Noto Sans TC", "Microsoft JhengHei", sans-serif; }
p { margin: .45em 0; }
a { color: #1a4f8b; text-decoration: none; }
table { border-collapse: collapse; margin: .8em auto; font-size: 8.6pt; line-height: 1.4;
  page-break-inside: avoid; }
th, td { padding: 2.5px 6px; border-bottom: 1px solid #ddd; }
thead th { border-top: 1.5px solid #333; border-bottom: 1px solid #333; background: #f4f4f4; }
tbody tr:last-child td { border-bottom: 1.5px solid #333; }
code { font-family: Consolas, monospace; font-size: .9em; background: #f3f3f3; padding: 0 2px; }
#abstract-box { border: 1px solid #ccc; background: #fafafa; padding: .6em 1em; }
section.refs p, .refs p { text-align: left; padding-left: 2.2em; text-indent: -2.2em; font-size: 9.2pt;
  margin: .25em 0; }
math { font-size: 1.05em; }
"""


def find_browser() -> str:
    for candidate in BROWSERS:
        if Path(candidate).exists() or shutil.which(candidate):
            return candidate
    raise SystemExit("Chrome or Edge is required to print the PDF")


def prepare_markdown(text: str) -> str:
    text = re.sub(r"\]\(\.\./([^)]+)\)", lambda m: f"]({REPO}{m.group(1)})", text)
    text = re.sub(r"\]\((final_report\.md)\)", lambda m: f"]({REPO}report/{m.group(1)})", text)
    title, rest = text.split("\n", 1)
    author = ""
    match = re.match(r"\s*作者：(.+)\n", rest)
    if match:
        author = f"author: \"{match.group(1).strip()}\"\n"
        rest = rest[match.end():]
    meta = ("---\n"
            f"title: \"{title.lstrip('# ').strip()}\"\n" + author +
            "subtitle: \"資料科學導論 期末專題報告\"\n"
            "date: \"2026 年 12 月\"\n"
            "lang: zh-Hant\n"
            "---\n")
    # Reference list paragraphs get a hanging indent.
    head, refs = rest.split("## 參考文獻 References", 1)
    refs, tail = refs.split("\n## ", 1)
    return meta + head + "## 參考文獻 References\n\n::: refs\n" + refs.strip() + "\n:::\n\n## " + tail


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.root.resolve()
    source = root / "report/v2_manuscript.md"
    target = root / "report/v2_manuscript.pdf"
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        figures = (root / "report" / "figures").as_uri() + "/"
        text = prepare_markdown(source.read_text(encoding="utf-8")).replace("](figures/", f"]({figures}")
        (work / "paper.md").write_text(text, encoding="utf-8")
        (work / "paper.css").write_text(CSS, encoding="utf-8")
        subprocess.run(["pandoc", "paper.md", "-f", "markdown+tex_math_dollars+pipe_tables+fenced_divs",
                        "-t", "html5", "--standalone", "--mathml", "--css", "paper.css",
                        "--metadata", "pagetitle=v2 manuscript", "-o", "paper.html"], cwd=work, check=True)
        subprocess.run([find_browser(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={target}", (work / "paper.html").as_uri()], check=True,
                       capture_output=True)
    print(target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
