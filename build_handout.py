#!/usr/bin/env python3
"""Render a markdown file to PDF for the capstone demo.

Usage:
    python build_handout.py                       # results_handout.md -> results_handout.pdf
    python build_handout.py README.md             # README.md -> README.pdf
    python build_handout.py path/to/foo.md        # foo.md -> foo.pdf (alongside the source)
"""
import base64
import re
import subprocess
import sys
from pathlib import Path

import fitz

HERE = Path(__file__).parent
MD = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results_handout.md"
if not MD.is_absolute():
    MD = (HERE / MD).resolve()
PDF = MD.with_suffix(".pdf")
TITLE = MD.stem.replace("_", " ").replace("-", " ").title()

html = subprocess.run(
    ["pandoc", str(MD), "-f", "markdown", "-t", "html5", "--standalone",
     "--metadata", f"title={TITLE}"],
    capture_output=True, text=True, check=True,
).stdout


def embed(match):
    tag = match.group(0)
    m = re.search(r'src="([^"]+)"', tag)
    if not m:
        return tag
    path = (HERE / m.group(1)).resolve()
    if not path.exists():
        return tag
    mime = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg"}.get(
        path.suffix.lower().lstrip("."), "image/png"
    )
    b64 = base64.b64encode(path.read_bytes()).decode()
    return tag.replace(m.group(1), f"data:{mime};base64,{b64}")


html = re.sub(r"<img[^>]+>", embed, html)

css = """
<style>
  body { font-family: Helvetica, Arial, sans-serif; font-size: 10.5px; line-height: 1.35;
         max-width: 720px; margin: 0 auto; padding: 10px; }
  p { margin: 6px 0; }
  ul, ol { margin: 6px 0; padding-left: 20px; }
  li { margin: 2px 0; }
  h1 { font-size: 17px; border-bottom: 2px solid #333; padding-bottom: 4px; margin: 10px 0 8px; }
  h2 { font-size: 13.5px; border-bottom: 1px solid #999; padding-bottom: 2px; margin-top: 14px; margin-bottom: 6px; }
  h3 { font-size: 11.5px; margin-top: 10px; margin-bottom: 4px; }
  table { border-collapse: collapse; width: 100%; margin: 6px 0; font-size: 9.5px; }
  th, td { border: 1px solid #ccc; padding: 3px 6px; text-align: left; }
  th { background: #f0f0f0; font-weight: bold; }
  tr:nth-child(even) { background: #fafafa; }
  img { max-width: 100%; height: auto; margin: 6px 0; }
  code { background: #f5f5f5; padding: 1px 4px; border-radius: 3px; font-size: 9.5px; }
  hr { border: none; border-top: 1px solid #ddd; margin: 10px 0; }
  strong { font-weight: 600; }
</style>
"""
html = html.replace("</head>", css + "</head>")

story = fitz.Story(html)
writer = fitz.DocumentWriter(str(PDF))
mediabox = fitz.paper_rect("letter")
content_rect = mediabox + (54, 54, -54, -54)
while True:
    device = writer.begin_page(mediabox)
    more, _ = story.place(content_rect)
    story.draw(device)
    writer.end_page()
    if not more:
        break
writer.close()
print(f"PDF saved: {PDF} ({PDF.stat().st_size / 1024:.0f} KB)")
