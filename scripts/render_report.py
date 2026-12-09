"""Render a Markdown report to a self-contained HTML file (figures inlined) and a PDF.

Usage: python scripts/render_report.py MitoGuard_GPU_Report.md [--out-dir reports]
Needs ``markdown-it-py`` (CommonMark, as rendered on GitHub); the PDF step needs Google Chrome
or Chromium on PATH.
"""

from __future__ import annotations

import argparse
import base64
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

CSS = """
:root { --ink: #1d1d1f; --muted: #5f6368; --rule: #d9dce1; --head: #f4f6f8; --accent: #257de0; }
html { font-size: 15px; }
body { font-family: "Inter", "Segoe UI", "Helvetica Neue", Arial, sans-serif; color: var(--ink);
       line-height: 1.55; max-width: 980px; margin: 2.5rem auto; padding: 0 1.5rem; }
h1 { font-size: 1.9rem; margin-bottom: .4rem; }
h2 { font-size: 1.35rem; margin-top: 2.2rem; padding-bottom: .25rem; border-bottom: 2px solid var(--rule); }
h3 { font-size: 1.1rem; margin-top: 1.6rem; }
p, li { font-variant-numeric: tabular-nums; }
code { font-family: "JetBrains Mono", "SFMono-Regular", Consolas, monospace; font-size: .86em;
       background: #f1f3f5; padding: .05em .3em; border-radius: 3px; }
pre { background: #f6f8fa; border: 1px solid var(--rule); border-radius: 6px; padding: .8rem 1rem; overflow-x: auto; }
pre code { background: none; padding: 0; }
table { border-collapse: collapse; width: 100%; margin: .9rem 0 1.2rem; font-size: .88rem;
        font-variant-numeric: tabular-nums; }
th, td { border: 1px solid var(--rule); padding: .35rem .55rem; vertical-align: top; }
th { background: var(--head); text-align: left; font-weight: 600; }
td[style*="right"], th[style*="right"] { white-space: nowrap; }
img { max-width: 100%; height: auto; display: block; margin: 1rem auto; }
hr { border: 0; border-top: 1px solid var(--rule); margin: 1.5rem 0; }
a { color: var(--accent); text-decoration: none; }
@media print {
  @page { size: A4; margin: 16mm 14mm; }
  html { font-size: 10.5pt; }
  body { max-width: none; margin: 0; padding: 0; }
  h2 { break-after: avoid; }
  h3 { break-after: avoid; }
  table, img, pre { break-inside: avoid; }
}
"""


def inline_images(html: str, base: Path) -> str:
    def repl(m: re.Match) -> str:
        src = m.group(2)
        path = (base / src).resolve()
        if src.startswith(("http:", "https:", "data:")) or not path.exists():
            return m.group(0)
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        data = base64.b64encode(path.read_bytes()).decode()
        return f'{m.group(1)}data:{mime};base64,{data}{m.group(3)}'

    return re.sub(r'(<img[^>]*src=")([^"]+)(")', repl, html)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("markdown_file", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()
    from markdown_it import MarkdownIt

    src = args.markdown_file.resolve()
    text = src.read_text(encoding="utf-8")
    title = next((ln[2:].strip() for ln in text.splitlines() if ln.startswith("# ")), src.stem)
    body = MarkdownIt("commonmark").enable(["table", "strikethrough"]).render(text)
    body = inline_images(body, src.parent)
    html = (f'<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">'
            f"<title>{title}</title><style>{CSS}</style></head><body>{body}</body></html>\n")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_html = args.out_dir / f"{src.stem}.html"
    out_html.write_text(html, encoding="utf-8")
    print(f"wrote {out_html}")
    chrome = next((shutil.which(c) for c in ("google-chrome", "chromium", "chromium-browser") if shutil.which(c)), None)
    if not chrome:
        print("Chrome/Chromium not found; skipped PDF")
        return 0
    out_pdf = args.out_dir / f"{src.stem}.pdf"
    with tempfile.TemporaryDirectory() as profile:
        subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--user-data-dir={profile}", f"--print-to-pdf={out_pdf.resolve()}",
                        out_html.resolve().as_uri()], check=True, capture_output=True, timeout=180)
    print(f"wrote {out_pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
