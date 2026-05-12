"""Convert the results_report.md to PDF via Markdown -> HTML -> WeasyPrint."""

import base64
import re
from pathlib import Path

import markdown
from weasyprint import HTML

REPORT_DIR = Path("data/scratchpad/convergence_locality_analysis")
MD_FILE = REPORT_DIR / "results_report.md"
PDF_FILE = REPORT_DIR / "results_report.pdf"


def embed_images(html: str, base_dir: Path) -> str:
    """Replace <img src="local_file"> with base64-encoded data URIs."""

    def replace_img(match):
        src = match.group(1)
        img_path = base_dir / src
        if img_path.exists():
            suffix = img_path.suffix.lstrip(".")
            mime = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg",
                    "svg": "image/svg+xml", "pdf": "application/pdf"}.get(suffix, "image/png")
            b64 = base64.b64encode(img_path.read_bytes()).decode()
            return f'src="data:{mime};base64,{b64}"'
        return match.group(0)

    return re.sub(r'src="([^"]+)"', replace_img, html)


def main():
    md_text = MD_FILE.read_text()

    # Convert Markdown to HTML
    html_body = markdown.markdown(
        md_text,
        extensions=["tables", "fenced_code", "codehilite"],
    )

    # Embed local images as base64
    html_body = embed_images(html_body, REPORT_DIR)

    # Wrap in full HTML with styling
    html_full = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
@page {{
    size: A4;
    margin: 2cm 2.5cm;
}}
body {{
    font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
    font-size: 11pt;
    line-height: 1.5;
    color: #222;
    max-width: 100%;
}}
h1 {{
    font-size: 20pt;
    border-bottom: 2px solid #333;
    padding-bottom: 6px;
    margin-top: 0;
}}
h2 {{
    font-size: 15pt;
    color: #333;
    border-bottom: 1px solid #ccc;
    padding-bottom: 4px;
    margin-top: 28px;
    page-break-after: avoid;
}}
h3 {{
    font-size: 12pt;
    color: #444;
    margin-top: 18px;
    page-break-after: avoid;
}}
table {{
    border-collapse: collapse;
    width: 100%;
    margin: 12px 0;
    font-size: 10pt;
    page-break-inside: avoid;
}}
th, td {{
    border: 1px solid #ccc;
    padding: 5px 8px;
    text-align: center;
}}
th {{
    background-color: #f5f5f5;
    font-weight: 600;
}}
td:first-child, th:first-child {{
    text-align: left;
}}
img {{
    max-width: 100%;
    height: auto;
    display: block;
    margin: 12px auto;
    page-break-inside: avoid;
}}
hr {{
    border: none;
    border-top: 1px solid #ddd;
    margin: 20px 0;
}}
p {{
    margin: 8px 0;
}}
strong {{
    color: #111;
}}
ol, ul {{
    margin: 8px 0;
    padding-left: 24px;
}}
li {{
    margin: 4px 0;
}}
code {{
    font-family: "Menlo", "Consolas", monospace;
    font-size: 9.5pt;
    background-color: #f4f4f4;
    padding: 1px 4px;
    border-radius: 3px;
}}
</style>
</head>
<body>
{html_body}
</body>
</html>"""

    # Generate PDF
    HTML(string=html_full).write_pdf(str(PDF_FILE))
    print(f"PDF written to: {PDF_FILE}")
    print(f"Size: {PDF_FILE.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
