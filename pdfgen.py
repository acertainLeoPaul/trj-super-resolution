"""Render PAPER.md to PDF.

No local pandoc/LaTeX is available, so this converts the markdown subset the
paper actually uses (headings, paragraphs, tables, bold/italic/code, lists,
rules) into ReportLab flowables.
"""

import re

import modal

MINUTES = 60

app = modal.App("jacsr-pdf")

pdf_image = modal.Image.debian_slim(python_version="3.12").uv_pip_install("reportlab")


def md_to_flowables(md: str):
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_JUSTIFY
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.platypus import Paragraph, Spacer, Table, TableStyle

    ss = getSampleStyleSheet()
    body = ParagraphStyle(
        "Body",
        parent=ss["BodyText"],
        fontSize=9.5,
        leading=13.5,
        alignment=TA_JUSTIFY,
        spaceAfter=5,
    )
    h1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=16, leading=20, spaceAfter=8)
    h2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=12, leading=16, spaceBefore=10, spaceAfter=5)
    h3 = ParagraphStyle("H3", parent=ss["Heading3"], fontSize=10.5, leading=14, spaceBefore=6, spaceAfter=3)
    cell = ParagraphStyle("Cell", parent=body, fontSize=7.6, leading=9.6, alignment=0, spaceAfter=0)

    def inline(t):
        t = t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
        t = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"<i>\1</i>", t)
        t = re.sub(r"`(.+?)`", r'<font face="Courier">\1</font>', t)
        t = re.sub(r"~~(.+?)~~", r"<strike>\1</strike>", t)
        return t

    flow = []
    lines = md.split("\n")
    i = 0
    while i < len(lines):
        ln = lines[i]

        if ln.startswith("|") and i + 1 < len(lines) and set(lines[i + 1].replace("|", "").strip()) <= set("-: "):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                if not set(lines[i].replace("|", "").strip()) <= set("-: "):
                    rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            ncol = max(len(r) for r in rows)
            data = [[Paragraph(inline(c), cell) for c in (r + [""] * (ncol - len(r)))] for r in rows]
            t = Table(data, repeatRows=1, hAlign="LEFT")
            t.setStyle(
                TableStyle(
                    [
                        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#999999")),
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eaeaea")),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 3),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                        ("TOPPADDING", (0, 0), (-1, -1), 2),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                    ]
                )
            )
            flow += [t, Spacer(1, 8)]
            continue

        if ln.startswith("# "):
            flow.append(Paragraph(inline(ln[2:]), h1))
        elif ln.startswith("## "):
            flow.append(Paragraph(inline(ln[3:]), h2))
        elif ln.startswith("### "):
            flow.append(Paragraph(inline(ln[4:]), h3))
        elif ln.strip() == "---":
            flow.append(Spacer(1, 6))
        elif ln.strip().startswith(("- ", "* ")):
            while i < len(lines) and lines[i].strip().startswith(("- ", "* ")):
                flow.append(Paragraph("&bull; " + inline(lines[i].strip()[2:]), body))
                i += 1
            continue
        elif re.match(r"^\d+\.\s", ln.strip()):
            while i < len(lines) and re.match(r"^\d+\.\s", lines[i].strip()):
                flow.append(Paragraph(inline(lines[i].strip()), body))
                i += 1
            continue
        elif ln.strip():
            buf = [ln.strip()]
            i += 1
            while i < len(lines) and lines[i].strip() and not lines[i].startswith(("#", "|", "-", "*", "---")):
                buf.append(lines[i].strip())
                i += 1
            flow.append(Paragraph(inline(" ".join(buf)), body))
            continue
        i += 1
    return flow


@app.function(image=pdf_image, timeout=10 * MINUTES)
def render(md_text: str, strip_png_b64: str = "", flicker_png_b64: str = "") -> str:
    import base64
    import io

    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import Image, PageBreak, SimpleDocTemplate, Spacer

    flow = md_to_flowables(md_text)

    if strip_png_b64:
        for label, payload, width in [
            ("", strip_png_b64, 470),
            ("", flicker_png_b64, 470),
        ]:
            if not payload:
                continue
            bio = io.BytesIO(base64.b64decode(payload))
            img = Image(bio)
            ratio = img.imageHeight / img.imageWidth
            img.drawWidth = width
            img.drawHeight = width * ratio
            flow += [PageBreak(), img, Spacer(1, 8)]

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=48,
        rightMargin=48,
        topMargin=48,
        bottomMargin=44,
        title="Temporal Radioactive Jacobian Regularization",
    )
    doc.build(flow)
    return base64.b64encode(buf.getvalue()).decode()


@app.local_entrypoint()
def build():
    import base64
    import pathlib

    here = pathlib.Path(".")
    md = (here / "PAPER.md").read_text(encoding="utf-8")
    strip = base64.b64encode((here / "artifacts" / "sr_strip.png").read_bytes()).decode()
    flick = base64.b64encode((here / "artifacts" / "sr_flicker.png").read_bytes()).decode()
    out = render.remote(md_text=md, strip_png_b64=strip, flicker_png_b64=flick)
    dest = here / "Temporal-Radioactive-Jacobian.pdf"
    dest.write_bytes(base64.b64decode(out))
    print("wrote", dest.resolve(), dest.stat().st_size, "bytes")
