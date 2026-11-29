"""Render the paper to PDF.

The PDF is the canonical artifact; PAPER.md is its source. No local pandoc or
LaTeX is available, so this converts the markdown subset the paper actually uses
(headings, paragraphs, tables, bold/italic/code, lists, rules) into ReportLab
flowables.

    modal run pdfgen.py::build      # src/PAPER.md -> PAPER.pdf
    modal run pdfgen.py::preview    # first pages as PNG, for layout checks
"""

import re

import modal

MINUTES = 60

app = modal.App("jacsr-pdf")

pdf_image = modal.Image.debian_slim(python_version="3.12").uv_pip_install(
    "reportlab", "matplotlib"
)


def register_fonts():
    """ReportLab's built-in Helvetica lacks glyphs for ŷ, ‖, ᵀ and ∂.

    matplotlib bundles DejaVu Sans, which covers them, so register it for both
    the body font and the bold/mono variants.
    """
    import os

    from matplotlib import font_manager
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    d = os.path.join(os.path.dirname(font_manager.__file__), "mpl-data", "fonts", "ttf")
    pdfmetrics.registerFont(TTFont("DejaVu", os.path.join(d, "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVu-Bold", os.path.join(d, "DejaVuSans-Bold.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVu-Oblique", os.path.join(d, "DejaVuSans-Oblique.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVu-BoldOblique", os.path.join(d, "DejaVuSans-BoldOblique.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVuMono", os.path.join(d, "DejaVuSansMono.ttf")))
    from reportlab.pdfbase.pdfmetrics import registerFontFamily

    registerFontFamily(
        "DejaVu",
        normal="DejaVu",
        bold="DejaVu-Bold",
        italic="DejaVu-Oblique",
        boldItalic="DejaVu-BoldOblique",
    )


def md_to_flowables(md: str):
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_JUSTIFY
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.platypus import Paragraph, Spacer, Table, TableStyle

    ss = getSampleStyleSheet()
    body = ParagraphStyle(
        "Body",
        parent=ss["BodyText"],
        fontName="DejaVu",
        fontSize=9.5,
        leading=13.5,
        alignment=TA_JUSTIFY,
        spaceAfter=6,
    )
    h1 = ParagraphStyle("H1", parent=ss["Heading1"], fontName="DejaVu-Bold",
                        fontSize=15.5, leading=20, spaceAfter=8)
    h2 = ParagraphStyle("H2", parent=ss["Heading2"], fontName="DejaVu-Bold",
                        fontSize=12, leading=16, spaceBefore=11, spaceAfter=5)
    h3 = ParagraphStyle("H3", parent=ss["Heading3"], fontName="DejaVu-Bold",
                        fontSize=10.2, leading=14, spaceBefore=7, spaceAfter=3)
    cell = ParagraphStyle(
        "Cell", parent=body, fontName="DejaVu", fontSize=7.4, leading=9.4,
        alignment=0, spaceAfter=0,
    )

    def inline(t):
        t = t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
        t = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"<i>\1</i>", t)
        # DejaVu Sans Mono lacks glyphs for ŷ, ᵀ and ∂, which appear
        # inside code spans in the method section; use the proportional
        # face whenever the span is not pure ASCII.
        def _code(m):
            inner = m.group(1)
            face = "DejaVuMono" if inner.isascii() else "DejaVu"
            return f'<font face="{face}" size="8.6">{inner}</font>'
        t = re.sub(r"`(.+?)`", _code, t)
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
        elif re.match(r"^[-*]\s+\S", ln.strip()) and not ln.strip().startswith("**"):
            # a bullet may wrap across source lines; join continuations until the
            # next bullet, blank line, heading or rule
            while i < len(lines):
                raw = lines[i]
                if not re.match(r"^[-*]\s+\S", raw.strip()) or raw.strip().startswith("**"):
                    break
                parts = [raw.strip()[2:]]
                i += 1
                while (
                    i < len(lines)
                    and lines[i].strip()
                    and not re.match(r"^[-*]\s+\S", lines[i].strip())
                    and not lines[i].startswith(("#", "|", "---"))
                ):
                    parts.append(lines[i].strip())
                    i += 1
                flow.append(Paragraph("&bull; " + inline(" ".join(parts)), body))
            continue
        elif re.match(r"^\d+\.\s", ln.strip()):
            # join wrapped continuations so each numbered item is one paragraph
            while i < len(lines) and re.match(r"^\d+\.\s", lines[i].strip()):
                parts = [lines[i].strip()]
                i += 1
                while (
                    i < len(lines)
                    and lines[i].strip()
                    and not re.match(r"^\d+\.\s", lines[i].strip())
                    and not lines[i].startswith(("#", "|", "---"))
                ):
                    parts.append(lines[i].strip())
                    i += 1
                flow.append(Paragraph(inline(" ".join(parts)), body))
            continue
        elif ln.strip():
            buf = [ln.strip()]
            i += 1
            while (
                i < len(lines)
                and lines[i].strip()
                and not lines[i].startswith(("#", "|", "---"))
                and not (re.match(r"^[-*]\s+\S", lines[i].strip()) and not lines[i].strip().startswith("**"))
            ):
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

    register_fonts()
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
    md = (here / "src" / "PAPER.md").read_text(encoding="utf-8")
    strip = base64.b64encode((here / "artifacts" / "sr_strip.png").read_bytes()).decode()
    flick = base64.b64encode((here / "artifacts" / "sr_flicker.png").read_bytes()).decode()
    out = render.remote(md_text=md, strip_png_b64=strip, flicker_png_b64=flick)
    dest = here / "PAPER.pdf"
    dest.write_bytes(base64.b64decode(out))
    print("wrote", dest.resolve(), dest.stat().st_size, "bytes")


@app.function(image=pdf_image.uv_pip_install("pypdfium2", "pillow"), timeout=15 * MINUTES)
def render_pages(pdf_b64: str, pages: str = "0,1,2") -> list:
    """Rasterise selected pages so the layout can be inspected."""
    import base64
    import io

    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(io.BytesIO(base64.b64decode(pdf_b64)))
    out = []
    for idx in [int(p) for p in pages.split(",") if p.strip()]:
        if idx >= len(doc):
            continue
        page = doc[idx]
        bitmap = page.render(scale=1.6)
        img = bitmap.to_pil()
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        out.append({"page": idx, "png": base64.b64encode(buf.getvalue()).decode()})
    return out


@app.local_entrypoint()
def preview(pages: str = "0,1,2"):
    import base64
    import pathlib

    here = pathlib.Path(".")
    pdf = here / "PAPER.pdf"
    data = base64.b64encode(pdf.read_bytes()).decode()
    outdir = here / "preview"
    outdir.mkdir(exist_ok=True)
    for row in render_pages.remote(pdf_b64=data, pages=pages):
        p = outdir / f"page_{row['page']}.png"
        p.write_bytes(base64.b64decode(row["png"]))
        print("wrote", p)
