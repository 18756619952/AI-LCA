import argparse
from matplotlib import font_manager


import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas







COLORS = {
    "deepseek": "#303746",
    "gpt": "#2AA088",
    "qwen": "#E09A00",
    "red": "#DF6B61",
    "green": "#2AA06D",
    "grid": "#E6E6E6",
    "axis": "#222222",
    "text": "#222222",
    "muted": "#565656",
}

MODEL_COLORS = {
    "DeepSeek": COLORS["deepseek"],
    "GPT-5.5": COLORS["gpt"],
    "Qwen3.7-Max": COLORS["qwen"],
}

MODEL_LABELS = {
    "DeepSeek": "DeepSeek-V4-Pro",
    "GPT-5.5": "GPT-5.5",
    "Qwen3.7-Max": "Qwen3.7-Max",
}

CASE_LABELS = {
    "Concrete_AU_OPC_32MPa_Grant2015": ("Conc.", "Conc-OPC"),
    "Cement_RDF_substitution_Portland_cement_Sci2025": ("Cem.", "Cem-RDF"),
    "Paper_packaging_duplex_board_recycled_fiber_Simamora2023": ("Paper", "Paper-recycled"),
    "PP_Virgin_polypropylene_resin_ACCFranklin2021": ("PP", "PP-virgin"),
    "Aluminum_Primary_aluminum_Zhang2016": ("Al", "Al-primary"),
}

OPT_CASE_ORDER = [
    "Concrete_AU_OPC_32MPa_Grant2015",
    "Cement_RDF_substitution_Portland_cement_Sci2025",
    "Paper_packaging_duplex_board_recycled_fiber_Simamora2023",
    "PP_Virgin_polypropylene_resin_ACCFranklin2021",
    "Aluminum_Primary_aluminum_Zhang2016",
]

CASE_SHORT_LABELS = {
    "Aluminum_Primary_aluminum_Zhang2016": "Al-primary",
    "Aluminum_Secondary_recycled_AlSi_alloy_Zhang2023": "Al-secondary",
    "Concrete_AU_OPC_32MPa_Grant2015": "Conc-OPC",
    "Concrete_AU_GGBFS_32MPa_Grant2015": "Conc-GGBFS",
    "Biodiesel_Palm_oil_Malaysia_Yung2021": "BD-palm",
    "Biodiesel_UCO_Bogota_export_Spain_Casas2023": "BD-UCO",
    "Cement_OPC_India_Nandyal_Basavaraj2024": "Cem-OPC",
    "Cement_RDF_substitution_Portland_cement_Sci2025": "Cem-RDF",
    "HDPE_Virgin_fossil_HDPE_ACCFranklin2020_screened": "HDPE-virgin",
    "HDPE_recycled_Franklin2011": "HDPE-recycled",
    "Hydrogen_SMR_from_natural_gas_NRCCanada2022": "H2-SMR",
    "Hydrogen_Water_electrolysis_NRCCanada2022": "H2-electrolysis",
    "LiOH_H2O_Chile_Atacama_brine_Kelly2021_Chordia2022": "LiOH-brine",
    "LiOH_H2O_Australia_spodumene_Kelly2021_Chordia2022": "LiOH-spodumene",
    "Methanol_Natural_gas_SMR_GreenChem2020": "MeOH-SMR",
    "Methanol_Natural_gas_reformer_Rolfe2022": "MeOH-reformer",
    "PET_Virgin_PET_resin_NAPCORFranklin2020_screened": "PET-virgin",
    "PET_recycled_flake_Franklin2011": "PET-recycled",
    "PP_Virgin_polypropylene_resin_ACCFranklin2021": "PP-virgin",
    "PP_recycled_postconsumer_pellet_APRFranklin2018": "PP-recycled",
    "Paper_packaging_folding_boxboard_virgin_fiber_Simamora2023": "Paper-virgin",
    "Paper_packaging_duplex_board_recycled_fiber_Simamora2023": "Paper-recycled",
    "Steel_BF_BOF_primary_steel_BurchartKorol2013": "Steel-BF-BOF",
    "Steel_Scrap_EAF_steel_BurchartKorol2013": "Steel-EAF",
}


def read_csv_file(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def model_profile_to_panel_model(profile: str) -> str:
    normalized = profile.lower().replace("_", "-")
    if "qwen" in normalized:
        return "Qwen3.7-Max"
    if "gpt" in normalized:
        return "GPT-5.5"
    if "deepseek" in normalized:
        return "DeepSeek"
    return profile














def hex_to_rgb(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    return tuple(int(value[i : i + 2], 16) for i in (0, 2, 4))




def text_size(draw: ImageDraw.ImageDraw, text: str, fnt: ImageFont.ImageFont) -> tuple[int, int]:
    box = draw.textbbox((0, 0), text, font=fnt)
    return box[2] - box[0], box[3] - box[1]


def text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    value: str,
    size: int,
    color: str = COLORS["text"],
    bold: bool = False,
    anchor: str = "la",
) -> None:
    draw.text(xy, value, font=font(size, bold=bold), fill=hex_to_rgb(color), anchor=anchor)


def line(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float, float, float],
    color: str = COLORS["axis"],
    width: int = 3,
) -> None:
    draw.line(xy, fill=hex_to_rgb(color), width=width)


def rect(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float, float, float],
    color: str,
    outline: str | None = None,
    width: int = 1,
) -> None:
    draw.rectangle(xy, fill=hex_to_rgb(color), outline=hex_to_rgb(outline) if outline else None, width=width)


def draw_panel_label(draw: ImageDraw.ImageDraw, label: str, x: int, y: int) -> None:
    text(draw, (x, y), label, 76, bold=True, anchor="mm")


def text_rotated(
    image: Image.Image,
    xy: tuple[float, float],
    value: str,
    size: int,
    color: str = COLORS["text"],
    bold: bool = False,
    angle: int = 90,
) -> None:
    fnt = font(size, bold=bold)
    dummy = Image.new("RGBA", (32, 32), (255, 255, 255, 0))
    d = ImageDraw.Draw(dummy)
    box = d.textbbox((0, 0), value, font=fnt)
    tw = box[2] - box[0]
    th = box[3] - box[1]
    text_img = Image.new("RGBA", (tw + 12, th + 12), (255, 255, 255, 0))
    td = ImageDraw.Draw(text_img)
    td.text((6, 6), value, font=fnt, fill=hex_to_rgb(color) + (255,))
    rotated = text_img.rotate(angle, expand=True)
    image.alpha_composite(rotated, (int(xy[0] - rotated.width / 2), int(xy[1] - rotated.height / 2)))


def draw_panel_a(draw: ImageDraw.ImageDraw) -> None:
    rows = read_csv(A_DATA)
    rows = sorted(
        rows,
        key=lambda r: (
            int(r["provider_failed_rows"]),
            int(r["provider_mapping_required_rows"]),
        ),
        reverse=True,
    )

    x0, y0 = 620, 255
    w, h = 3320, 1230
    x1, y1 = x0 + w, y0 + h
    xmax = 12
    row_h = h / len(rows)

    draw_panel_label(draw, "a", 470, 125)
    text(draw, (620, 103), "No-LLM LCIA ablation by case", 66, anchor="la")

    legend_y = 98
    rect(draw, (2680, legend_y - 22, 2730, legend_y + 18), COLORS["green"])
    text(draw, (2775, legend_y - 5), "No failed match", 46, anchor="la")
    rect(draw, (3260, legend_y - 22, 3310, legend_y + 18), COLORS["red"])
    text(draw, (3355, legend_y - 5), "Failed match(es)", 46, anchor="la")

    for tick in range(0, xmax + 1, 2):
        tx = x0 + w * tick / xmax
        line(draw, (tx, y0, tx, y1), COLORS["grid"], 3)
        text(draw, (tx, y1 + 35), str(tick), 48, anchor="mt")

    line(draw, (x0, y0, x0, y1), COLORS["axis"], 5)
    line(draw, (x0, y1, x1, y1), COLORS["axis"], 5)

    for i, r in enumerate(rows):
        failed = int(r["provider_failed_rows"])
        required = int(r["provider_mapping_required_rows"])
        label = r["short_label"]
        cy = y0 + row_h * (i + 0.5)
        bar_h = min(34, row_h * 0.58)
        color = COLORS["green"] if failed == 0 else COLORS["red"]
        bw = w * failed / xmax
        if failed == 0:
            bw = 44
        rect(draw, (x0, cy - bar_h / 2, x0 + bw, cy + bar_h / 2), color)
        text(draw, (x0 - 28, cy + 1), label, 44, anchor="rm")
        text(draw, (x0 + bw + 34, cy + 1), f"{failed}/{required}", 42, COLORS["muted"], anchor="lm")

    text(draw, ((x0 + x1) / 2, y1 + 150), "Failed background-process matches without LLM", 56, anchor="mm")


def draw_panel_b(image: Image.Image, draw: ImageDraw.ImageDraw) -> None:
    rows = read_csv(B_DATA)
    models = ["DeepSeek", "GPT-5.5", "Qwen3.7-Max"]
    cases = OPT_CASE_ORDER

    x0, y0 = 620, 1980
    w, h = 1260, 820
    y1 = y0 + h
    ymax = 30

    draw_panel_label(draw, "b", 455, 1860)
    text(draw, (620, 1835), "LCIA calculation accuracy", 56, anchor="la")

    for tick in range(0, ymax + 1, 5):
        ty = y1 - h * tick / ymax
        line(draw, (x0, ty, x0 + w, ty), COLORS["grid"], 2)
        text(draw, (x0 - 35, ty), str(tick), 42, anchor="rm")
    line(draw, (x0, y0, x0, y1), COLORS["axis"], 4)
    line(draw, (x0, y1, x0 + w, y1), COLORS["axis"], 4)
    lookup = {(r["case_id"], r["model"]): float(r["relative_error_percent"]) for r in rows}
    group_w = w / len(cases)
    bar_w = 46
    offsets = [-bar_w * 1.25, 0, bar_w * 1.25]
    for i, cid in enumerate(cases):
        cx = x0 + group_w * (i + 0.5)
        for j, model in enumerate(models):
            val = lookup[(cid, model)]
            bh = h * min(val, ymax) / ymax
            rect(
                draw,
                (cx + offsets[j] - bar_w / 2, y1 - bh, cx + offsets[j] + bar_w / 2, y1),
                MODEL_COLORS[model],
            )
        text(draw, (cx, y1 + 52), CASE_LABELS[cid][0], 44, anchor="mt")

    text_rotated(image, (x0 - 340, (y0 + y1) / 2), "Relative difference (%)", 48, angle=90)

    ly = y0 + 10
    for i, model in enumerate(models):
        rect(draw, (x0 + 60, ly + i * 70, x0 + 104, ly + 44 + i * 70), MODEL_COLORS[model])
        text(draw, (x0 + 140, ly + 23 + i * 70), MODEL_LABELS[model], 38, anchor="lm")


def draw_panel_c(draw: ImageDraw.ImageDraw) -> None:
    rows = read_csv(C_DATA)
    models = ["DeepSeek", "GPT-5.5", "Qwen3.7-Max"]
    agg = {}
    for model in models:
        mrows = [r for r in rows if r["model"] == model]
        agg[model] = {
            "tokens": sum(float(r["total_tokens"]) for r in mrows) / 1000.0,
            "runtime": sum(float(r["elapsed_seconds"]) for r in mrows) / 60.0,
        }

    x0, y0 = 2390, 1980
    w = 1580
    top_h = 330
    gap_h = 92
    bot_h = 330
    top_y0 = y0 + 60
    bot_y0 = top_y0 + top_h + gap_h
    top_y1 = top_y0 + top_h
    bot_y1 = bot_y0 + bot_h
    token_max = 700
    runtime_max = 120

    draw_panel_label(draw, "c", 2230, 1860)
    text(draw, (2390, 1835), "Token and runtime cost", 56, anchor="la")
    text(draw, (x0 + 6, top_y0 - 72), "Tokens (thousand)", 34, COLORS["muted"], anchor="la")
    text(draw, (x0 + 6, bot_y0 - 44), "Runtime (min)", 34, COLORS["muted"], anchor="la")

    for tick in range(0, token_max + 1, 100):
        ty = top_y1 - top_h * tick / token_max
        line(draw, (x0, ty, x0 + w, ty), COLORS["grid"], 2)
        text(draw, (x0 - 30, ty), str(tick), 38, anchor="rm")
    for tick in range(0, runtime_max + 1, 20):
        ty = bot_y1 - bot_h * tick / runtime_max
        line(draw, (x0, ty, x0 + w, ty), COLORS["grid"], 2)
        text(draw, (x0 - 30, ty), str(tick), 38, anchor="rm")

    line(draw, (x0, top_y0, x0, top_y1), COLORS["axis"], 4)
    line(draw, (x0, top_y1, x0 + w, top_y1), COLORS["axis"], 4)
    line(draw, (x0, bot_y0, x0, bot_y1), COLORS["axis"], 4)
    line(draw, (x0, bot_y1, x0 + w, bot_y1), COLORS["axis"], 4)

    group_w = w / len(models)
    bar_w = 170
    for i, model in enumerate(models):
        cx = x0 + group_w * (i + 0.5)

        tokens = agg[model]["tokens"]
        t_h = top_h * tokens / token_max
        rect(draw, (cx - bar_w / 2, top_y1 - t_h, cx + bar_w / 2, top_y1), MODEL_COLORS[model])
        token_label_y = max(top_y0 + 16, top_y1 - t_h - 34)
        text(draw, (cx, token_label_y), f"{round(tokens):.0f}k", 42, anchor="mm")

        runtime = agg[model]["runtime"]
        r_h = bot_h * runtime / runtime_max
        rect(draw, (cx - bar_w / 2, bot_y1 - r_h, cx + bar_w / 2, bot_y1), MODEL_COLORS[model])
        text(draw, (cx, bot_y1 - r_h - 30), f"{round(runtime):.0f}", 42, anchor="mm")
        text(draw, (cx, bot_y1 + 54), MODEL_LABELS[model], 34, anchor="mt")


def draw_panel_d(draw: ImageDraw.ImageDraw) -> None:
    rows = read_csv(D_DATA)
    lookup = {(r["case_id"], r["model"]): r for r in rows}
    models = ["DeepSeek", "GPT-5.5", "Qwen3.7-Max"]

    x0, y0 = 620, 3160
    w, h = 3500, 1020
    y1 = y0 + h
    xmax = 90

    draw_panel_label(draw, "d", 455, 3060)
    text(draw, (620, 3028), "Optimization intervals", 56, anchor="la")

    lx = x0 + 1760
    legend_y = 3105
    for i, model in enumerate(models):
        px = lx + i * 560
        line(draw, (px, legend_y, px + 105, legend_y), MODEL_COLORS[model], 12)
        draw.ellipse((px + 43, legend_y - 17, px + 77, legend_y + 17), fill=hex_to_rgb(MODEL_COLORS[model]), outline=hex_to_rgb("FFFFFF"), width=4)
        text(draw, (px + 130, legend_y), MODEL_LABELS[model], 34, anchor="lm")

    for tick in range(0, xmax + 1, 10):
        tx = x0 + w * tick / xmax
        line(draw, (tx, y0, tx, y1), COLORS["grid"], 3)
        text(draw, (tx, y1 + 43), str(tick), 44, anchor="mt")
    line(draw, (x0, y0, x0, y1), COLORS["axis"], 4)
    line(draw, (x0, y1, x0 + w, y1), COLORS["axis"], 4)

    band_h = h / len(OPT_CASE_ORDER)
    model_offsets = [-45, 0, 45]
    for i, cid in enumerate(OPT_CASE_ORDER):
        base_y = y0 + band_h * (i + 0.5)
        text(draw, (x0 - 60, base_y), CASE_LABELS[cid][1], 42, anchor="rm")
        for j, model in enumerate(models):
            r = lookup[(cid, model)]
            cons = float(r["conservative_percent"])
            cen = float(r["central_percent"])
            amb = float(r["ambitious_percent"])
            y = base_y + model_offsets[j]
            x_cons = x0 + w * cons / xmax
            x_cen = x0 + w * cen / xmax
            x_amb = x0 + w * amb / xmax
            line(draw, (x_cons, y, x_amb, y), MODEL_COLORS[model], 12)
            draw.ellipse((x_cen - 17, y - 17, x_cen + 17, y + 17), fill=hex_to_rgb(MODEL_COLORS[model]), outline=hex_to_rgb("FFFFFF"), width=4)

    text(draw, ((x0 + x0 + w) / 2, y1 + 155), "Optimization potential (%)", 56, anchor="mm")


def save_pdf_from_png(png_path: Path, pdf_path: Path, width_px: int, height_px: int) -> None:
    page_w = width_px / 300 * 72
    page_h = height_px / 300 * 72
    c = canvas.Canvas(str(pdf_path), pagesize=(page_w, page_h))
    c.drawImage(ImageReader(str(png_path)), 0, 0, width=page_w, height=page_h)
    c.showPage()
    c.save()


def build_png() -> None:
    width, height = 4598, 4650
    image = Image.new("RGBA", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw_panel_a(draw)
    draw_panel_b(image, draw)
    draw_panel_c(draw)
    draw_panel_d(draw)
    png_path = OUT_BASE.with_suffix(".png")
    rgb_image = image.convert("RGB")
    rgb_image.save(png_path, dpi=(300, 300))
    rgb_image.save(OUT_BASE.with_suffix(".tiff"), dpi=(300, 300), compression="tiff_lzw")
    save_pdf_from_png(png_path, OUT_BASE.with_suffix(".pdf"), width, height)


def svg_escape(value: str) -> str:
    return value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class Svg:
    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            '<rect width="100%" height="100%" fill="white"/>',
            '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#222} .muted{fill:#565656}</style>',
        ]

    def rect(self, x: float, y: float, w: float, h: float, fill: str, stroke: str | None = None, sw: int = 1):
        stroke_attr = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
        self.parts.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{fill}"{stroke_attr}/>')

    def line(self, x1: float, y1: float, x2: float, y2: float, stroke: str, sw: int = 3):
        self.parts.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{stroke}" stroke-width="{sw}" stroke-linecap="round"/>')

    def circle(self, x: float, y: float, r: float, fill: str, stroke: str = "white", sw: int = 4):
        self.parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r:.2f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')

    def diamond(self, x: float, y: float, r: float, fill: str):
        pts = f"{x:.2f},{y-r:.2f} {x+r:.2f},{y:.2f} {x:.2f},{y+r:.2f} {x-r:.2f},{y:.2f}"
        self.parts.append(f'<polygon points="{pts}" fill="{fill}"/>')

    def text(self, x: float, y: float, value: str, size: int, anchor: str = "start", weight: str = "400", fill: str = "#222"):
        self.parts.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" dominant-baseline="middle" fill="{fill}">{svg_escape(value)}</text>')

    def text_rotated(self, x: float, y: float, value: str, size: int, angle: int = -90, anchor: str = "middle", weight: str = "400", fill: str = "#222"):
        self.parts.append(
            f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" dominant-baseline="middle" fill="{fill}" transform="rotate({angle} {x:.2f} {y:.2f})">{svg_escape(value)}</text>'
        )

    def finish(self) -> str:
        return "\n".join(self.parts + ["</svg>\n"])


def build_svg() -> None:
    svg = Svg(4598, 4650)

    # Panel a
    rows = read_csv(A_DATA)
    rows = sorted(rows, key=lambda r: (int(r["provider_failed_rows"]), int(r["provider_mapping_required_rows"])), reverse=True)
    x0, y0, w, h = 620, 255, 3320, 1230
    x1, y1, xmax = x0 + w, y0 + h, 12
    row_h = h / len(rows)
    svg.text(470, 125, "a", 76, "middle", "700")
    svg.text(620, 103, "No-LLM LCIA ablation by case", 66)
    svg.rect(2680, 76, 50, 40, COLORS["green"])
    svg.text(2775, 93, "No failed match", 46)
    svg.rect(3260, 76, 50, 40, COLORS["red"])
    svg.text(3355, 93, "Failed match(es)", 46)
    for tick in range(0, xmax + 1, 2):
        tx = x0 + w * tick / xmax
        svg.line(tx, y0, tx, y1, COLORS["grid"], 3)
        svg.text(tx, y1 + 58, str(tick), 48, "middle")
    svg.line(x0, y0, x0, y1, COLORS["axis"], 5)
    svg.line(x0, y1, x1, y1, COLORS["axis"], 5)
    for i, r in enumerate(rows):
        failed = int(r["provider_failed_rows"])
        required = int(r["provider_mapping_required_rows"])
        cy = y0 + row_h * (i + 0.5)
        bh = min(34, row_h * 0.58)
        bw = w * failed / xmax if failed else 44
        color = COLORS["green"] if failed == 0 else COLORS["red"]
        svg.rect(x0, cy - bh / 2, bw, bh, color)
        svg.text(x0 - 28, cy, r["short_label"], 44, "end")
        svg.text(x0 + bw + 34, cy, f"{failed}/{required}", 42, "start", "400", COLORS["muted"])
    svg.text((x0 + x1) / 2, y1 + 150, "Failed background-process matches without LLM", 56, "middle")

    # Panel b
    b_rows = read_csv(B_DATA)
    models = ["DeepSeek", "GPT-5.5", "Qwen3.7-Max"]
    cases = OPT_CASE_ORDER
    x0, y0, w, h = 620, 1980, 1260, 820
    y1, ymax = y0 + h, 30
    svg.text(455, 1860, "b", 76, "middle", "700")
    svg.text(620, 1835, "LCIA calculation accuracy", 56)
    for tick in range(0, ymax + 1, 5):
        ty = y1 - h * tick / ymax
        svg.line(x0, ty, x0 + w, ty, COLORS["grid"], 2)
        svg.text(x0 - 35, ty, str(tick), 42, "end")
    svg.line(x0, y0, x0, y1, COLORS["axis"], 4)
    svg.line(x0, y1, x0 + w, y1, COLORS["axis"], 4)
    lookup = {(r["case_id"], r["model"]): float(r["relative_error_percent"]) for r in b_rows}
    group_w, bar_w = w / len(cases), 46
    offsets = [-bar_w * 1.25, 0, bar_w * 1.25]
    for i, cid in enumerate(cases):
        cx = x0 + group_w * (i + 0.5)
        for j, model in enumerate(models):
            val = lookup[(cid, model)]
            bh = h * min(val, ymax) / ymax
            svg.rect(cx + offsets[j] - bar_w / 2, y1 - bh, bar_w, bh, MODEL_COLORS[model])
        svg.text(cx, y1 + 82, CASE_LABELS[cid][0], 44, "middle")
    svg.text_rotated(x0 - 340, (y0 + y1) / 2, "Relative difference (%)", 48, -90)
    for i, model in enumerate(models):
        svg.rect(x0 + 60, y0 + 10 + i * 70, 44, 44, MODEL_COLORS[model])
        svg.text(x0 + 140, y0 + 32 + i * 70, MODEL_LABELS[model], 38)

    # Panel c
    c_rows = read_csv(C_DATA)
    agg = {}
    for model in models:
        mrows = [r for r in c_rows if r["model"] == model]
        agg[model] = {
            "tokens": sum(float(r["total_tokens"]) for r in mrows) / 1000,
            "runtime": sum(float(r["elapsed_seconds"]) for r in mrows) / 60,
        }
    x0, y0, w = 2390, 1980, 1580
    top_h, gap_h, bot_h = 330, 92, 330
    top_y0 = y0 + 60
    bot_y0 = top_y0 + top_h + gap_h
    top_y1 = top_y0 + top_h
    bot_y1 = bot_y0 + bot_h
    token_max, runtime_max = 700, 120
    svg.text(2230, 1860, "c", 76, "middle", "700")
    svg.text(2390, 1835, "Token and runtime cost", 56)
    svg.text(x0 + 6, top_y0 - 72, "Tokens (thousand)", 34, "start", "400", COLORS["muted"])
    svg.text(x0 + 6, bot_y0 - 44, "Runtime (min)", 34, "start", "400", COLORS["muted"])
    for tick in range(0, token_max + 1, 100):
        ty = top_y1 - top_h * tick / token_max
        svg.line(x0, ty, x0 + w, ty, COLORS["grid"], 2)
        svg.text(x0 - 30, ty, str(tick), 38, "end")
    for tick in range(0, runtime_max + 1, 20):
        ty = bot_y1 - bot_h * tick / runtime_max
        svg.line(x0, ty, x0 + w, ty, COLORS["grid"], 2)
        svg.text(x0 - 30, ty, str(tick), 38, "end")
    svg.line(x0, top_y0, x0, top_y1, COLORS["axis"], 4)
    svg.line(x0, top_y1, x0 + w, top_y1, COLORS["axis"], 4)
    svg.line(x0, bot_y0, x0, bot_y1, COLORS["axis"], 4)
    svg.line(x0, bot_y1, x0 + w, bot_y1, COLORS["axis"], 4)
    centers, group_w, bar_w = [], w / len(models), 170
    for i, model in enumerate(models):
        cx = x0 + group_w * (i + 0.5)
        centers.append(cx)
        tokens = agg[model]["tokens"]
        runtime = agg[model]["runtime"]
        t_h = top_h * tokens / token_max
        r_h = bot_h * runtime / runtime_max
        svg.rect(cx - bar_w / 2, top_y1 - t_h, bar_w, t_h, MODEL_COLORS[model])
        token_label_y = max(top_y0 + 16, top_y1 - t_h - 34)
        svg.text(cx, token_label_y, f"{round(tokens):.0f}k", 42, "middle")
        svg.rect(cx - bar_w / 2, bot_y1 - r_h, bar_w, r_h, MODEL_COLORS[model])
        svg.text(cx, bot_y1 - r_h - 30, f"{round(runtime):.0f}", 42, "middle")
        svg.text(cx, bot_y1 + 80, MODEL_LABELS[model], 34, "middle")

    # Panel d
    d_rows = read_csv(D_DATA)
    lookup = {(r["case_id"], r["model"]): r for r in d_rows}
    x0, y0, w, h = 620, 3160, 3500, 1020
    y1, xmax = y0 + h, 90
    svg.text(455, 3060, "d", 76, "middle", "700")
    svg.text(620, 3028, "Optimization intervals", 56)
    lx = x0 + 1760
    legend_y = 3105
    for i, model in enumerate(models):
        px = lx + i * 560
        svg.line(px, legend_y, px + 105, legend_y, MODEL_COLORS[model], 12)
        svg.circle(px + 60, legend_y, 17, MODEL_COLORS[model])
        svg.text(px + 130, legend_y, MODEL_LABELS[model], 34)
    for tick in range(0, xmax + 1, 10):
        tx = x0 + w * tick / xmax
        svg.line(tx, y0, tx, y1, COLORS["grid"], 3)
        svg.text(tx, y1 + 73, str(tick), 44, "middle")
    svg.line(x0, y0, x0, y1, COLORS["axis"], 4)
    svg.line(x0, y1, x0 + w, y1, COLORS["axis"], 4)
    band_h, offsets = h / len(OPT_CASE_ORDER), [-45, 0, 45]
    for i, cid in enumerate(OPT_CASE_ORDER):
        base_y = y0 + band_h * (i + 0.5)
        svg.text(x0 - 60, base_y, CASE_LABELS[cid][1], 42, "end")
        for j, model in enumerate(models):
            r = lookup[(cid, model)]
            cons = float(r["conservative_percent"])
            cen = float(r["central_percent"])
            amb = float(r["ambitious_percent"])
            y = base_y + offsets[j]
            x_cons = x0 + w * cons / xmax
            x_cen = x0 + w * cen / xmax
            x_amb = x0 + w * amb / xmax
            svg.line(x_cons, y, x_amb, y, MODEL_COLORS[model], 12)
            svg.circle(x_cen, y, 17, MODEL_COLORS[model])
    svg.text((x0 + x0 + w) / 2, y1 + 155, "Optimization potential (%)", 56, "middle")

    OUT_BASE.with_suffix(".svg").write_text(svg.finish(), encoding="utf-8")






A_DATA = B_DATA = C_DATA = D_DATA = OUT_BASE = None
FONT_PATH = None

def read_csv(path):
    return read_csv_file(path)

def font(size, bold=False):
    path = FONT_PATH or font_manager.findfont(font_manager.FontProperties(
        family="DejaVu Sans", weight="bold" if bold else "normal"))
    return ImageFont.truetype(str(path), size)

def main():
    global A_DATA, B_DATA, C_DATA, D_DATA, OUT_BASE, FONT_PATH, OPT_CASE_ORDER, CASE_LABELS
    parser = argparse.ArgumentParser(description="Render the original ablation/multimodel panels from explicit input tables")
    parser.add_argument('--ablation-csv', required=True, type=Path)
    parser.add_argument('--baseline-csv', required=True, type=Path)
    parser.add_argument('--cost-csv', required=True, type=Path)
    parser.add_argument('--mitigation-csv', required=True, type=Path)
    parser.add_argument('--output-stem', required=True, type=Path)
    parser.add_argument('--font', type=Path)
    args = parser.parse_args()
    A_DATA, B_DATA, C_DATA, D_DATA = args.ablation_csv, args.baseline_csv, args.cost_csv, args.mitigation_csv
    OUT_BASE, FONT_PATH = args.output_stem, args.font
    for path in (A_DATA, B_DATA, C_DATA, D_DATA):
        if not path.is_file():
            parser.error(f"input file not found: {path}")
    rows = read_csv(D_DATA)
    OPT_CASE_ORDER = list(dict.fromkeys(row['case_id'] for row in rows))
    if not OPT_CASE_ORDER:
        parser.error('mitigation table must contain cases')
    for cid in OPT_CASE_ORDER:
        if cid not in CASE_LABELS:
            CASE_LABELS[cid] = (cid, cid)
    OUT_BASE.parent.mkdir(parents=True, exist_ok=True)
    build_png()
    build_svg()
    print(OUT_BASE)

if __name__ == '__main__':
    main()
