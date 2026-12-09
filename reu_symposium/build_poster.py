"""Build REU symposium figures and 48x36 poster."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle
import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from PIL import Image
from pptx.util import Inches, Pt

OUT = Path(__file__).resolve().parent
GREEN = "#006747"
GOLD = "#C4A35A"
DARK = "#1F2937"
MUTED = "#4B5563"
LIGHT = "#F3F7F5"
P1C = "#006747"
GRAY = "#6B7280"
NAVY = "#1F4E79"
RUST = "#9A3412"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "axes.labelcolor": DARK,
        "xtick.color": DARK,
        "ytick.color": DARK,
        "text.color": DARK,
    }
)


def save(fig, name: str):
    path = OUT / name
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white", pad_inches=0.12)
    plt.close(fig)
    print("wrote", path.name)
    return path


def fig_problem():
    fig, ax = plt.subplots(figsize=(12.4, 3.7), dpi=200)
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 4.0)
    ax.axis("off")
    ax.set_title(
        'Same name, different people  |  "Wei Zhang" example',
        fontsize=14,
        fontweight="bold",
        color=GREEN,
        pad=4,
        loc="left",
    )

    def cluster(cx, cy, color, label, n=3, r=0.22):
        offsets = [(-0.42, 0.22), (0.42, 0.22), (0.0, -0.32)][:n]
        for dx, dy in offsets:
            ax.add_patch(Circle((cx + dx, cy + dy), r, facecolor=color, edgecolor="white", lw=1.3, zorder=3))
            ax.text(cx + dx, cy + dy, "P", ha="center", va="center", color="white", fontsize=8, fontweight="bold", zorder=4)
        ax.add_patch(
            FancyBboxPatch(
                (cx - 0.95, cy - 0.72),
                1.9,
                1.42,
                boxstyle="round,pad=0.06,rounding_size=0.14",
                facecolor="none",
                edgecolor=color,
                lw=2.0,
                linestyle="--",
            )
        )
        ax.text(cx, cy - 0.92, label, ha="center", va="top", fontsize=9, fontweight="bold", color=color)

    cluster(1.35, 2.35, "#6B7280", "W1 cluster A\n(split person 1)", n=3)
    cluster(3.55, 2.35, "#9CA3AF", "W1 cluster B\n(split person 1)", n=3)
    cluster(5.75, 2.35, "#D97706", "W1 cluster C\n(person 2)", n=3)
    ax.annotate("", xy=(8.05, 2.35), xytext=(6.85, 2.35), arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=2.3))
    ax.text(7.45, 2.72, "LLM\njudge", ha="center", va="bottom", fontsize=9, fontweight="bold", color=GREEN)
    cluster(9.45, 2.35, GREEN, "True person 1\n(A+B merged)", n=3)
    cluster(11.7, 2.35, "#D97706", "True person 2\n(kept separate)", n=3)
    save(fig, "fig_problem.png")


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(12.6, 4.55), dpi=200)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 5.15)
    ax.axis("off")
    ax.set_title("Selective LLM post-merge pipeline", fontsize=14, fontweight="bold", color=GREEN, loc="left", pad=3)

    boxes = [
        (0.25, 2.45, "1. Wu graph (W1)", "Co-author, citation,\nco-citation, keyword,\ninstitution edges", GREEN),
        (3.7, 2.45, "2. Dual-signal gating", "Need >=2 of:\nco-authors, keywords,\ninstitution. Max 50/name", NAVY),
        (7.15, 2.45, "3. Llama 3.3 judge", "See two papers.\nYES = same person\nNO  = keep split", GREEN),
        (10.6, 2.45, "4. Selective merge", "Union-find only YES\npairs. Output = P1", GOLD),
    ]
    for x, y, title, body, color in boxes:
        ax.add_patch(
            FancyBboxPatch(
                (x, y), 3.05, 2.35,
                boxstyle="round,pad=0.07,rounding_size=0.14",
                facecolor="#F8FAFC", edgecolor=color, lw=2.2,
            )
        )
        ax.add_patch(Rectangle((x, y + 1.97), 3.05, 0.38, facecolor=color, edgecolor="none"))
        ax.text(x + 1.52, y + 2.14, title, ha="center", va="center", color="white", fontsize=10, fontweight="bold")
        ax.text(x + 1.52, y + 0.95, body, ha="center", va="center", fontsize=9.5, color=DARK)
    for x in (3.3, 6.75, 10.2):
        ax.annotate("", xy=(x + 0.4, 3.6), xytext=(x, 3.6), arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=2.1))

    ax.add_patch(
        FancyBboxPatch(
            (3.7, 0.12), 6.5, 1.95,
            boxstyle="round,pad=0.07,rounding_size=0.14",
            facecolor="#FFF7ED", edgecolor=RUST, lw=1.7,
        )
    )
    ax.text(6.95, 1.72, "Matched controls on the SAME candidate pairs", ha="center", fontsize=10, fontweight="bold", color=RUST)
    ax.text(
        6.95, 0.85,
        "R1 / T1  rule or score on the same Wu pairs\n"
        "S2 LightGBM, U2 SPECTER2, SND  = stronger bases\n"
        "Those three have not received the LLM judge yet",
        ha="center", va="center", fontsize=9.5, color=DARK,
    )
    ax.annotate("", xy=(5.2, 2.07), xytext=(5.2, 2.45), arrowprops=dict(arrowstyle="-|>", color=RUST, lw=1.6))
    save(fig, "fig_pipeline.png")


def fig_f1():
    labels = [
        "W1\nWu graph",
        "R1\nRule merge",
        "T1\nThreshold",
        "P1\nLLM on W1",
        "S2\nLightGBM",
        "U2\nSPECTER2",
        "SND",
    ]
    f1 = np.array([0.5959, 0.6236, 0.6484, 0.7159, 0.7330, 0.7575, 0.8851])
    lo = np.array([0.5682, 0.5943, 0.6228, 0.6922, 0.7097, 0.7336, 0.8665])
    hi = np.array([0.6229, 0.6530, 0.6736, 0.7392, 0.7559, 0.7812, 0.9027])
    colors = [GRAY, GRAY, GRAY, GREEN, "#93C5FD", "#93C5FD", "#FDBA74"]
    fig, ax = plt.subplots(figsize=(11.6, 5.15), dpi=200)
    x = np.arange(len(labels))
    bars = ax.bar(x, f1, color=colors, width=0.72, zorder=2, edgecolor=["#6B7280", "#6B7280", "#6B7280", GREEN, NAVY, NAVY, RUST], linewidth=1.2)
    for i in (4, 5, 6):
        bars[i].set_hatch("///")
        bars[i].set_alpha(0.92)
    ax.errorbar(x, f1, yerr=[f1 - lo, hi - f1], fmt="none", ecolor=DARK, elinewidth=1.3, capsize=4, zorder=3)
    for i, v in enumerate(f1):
        ax.text(i, v + 0.028, f"{v:.3f}", ha="center", fontsize=11, fontweight="bold")
    for i in (4, 5, 6):
        ax.text(i, min(f1[i] + 0.09, 1.02), "+ LLM next", ha="center", fontsize=8, color=NAVY, fontstyle="italic")
    ax.axvline(3.5, color="#9CA3AF", ls=":", lw=1.5, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Official per-name macro F1", fontsize=12, fontweight="bold")
    ax.set_title("WhoIsWho na-v3  |  LLM is a plug-in judge  |  95% bootstrap CI", fontsize=13, pad=10)
    ax.text(1.5, 1.055, "Done: same judge on Wu", ha="center", fontsize=10, fontweight="bold", color=GREEN)
    ax.text(5.5, 1.055, "Stronger bases still waiting for the LLM", ha="center", fontsize=10, fontweight="bold", color=NAVY)
    ax.set_facecolor("#F8FAFC")
    save(fig, "fig_f1.png")


def fig_pr():
    labels = ["W1", "R1", "T1", "P1", "S2", "U2", "SND"]
    p = [0.8506, 0.5804, 0.8434, 0.8119, 0.7883, 0.7973, 0.8482]
    r = [0.4988, 0.7642, 0.5630, 0.6723, 0.7246, 0.7539, 0.9527]
    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(11.6, 4.4), dpi=200)
    ax.bar(x - w / 2, p, w, label="Precision", color=NAVY, zorder=2)
    ax.bar(x + w / 2, r, w, label="Recall", color=GREEN, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12, fontweight="bold")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Macro pairwise score", fontsize=12, fontweight="bold")
    ax.set_title("On Wu, the LLM lifts recall without wrecking precision", fontsize=13, pad=8)
    ax.legend(frameon=False, fontsize=11, loc="upper left")
    ax.set_facecolor("#F8FAFC")
    # annotate the story
    ax.annotate("high P, low R\n(under-merge)", xy=(0, 0.50), xytext=(-0.2, 0.18),
                fontsize=8, color=MUTED, ha="center")
    ax.annotate("recall up,\nprecision collapses", xy=(1, 0.58), xytext=(1, 0.18),
                fontsize=8, color=RUST, ha="center")
    ax.annotate("balanced\nlift", xy=(3, 0.67), xytext=(3, 0.22),
                fontsize=8, color=GREEN, ha="center", fontweight="bold")
    save(fig, "fig_pr.png")


def fig_ablation():
    labels = ["P1\nLlama 3.3\ndual, 50 pairs", "A1\nno dual-signal\n(looser pairs)", "A2\nMistral\ninstead of Llama", "A3\nmax 20 pairs\ninstead of 50"]
    f1 = [0.7159, 0.7186, 0.6798, 0.6787]
    colors = [GREEN, "#4ADE80", GRAY, GRAY]
    fig, ax = plt.subplots(figsize=(11.2, 4.2), dpi=200)
    x = np.arange(len(labels))
    ax.bar(x, f1, color=colors, width=0.62, zorder=2)
    for i, v in enumerate(f1):
        ax.text(i, v + 0.012, f"{v:.3f}", ha="center", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0.55, 0.78)
    ax.set_ylabel("Macro F1", fontsize=12, fontweight="bold")
    ax.set_title("Ablations: model choice and pair budget matter more than gating", fontsize=13, pad=8)
    ax.set_facecolor("#F8FAFC")
    save(fig, "fig_ablation.png")


def fig_clusters():
    labels = ["W1", "T1", "P1", "R1", "S2", "U2", "SND"]
    counts = [16511, 15712, 12987, 11618, 12388, 3675, 2777]
    colors = [GRAY, GRAY, GREEN, GRAY, NAVY, NAVY, RUST]
    fig, ax = plt.subplots(figsize=(11.2, 3.8), dpi=200)
    x = np.arange(len(labels))
    ax.bar(x, counts, color=colors, width=0.66, zorder=2)
    for i, v in enumerate(counts):
        ax.text(i, v + 250, f"{v:,}", ha="center", fontsize=10, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12, fontweight="bold")
    ax.set_ylabel("Predicted clusters", fontsize=12, fontweight="bold")
    ax.set_title("Stronger bases already merge more \u2014 that is a better starting point for the same judge", fontsize=12, pad=8)
    ax.set_facecolor("#F8FAFC")
    save(fig, "fig_clusters.png")


def add_run(p, text, size, bold=False, color=RGBColor(0x1F, 0x29, 0x37), italic=False):
    run = p.add_run()
    run.text = text
    run.font.name = "Calibri"
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    return run


def add_tb(slide, l, t, w, h, paragraphs, *, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.auto_size = None
    try:
        tf._txBody.bodyPr.set("anchor", {MSO_ANCHOR.TOP: "t", MSO_ANCHOR.MIDDLE: "ctr", MSO_ANCHOR.BOTTOM: "b"}.get(anchor, "t"))
    except Exception:
        pass
    first = True
    for item in paragraphs:
        if isinstance(item, str):
            item = {"text": item, "size": 16}
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.alignment = item.get("align", align)
        p.space_after = Pt(item.get("after", 6))
        p.space_before = Pt(item.get("before", 0))
        p.line_spacing = item.get("line", 1.05)
        add_run(
            p,
            item["text"],
            item.get("size", 16),
            bold=item.get("bold", False),
            color=item.get("color", RGBColor(0x1F, 0x29, 0x37)),
            italic=item.get("italic", False),
        )
    return box


def add_pic(slide, path, l, t, w, max_h):
    """Place an image at full column width, squashing height if needed so text never overlaps."""
    im = Image.open(path)
    aspect = im.width / float(im.height)
    h = min(w / aspect, max_h)
    slide.shapes.add_picture(str(path), Inches(l), Inches(t), width=Inches(w), height=Inches(h))
    return h


def card(slide, l, t, w, h, title):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(l), Inches(t), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = RGBColor(0xF4, 0xF8, 0xF6)
    shape.line.color.rgb = RGBColor(0xD1, 0xD5, 0xDB)
    shape.line.width = Pt(1)
    strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(l), Inches(t), Inches(w), Inches(0.62))
    strip.fill.solid()
    strip.fill.fore_color.rgb = RGBColor(0x00, 0x67, 0x47)
    strip.line.fill.background()
    add_tb(
        slide,
        l + 0.18,
        t + 0.08,
        w - 0.36,
        0.48,
        [{"text": title, "size": 20, "bold": True, "color": RGBColor(0xFF, 0xFF, 0xFF), "after": 0}],
    )


def build_poster():
    prs = Presentation()
    prs.slide_width = Inches(48)
    prs.slide_height = Inches(36)
    s = prs.slides.add_slide(prs.slide_layouts[6])

    bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(48), Inches(36))
    bg.fill.solid()
    bg.fill.fore_color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    bg.line.fill.background()

    hdr = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(48), Inches(4.15))
    hdr.fill.solid()
    hdr.fill.fore_color.rgb = RGBColor(0x00, 0x67, 0x47)
    hdr.line.fill.background()
    gold = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(4.15), Inches(48), Inches(0.12))
    gold.fill.solid()
    gold.fill.fore_color.rgb = RGBColor(0xC4, 0xA3, 0x5A)
    gold.line.fill.background()

    add_tb(
        s, 0.7, 0.28, 46.6, 1.35,
        [{"text": "Selective Large Language Model Judgment for Author Name Disambiguation",
          "size": 36, "bold": True, "color": RGBColor(0xFF, 0xFF, 0xFF), "after": 0, "align": PP_ALIGN.CENTER}],
        align=PP_ALIGN.CENTER,
    )
    add_tb(
        s, 0.7, 1.7, 46.6, 0.55,
        [{"text": "Ishfat Abrar Islam   |   Faculty Mentor: Ken Christensen",
          "size": 22, "color": RGBColor(0xFF, 0xFF, 0xFF), "after": 0, "align": PP_ALIGN.CENTER}],
        align=PP_ALIGN.CENTER,
    )
    add_tb(
        s, 0.7, 2.28, 46.6, 0.85,
        [{"text": "Bellini College of Artificial Intelligence, Cybersecurity and Computing  ·  University of South Florida",
          "size": 18, "color": RGBColor(0xD7, 0xEC, 0xE3), "after": 2, "align": PP_ALIGN.CENTER},
         {"text": "REU Program  ·  Mentored Research in Computing",
          "size": 16, "color": RGBColor(0xD7, 0xEC, 0xE3), "after": 0, "align": PP_ALIGN.CENTER}],
        align=PP_ALIGN.CENTER,
    )
    add_tb(
        s, 0.7, 3.35, 46.6, 0.55,
        [{"text": "Acknowledgements: CRA UR2PhD Program  ·  Florida High Tech Corridor  ·  Bellini College",
          "size": 15, "color": RGBColor(0xE8, 0xF5, 0xEF), "after": 0, "align": PP_ALIGN.CENTER}],
        align=PP_ALIGN.CENTER,
    )

    # Column geometry
    L, M, R, W = 0.40, 16.20, 31.95, 15.45

    # LEFT 1 problem
    card(s, L, 4.50, W, 10.55, "1  The Problem: One Name, Many People")
    add_pic(s, OUT / "fig_problem.png", L + 0.25, 5.22, 14.95, 3.70)
    add_tb(
        s, L + 0.3, 9.15, W - 0.6, 5.60,
        [
            {"text": "Author name disambiguation (AND) decides which papers belong to the same real person when many researchers share a romanized name such as Wei Zhang.", "size": 15, "after": 7},
            {"text": "Graph clustering (Wu-style) links papers by co-authors, citations, co-citation, keywords, and institution, then cuts the graph at a similarity threshold.", "size": 15, "after": 7},
            {"text": "A high cut keeps precision but splits one person into several clusters (under-merging). A low cut glues different people together (over-merging).", "size": 15, "after": 7},
            {"text": "This project attacks that split/lump tradeoff: merge true splits, refuse false ones.", "size": 15, "bold": True, "after": 0},
        ],
    )

    # LEFT 2 question
    card(s, L, 15.20, W, 8.55, "2  Question, Hypothesis, Why It Matters")
    add_tb(
        s, L + 0.3, 16.00, W - 0.6, 7.5,
        [
            {"text": "RESEARCH QUESTION", "size": 16, "bold": True, "color": RGBColor(0x00, 0x67, 0x47), "after": 4},
            {"text": "Can a large language model act as a selective post-merge judge: after graph clustering, review only high-signal candidate cluster pairs, and merge them only when it decides they are the same person?", "size": 15, "after": 10},
            {"text": "HYPOTHESIS", "size": 16, "bold": True, "color": RGBColor(0x00, 0x67, 0x47), "after": 4},
            {"text": "If the LLM is doing real judgment, it must beat (a) the graph alone and (b) a naive rule that merges every candidate pair. The rule baseline R1 uses identical gated pairs, so any P1 gain is from YES/NO decisions, not from finding extra pairs.", "size": 15, "after": 10},
            {"text": "WHY IT MATTERS", "size": 16, "bold": True, "color": RGBColor(0x00, 0x67, 0x47), "after": 4},
            {"text": "Clean author identities underpin citation graphs, scholarly search, and hiring or funding analytics. Because the judge is a plug-in — not a full AND system — any stronger clustering we attach it to should raise the ceiling above the Wu result.", "size": 15, "after": 10},
            {"text": "THE NUMBERS BEHIND THE TRADEOFF", "size": 16, "bold": True, "color": RGBColor(0x00, 0x67, 0x47), "after": 4},
            {"text": "W1 is conservative: 16,511 clusters, precision 0.851, recall only 0.499. R1 blindly merges the same candidates down to 11,618 clusters and recall 0.764, but precision collapses to 0.580. P1 lands in between: 12,987 clusters, precision 0.812, recall 0.672, F1 0.716.", "size": 15, "after": 0},
        ],
    )

    # LEFT 3 data
    card(s, L, 23.90, W, 11.20, "3  Data, Metric, and Protocol")
    add_tb(
        s, L + 0.3, 24.70, W - 0.6, 10.1,
        [
            {"text": "DATASET  —  WhoIsWho na-v3 training set", "size": 16, "bold": True, "color": RGBColor(0x00, 0x67, 0x47), "after": 4},
            {"text": "160 ambiguous atomic names  ·  74,117 paper-author records  ·  gold person IDs for every record. Citations for the Wu graph come from OpenAlex / Semantic Scholar (in-corpus references + co-citation).", "size": 15, "after": 10},
            {"text": "OFFICIAL METRIC", "size": 16, "bold": True, "color": RGBColor(0x00, 0x67, 0x47), "after": 4},
            {"text": "WhoIsWho pairwise Precision, Recall, and F1: for each name, score predicted same-cluster paper pairs against gold same-person pairs. We report the per-name macro average (every name equally) with 1,000-sample bootstrap 95% CIs, plus paired name-wise significance tests.", "size": 15, "after": 10},
            {"text": "WHAT SUCCESS LOOKS LIKE", "size": 16, "bold": True, "color": RGBColor(0x00, 0x67, 0x47), "after": 4},
            {"text": "P1 > W1, R1, and T1 on the same Wu candidates: the LLM is a real judge, not extra search. LightGBM, SPECTER2, and SND are stronger starting clusterings. The LLM has not been combined with them yet — that is the next, higher-ceiling experiment.", "size": 15, "after": 10},
            {"text": "STAT  |  P1 vs W1: +0.120 macro F1, CI [0.102, 0.138], better on 93% of names.", "size": 15, "bold": True, "after": 0},
        ],
    )

    # MID 4 pipeline
    card(s, M, 4.50, W, 11.35, "4  Method: Graph, Gate, then Judge")
    add_pic(s, OUT / "fig_pipeline.png", M + 0.22, 5.20, 15.00, 4.45)
    add_tb(
        s, M + 0.3, 10.00, W - 0.6, 5.55,
        [
            {"text": "W1 graph weights (citation-augmented Wu): co-author 0.45, shared references 0.28, co-citation 0.17, keywords 0.05, institution 0.05. Papers become nodes; an edge is added if the weighted score exceeds theta ≈ 0.12. Connected components are the initial clusters.", "size": 14, "after": 6},
            {"text": "Dual-signal gating proposes a pair only if at least two of these fire: ≥2 shared co-authors, overlapping keywords, shared normalized institution. Pairs are ranked by signal count and capped at 50 per name so the LLM is spent on the highest-value decisions.", "size": 14, "after": 6},
            {"text": "R1/T1/S1/S2 are scored on this same candidate list. That is the causal trick: any P1 gain over those systems is judgment, not extra search.", "size": 14, "bold": True, "after": 0},
        ],
    )

    # MID 5 judge
    card(s, M, 16.00, W, 8.70, "5  What the LLM Sees — and How It Decides")
    add_tb(
        s, M + 0.3, 16.80, W - 0.6, 7.65,
        [
            {"text": "Each candidate pair is turned into a YES/NO prompt with two representative papers (title, year, venue, affiliation, co-authors) plus the triggering evidence (shared co-author / keyword / institution).", "size": 15, "after": 8},
            {"text": "DECISION RULES IN THE PROMPT", "size": 16, "bold": True, "color": RGBColor(0x00, 0x67, 0x47), "after": 4},
            {"text": "• Default NO when uncertain. YES only if several strong signals agree.", "size": 15, "after": 3},
            {"text": "• One shared co-author is weak — collaborators are reused across people.", "size": 15, "after": 3},
            {"text": "• Clearly different fields (biology vs. computer science) → NO.", "size": 15, "after": 3},
            {"text": "• Similar venues AND overlapping co-authors is a strong YES.", "size": 15, "after": 3},
            {"text": "• Large year gaps (>10 years, no overlap) suggest different people.", "size": 15, "after": 8},
            {"text": "Judge model for the main result is Llama 3.3 via Ollama. Merges are applied with union-find. The same prompt, gating, and pair cap are reused for every control so comparisons stay causal.", "size": 15, "after": 0},
        ],
    )

    # MID 6 matrix
    card(s, M, 24.85, W, 10.25, "6  Experimental Matrix and Ablations")
    add_tb(
        s, M + 0.3, 25.55, W - 0.6, 2.55,
        [
            {"text": "Completed: P1 = Llama 3.3 judge on the Wu+citation graph. Controls R1/T1 use the same Wu candidate pairs.", "size": 13, "after": 4},
            {"text": "Not combined yet: LightGBM, SPECTER2, and SND are stronger bases (F1 0.73 / 0.76 / 0.89). The same plug-in judge is designed to sit on top of them next.", "size": 13, "after": 4},
            {"text": "A stronger start should raise the ceiling above P1's 0.716 — that is the point of a plug-in judge.", "size": 13, "bold": True, "after": 0},
        ],
    )
    add_pic(s, OUT / "fig_ablation.png", M + 0.22, 28.20, 15.00, 6.50)

    # RIGHT 7 F1
    card(s, R, 4.50, W, 9.55, "7  Main Result: Macro F1")
    add_pic(s, OUT / "fig_f1.png", R + 0.22, 5.18, 15.00, 5.95)
    add_tb(
        s, R + 0.3, 11.40, W - 0.6, 2.40,
        [
            {"text": "P1 = 0.716 F1 on Wu  |  +0.120 over W1  |  beats R1 and T1 on the same pairs", "size": 14, "bold": True, "after": 5},
            {"text": "Hatched bars are stronger clusterings we have not attached the LLM to yet (LightGBM 0.733, SPECTER2 0.758, SND 0.885). The judge is a second stage: start higher, and the same YES/NO filter should land higher than 0.716.", "size": 13, "after": 0},
        ],
    )

    # RIGHT 8 PR + clusters
    card(s, R, 14.20, W, 10.55, "8  Why F1 Moves: Precision, Recall, Splits")
    add_pic(s, OUT / "fig_pr.png", R + 0.22, 14.95, 15.00, 4.55)
    add_pic(s, OUT / "fig_clusters.png", R + 0.22, 19.70, 15.00, 4.75)

    # RIGHT 9 findings
    card(s, R, 24.90, W, 10.20, "9  Findings, Limits, Next Steps")
    add_tb(
        s, R + 0.28, 25.62, W - 0.55, 9.25,
        [
            {"text": "WHAT WE CAN CLAIM", "size": 15, "bold": True, "color": RGBColor(0x00, 0x67, 0x47), "after": 3},
            {"text": "• Selective Llama 3.3 judgment raises Wu+citation F1 from 0.596 to 0.716 (CI entirely positive; better on 149/160 names).", "size": 13, "after": 3},
            {"text": "• Same-pair controls: R1 0.624, T1 0.648. The extra +0.07–0.09 F1 is from YES/NO, not from seeing more pairs.", "size": 13, "after": 3},
            {"text": "• Mechanism: W1 is precise (P=0.851) but incomplete (R=0.499). P1 keeps P=0.812 and lifts R to 0.672. Blind R1 recovers recall (0.764) by destroying precision (0.580).", "size": 13, "after": 3},
            {"text": "• Ablations: Mistral (A2=0.680) and a 20-pair cap (A3=0.679) both hurt. Dropping dual-signal (A1=0.719) is similar to P1 — gating is mainly for cost/quality control.", "size": 13, "after": 8},
            {"text": "NEXT: THE SAME JUDGE ON STRONGER BASES", "size": 15, "bold": True, "color": RGBColor(0x00, 0x67, 0x47), "after": 3},
            {"text": "P1 proves the plug-in on Wu. LightGBM, SPECTER2, and SND already start at 0.73–0.89 F1. Attaching Llama 3.3 to those clusterings is the natural next run — a better start gives the same judge a higher ceiling than 0.716. Then: cheaper embedding gates, false YES/NO error analysis, and tests beyond WhoIsWho.", "size": 13, "after": 8},
            {"text": "SELECTED REFERENCES", "size": 15, "bold": True, "color": RGBColor(0x00, 0x67, 0x47), "after": 3},
            {"text": "WhoIsWho AND benchmark (THUDM).  Wu et al. graph AND (co-author + refs + co-citation).  SPECTER2 (AllenAI).  Llama 3 family (Meta).  SND-all official WhoIsWho pipeline.", "size": 12, "after": 0},
        ],
    )

    foot = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(35.25), Inches(48), Inches(0.75))
    foot.fill.solid()
    foot.fill.fore_color.rgb = RGBColor(0x00, 0x67, 0x47)
    foot.line.fill.background()
    add_tb(
        s, 0.7, 35.35, 46.6, 0.50,
        [{"text": "USF REU Symposium  ·  December 4, 2026  ·  Bellini College of AI, Cybersecurity and Computing  ·  Supported by CRA UR2PhD, Florida High Tech Corridor, and Bellini College",
          "size": 13, "color": RGBColor(0xFF, 0xFF, 0xFF), "after": 0, "align": PP_ALIGN.CENTER}],
        align=PP_ALIGN.CENTER,
    )

    out = OUT / "Selective_LLM_Judgment_Author_Name_Disambiguation_Poster.pptx"
    prs.save(out)
    print("saved", out)
    return out


def fig_f1_preview():
    """Compact widescreen chart for the 16:9 preview slide (does not overwrite poster fig_f1.png)."""
    labels = ["W1\nWu graph", "R1\nRule merge", "T1\nThreshold", "P1\nLLM on W1", "S2\nLightGBM", "U2\nSPECTER2", "SND"]
    f1 = np.array([0.5959, 0.6236, 0.6484, 0.7159, 0.7330, 0.7575, 0.8851])
    lo = np.array([0.5682, 0.5943, 0.6228, 0.6922, 0.7097, 0.7336, 0.8665])
    hi = np.array([0.6229, 0.6530, 0.6736, 0.7392, 0.7559, 0.7812, 0.9027])
    face = [GRAY, GRAY, GRAY, GREEN, "#93C5FD", "#93C5FD", "#FDBA74"]
    edge = ["#4B5563", "#4B5563", "#4B5563", GREEN, NAVY, NAVY, RUST]
    fig, ax = plt.subplots(figsize=(12.2, 4.05), dpi=220)
    x = np.arange(len(labels))
    bars = ax.bar(x, f1, color=face, width=0.68, zorder=2, edgecolor=edge, linewidth=1.15)
    for i in (4, 5, 6):
        bars[i].set_hatch("///")
        bars[i].set_alpha(0.95)
    ax.errorbar(x, f1, yerr=[f1 - lo, hi - f1], fmt="none", ecolor=DARK, elinewidth=1.2, capsize=3.5, zorder=3)
    for i, v in enumerate(f1):
        ax.text(i, v + 0.035, f"{v:.3f}", ha="center", va="bottom", fontsize=12, fontweight="bold")
    ax.axvline(3.5, color="#9CA3AF", ls=":", lw=1.4, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim(0, 1.08)
    ax.set_xlim(-0.55, 6.55)
    ax.set_ylabel("Official per-name macro F1", fontsize=11, fontweight="bold")
    ax.tick_params(axis="y", labelsize=10)
    ax.axhline(0, color="#D1D5DB", lw=0.8)
    ax.text(1.5, 1.015, "Same judge on Wu  (this result)", ha="center", fontsize=10, fontweight="bold", color=GREEN)
    ax.text(5.5, 1.015, "Stronger bases  —  LLM not run yet", ha="center", fontsize=10, fontweight="bold", color=NAVY)
    ax.set_facecolor("white")
    fig.subplots_adjust(left=0.07, right=0.99, top=0.90, bottom=0.18)
    path = OUT / "fig_f1_preview.png"
    fig.savefig(path, dpi=220, facecolor="white", pad_inches=0.04)
    plt.close(fig)
    print("wrote", path.name)
    return path


def build_preview():
    fig_f1_preview()
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    s = prs.slides.add_slide(prs.slide_layouts[6])

    bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    bg.line.fill.background()

    left = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.22), Inches(7.5))
    left.fill.solid()
    left.fill.fore_color.rgb = RGBColor(0x00, 0x67, 0x47)
    left.line.fill.background()

    header = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.42))
    header.fill.solid()
    header.fill.fore_color.rgb = RGBColor(0xF4, 0xF8, 0xF6)
    header.line.fill.background()
    top = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.12))
    top.fill.solid()
    top.fill.fore_color.rgb = RGBColor(0x00, 0x67, 0x47)
    top.line.fill.background()

    add_tb(
        s, 0.48, 0.20, 12.5, 0.55,
        [{"text": "Selective Large Language Model Judgment for Author Name Disambiguation",
          "size": 24, "bold": True, "color": RGBColor(0x00, 0x67, 0x47), "after": 0}],
    )
    add_tb(
        s, 0.48, 0.72, 12.5, 0.28,
        [{"text": "Ishfat Abrar Islam  ·  Faculty Mentor: Ken Christensen  ·  University of South Florida",
          "size": 14, "color": RGBColor(0x4B, 0x55, 0x63), "after": 0}],
    )
    add_tb(
        s, 0.48, 1.00, 12.5, 0.34,
        [{"text": "Can an LLM decide when to merge author clusters — without supervised retraining?",
          "size": 18, "bold": True, "color": RGBColor(0x1F, 0x29, 0x37), "after": 0}],
    )

    add_pic(s, OUT / "fig_f1_preview.png", 0.42, 1.52, 12.50, 5.18)

    foot = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(6.78), Inches(13.333), Inches(0.72))
    foot.fill.solid()
    foot.fill.fore_color.rgb = RGBColor(0x00, 0x67, 0x47)
    foot.line.fill.background()
    add_tb(
        s, 0.48, 6.90, 12.5, 0.50,
        [{"text": "Find our poster  ·  An LLM plug-in lifts Wu from 0.60 to 0.72 F1  ·  Next we attach the same judge to stronger clusterings",
          "size": 16, "bold": True, "color": RGBColor(0xFF, 0xFF, 0xFF), "after": 0, "align": PP_ALIGN.CENTER}],
        align=PP_ALIGN.CENTER,
        anchor=MSO_ANCHOR.MIDDLE,
    )

    out = OUT / "One_Slide_Research_Preview.pptx"
    try:
        prs.save(out)
    except PermissionError:
        out = OUT / "One_Slide_Research_Preview_new.pptx"
        prs.save(out)
        print("original pptx is open; saved", out)
        return out
    print("saved", out)
    return out


if __name__ == "__main__":
    fig_problem()
    fig_pipeline()
    fig_f1()
    fig_pr()
    fig_ablation()
    fig_clusters()
    build_poster()
    build_preview()
    print("done")
