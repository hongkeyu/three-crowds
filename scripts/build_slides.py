"""Build slides/three_crowds_final.pptx (python-pptx). Figures come from figures/*.png.

Structure (6 min, 2 presenters): 1-5 Kevin (framing + method), 6-9 Osborn (results), appendix.
Speaker notes hold the script for each slide.
"""
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
OUT = ROOT / "slides" / "three_crowds_final.pptx"

INK = RGBColor(0x1F, 0x29, 0x33)       # dark slides / body text
PAPER = RGBColor(0xF7, 0xF5, 0xF0)     # light slides
MUTED = RGBColor(0x6B, 0x72, 0x80)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
PUBLIC = RGBColor(0xD1, 0x49, 0x5B)
ENTH = RGBColor(0xED, 0xAE, 0x49)
RESEARCH = RGBColor(0x00, 0x79, 0x8C)
NAVY = RGBColor(0x30, 0x63, 0x8E)
HEAD, BODY = "Georgia", "Calibri"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


# ------------------------------------------------------------------ helpers
def bg(slide, color):
    f = slide.background.fill
    f.solid()
    f.fore_color.rgb = color


def text(slide, x, y, w, h, runs, size=16, color=INK, font=BODY, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, spacing=1.1):
    """runs: str, or list of paragraphs; a paragraph is str or list of (text, overrides) tuples."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, 0)
    paras = [runs] if isinstance(runs, str) else runs
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        for chunk in ([(para, {})] if isinstance(para, str) else para):
            t, o = chunk if isinstance(chunk, tuple) else (chunk, {})
            r = p.add_run()
            r.text = t
            r.font.name = o.get("font", font)
            r.font.size = Pt(o.get("size", size))
            r.font.bold = o.get("bold", bold)
            r.font.italic = o.get("italic", False)
            r.font.color.rgb = o.get("color", color)
    return tb


def rect(slide, x, y, w, h, color, shape=MSO_SHAPE.RECTANGLE):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = color
    s.line.fill.background()
    s.shadow.inherit = False
    return s


def card(slide, x, y, w, h, accent, title, body, title_size=17, body_size=13, t_off=0.22, b_off=0.75):
    rect(slide, x, y, w, h, WHITE)
    rect(slide, x, y, 0.09, h, accent)
    text(slide, x + 0.3, y + t_off, w - 0.5, 0.5, title, size=title_size, bold=True, color=accent, font=HEAD)
    text(slide, x + 0.3, y + b_off, w - 0.5, h - b_off - 0.1, body, size=body_size)


def stat(slide, x, y, w, number, label, color, nsize=54):
    text(slide, x, y, w, nsize / 72 * 1.2, number, size=nsize, bold=True, color=color, font=HEAD)
    text(slide, x, y + nsize / 72 * 1.3, w, 0.8, label, size=13, color=MUTED)


def crowd_dots(slide, x, y, d=0.16, gap=0.1):
    for k, c in enumerate([PUBLIC, ENTH, RESEARCH]):
        rect(slide, x + k * (d + gap), y, d, d, c, MSO_SHAPE.OVAL)


def header(slide, kicker, title, dark=False):
    crowd_dots(slide, 0.6, 0.5)
    text(slide, 1.5, 0.43, 8, 0.3, kicker.upper(), size=11, bold=True, color=MUTED)
    text(slide, 0.6, 0.85, 12.1, 0.9, title, size=30, bold=True, font=HEAD, color=WHITE if dark else INK)


def footer(slide, n, speaker):
    text(slide, 0.6, 7.05, 6, 0.3, "Three Crowds, One Model · DS-GA 1007", size=10, color=MUTED)
    text(slide, 9.7, 7.05, 3.0, 0.3, f"{speaker}  ·  {n}", size=10, color=MUTED, align=PP_ALIGN.RIGHT)


def picture(slide, path, x, y, w=None, h=None):
    kw = {}
    if w:
        kw["width"] = Inches(w)
    if h:
        kw["height"] = Inches(h)
    return slide.shapes.add_picture(str(path), Inches(x), Inches(y), **kw)


def notes(slide, s):
    slide.notes_slide.notes_text_frame.text = s.strip()


def new(dark=False):
    s = prs.slides.add_slide(BLANK)
    bg(s, INK if dark else PAPER)
    return s


# ------------------------------------------------------------------ 1 title
s = new(dark=True)
crowd_dots(s, 0.9, 1.6, d=0.34, gap=0.18)
text(s, 0.9, 2.3, 11.5, 1.2, "Three Crowds, One Model", size=54, bold=True, font=HEAD, color=WHITE)
text(s, 0.9, 3.45, 11.5, 1.0,
     "How attention to a new LLM travels from the public to enthusiasts to researchers, 2023–2026",
     size=22, color=RGBColor(0xCB, 0xD2, 0xD9))
text(s, 0.9, 5.3, 11, 0.4, "Kevin Hong (kh4300)  ·  Osborn Wang (qw2167)", size=16, color=WHITE)
text(s, 0.9, 5.75, 11, 0.4, "DS-GA 1007 Programming for Data Science · Final presentation · December 2026",
     size=13, color=RGBColor(0x9A, 0xA5, 0xB1))
notes(s, """
[Kevin, ~15 s] Hi, we're Kevin and Osborn. When a new model like GPT-5 or DeepSeek-R1 comes out, people
notice it at very different speeds. We measured how fast, and in which order, three different crowds react.
""")

# ------------------------------------------------------------------ 2 framing
s = new()
header(s, "The idea", "Three crowds, three traces")
for k, (c, t, b) in enumerate([
    (PUBLIC, "Public", "Wikipedia pageviews of the brand\n50 article titles, daily, 2023 →\n\nmeasures awareness"),
    (ENTH, "Enthusiasts", "Battles on LMArena, whole platform\n253 leaderboard snapshots\n\nmeasures activity of model testers"),
    (RESEARCH, "Researchers", "Model names in arXiv abstracts\n548k CS papers, 2023 →\n\nmeasures research relevance"),
]):
    card(s, 0.6 + k * 4.1, 2.0, 3.8, 2.55, c, t, b, body_size=14)
text(s, 0.6, 4.85, 12.1, 0.4, "Arena ratings are our quality yardstick, not an attention signal:",
     size=14, bold=True)
text(s, 0.6, 5.2, 12.1, 0.4, "the platform, not the voter, decides which models appear in a battle.", size=14, color=MUTED)
for k, (q, t) in enumerate([("Q1", "Who responds first after a release, and how much later do the others follow?"),
                            ("Q2", "Do open-weight models get more research attention than closed ones?"),
                            ("Q3", "Which models are stars with one crowd but not the other?")]):
    text(s, 0.6 + k * 4.1, 5.85, 3.8, 1.0, [[(q + "  ", {"bold": True, "color": NAVY, "font": HEAD, "size": 16}),
                                            (t, {"size": 13})]])
footer(s, 2, "Kevin")
notes(s, """
[Kevin, ~40 s] Three crowds. The public: we use Wikipedia pageviews. Enthusiasts: people who test models on
LMArena. Researchers: we count model names in arXiv abstracts.
One design decision matters: on Arena you don't pick which models you vote on, the platform does. So a model's
vote count tells you about the platform's sampling, not about interest. New models, for example, are shown to
voters much more often while their rating settles. We use Arena ratings as a quality
yardstick, and only total platform traffic as the enthusiast signal.
Three questions: who reacts first, is there an open-weight premium, and who is a star with only one crowd.
""")

# ------------------------------------------------------------------ 3 pipeline
s = new()
header(s, "Method", "Four sources, one registry, one weekly panel")
srcs = [(PUBLIC, "Wikipedia API", "cached + rate-limited client\n(decorators), redirect stitching"),
        (ENTH, "Arena snapshots", "1.2M rows → weekly traffic\nfrom per-version vote diffs"),
        (ENTH, "Arena battles", "135k raw battles →\nBradley-Terry from scratch"),
        (RESEARCH, "arXiv dump, 5.6 GB", "generator + multiprocessing\nstream, 3.7 min on 4 cores")]
for k, (c, t, b) in enumerate(srcs):
    card(s, 0.6, 1.95 + k * 1.2, 4.0, 1.05, c, t, b, title_size=14, body_size=11, t_off=0.1, b_off=0.45)
for k in range(4):
    a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(4.75), Inches(2.3 + k * 1.2), Inches(0.55), Inches(0.35))
    a.fill.solid(); a.fill.fore_color.rgb = MUTED; a.line.fill.background()
rect(s, 5.45, 1.95, 3.3, 4.65, INK)
text(s, 5.7, 2.15, 2.9, 0.5, "ModelRegistry", size=20, bold=True, color=WHITE, font=HEAD)
text(s, 5.7, 2.75, 2.9, 3.7, ["16 brands → 62 families → versions", "",
                              "Arena name → family", "brand → Wikipedia titles", "text → families mentioned", "",
                              "YAML config + 74 pytest cases"],
     size=13, color=RGBColor(0xCB, 0xD2, 0xD9))
a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(8.9), Inches(4.1), Inches(0.55), Inches(0.35))
a.fill.solid(); a.fill.fore_color.rgb = MUTED; a.line.fill.background()
card(s, 9.6, 1.95, 3.1, 2.1, NAVY, "Weekly panel", "brand / family × week\nfor all three crowds\n+ release table (t = 0)",
     title_size=15, body_size=12)
card(s, 9.6, 4.3, 3.1, 2.3, NAVY, "Analyses", "Q1 event study + placebo\nQ2 open vs closed\nQ3 brand shares", title_size=15,
     body_size=12)
footer(s, 3, "Kevin")
notes(s, """
[Kevin, ~35 s] The pipeline. Four sources, each with its own Python problem: an API client with caching and
rate-limit decorators; Arena snapshots where we rebuild weekly traffic from vote-count differences; raw battles
where we re-implement the rating; and a 5.6 GB arXiv dump we stream with a generator and a process pool, never
loading it into memory.
Everything goes through one class, the ModelRegistry, because the three sources name models differently.
""")

# ------------------------------------------------------------------ 4 registry + accuracy
s = new()
header(s, "The hardest cleaning step", "One model, three spellings, many false friends")
rows = [("GPT-4o (2024-05-13)  ·  gpt-4o-2024-05-13", "→ gpt-4o", RESEARCH),
        ("“Claude AI (Sonnet 3.5)”, “Gemini~2.5 Flash”", "→ claude-3.5, gemini-2.5", RESEARCH),
        ("“a GLM with logit link”", "→ nothing (statistics)", PUBLIC),
        ("“the llama and alpaca populations”", "→ nothing (animals)", PUBLIC),
        ("“since Claude Shannon”", "→ nothing (person)", PUBLIC)]
for k, (a_, b_, c) in enumerate(rows):
    y = 2.0 + k * 0.72
    rect(s, 0.6, y, 7.2, 0.58, WHITE)
    rect(s, 0.6, y, 0.09, 0.58, c)
    text(s, 0.85, y + 0.15, 4.3, 0.4, a_, size=12)
    text(s, 5.15, y + 0.15, 2.6, 0.4, b_, size=12, bold=True, color=c)
text(s, 0.6, 5.75, 7.2, 1.0,
     "Accuracy measured on a fresh stratified sample of 220 abstracts, labelled by an LLM (Claude Fable 5.2, fixed "
     "prompt). Round 1 errors were used to fix the regexes; round 2 grades them.",
     size=11, color=MUTED)
stat(s, 8.5, 1.9, 4.2, "97.9%", "precision  [95.7, 99.5]", RESEARCH)
stat(s, 8.5, 3.75, 4.2, "82.5%", "recall, weighted by stratum  [72.6, 91.8]", NAVY)
text(s, 8.5, 5.6, 4.2, 1.2, "Misses are unusual spellings: LLaMa, LLAMA, claude-sonnet-4.5, bare \"GPT\".",
     size=12, color=MUTED)
footer(s, 4, "Kevin")
notes(s, """
[Kevin, ~40 s] Matching names is the hardest data-cleaning step. Arena changed its naming in 2026, so one
version has two names. Papers write "Sonnet 3.5" or "Gemini tilde 2.5" from LaTeX. And GLM is also a
generalized linear model, minimax is game theory, llama is an animal.
We measured accuracy on a stratified sample annotated by an LLM with a fixed prompt. We fixed
the regexes using round one, and graded on a fresh sample: 98% precision, 83% recall. The misses are unusual
spellings like LLaMa in odd casing.
""")

# ------------------------------------------------------------------ 5 BT
s = new()
header(s, "Trusting the yardstick", "Rebuilding the Arena leaderboard from raw battles")
picture(s, FIG / "bt_validation.png", 0.6, 1.85, h=4.95)
text(s, 7.0, 2.0, 5.7, 1.2, [[("Bradley–Terry, ", {"bold": True}), ("P(i beats j) = pᵢ / (pᵢ + pⱼ)", {})],
                             "fitted with the MM algorithm, ties = half a win, 100 bootstrap resamples for 95% CIs"],
     size=14)
stat(s, 7.0, 3.35, 2.8, "0.974", "Spearman ρ vs official\nsnapshot, 41 models", RESEARCH, nsize=40)
stat(s, 9.9, 3.35, 2.8, "400×+", "NumPy vs pure-Python\nloop, same result to 1e-11", NAVY, nsize=40)
text(s, 7.0, 5.6, 5.7, 1.0, "3.4 s → 0.008 s: the loop touches one battle at a time; the vectorised version updates "
     "all models at once on the n × n count matrix.", size=12, color=MUTED)
footer(s, 5, "Kevin")
notes(s, """
[Kevin, ~35 s] Before using Arena ratings as our quality yardstick, we wanted to know where the numbers come from.
We implemented Bradley-Terry from scratch: once as a plain Python loop, once vectorised in NumPy on the count
matrix. Ties count as half a win, and we bootstrap a hundred times for confidence intervals. Same result to 11 decimal places, more than 400 times faster. Our ranking matches the official one with Spearman
0.974. Osborn will now show what we found.
""")

# ------------------------------------------------------------------ 6 Q1
s = new()
header(s, "Q1 · Who responds first?", "The public reacts in days, researchers in months")
picture(s, FIG / "q1_event_study.png", 0.6, 1.8, w=12.1)
y = 5.75
stat(s, 0.6, y, 3.6, "≤ 1 week", "public peak: 1.8× baseline vs 1.2× in\nrandom weeks (p < 10⁻⁵), 42 releases", PUBLIC,
     nsize=30)
stat(s, 8.9, y, 3.8, "~12 weeks", "for research to reach half its peak\n[10, 15]; top-10 debuts ≈ 2× the peak",
     RESEARCH, nsize=30)
stat(s, 4.75, y, 3.95, "weak", "Arena traffic: models ship almost weekly,\nonly 10 quiet weeks as control (p = 0.03)",
     ENTH, nsize=30)
footer(s, 6, "Osborn")
notes(s, """
[Osborn, ~55 s] Q1, an event study over 57 releases: time zero is the release week. In each panel the line is
the median across releases, and the shaded band is the middle half.
Left: Wikipedia views jump in the release week and peak within a week, at about 1.8 times the baseline;
random weeks only give 1.2. That comparison is a placebo test: we took weeks far from any release and computed
the same bump, and real releases beat them with p below ten to the minus five.
Right: research attention builds slowly, about 12 weeks to half its peak, because papers take months.
And quality matters: models that debut in the Arena top 10 get about twice the research peak.
The middle panel is a negative result: since 2024 a model ships almost every week, so platform traffic can't be
tied to one release.
""")

# ------------------------------------------------------------------ 7 Q2
s = new()
header(s, "Q2 · Open-weight premium", "Research went open-weight; the frontier did not")
picture(s, FIG / "q2_open_share.png", 0.6, 1.85, w=7.6)
stat(s, 8.7, 1.9, 4.0, "29% → 68%", "open-weight share of arXiv model\nmentions, Jan 2024 → Oct 2026", RESEARCH,
     nsize=40)
stat(s, 8.7, 3.65, 4.0, "20–50%", "open-weight share of the Arena\ntop-10, no trend", MUTED, nsize=40)
text(s, 8.7, 5.4, 4.0, 1.4, "Publicly, DeepSeek is the only open-weight brand with mass attention.", size=12, color=MUTED)
footer(s, 7, "Osborn")
notes(s, """
[Osborn, ~40 s] Q2. The teal line is the share of model mentions in papers that go to open-weight models: from
29 percent in early 2024 to 68 percent now. The dashed line is the share of open models in the Arena top 10,
which stays between 20 and 50 percent with no trend. So researchers didn't follow quality, they followed access: you can
fine-tune and probe an open model. The public is different: DeepSeek is the only open brand with mass attention. Appendix A3 breaks this down by
Arena debut rank.
""")

# ------------------------------------------------------------------ 8 Q3
s = new()
header(s, "Q3 · Single-crowd stars", "Research favourites are invisible to the public")
picture(s, FIG / "q3_brands.png", 0.6, 1.75, h=5.15)
card(s, 7.4, 1.9, 5.3, 1.55, RESEARCH, "Research darlings", "Qwen, Llama, Gemma — all open-weight", body_size=14)
card(s, 7.4, 3.65, 5.3, 1.55, PUBLIC, "Public darlings", "Grok, MiniMax, Cohere, Kimi", body_size=14)
card(s, 7.4, 5.4, 5.3, 1.4, NAVY, "Our hypothesis, rejected", "“Gemini = public-high, research-low”: it sits "
     "slightly on the research side", body_size=13)
footer(s, 8, "Osborn")
notes(s, """
[Osborn, ~35 s] Q3: each dot is a brand, plotted by its share of public attention against its share of research attention,
on a log scale.
ChatGPT alone holds 87 percent of public views, so we read distance from the trend line, not raw ratios.
Above the line, research darlings: Qwen, Llama, Gemma, all open. Below, brands the public likes more:
Grok, MiniMax. DeepSeek and OpenAI sit right on the line: big with both crowds.
One of our proposal hypotheses was wrong: Gemini is not a public-only brand.
""")

# ------------------------------------------------------------------ 9 conclusions
s = new(dark=True)
header(s, "Takeaways", "What three crowds tell us about one model", dark=True)
for k, (c, t, b) in enumerate([
    (PUBLIC, "Days vs months", "The public peaks within a week;\nresearch needs ~12 weeks to half-peak."),
    (RESEARCH, "Quality still counts", "Top-10 Arena debuts earn about\ntwice the research attention."),
    (NAVY, "Access beats the frontier", "68% of research mentions are open-weight,\nvs ~40% of the Arena top 10."),
    (ENTH, "One release lifts the field", "In the DeepSeek-R1 week, public attention\njumped for 7 brands at once."),
]):
    x, y = 0.6 + (k % 2) * 6.15, 2.0 + (k // 2) * 2.3
    rect(s, x, y, 5.95, 2.0, RGBColor(0x2B, 0x37, 0x44))
    rect(s, x, y, 0.09, 2.0, c)
    text(s, x + 0.35, y + 0.25, 5.4, 0.5, t, size=20, bold=True, color=WHITE, font=HEAD)
    text(s, x + 0.35, y + 0.9, 5.4, 1.0, b, size=14, color=RGBColor(0xCB, 0xD2, 0xD9))
text(s, 0.6, 6.75, 12, 0.4, "Code: github.com/hongkeyu/three-crowds  ·  data links in appendix A6", size=12,
     color=RGBColor(0x9A, 0xA5, 0xB1))
notes(s, """
[Osborn, ~30 s] Four takeaways. Attention reaches the public in days and researchers in months. Quality still
counts: top-10 debuts get twice the research attention. But researchers follow access more than the frontier.
And one release can lift the whole field: in the DeepSeek-R1 week, public attention jumped for seven
brands at once. Thank you, happy to take questions.
""")

# ------------------------------------------------------------------ appendix
def appendix(title, img, caption, n, w=None, h=None, x=0.6, y=1.8):
    s = new()
    header(s, "Appendix", title)
    picture(s, FIG / img, x, y, w=w, h=h)
    text(s, 0.6, 6.55, 12.1, 0.45, caption, size=12, color=MUTED)
    footer(s, n, "Q&A")
    return s


appendix("A1 · Three-layer timelines for flagship brands", "timeline_flagships.png",
         "Wikipedia (red) vs arXiv (teal), z-scored, 4-week rolling. In the week of 2025-01-27 (DeepSeek-R1) public "
         "attention jumped for Llama, Mistral, Qwen, OpenAI, Anthropic and Kimi at the same time.", "A1", h=4.55, x=1.75)
appendix("A2 · Arena platform traffic", "arena_traffic.png",
         "New battles per week rebuilt from per-version vote-count diffs; grey lines = releases that debuted top-3. "
         "Releases are too frequent to attribute traffic to one of them.", "A2", h=4.5, x=0.75)
appendix("A3 · Research attention by Arena debut rank", "q2_bands.png",
         "Mean arXiv mentions per 1k CS papers in the 26 weeks after release. Open 2.9× closed in the top 5 "
         "(n = 4 open), reversed in ranks 6–15 (n = 5 closed).", "A3", h=4.6, x=3.2)
appendix("A4 · Data coverage", "eda_overview.png",
         "Families per paper (mean 1.21, 22% brand-only), share of CS papers naming a registry model over time, "
         "papers per family. Excluded from Q1: gpt-3.5 (pre-window), mistral-small, glm-4, aya, hunyuan "
         "(Arena debut > 180 days after the announcement).", "A4", w=12.1, y=2.3)

s = new()
header(s, "Appendix", "A5 · Limitations")
lim = [("Enthusiasts only at platform level", "per-model votes are allocated by the platform"),
       ("Extractor recall ≈ 83%", "misses are unusual spellings (LLaMa, claude-sonnet-4.5)"),
       ("Public layer is brand-level", "Wikipedia can't separate GPT-4o from GPT-5"),
       ("2026 release dates", "web sources, confidence column in config/release_dates.csv"),
       ("Overlapping releases", "placebo test against weeks ≥ 4 weeks from any release")]
for k, (a_, b_) in enumerate(lim):
    x, y = 0.6 + (k % 2) * 6.15, 1.95 + (k // 2) * 1.55
    card(s, x, y, 5.95, 1.35, NAVY, a_, b_, title_size=15, body_size=13)
footer(s, "A5", "Q&A")

s = new()
header(s, "Appendix", "A6 · Data sources")
src = [(PUBLIC, "Public · Wikipedia pageviews",
        "Wikimedia Pageviews REST API\nwikimedia.org/api/rest_v1/metrics/pageviews"),
       (ENTH, "Enthusiasts + quality · LMArena leaderboard",
        "253 snapshots, CC-BY-4.0\nhuggingface.co/datasets/lmarena-ai/leaderboard-dataset"),
       (NAVY, "Rating validation · LMArena raw battles",
        "135,634 battles, Apr–Jul 2025\nhuggingface.co/datasets/lmarena-ai/arena-human-preference-140k"),
       (RESEARCH, "Researchers · arXiv metadata",
        "2.9M papers, 5.6 GB, CC0\nkaggle.com/datasets/Cornell-University/arxiv")]
for k, (c, a_, b_) in enumerate(src):
    x, y = 0.6 + (k % 2) * 6.15, 1.95 + (k // 2) * 2.1
    card(s, x, y, 5.95, 1.85, c, a_, b_, title_size=15, body_size=12)
text(s, 0.6, 6.3, 12, 0.4, "Release dates: hand-curated, config/release_dates.csv in the repo", size=12, color=MUTED)
footer(s, "A6", "Q&A")

OUT.parent.mkdir(exist_ok=True)
prs.save(OUT)
print("wrote", OUT, len(prs.slides), "slides")
