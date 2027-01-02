"""Render the post as 1080x1350 (4:5) PNG slides with Pillow, plus caption.txt and post.json.

Look: light nude backgrounds, a different one for each post, with content on cards that grow to
fill the slide. A figure in a point ("71%", "$15") is pulled out large so it can be read at a glance.
"""

from __future__ import annotations

import re
import zlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image, ImageChops, ImageDraw, ImageFont

from .config import ROOT
from .models import Item, Post, Slide, Table
from .verify import closing_question

W, H = 1080, 1350
MARGIN = 72
CONTENT_W = W - 2 * MARGIN
TOP, BOTTOM = 64, H - 104  # header line, and where content must end
GAP = 24


@dataclass(frozen=True)
class Theme:
    name: str
    bg: tuple[int, int, int]
    card: tuple[int, int, int]
    soft: tuple[int, int, int]  # large decorative shapes
    accent: tuple[int, int, int]
    ink: tuple[int, int, int]


def _theme(name: str, *colors: str) -> Theme:
    return Theme(name, *(tuple(int(c[i:i + 2], 16) for i in (0, 2, 4)) for c in colors))


# Ordered so that neighbours differ clearly: consecutive posts sit side by side on the profile.
THEMES = [
    _theme("sand", "F1E4D3", "FBF5EC", "DDC4A4", "86471F", "2E211A"),
    _theme("blush", "F6DDD6", "FDF3F0", "E9B9AC", "983A35", "34201E"),
    _theme("sage", "E2E6D6", "F5F7EE", "BFCAA9", "46602F", "232A1C"),
    _theme("peach", "F9DCC4", "FEF3E9", "F0B78F", "9A4016", "351F14"),
    _theme("mauve", "E9DADD", "F8F1F2", "D0AFB7", "7B3858", "2F1E26"),
    _theme("honey", "F3E0B8", "FCF6E6", "E0BE78", "76500A", "2F2410"),
    _theme("mushroom", "E0D7CF", "F5F1ED", "C0AFA1", "5E4536", "2A221D"),
    _theme("rose", "F0D3CF", "FBEFED", "DDA49F", "8A2F45", "331B20"),
    _theme("latte", "E6D1BD", "F7EDE3", "CBA685", "6E3B22", "2E1E15"),
    _theme("oat", "EFEBDD", "FBFAF4", "D3CBAE", "5C5722", "28261A"),
]
_BY_NAME = {t.name: t for t in THEMES}


def next_theme(recent: list[str]) -> str:
    """The color used longest ago. `recent` lists earlier posts' colors, newest first."""
    unused = [t.name for t in THEMES if t.name not in recent]
    return unused[0] if unused else max(_BY_NAME, key=recent.index)


def theme_for(post: Post) -> Theme:
    """Posts made before themes existed get a color from their headline, so it stays the same."""
    return _BY_NAME.get(post.theme) or THEMES[zlib.crc32(post.headline.encode()) % len(THEMES)]


FONT_DIR = ROOT / "assets" / "fonts"
_WEIGHTS = {"display": "BricolageGrotesque-ExtraBold.ttf", "regular": "Inter-Regular.otf",
            "medium": "Inter-Medium.otf", "semibold": "Inter-SemiBold.otf", "bold": "Inter-Bold.otf"}
_FALLBACKS = ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "C:/Windows/Fonts/segoeui.ttf",
              "/System/Library/Fonts/Helvetica.ttc"]


@lru_cache(maxsize=512)
def font(weight: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in [FONT_DIR / _WEIGHTS[weight], *map(Path, _FALLBACKS)]:
        try:
            return ImageFont.truetype(str(path), size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def wrap(text: str, fnt, max_w: int) -> list[str]:
    """Greedy word wrap; words wider than the box are split by character."""
    lines: list[str] = []
    cur = ""
    for word in text.split():
        trial = f"{cur} {word}".strip()
        if fnt.getlength(trial) <= max_w:
            cur = trial
            continue
        if cur:
            lines.append(cur)
        while fnt.getlength(word) > max_w and len(word) > 1:
            cut = len(word) - 1
            while cut > 1 and fnt.getlength(word[:cut]) > max_w:
                cut -= 1
            lines.append(word[:cut])
            word = word[cut:]
        cur = word
    if cur:
        lines.append(cur)
    return lines or [""]


def fit(text: str, weight: str, max_w: int, max_h: int, start: int, min_size: int, spacing: float = 1.25):
    """Largest font size (start..min_size) whose wrapped text fits the box. Returns (font, lines, line_h).
    Sizes that would split a word in two are passed over while a smaller one can avoid it."""
    longest = max(text.split(), key=len, default="")
    for size in range(start, min_size - 1, -2):
        f = font(weight, size)
        if f.getlength(longest) > max_w and size - 2 >= min_size:
            continue
        lines = wrap(text, f, max_w)
        lh = int(size * spacing)
        if len(lines) * lh <= max_h:
            return f, lines, lh
    f = font(weight, min_size)
    lh = int(min_size * spacing)
    lines = wrap(text, f, max_w)
    max_lines = max(1, int(max_h // lh))
    if len(lines) > max_lines:  # still too long at the minimum size: truncate with an ellipsis
        lines = lines[:max_lines]
        while lines[-1] and f.getlength(lines[-1] + "…") > max_w:
            lines[-1] = lines[-1][:-1]
        lines[-1] = lines[-1].rstrip() + "…"
    return f, lines, lh


def domain(url: str) -> str:
    host = urlsplit(url).netloc.lower()
    return host[4:] if host.startswith("www.") else host


_MONEY_OR_SHARE = re.compile(
    r"[$€£]\d[\d,]*(?:\.\d+)?(?:\s?(?:million|billion|trillion|[KMB]\b))?"
    r"|(?<![\w.$€£-])\d[\d,]*(?:\.\d+)?(?:\s?%|x\b|[KMB]\b|\s(?:million|billion|trillion|percent)\b)")
_AMOUNT = re.compile(r"(?<![\w.$€£-])\d[\d,]*(?:\.\d+)?\s(?:minutes|hours|days|weeks|months|countries|languages|"
                     r"qubits|people|users|times)\b")


def key_figure(text: str) -> str:
    """The figure worth showing large, copied exactly as the sentence writes it, or "".
    Prices and percentages win over plain amounts."""
    found = [m.group(0) for m in _MONEY_OR_SHARE.finditer(text)] or [m.group(0) for m in _AMOUNT.finditer(text)]
    # "NIS 250M ($75M)": a bare 250M means little, so the amount that shows its currency wins.
    best = next((f for f in found if f[0] in "$€£"), found[0] if found else "")
    return best.replace(" percent", "%")


def _blend(a, b, share: float) -> tuple[int, int, int]:
    return tuple(round(x + (y - x) * share) for x, y in zip(a, b))


class Canvas:
    SS = 3  # shapes are drawn 3x larger and shrunk, because Pillow does not smooth their edges

    def __init__(self, theme: Theme):
        self.t = theme
        self.img = Image.new("RGB", (W, H), theme.bg)
        self.d = ImageDraw.Draw(self.img)

    def shape(self, kind: str, box, fill, **kw):
        """kind is a method name of ImageDraw such as "ellipse"; `width` draws an outline instead."""
        x0, y0, x1, y1 = (int(v) for v in box)
        s, width = self.SS, kw.pop("width", 0)
        mask = Image.new("L", ((x1 - x0) * s, (y1 - y0) * s), 0)
        style = {"outline": 255, "width": width * s} if width else {"fill": 255}
        if "radius" in kw:
            kw["radius"] *= s
        getattr(ImageDraw.Draw(mask), kind)([0, 0, mask.width - 1, mask.height - 1], **style, **kw)
        self.img.paste(fill, (x0, y0), mask.resize((x1 - x0, y1 - y0), Image.LANCZOS))

    def card(self, box, fill=None):
        self.shape("rounded_rectangle", box, fill or self.t.card, radius=34)

    def circle(self, cx, cy, r, fill, width=0):
        self.shape("ellipse", (cx - r, cy - r, cx + r, cy + r), fill, width=width)

    def lines(self, x, y, lines, fnt, lh, fill=None) -> int:
        for line in lines:
            self.d.text((x, y), line, font=fnt, fill=fill or self.t.ink)
            y += lh
        return y

    def header(self, brand: str, idx: int, total: int):
        """A story-style progress bar, so readers see how short the post is."""
        gap = 8
        seg = (CONTENT_W - gap * (total - 1)) / total
        for n in range(total):
            x = MARGIN + n * (seg + gap)
            self.shape("rounded_rectangle", (x, TOP, x + seg, TOP + 8), self.t.accent if n < idx else self.t.soft, radius=4)
        self.d.text((MARGIN, TOP + 28), brand, font=font("semibold", 28), fill=self.t.accent)

    def footer(self, left: str, right: str = ""):
        f = font("semibold", 26)
        room = CONTENT_W
        if right:
            self.d.text((W - MARGIN - f.getlength(right), H - 72), right, font=f, fill=self.t.accent)
            room -= int(f.getlength(right)) + 30
        if left:
            lf, ll, lh = fit(left, "medium", room, 32, 24, 18)
            self.lines(MARGIN, H - 71, ll, lf, lh)


# ---- cover art: one simple picture per kind of post -------------------------------------------------
def _art(c: Canvas, kind: str):
    t = c.t
    if kind == "comparison":  # two things that overlap
        c.circle(W - 470, 330, 190, t.soft)
        c.circle(W - 262, 330, 190, t.accent)
        big = [Image.new("L", (W * 2, 1200), 0) for _ in range(2)]
        for m, cx in zip(big, (W - 470, W - 262)):
            ImageDraw.Draw(m).ellipse([(cx - 190) * 2, 280, (cx + 190) * 2, 1040], fill=255)
        c.img.paste(t.card, (0, 0), ImageChops.darker(*big).resize((W, 600), Image.LANCZOS))
    elif kind == "quantum":  # an atom
        for angle in (0, 60, 120):
            big = Image.new("L", (1320, 1320), 0)
            ImageDraw.Draw(big).ellipse((60, 420, 1260, 900), outline=255, width=24)
            ring = big.rotate(angle, resample=Image.BICUBIC).resize((440, 440), Image.LANCZOS)
            c.img.paste(t.accent if angle == 0 else t.soft, (W - 520, 130), ring)
        c.circle(W - 300, 350, 46, t.accent)
        c.circle(W - 112, 306, 20, t.ink)
    elif kind == "company":  # rising blocks
        for n, h in enumerate((130, 220, 310, 400)):
            x = W - 560 + n * 124
            c.shape("rounded_rectangle", (x, 540 - h, x + 104, 540), t.accent if n == 3 else t.soft, radius=24)
    elif kind in ("model", "launch"):  # a small network
        pts = [(W - 500, 230), (W - 500, 450), (W - 300, 160), (W - 300, 340), (W - 300, 520), (W - 120, 340)]
        big = Image.new("L", (W * 2, 1200), 0)
        d = ImageDraw.Draw(big)
        for a, b in [(0, 2), (0, 3), (0, 4), (1, 2), (1, 3), (1, 4), (2, 5), (3, 5), (4, 5)]:
            d.line([(pts[a][0] * 2, pts[a][1] * 2), (pts[b][0] * 2, pts[b][1] * 2)], fill=255, width=12)
        c.img.paste(t.soft, (0, 0), big.resize((W, 600), Image.LANCZOS))
        for n, (x, y) in enumerate(pts):
            c.circle(x, y, 52 if n == 5 else 36, t.accent if n in (3, 5) else t.soft)
    else:  # news: a radar picking up a signal
        for r, w in ((230, 0), (165, 5), (95, 5)):
            c.circle(W - 290, 340, r, t.card if w else t.soft, width=w)
        c.shape("pieslice", (W - 520, 110, W - 60, 570), t.accent, start=285, end=335)
        c.circle(W - 290, 340, 20, t.ink)
        c.circle(W - 425, 265, 17, t.accent)


_TAG = {"launch": "New launch", "comparison": "Tool face-off", "news": "For builders", "quantum": "Quantum",
        "company": "Company update", "model": "New model"}


def _cover(c: Canvas, slide: Slide, kind: str, date_str: str):
    _art(c, kind)
    sub = slide.bullets[0] if slide.bullets else ""
    sf, sl, slh = fit(sub, "medium", CONTENT_W, 104, 38, 26)
    sub_h = len(sl) * slh + 28 if sub else 0
    tf, tl, tlh = fit(slide.title, "display", CONTENT_W, BOTTOM - 700 - sub_h, 124, 48, 1.06)
    y = BOTTOM - 16 - sub_h - len(tl) * tlh  # the words sit at the bottom, whatever their length
    f = font("bold", 30)
    c.shape("rounded_rectangle", (MARGIN, y - 86, MARGIN + f.getlength(_TAG[kind]) + 56, y - 28), c.t.accent, radius=29)
    c.d.text((MARGIN + 28, y - 76), _TAG[kind], font=f, fill=c.t.card)
    y = c.lines(MARGIN, y, tl, tf, tlh)
    if sub:
        c.lines(MARGIN, y + 28, sl, sf, slh)
    c.footer(date_str, "Swipe →")


# ---- inside slides ---------------------------------------------------------------------------------
def _heading(c: Canvas, title: str) -> int:
    """Draws the slide title and returns where the content starts."""
    f, lines, lh = fit(title, "display", CONTENT_W, 210, 82, 44, 1.08)
    return c.lines(MARGIN, 150, lines, f, lh) + 36


def _centered(c: Canvas, box, text: str, weight: str, start: int, low: int, spacing=1.32, fill=None):
    x0, y0, x1, y1 = box
    f, lines, lh = fit(text, weight, x1 - x0, y1 - y0, start, low, spacing)
    c.lines(x0, y0 + max(0, (y1 - y0 - len(lines) * lh) // 2), lines, f, lh, fill)


def _statement(c: Canvas, text: str, y: int):
    """One point owns the whole slide."""
    c.card((MARGIN, y, W - MARGIN, BOTTOM))
    x0, x1, pad = MARGIN + 56, W - MARGIN - 56, 56
    fig = key_figure(text)
    if fig:
        f, lines, lh = fit(fig, "display", x1 - x0, 230, 220, 90, 1.05)
        c.lines(x0, y + pad, lines, f, lh, c.t.accent)
        _centered(c, (x0, y + pad + lh * len(lines) + 20, x1, BOTTOM - pad), text, "medium", 60, 30)
    else:
        _centered(c, (x0, y + pad, x1, BOTTOM - pad), text, "display", 104, 34, 1.14)


def _cards(c: Canvas, rows: list[tuple[str, str]], y: int):
    """Stacked cards that share the free height. Each row is (label, text); the label may be ""."""
    n = len(rows)
    start = {1: 64, 2: 56, 3: 46}.get(n, 40)
    h = (BOTTOM - y - GAP * (n - 1)) // n
    size = start  # one text size for every card on the slide
    boxes = []
    for i, (label, text) in enumerate(rows):
        top, pad = y + i * (h + GAP), 34
        fig = key_figure(text)
        x0 = MARGIN + 44 + (290 if fig else 0)
        t0 = top + pad + (58 if label else 0)
        boxes.append((top, fig, label, text, (x0, t0, W - MARGIN - 44, top + h - pad)))
        bx = boxes[-1][4]
        size = min(size, fit(text, "medium", bx[2] - bx[0], bx[3] - bx[1], start, 22, 1.32)[0].size)
    for top, fig, label, text, bx in boxes:
        c.card((MARGIN, top, W - MARGIN, top + h))
        if label:
            f, lines, lh = fit(label, "bold", CONTENT_W - 88, 50, 40, 24)
            c.lines(MARGIN + 44, top + 34, lines, f, lh, c.t.accent)
        if fig:
            # A figure with a unit reads best on two lines: "9" over "minutes".
            num, _, unit = fig.partition(" ")
            f, _, lh = fit(num, "display", 256, 120, 104, 40, 1.05)
            uf, _, ulh = fit(unit, "bold", 256, 44, 34, 20)
            block = lh + (ulh if unit else 0)
            fy = bx[1] + max(0, (bx[3] - bx[1] - block) // 2)
            c.d.text((MARGIN + 44, fy), num, font=f, fill=c.t.accent)
            if unit:
                c.d.text((MARGIN + 46, fy + lh + 4), unit, font=uf, fill=c.t.ink)
        _centered(c, bx, text, "medium", size, 22)


def _table(c: Canvas, table: Table, y: int):
    n, pad = len(table.headers), 20
    if n == 2 and len(table.rows) <= 3:  # a small table is easier to read as cards
        _cards(c, [(r[0], r[1]) for r in table.rows], y)
        return
    first = int(CONTENT_W * (0.30 if n > 2 else 0.36))
    widths = [first] + [(CONTENT_W - first) // (n - 1)] * (n - 1)
    avail = BOTTOM - y
    rows = [table.headers, *table.rows]

    def heights(size: int) -> list[int]:
        lh = int(size * 1.28)
        return [max(len(wrap(cell, font("bold" if r == 0 or i == 0 else "medium", size), widths[i] - 2 * pad))
                    for i, cell in enumerate(row)) * lh + 2 * pad for r, row in enumerate(rows)]

    for size in range(40, 21, -2):
        # A word wider than its column would be cut in two, so keep shrinking until none is.
        whole = all(font("bold", size).getlength(w) <= widths[i] - 2 * pad
                    for row in rows for i, cell in enumerate(row) for w in cell.split())
        hs = heights(size)
        if sum(hs) <= avail and (whole or size == 22):
            hs = [h + (avail - sum(hs)) // len(table.rows) if r else h for r, h in enumerate(hs)]
            break
    else:  # too much text even when small: equal rows, and long cells end in an ellipsis
        hs = [avail // len(rows)] * len(rows)
    c.card((MARGIN, y, W - MARGIN, y + sum(hs)))
    c.shape("rounded_rectangle", (MARGIN, y, W - MARGIN, y + hs[0]), c.t.accent, radius=min(34, hs[0] // 2))
    for r, row in enumerate(rows):
        if r > 1:
            c.d.line([(MARGIN + pad, y), (W - MARGIN - pad, y)], fill=c.t.soft, width=2)
        x = MARGIN
        for i, cell in enumerate(row):
            _centered(c, (x + pad, y + 8, x + widths[i] - pad, y + hs[r] - 8), cell,
                      "bold" if r == 0 or i == 0 else "medium", size, 20, 1.28,
                      c.t.card if r == 0 else c.t.accent if i == 0 else c.t.ink)
            x += widths[i]
        y += hs[r]


def _content(c: Canvas, slide: Slide, footer: str):
    c.circle(W - 40, 110, 210, _blend(c.t.bg, c.t.soft, 0.4))
    c.header(c.brand, c.idx, c.total)
    y = _heading(c, slide.title)
    if slide.table:
        if slide.bullets:
            f, lines, lh = fit(" ".join(slide.bullets), "medium", CONTENT_W, 130, 34, 24)
            y = c.lines(MARGIN, y - 10, lines, f, lh) + 24
        _table(c, slide.table, y)
    elif len(slide.bullets) == 1:
        _statement(c, slide.bullets[0], y)
    elif slide.bullets:
        _cards(c, [("", b) for b in slide.bullets], y)
    c.footer(footer, "→")


def _glossary_slide(c: Canvas, post: Post):
    c.circle(W - 40, 110, 210, _blend(c.t.bg, c.t.soft, 0.4))
    c.header(c.brand, c.idx, c.total)
    y = _heading(c, "In plain words")
    if len(post.glossary) == 1:
        t = post.glossary[0]
        c.card((MARGIN, y, W - MARGIN, BOTTOM))
        f, lines, lh = fit(t.term[:1].upper() + t.term[1:], "display", CONTENT_W - 112, 240, 100, 44, 1.08)
        end = c.lines(MARGIN + 56, y + 56, lines, f, lh, c.t.accent)
        _centered(c, (MARGIN + 56, end + 30, W - MARGIN - 56, BOTTOM - 56), t.meaning, "medium", 64, 30)
    else:
        _cards(c, [(t.term[:1].upper() + t.term[1:], t.meaning) for t in post.glossary], y)
    c.footer("", "→")


def _take_slide(c: Canvas, post: Post):
    """The one opinion in the post, on a dark card so nobody mistakes it for reporting."""
    c.header(c.brand, c.idx, c.total)
    c.card((MARGIN, 150, W - MARGIN, BOTTOM), c.t.accent)
    c.d.text((MARGIN + 56, 210), "My take", font=font("bold", 40), fill=c.t.soft)
    _centered(c, (MARGIN + 56, 290, W - MARGIN - 56, BOTTOM - 70), post.take, "display", 104, 40, 1.14, c.t.card)
    c.footer("This is opinion. The facts are on the slides before.", "→")


def _sources_slide(c: Canvas, post: Post, items: list[Item], handle: str):
    c.header(c.brand, c.idx, c.total)
    room = min(130, 480 // max(1, len(items)))
    src_h = 84 + room * len(items) + 60
    split = BOTTOM - src_h
    c.card((MARGIN, 150, W - MARGIN, split - GAP), c.t.accent)
    c.d.text((MARGIN + 56, 200), "Your turn", font=font("bold", 34), fill=c.t.soft)
    _centered(c, (MARGIN + 56, 260, W - MARGIN - 56, split - GAP - 50), closing_question(post.caption) or "What do you make of this one?",
              "display", 96, 40, 1.1, c.t.card)
    c.card((MARGIN, split, W - MARGIN, BOTTOM))
    c.d.text((MARGIN + 40, split + 30), "Sources", font=font("bold", 34), fill=c.t.accent)
    y = split + 88
    for it in items:
        c.d.text((MARGIN + 40, y), domain(it.url), font=font("semibold", 26), fill=c.t.ink)
        f, lines, lh = fit(it.title, "regular", CONTENT_W - 80, max(28, room - 44), 26, 20)
        c.lines(MARGIN + 40, y + 34, lines, f, lh)
        y += room
    c.d.text((MARGIN + 40, BOTTOM - 50), "AI-assisted summary. Check the details at the source.",
             font=font("medium", 22), fill=c.t.ink)
    c.footer(f"Follow {handle or c.brand} for AI news you can build with")


def render_slides(post: Post, items: dict[str, Item], *, brand: str = "AI Radar", handle: str = "",
                  date_str: str = "") -> list[Image.Image]:
    cited = [items[i] for i in post.all_source_ids() if i in items] or list(items.values())
    theme, total = theme_for(post), len(post.slides) + bool(post.glossary) + bool(post.take) + 1
    images: list[Image.Image] = []

    def new() -> Canvas:
        c = Canvas(theme)
        c.brand, c.idx, c.total = brand, len(images) + 1, total
        images.append(c.img)
        return c

    for n, slide in enumerate(post.slides):
        c = new()
        if n == 0:
            c.header(brand, 1, total)
            _cover(c, slide, post.kind, date_str)
        else:
            doms = list(dict.fromkeys(domain(items[s].url) for s in slide.sources if s in items))
            _content(c, slide, ("Source: " + ", ".join(doms)) if doms else "")
    if post.glossary:
        _glossary_slide(new(), post)
    if post.take:
        _take_slide(new(), post)
    _sources_slide(new(), post, cited, handle)
    return images


def render_post(post: Post, items: dict[str, Item], out_dir: Path, *, brand: str = "AI Radar",
                handle: str = "", date_str: str = "") -> list[Path]:
    """Write slide_01.png ..., caption.txt and post.json into out_dir. Returns the PNG paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("slide_*.png"):
        old.unlink()
    paths = []
    for n, img in enumerate(render_slides(post, items, brand=brand, handle=handle, date_str=date_str), 1):
        p = out_dir / f"slide_{n:02d}.png"
        img.save(p)  # no optimize=True: slower for no visible gain
        paths.append(p)
    caption = post.caption.strip() + ("\n\n" + " ".join(post.hashtags) if post.hashtags else "")
    (out_dir / "caption.txt").write_text(caption + "\n", encoding="utf-8")
    (out_dir / "post.json").write_text(post.model_dump_json(indent=2), encoding="utf-8")
    return paths
