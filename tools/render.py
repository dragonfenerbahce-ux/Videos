"""Render a full video (visuals + captions + voice + ambience) from script.json.

Usage: python tools/render.py videos/<name>   (run tools/tts.py first)
Outputs: videos/<name>/video.mp4 and videos/<name>/thumbnail.jpg
"""
import json
import math
import os
import random
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FONTS = os.path.join(ROOT, "assets", "fonts")
W, H, FPS = 1920, 1080, 30
GAP = 0.45          # silence after each segment (s)
LEAD = 0.5          # silence before the first segment (s)
SCALE = 1.12        # background oversize for Ken Burns motion

GOLD = (232, 195, 114)
GOLD_D = (176, 132, 58)
WHITE = (245, 242, 235)
INK = (16, 14, 10)
BESMELE = "بِسْمِ اللَّهِ الرَّحْمَنِ الرَّحِيمِ"


def font(name, size):
    return ImageFont.truetype(os.path.join(FONTS, name + ".ttf"), size)


# ---------------------------------------------------------------- drawing helpers
def text_size(f, s, **kw):
    b = ImageDraw.Draw(Image.new("L", (1, 1))).textbbox((0, 0), s, font=f, **kw)
    return b[2] - b[0], b[3] - b[1], b


def fit_font(name, s, max_w, start):
    size = start
    while size > 20:
        f = font(name, size)
        if text_size(f, s)[0] <= max_w:
            return f
        size -= 4
    return font(name, size)


def wrap(f, s, max_w):
    lines, cur = [], ""
    for w in s.split():
        t = (cur + " " + w).strip()
        if text_size(f, t)[0] <= max_w or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def draw_text(layer, xy, s, f, fill, glow=None, glow_r=18, stroke=0, stroke_fill=None,
              anchor="mm", **kw):
    """Draw text with optional soft glow onto an RGBA layer."""
    if glow:
        g = Image.new("RGBA", layer.size, (0, 0, 0, 0))
        ImageDraw.Draw(g).text(xy, s, font=f, fill=glow + (255,), anchor=anchor,
                               stroke_width=stroke + 4, stroke_fill=glow + (255,), **kw)
        g = g.filter(ImageFilter.GaussianBlur(glow_r))
        a = np.array(g)
        a[..., 3] = (a[..., 3] * 0.75).astype(np.uint8)
        layer.alpha_composite(Image.fromarray(a))
    ImageDraw.Draw(layer).text(xy, s, font=f, fill=fill, anchor=anchor, stroke_width=stroke,
                               stroke_fill=stroke_fill, **kw)


def ornament(d, cx, y, half=260, color=GOLD + (220,)):
    d.line([(cx - half, y), (cx - 22, y)], fill=color, width=3)
    d.line([(cx + 22, y), (cx + half, y)], fill=color, width=3)
    d.polygon([(cx, y - 12), (cx + 12, y), (cx, y + 12), (cx - 12, y)], fill=color)


# ---------------------------------------------------------------- backgrounds
def star_points(cx, cy, r, rot=0.0):
    pts = []
    for i in range(16):
        rr = r if i % 2 == 0 else r * 0.62
        a = rot + i * math.pi / 8
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    return pts


def make_background(seed, tint):
    rnd = random.Random(seed)
    bw, bh = int(W * SCALE), int(H * SCALE)
    yy, xx = np.mgrid[0:bh, 0:bw].astype(np.float32)
    cx, cy = bw * rnd.uniform(0.4, 0.6), bh * 0.38
    d = np.sqrt(((xx - cx) / bw) ** 2 + ((yy - cy) / bh) ** 2)
    base = np.clip(1.0 - d * 1.55, 0, 1) ** 1.6
    c0 = np.array([5, 8, 14], np.float32)
    c1 = np.array(tint, np.float32)
    img = c0 + base[..., None] * (c1 - c0)
    im = Image.fromarray(img.clip(0, 255).astype(np.uint8)).convert("RGBA")

    # faint geometric 8-point star lattice
    pat = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    pd = ImageDraw.Draw(pat)
    step = 170
    for gy in range(-step, bh + step, step):
        for gx in range(-step, bw + step, step):
            off = step / 2 if (gy // step) % 2 else 0
            pd.polygon(star_points(gx + off, gy, 62), outline=GOLD + (34,), width=2)
            pd.ellipse([gx + off - 5, gy - 5, gx + off + 5, gy + 5], outline=GOLD + (28,))
    mask = Image.fromarray((np.clip(1.0 - d * 1.4, 0, 1) * 255).astype(np.uint8))
    pat.putalpha(Image.fromarray((np.array(pat)[..., 3] * (np.array(mask) / 255.0)).astype(np.uint8)))
    im.alpha_composite(pat)

    # god rays from the top
    rays = Image.new("L", (bw, bh), 0)
    rd = ImageDraw.Draw(rays)
    ox = cx + rnd.uniform(-200, 200)
    for _ in range(7):
        a = rnd.uniform(-0.55, 0.55) + math.pi / 2
        spread = rnd.uniform(0.03, 0.08)
        L = bh * 1.6
        rd.polygon([(ox, -50), (ox + L * math.cos(a - spread), L * math.sin(a - spread)),
                    (ox + L * math.cos(a + spread), L * math.sin(a + spread))],
                   fill=rnd.randint(18, 40))
    rays = rays.filter(ImageFilter.GaussianBlur(40))
    ray_col = Image.new("RGBA", (bw, bh), (255, 226, 160, 0))
    ray_col.putalpha(rays)
    im.alpha_composite(ray_col)

    # vignette
    v = np.clip((d - 0.25) * 1.6, 0, 1) ** 1.3
    vig = np.zeros((bh, bw, 4), np.uint8)
    vig[..., 3] = (v * 235).astype(np.uint8)
    im.alpha_composite(Image.fromarray(vig))
    return im.convert("RGB")


TINTS = [(26, 52, 66), (40, 34, 22), (18, 40, 44), (34, 28, 48), (20, 46, 38)]


# ---------------------------------------------------------------- scene foregrounds
def fg_title(v):
    L = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(L)
    f_top = fit_font("montserrat900", v["top"], 1300, 70)
    f_big = fit_font("montserrat900", v["big"], 1600, 220)
    f_box = fit_font("montserrat900", v["box"], 1100, 96)
    draw_text(L, (W // 2, 250), v["top"], f_top, WHITE, glow=(0, 0, 0), glow_r=12, stroke=3,
              stroke_fill=INK)
    draw_text(L, (W // 2, 430), v["big"], f_big, WHITE, glow=GOLD_D, glow_r=28, stroke=6,
              stroke_fill=INK)
    bw_, bh_, _ = text_size(f_box, v["box"])
    pad = 34
    d.rounded_rectangle([W // 2 - bw_ // 2 - pad, 610 - bh_ // 2 - 26, W // 2 + bw_ // 2 + pad,
                         610 + bh_ // 2 + 26], radius=14, fill=GOLD + (255,))
    d.text((W // 2, 610), v["box"], font=f_box, fill=INK, anchor="mm")
    return L


def fg_keyword(v):
    L = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    f_big = fit_font("cinzel900", v["word"], 1650, 170)
    draw_text(L, (W // 2, 400), v["word"], f_big, GOLD, glow=GOLD_D, glow_r=30, stroke=2,
              stroke_fill=(90, 66, 28))
    d = ImageDraw.Draw(L)
    ornament(d, W // 2, 530)
    if v.get("sub"):
        f_sub = fit_font("montserrat700", v["sub"], 1500, 60)
        draw_text(L, (W // 2, 620), v["sub"], f_sub, WHITE, glow=(0, 0, 0), glow_r=10)
    return L


def fg_quote(v):
    L = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    f = font("montserrat700", 56)
    lines = wrap(f, v["text"], 1320)
    while len(lines) > 5:
        f = font("montserrat700", f.size - 4)
        lines = wrap(f, v["text"], 1320)
    lh = int(f.size * 1.38)
    box_h = lh * len(lines) + 230
    top = max(110, 470 - box_h // 2)
    card = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    cd = ImageDraw.Draw(card)
    cd.rounded_rectangle([230, top, W - 230, top + box_h], radius=28, fill=(6, 10, 16, 190),
                         outline=GOLD + (200,), width=3)
    cd.rounded_rectangle([246, top + 16, W - 246, top + box_h - 16], radius=20,
                         outline=GOLD + (70,), width=1)
    L.alpha_composite(card)
    d = ImageDraw.Draw(L)
    d.text((300, top + 18), "“", font=font("cinzel900", 190), fill=GOLD + (230,), anchor="la")
    y = top + 105
    for ln in lines:
        draw_text(L, (W // 2, y + lh // 2), ln, f, WHITE)
        y += lh
    ornament(d, W // 2, y + 30, half=180)
    d.text((W // 2, y + 80), v["ref"], font=font("montserrat700", 36), fill=GOLD, anchor="mm")
    return L


def fg_besmele(v):
    L = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    f = font("amiri700", 150)
    draw_text(L, (W // 2, 390), BESMELE, f, GOLD, glow=GOLD_D, glow_r=34, direction="rtl")
    d = ImageDraw.Draw(L)
    ornament(d, W // 2, 560, half=320)
    if v.get("caption"):
        draw_text(L, (W // 2, 645), v["caption"], fit_font("montserrat700", v["caption"], 1500, 58),
                  WHITE, glow=(0, 0, 0), glow_r=10)
    return L


def fg_number_static(v):
    L = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(L)
    ornament(d, W // 2, 600, half=300)
    draw_text(L, (W // 2, 690), v["label"], fit_font("montserrat700", v["label"], 1500, 64), WHITE,
              glow=(0, 0, 0), glow_r=10)
    return L


def number_layer(value_text):
    L = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw_text(L, (W // 2, 390), value_text, font("cinzel900", 330), GOLD, glow=GOLD_D, glow_r=40,
              stroke=3, stroke_fill=(90, 66, 28))
    return L


def fg_end(v):
    L = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(L)
    f = font("montserrat900", 120)
    tw, th, _ = text_size(f, v["text"])
    d.rounded_rectangle([W // 2 - tw // 2 - 60, 400 - th // 2 - 44, W // 2 + tw // 2 + 60,
                         400 + th // 2 + 44], radius=26, fill=(204, 30, 36, 255))
    d.text((W // 2, 400), v["text"], font=f, fill=WHITE, anchor="mm")
    ornament(d, W // 2, 560, half=300)
    draw_text(L, (W // 2, 640), v["sub"], font("montserrat700", 58), WHITE, glow=(0, 0, 0),
              glow_r=10)
    return L


FG = {"title": fg_title, "keyword": fg_keyword, "quote": fg_quote, "besmele": fg_besmele,
      "number": fg_number_static, "end": fg_end}


# ---------------------------------------------------------------- captions
def caption_groups(text, words, seg_end):
    """Split word timings into on-screen caption groups (<=5 words, break at punctuation)."""
    cursor, marked = 0, []
    for w in words:
        i = text.find(w["text"], cursor)
        if i < 0:
            marked.append((w, False))
            continue
        cursor = i + len(w["text"])
        nxt = text[cursor:cursor + 1]
        marked.append((w, nxt in ".,?!:;"))
    groups, cur = [], []
    for w, brk in marked:
        cur.append(w)
        if brk or len(cur) >= 5 or sum(len(x["text"]) + 1 for x in cur) > 30:
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    out = []
    for gi, g in enumerate(groups):
        end = groups[gi + 1][0]["start"] if gi + 1 < len(groups) else seg_end
        out.append({"start": g[0]["start"], "end": end, "words": g})
    return out


CAP_FONT = None


def caption_image(group, active):
    global CAP_FONT
    if CAP_FONT is None:
        CAP_FONT = font("montserrat900", 62)
    f = CAP_FONT
    words = [w["text"].replace("i", "İ").replace("ı", "I").upper() for w in group["words"]]
    space = text_size(f, " ")[0] + 6
    widths = [text_size(f, w)[0] for w in words]
    total = sum(widths) + space * (len(words) - 1)
    L = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(L)
    y = 960
    x = W // 2 - total // 2
    d.rounded_rectangle([x - 34, y - 52, x + total + 34, y + 50], radius=18, fill=(0, 0, 0, 150))
    for i, (w, ww) in enumerate(zip(words, widths)):
        col = GOLD if i == active else WHITE
        d.text((x, y), w, font=f, fill=col, anchor="lm", stroke_width=3, stroke_fill=INK)
        x += ww + space
    return L


# ---------------------------------------------------------------- particles
class Dust:
    def __init__(self, seed, n=90):
        r = np.random.default_rng(seed)
        self.x = r.uniform(0, W, n)
        self.y = r.uniform(0, H, n)
        self.vx = r.uniform(-6, 6, n)
        self.vy = r.uniform(-22, -6, n)
        self.s = r.uniform(1.2, 3.6, n)
        self.ph = r.uniform(0, 6.28, n)
        self.sp = r.uniform(0.6, 1.8, n)

    def layer(self, t):
        L = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(L)
        xs = (self.x + self.vx * t) % W
        ys = (self.y + self.vy * t) % H
        a = (0.5 + 0.5 * np.sin(self.ph + t * self.sp)) * 170 + 20
        for x, y, s, al in zip(xs, ys, self.s, a):
            d.ellipse([x - s, y - s, x + s, y + s], fill=(255, 220, 150, int(al)))
        return L


# ---------------------------------------------------------------- segment render
def ease(x):
    x = min(max(x, 0.0), 1.0)
    return 1 - (1 - x) ** 3


def render_segment(args):
    idx, seg, timing, dur, out_path, global_t0 = args
    v = seg["visual"]
    bg = Image.open(os.path.join(os.path.dirname(out_path), f"bg_{idx:02d}.png"))
    fg = FG[v["type"]](v)
    groups = caption_groups(seg["text"], timing["words"], dur)
    dust = Dust(1000 + idx)
    cap_cache = {}
    bw, bh = bg.size
    direction = 1 if idx % 2 == 0 else -1
    nframes = int(round(dur * FPS))
    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium",
         "-crf", "19", "-pix_fmt", "yuv420p", out_path], stdin=subprocess.PIPE)
    num_cache = {}
    for fi in range(nframes):
        t = fi / FPS
        p = t / max(dur, 0.01)
        # Ken Burns: slow zoom + pan
        z = 1.03 + 0.09 * p if direction > 0 else 1.12 - 0.09 * p
        cw, ch = W * SCALE / z, H * SCALE / z
        cx = bw / 2 + direction * (p - 0.5) * (bw - cw) * 0.8
        cy = bh / 2
        x0 = min(max(cx - cw / 2, 0.0), bw - cw)
        y0 = min(max(cy - ch / 2, 0.0), bh - ch)
        box = (x0, y0, x0 + cw, y0 + ch)
        frame = bg.resize((W, H), Image.BILINEAR, box=box).convert("RGBA")
        frame.alpha_composite(dust.layer(global_t0 + t))

        # foreground fade/slide-in
        k = ease(t / 0.7)
        layer = fg
        if v["type"] == "number":
            target = int(v["value"])
            start_val = int(v.get("from", 0))
            cnt = int(round(start_val + (target - start_val) * ease(t / 1.1)))
            if cnt not in num_cache:
                nl = number_layer(str(cnt))
                num_cache[cnt] = nl
            layer = fg.copy()
            layer.alpha_composite(num_cache[cnt])
        if v["type"] == "besmele":
            # reveal calligraphy right-to-left
            rev = ease(t / 1.6)
            layer = fg.copy()
            a = np.array(layer)
            cut = int(W - rev * W)
            a[:560, :cut, 3] = 0
            layer = Image.fromarray(a)
        if k < 1:
            a = np.array(layer)
            a[..., 3] = (a[..., 3] * k).astype(np.uint8)
            shifted = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            shifted.paste(Image.fromarray(a), (0, int((1 - k) * 40)))
            layer = shifted
        frame.alpha_composite(layer)

        # captions
        for gi, g in enumerate(groups):
            if g["start"] - 0.05 <= t < g["end"]:
                active = 0
                for wi, w in enumerate(g["words"]):
                    if t >= w["start"] - 0.03:
                        active = wi
                key = (gi, active)
                if key not in cap_cache:
                    cap_cache[key] = caption_image(g, active)
                frame.alpha_composite(cap_cache[key])
                break

        rgb = frame.convert("RGB")
        # dip-to-dark at segment edges
        edge = min(t / 0.25, (dur - t) / 0.25, 1.0)
        if edge < 1:
            arr = (np.asarray(rgb, np.float32) * (0.35 + 0.65 * max(edge, 0))).astype(np.uint8)
            rgb = Image.fromarray(arr)
        proc.stdin.write(rgb.tobytes())
    proc.stdin.close()
    proc.wait()
    return out_path


# ---------------------------------------------------------------- audio
def probe_duration(path):
    return float(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path]))


def make_ambience(path, total, boundaries, sr=44100):
    n = int(total * sr)
    t = np.arange(n) / sr
    rng = np.random.default_rng(7)
    sig = np.zeros(n, np.float32)
    for f0, amp in [(55.0, 0.5), (82.41, 0.32), (110.0, 0.22), (164.8, 0.08)]:
        lfo = 0.6 + 0.4 * np.sin(2 * np.pi * (0.03 + f0 / 5000) * t + f0)
        sig += (amp * lfo * np.sin(2 * np.pi * f0 * t)).astype(np.float32)
    # soft wind: low-passed noise
    noise = rng.standard_normal(n).astype(np.float32)
    k = 400
    wind = np.convolve(noise, np.ones(k) / k, mode="same") * 6
    sig += wind * (0.5 + 0.5 * np.sin(2 * np.pi * 0.05 * t)).astype(np.float32)
    # gentle whoosh on scene changes
    for b in boundaries:
        i0 = int((b - 0.35) * sr)
        ln = int(0.7 * sr)
        if i0 < 0 or i0 + ln > n:
            continue
        env = np.sin(np.linspace(0, np.pi, ln)) ** 2
        wn = np.convolve(rng.standard_normal(ln), np.ones(25) / 25, mode="same")
        sig[i0:i0 + ln] += (wn * env * 0.9).astype(np.float32)
    sig /= np.abs(sig).max() + 1e-6
    fade = int(2.0 * sr)
    sig[:fade] *= np.linspace(0, 1, fade)
    sig[-fade:] *= np.linspace(1, 0, fade)
    pcm = (sig * 0.9 * 32767).astype(np.int16)
    import wave
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


# ---------------------------------------------------------------- thumbnail
def make_thumbnail(spec, out):
    TW, TH = 1280, 720
    bg = make_background(42, (46, 36, 20)).resize((TW, TH), Image.LANCZOS).convert("RGBA")
    L = Image.new("RGBA", (TW, TH), (0, 0, 0, 0))
    # Besmele calligraphy with the last part faded out ("missing")
    cal = Image.new("RGBA", (TW, TH), (0, 0, 0, 0))
    draw_text(cal, (TW // 2, 210), BESMELE, font("amiri700", 120), GOLD, glow=GOLD_D, glow_r=26,
              direction="rtl")
    a = np.array(cal)
    grad = np.clip((np.arange(TW) - 330) / 420.0, 0, 1)  # left side (end of sentence) fades
    a[..., 3] = (a[..., 3] * (0.12 + 0.88 * grad[None, :])).astype(np.uint8)
    L.alpha_composite(Image.fromarray(a))
    th = spec["thumbnail"]
    d = ImageDraw.Draw(L)
    f_top = fit_font("montserrat900", th["top"], 1000, 54)
    draw_text(L, (TW // 2, 400), th["top"], f_top, WHITE, stroke=4, stroke_fill=INK,
              glow=(0, 0, 0), glow_r=10)
    f_big = fit_font("montserrat900", th["big"], 1180, 150)
    draw_text(L, (TW // 2, 510), th["big"], f_big, WHITE, stroke=6, stroke_fill=INK,
              glow=(0, 0, 0), glow_r=16)
    f_box = fit_font("montserrat900", th["box"], 700, 78)
    bw_, bh_, _ = text_size(f_box, th["box"])
    d.rounded_rectangle([TW // 2 - bw_ // 2 - 30, 635 - bh_ // 2 - 20, TW // 2 + bw_ // 2 + 30,
                         635 + bh_ // 2 + 20], radius=12, fill=GOLD + (255,))
    d.text((TW // 2, 635), th["box"], font=f_box, fill=INK, anchor="mm")
    bg.alpha_composite(L)
    bg.convert("RGB").save(out, quality=92)


# ---------------------------------------------------------------- main
def main(vdir):
    spec = json.load(open(os.path.join(vdir, "script.json"), encoding="utf-8"))
    bdir = os.path.join(vdir, "build")
    timings = json.load(open(os.path.join(bdir, "timings.json"), encoding="utf-8"))
    segs = spec["segments"]

    durs = [probe_duration(tm["audio"]) + GAP for tm in timings]
    durs[0] += LEAD
    # shift first segment's word timings by LEAD
    for w in timings[0]["words"]:
        w["start"] += LEAD
        w["end"] += LEAD

    for i in range(len(segs)):
        p = os.path.join(bdir, f"bg_{i:02d}.png")
        if not os.path.exists(p):
            make_background(i, TINTS[i % len(TINTS)]).save(p)

    starts = np.concatenate([[0], np.cumsum(durs)[:-1]])
    jobs = [(i, segs[i], timings[i], durs[i], os.path.join(bdir, f"part_{i:02d}.mp4"),
             float(starts[i])) for i in range(len(segs))]
    only = os.environ.get("ONLY")
    if only:
        jobs = [j for j in jobs if str(j[0]) in only.split(",")]
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
        for p in ex.map(render_segment, jobs):
            print("rendered", os.path.basename(p), flush=True)
    if only:
        return

    # video concat
    lst = os.path.join(bdir, "parts.txt")
    with open(lst, "w") as f:
        for i in range(len(segs)):
            f.write(f"file 'part_{i:02d}.mp4'\n")
    silent = os.path.join(bdir, "video_silent.mp4")
    subprocess.check_call(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                           "-i", lst, "-c", "copy", silent])

    # voice track: lead + seg + gap ...
    vlist = os.path.join(bdir, "voice.txt")
    sil = os.path.join(bdir, "sil_gap.wav")
    lead = os.path.join(bdir, "sil_lead.wav")
    for p, d_ in [(sil, GAP), (lead, LEAD)]:
        subprocess.check_call(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                               f"anullsrc=r=24000:cl=mono", "-t", str(d_), p])
    wavs = []
    for i, tm in enumerate(timings):
        wp = os.path.join(bdir, f"seg_{i:02d}.wav")
        subprocess.check_call(["ffmpeg", "-y", "-loglevel", "error", "-i", tm["audio"], "-ar",
                               "24000", "-ac", "1", wp])
        wavs.append(wp)
    with open(vlist, "w") as f:
        f.write("file 'sil_lead.wav'\n")
        for wp in wavs:
            f.write(f"file '{os.path.basename(wp)}'\nfile 'sil_gap.wav'\n")
    voice = os.path.join(bdir, "voice.wav")
    subprocess.check_call(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                           "-i", vlist, "-c", "pcm_s16le", voice])

    total = probe_duration(silent)
    amb = os.path.join(bdir, "ambience.wav")
    make_ambience(amb, total, list(np.cumsum(durs)[:-1]))

    out = os.path.join(vdir, "video.mp4")
    subprocess.check_call([
        "ffmpeg", "-y", "-loglevel", "error", "-i", silent, "-i", voice, "-i", amb,
        "-filter_complex",
        "[1:a]aresample=48000,highpass=f=70,acompressor=threshold=-18dB:ratio=3:attack=5:release=80,"
        "loudnorm=I=-15:TP=-1.5:LRA=9[v];"
        "[2:a]aresample=48000,volume=0.07[m];"
        "[v][m]amix=inputs=2:duration=first:normalize=0[a]",
        "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart", out])
    make_thumbnail(spec, os.path.join(vdir, "thumbnail.jpg"))
    print("done:", out, f"{total:.1f}s")


if __name__ == "__main__":
    main(sys.argv[1])
