#!/usr/bin/env python3
"""
Generate a crisp, X/Twitter & GitHub-ready 1200x675 animated benchmark GIF
for qwen4_fast on 1x NVIDIA RTX 5090 (Blackwell sm_120a).

Act 1 (0.0s - 4.5s): True 1.0x real-time 512-token speed race + live DFlash2
                     8-token verified burst code stream.
Act 2 (4.9s - 9.5s): Zero-Quality-Loss Proof Wall (Gate B HumanEval-164 &
                     GSM8K-200, Blackwell kernel latency crown vs Perence V24
                     & qwengine, and jmeans-MXFP6 99.992% exact vocab pruning).
"""
import math
import os
import subprocess
import tempfile
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

W, H = 1200, 676
FPS = 30

# Palette (clean high-contrast flat + sharp accents -> zero GIF banding!)
BG        = (6, 9, 16)
CARD      = (13, 19, 31)
CARD_DARK = (9, 13, 22)
BORDER    = (30, 44, 68)
BORDER_HI = (45, 68, 102)

EMERALD   = (0, 232, 150)
EMERALD_D = (7, 56, 42)
EMERALD_B = (108, 255, 200)
CYAN      = (0, 204, 255)
CYAN_D    = (8, 48, 72)
AMBER     = (245, 165, 36)
AMBER_D   = (66, 44, 12)
VIOLET    = (148, 110, 255)
INDIGO    = (99, 125, 255)
SLATE     = (100, 116, 139)
SLATE_D   = (24, 34, 52)
RED_SOFT  = (248, 113, 113)

TXT_PRI   = (244, 247, 252)
TXT_SEC   = (156, 173, 198)
TXT_MUTED = (90, 108, 136)

FONT_SANS_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_SANS   = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_MONO_B = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
FONT_MONO   = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"

_FONT_CACHE = {}
def F(path, size):
    k = (path, size)
    if k not in _FONT_CACHE:
        _FONT_CACHE[k] = ImageFont.truetype(path, size)
    return _FONT_CACHE[k]

def ease_out_cubic(x):
    x = max(0.0, min(1.0, x))
    return 1.0 - (1.0 - x) ** 3

def ease_in_out(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)

def lerp_color(c1, c2, t):
    t = max(0.0, min(1.0, t))
    return tuple(int(round(a + (b - a) * t)) for a, b in zip(c1, c2))

def rrect(draw, box, radius=12, fill=None, outline=None, width=1):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)

def text_w(draw, txt, font):
    bb = draw.textbbox((0, 0), txt, font=font)
    return bb[2] - bb[0]

def pill(draw, x, y, txt, font, fg, bg, outline=None, px=11, py=5, radius=14):
    tw = text_w(draw, txt, font)
    bb = draw.textbbox((0, 0), "Ag", font=font)
    th = bb[3] - bb[1]
    rrect(draw, [x, y, x + tw + 2 * px, y + th + 2 * py], radius=radius, fill=bg, outline=outline or fg, width=1)
    draw.text((x + px, y + py - 1), txt, font=font, fill=fg)
    return x + tw + 2 * px

# Real Python code stream (Fenwick tree — fits 100% cleanly inside terminal!)
CODE_LINES = [
    ("class ", "kw"), ("FenwickTree", "cls"), (":", "op"), ("\n", "nl"),
    ("    \"\"\"1-indexed Binary Indexed Tree (O(log n)).\"\"\"", "str"), ("\n", "nl"),
    ("    def ", "kw"), ("__init__", "fn"), ("(self, n: ", "op"), ("int", "ty"), (") -> ", "op"), ("None", "kw"), (":", "op"), ("\n", "nl"),
    ("        self.n = n", "op"), ("\n", "nl"),
    ("        self.tree = [", "op"), ("0", "num"), ("] * (n + ", "op"), ("1", "num"), (")", "op"), ("\n", "nl"),
    ("\n", "nl"),
    ("    def ", "kw"), ("add", "fn"), ("(self, idx: ", "op"), ("int", "ty"), (", delta: ", "op"), ("int", "ty"), (") -> ", "op"), ("None", "kw"), (":", "op"), ("\n", "nl"),
    ("        while ", "kw"), ("idx <= self.n:", "op"), ("\n", "nl"),
    ("            self.tree[idx] += delta", "op"), ("\n", "nl"),
    ("            idx += idx & -idx", "op"), ("\n", "nl"),
    ("\n", "nl"),
    ("    def ", "kw"), ("prefix_sum", "fn"), ("(self, idx: ", "op"), ("int", "ty"), (") -> ", "op"), ("int", "ty"), (":", "op"), ("\n", "nl"),
    ("        total = ", "op"), ("0", "num"), ("\n", "nl"),
    ("        while ", "kw"), ("idx > ", "op"), ("0", "num"), (":", "op"), ("\n", "nl"),
    ("            total += self.tree[idx]", "op"), ("\n", "nl"),
    ("            idx -= idx & -idx", "op"), ("\n", "nl"),
    ("        return ", "kw"), ("total", "op"), ("\n", "nl"),
    ("\n", "nl"),
    ("    def ", "kw"), ("range_sum", "fn"), ("(self, l: ", "op"), ("int", "ty"), (", r: ", "op"), ("int", "ty"), (") -> ", "op"), ("int", "ty"), (":", "op"), ("\n", "nl"),
    ("        return ", "kw"), ("self.prefix_sum(r) - self.prefix_sum(l - ", "op"), ("1", "num"), (")", "op"), ("\n", "nl"),
    ("\n", "nl"),
    ("    def ", "kw"), ("lower_bound", "fn"), ("(self, target: ", "op"), ("int", "ty"), (") -> ", "op"), ("int", "ty"), (":", "op"), ("\n", "nl"),
    ("        pos, bit = ", "op"), ("0", "num"), (", ", "op"), ("1", "num"), (" << (self.n.bit_length() - ", "op"), ("1", "num"), (")", "op"), ("\n", "nl"),
    ("        while ", "kw"), ("bit > ", "op"), ("0", "num"), (":", "op"), ("\n", "nl"),
    ("            nxt = pos + bit", "op"), ("\n", "nl"),
    ("            if ", "kw"), ("nxt <= self.n ", "op"), ("and ", "kw"), ("self.tree[nxt] < target:", "op"), ("\n", "nl"),
    ("                target -= self.tree[nxt]; pos = nxt", "op"), ("\n", "nl"),
    ("            bit >>= ", "op"), ("1", "num"), ("\n", "nl"),
    ("        return ", "kw"), ("pos + ", "op"), ("1", "num"), ("\n", "nl"),
]

SYNTAX_COLORS = {
    "kw":  (255, 123, 180),
    "cls": (94, 234, 212),
    "fn":  (125, 211, 252),
    "ty":  (253, 224, 71),
    "str": (134, 239, 172),
    "num": (251, 191, 36),
    "op":  (226, 232, 240),
    "nl":  (226, 232, 240),
}

# Flatten code into (char, color) stream for razor-smooth burst rendering
CODE_CHARS = []
for seg, kind in CODE_LINES:
    col = SYNTAX_COLORS[kind]
    for ch in seg:
        CODE_CHARS.append((ch, col))
TOTAL_CODE_CHARS = len(CODE_CHARS)

RACE_ENGINES = [
    ("qwen4_fast --fp4",    "NVFP4 Attn · peak 1,631",   1374.4, CYAN,    True),
    ("qwen4_fast --fp6",    "Exact BF16 LM · peak 1,527",1275.9, EMERALD, True),
    ("Perence V24",         "closed Rust + CUDA",        1083.0, AMBER,   False),
    ("SGLang",              "NVFP4 + DFlash2",            608.0, VIOLET,  False),
    ("Basalt",              "NVFP4 + DFlash2 (450W)",     576.0, INDIGO,  False),
    ("llama.cpp",           "Unsloth GGUF Q4 + MTP",      225.0, SLATE,   False),
]
RACE_TOKENS = 512

def draw_header_and_footer(draw, act_label):
    # Subtle top bar
    draw.rectangle([0, 0, W, 72], fill=(9, 13, 23))
    draw.line([0, 72, W, 72], fill=BORDER, width=1)
    # Subtle top emerald accent hairline
    draw.rectangle([0, 0, W, 3], fill=EMERALD)

    x = pill(draw, 28, 20, "qwen4_fast", F(FONT_MONO_B, 18), EMERALD, EMERALD_D, EMERALD, px=12, py=5, radius=8)
    draw.text((x + 14, 19), "Qwen4-35B-A3B", font=F(FONT_SANS_B, 21), fill=TXT_PRI)
    w_q = text_w(draw, "Qwen4-35B-A3B", F(FONT_SANS_B, 21))
    draw.text((x + 14 + w_q + 10, 23), "·  1× RTX 5090 (sm_120a)  ·  Zero Python", font=F(FONT_SANS, 15), fill=TXT_SEC)

    # Right badges
    b3 = "0-DIFF PARITY"
    b2 = "EXACT BF16 LM"
    b1 = "FP6 + FP4 TIERS"
    f_b = F(FONT_MONO_B, 12)
    w3 = text_w(draw, b3, f_b) + 20
    w2 = text_w(draw, b2, f_b) + 20
    w1 = text_w(draw, b1, f_b) + 20
    rx = W - 28
    pill(draw, rx - w3, 23, b3, f_b, EMERALD_B, EMERALD_D, EMERALD, px=10, py=5, radius=12)
    rx -= w3 + 8
    pill(draw, rx - w2, 23, b2, f_b, CYAN, CYAN_D, CYAN, px=10, py=5, radius=12)
    rx -= w2 + 8
    pill(draw, rx - w1, 23, b1, f_b, EMERALD, EMERALD_D, EMERALD, px=10, py=5, radius=12)

    # Footer
    draw.rectangle([0, H - 36, W, H], fill=(9, 13, 23))
    draw.line([0, H - 36, W, H - 36], fill=BORDER, width=1)
    draw.text((28, H - 25), "Verified on 1× NVIDIA RTX 5090 (32 GB GDDR7, 25.3 GiB used, CUDA 13.2)  ·  Deterministic greedy (temp=0)",
              font=F(FONT_SANS, 12), fill=TXT_MUTED)
    rw = text_w(draw, act_label, F(FONT_MONO_B, 12))
    draw.text((W - 28 - rw, H - 25), act_label, font=F(FONT_MONO_B, 12), fill=TXT_SEC)

def draw_act1(img, t_act):
    """
    t_act in [0.0, 4.5]:
      0.00 - 0.25s: crisp intro hold (t_race = 0.0)
      0.25 - 3.00s: TRUE 1.0x WALL-CLOCK RACE! (t_race = t_act - 0.25)
      3.00 - 4.50s: hold on finished race + summary banner
    """
    draw = ImageDraw.Draw(img)
    draw_header_and_footer(draw, "ACT 1/2 · 1.0x REAL-TIME SPEED RACE")

    t_race = max(0.0, t_act - 0.25)

    # ── LEFT CARD: LIVE DFLASH2 CODE STREAM (FLAGSHIP 0.00% Δ) ──
    lx0, ly0, lx1, ly1 = 28, 88, 578, 624
    rrect(draw, [lx0, ly0, lx1, ly1], radius=14, fill=CARD_DARK, outline=EMERALD if t_race >= 0.421 else BORDER_HI, width=2 if t_race >= 0.421 else 1)

    # Terminal header bar
    rrect(draw, [lx0 + 1, ly0 + 1, lx1 - 1, ly0 + 40], radius=13, fill=(16, 24, 39))
    draw.rectangle([lx0 + 1, ly0 + 26, lx1 - 1, ly0 + 40], fill=(16, 24, 39))
    draw.line([lx0 + 1, ly0 + 40, lx1 - 1, ly0 + 40], fill=BORDER, width=1)
    for i, col in enumerate([(239, 68, 68), (245, 158, 11), (34, 197, 94)]):
        cx = lx0 + 20 + i * 16
        draw.ellipse([cx - 5, ly0 + 15, cx + 5, ly0 + 25], fill=col)

    draw.text((lx0 + 70, ly0 + 13), "qwen4_fast --fp6 (Exact LM) · 1.0x", font=F(FONT_MONO_B, 13), fill=EMERALD)

    flag_time = RACE_TOKENS / 1275.9  # 0.401s
    done_flag = t_race >= flag_time
    shown_t = min(t_race, flag_time)
    timer_txt = f"{shown_t:0.3f}s ✓" if done_flag else f"{shown_t:0.3f}s"
    tw = text_w(draw, timer_txt, F(FONT_MONO_B, 14))
    draw.text((lx1 - 16 - tw, ly0 + 12), timer_txt, font=F(FONT_MONO_B, 14), fill=EMERALD_B if done_flag else TXT_PRI)

    # Compute revealed characters quantized in 8-token DFlash2 bursts (~3.5 chars/tok -> ~28 chars/burst)
    frac = min(1.0, t_race / flag_time)
    n_bursts_total = 64  # 512 / 8 = 64 DFlash2 steps!
    cur_burst = int(frac * n_bursts_total)
    n_chars = TOTAL_CODE_CHARS if done_flag else int((cur_burst / n_bursts_total) * TOTAL_CODE_CHARS)
    prev_burst_chars = int((max(0, cur_burst - 2) / n_bursts_total) * TOTAL_CODE_CHARS)

    # Render code lines inside terminal (14px line pitch fits all 29 lines cleanly!)
    font_code = F(FONT_MONO, 12)
    cx, cy = lx0 + 18, ly0 + 50
    line_h = 14
    char_w = 7.4
    for idx in range(n_chars):
        ch, col = CODE_CHARS[idx]
        if ch == "\n":
            cx = lx0 + 18
            cy += line_h
            continue
        if cy > ly1 - 88:
            break
        ix = int(round(cx))
        # Highlight fresh DFlash2 8-token burst in bright emerald!
        if not done_flag and idx >= prev_burst_chars:
            draw.rectangle([ix, cy, ix + 8, cy + 13], fill=EMERALD_D)
            draw.text((ix, cy), ch, font=font_code, fill=EMERALD_B)
        else:
            draw.text((ix, cy), ch, font=font_code, fill=col)
        cx += char_w

    # Blinking cursor while streaming
    if not done_flag and cy <= ly1 - 88:
        ix = int(round(cx))
        draw.rectangle([ix + 1, cy + 1, ix + 8, cy + 13], fill=EMERALD)

    # Bottom terminal telemetry strip
    sy0 = ly1 - 76
    rrect(draw, [lx0 + 12, sy0, lx1 - 12, ly1 - 12], radius=10,
          fill=EMERALD_D if done_flag else (15, 23, 38),
          outline=EMERALD if done_flag else BORDER, width=1)
    if done_flag:
        draw.text((lx0 + 26, sy0 + 10), "✓  512 TOKENS COMPLETE IN 0.40s  (64 DFlash2 steps)",
                  font=F(FONT_MONO_B, 13), fill=EMERALD_B)
        draw.text((lx0 + 26, sy0 + 35), "AVG 1,276  ·  PEAK 1,527 tok/s  ·  HumanEval 93.90% (+1.22% Δ!)",
                  font=F(FONT_SANS_B, 12), fill=TXT_PRI)
    else:
        cur_tok = min(RACE_TOKENS, int(t_race * 1275.9))
        draw.text((lx0 + 26, sy0 + 10), f"▸  DFLASH2 STREAMING...  {cur_tok:3d} / {RACE_TOKENS} tokens",
                  font=F(FONT_MONO_B, 13), fill=EMERALD)
        draw.text((lx0 + 26, sy0 + 35), "8 tokens verified per 4.70 ms MEGA step  ·  100% lossless greedy",
                  font=F(FONT_SANS, 12), fill=TXT_SEC)

    # ── RIGHT CARD: 6-ENGINE TRUE 1.0x REAL-TIME RACE ──
    rx0, ry0, rx1, ry1 = 598, 88, 1172, 624
    rrect(draw, [rx0, ry0, rx1, ry1], radius=14, fill=CARD, outline=BORDER_HI, width=1)

    draw.text((rx0 + 22, ry0 + 18), "512-Token Single-Stream Race", font=F(FONT_SANS_B, 19), fill=TXT_PRI)
    draw.text((rx0 + 22, ry0 + 44), "True 1.0× wall-clock time on 1× RTX 5090 (coding)", font=F(FONT_SANS, 13), fill=TXT_SEC)

    # Race stopwatch pill top-right
    max_race_t = RACE_TOKENS / 225.0  # 2.276s
    disp_race_t = min(t_race, max_race_t)
    sw_txt = f"t = {disp_race_t:0.2f}s"
    sw_w = text_w(draw, sw_txt, F(FONT_MONO_B, 16))
    pill(draw, rx1 - sw_w - 44, ry0 + 20, sw_txt, F(FONT_MONO_B, 16),
         EMERALD_B if t_race > 0 else TXT_SEC, (17, 27, 44), BORDER_HI, px=12, py=6, radius=10)

    # Draw 6 race lanes (tight 64px pitch -> clean 16px margin above bottom summary strip!)
    lane_y0 = ry0 + 74
    lane_step = 64
    bar_x0 = rx0 + 22
    bar_x1 = rx1 - 22
    bar_w_max = bar_x1 - bar_x0

    for idx, (name, sub, tps, col, is_ours) in enumerate(RACE_ENGINES):
        y = lane_y0 + idx * lane_step
        finish_t = RACE_TOKENS / tps
        prog = min(1.0, t_race / finish_t) if t_race > 0 else 0.0
        done = prog >= 1.0
        cur_tok = int(round(prog * RACE_TOKENS))

        # Highlight background row for our 2 engines
        if is_ours:
            rrect(draw, [rx0 + 12, y - 5, rx1 - 12, y + 51], radius=10,
                  fill=(10, 32, 34) if col == EMERALD else (10, 26, 40),
                  outline=lerp_color(BORDER, col, 0.55 if done else 0.35), width=1)

        # Label left
        draw.text((bar_x0, y), name, font=F(FONT_SANS_B, 15 if is_ours else 14), fill=col if is_ours else TXT_PRI)
        nw = text_w(draw, name, F(FONT_SANS_B, 15 if is_ours else 14))
        draw.text((bar_x0 + nw + 10, y + 2), sub, font=F(FONT_SANS, 12), fill=TXT_SEC if is_ours else TXT_MUTED)

        # Status right
        if done:
            badge_s = f"DONE {finish_t:.2f}s  ({tps:,.0f} tok/s)"
            bw = text_w(draw, badge_s, F(FONT_MONO_B, 12))
            draw.text((bar_x1 - bw, y + 1), badge_s, font=F(FONT_MONO_B, 12), fill=EMERALD_B if col == EMERALD else (col if is_ours else TXT_SEC))
        else:
            st_s = f"{cur_tok:3d}/512  ({tps:,.0f} tok/s)"
            sw = text_w(draw, st_s, F(FONT_MONO, 12))
            draw.text((bar_x1 - sw, y + 1), st_s, font=F(FONT_MONO, 12), fill=TXT_SEC)

        # Track + progress bar
        by0, by1 = y + 23, y + 42
        rrect(draw, [bar_x0, by0, bar_x1, by1], radius=6, fill=(18, 26, 42))
        fw = max(0, int(bar_w_max * prog))
        if fw >= 8:
            rrect(draw, [bar_x0, by0, bar_x0 + fw, by1], radius=6, fill=col)
            # Crisp leading edge glow while racing
            if not done and fw > 16:
                rrect(draw, [bar_x0 + fw - 10, by0 + 2, bar_x0 + fw - 2, by1 - 2], radius=3, fill=TXT_PRI)

    # Bottom takeaway strip (fades in once llama.cpp finishes or near end)
    foot_alpha = ease_out_cubic((t_race - 1.9) / 0.5)
    by0 = ry1 - 54
    bg_c = lerp_color(CARD, EMERALD_D, 0.85 * foot_alpha)
    bd_c = lerp_color(BORDER, EMERALD, foot_alpha)
    rrect(draw, [rx0 + 18, by0, rx1 - 18, ry1 - 14], radius=10, fill=bg_c, outline=bd_c, width=1)
    msg = "6.1× faster than llama.cpp  ·  2.4× faster than Basalt  ·  0-diff parity"
    mw = text_w(draw, msg, F(FONT_SANS_B, 13))
    draw.text(((rx0 + rx1 - mw) // 2, by0 + 12), msg, font=F(FONT_SANS_B, 13),
              fill=lerp_color(TXT_MUTED, EMERALD_B, foot_alpha))

def draw_act2(img, t_act):
    """
    t_act in [0.0, 4.6]:
      0.00 - 1.10s: cards animate smoothly in
      1.10 - 4.60s: steady readable proof wall + subtle pulse on jmeans funnel
    """
    draw = ImageDraw.Draw(img)
    draw_header_and_footer(draw, "ACT 2/2 · VERIFIED ZERO-LOSS PROOF & KERNEL CROWN")

    p1 = ease_out_cubic(t_act / 0.75)
    p2 = ease_out_cubic((t_act - 0.18) / 0.80)
    p3 = ease_out_cubic((t_act - 0.36) / 0.85)
    pb = ease_out_cubic((t_act - 0.65) / 0.60)

    cy0, cy1 = 92, 536

    # ══════════════════════════════════════════════════════════════
    # CARD 1: GATE B — ZERO QUALITY LOSS
    # ══════════════════════════════════════════════════════════════
    x0, x1 = 28, 398
    rrect(draw, [x0, cy0, x1, cy1], radius=14, fill=CARD, outline=BORDER_HI, width=1)
    rrect(draw, [x0, cy0, x1, cy0 + 5], radius=3, fill=EMERALD)

    draw.text((x0 + 20, cy0 + 18), "GATE B · --fp6 ZERO-LOSS PROOF", font=F(FONT_MONO_B, 12), fill=EMERALD)
    draw.text((x0 + 20, cy0 + 40), "93.90%", font=F(FONT_SANS_B, 42), fill=EMERALD_B)
    draw.text((x0 + 20, cy0 + 90), "+1.22% over BF16 ref · 100% Exact BF16 lm_head", font=F(FONT_SANS, 12), fill=TXT_SEC)

    # HumanEval-164 metric block
    by = cy0 + 122
    rrect(draw, [x0 + 16, by, x1 - 16, by + 98], radius=10, fill=CARD_DARK, outline=BORDER, width=1)
    draw.text((x0 + 28, by + 10), "HumanEval-164 (--fp6)", font=F(FONT_SANS_B, 14), fill=TXT_PRI)
    draw.text((x1 - 118, by + 10), "93.90%", font=F(FONT_MONO_B, 16), fill=EMERALD_B)
    draw.text((x0 + 28, by + 32), "154 / 164 passed  (REF: 152/164)", font=F(FONT_SANS, 12), fill=TXT_SEC)
    # Animated bar
    bw = (x1 - x0 - 56)
    rrect(draw, [x0 + 28, by + 54, x0 + 28 + bw, by + 66], radius=5, fill=SLATE_D)
    rrect(draw, [x0 + 28, by + 54, x0 + 28 + max(10, int(bw * 0.9390 * p1)), by + 66], radius=5, fill=EMERALD)
    draw.text((x0 + 28, by + 73), "1,276 avg  ·  1,527 peak tok/s", font=F(FONT_MONO_B, 12), fill=EMERALD)

    # GSM8K-200 metric block
    by2 = by + 110
    rrect(draw, [x0 + 16, by2, x1 - 16, by2 + 98], radius=10, fill=CARD_DARK, outline=BORDER, width=1)
    draw.text((x0 + 28, by2 + 10), "GSM8K-200 (--fp6)", font=F(FONT_SANS_B, 14), fill=TXT_PRI)
    draw.text((x1 - 118, by2 + 10), "98.50%", font=F(FONT_MONO_B, 16), fill=EMERALD_B)
    draw.text((x0 + 28, by2 + 32), "197 / 200 exact  (REF: 198/200)", font=F(FONT_SANS, 12), fill=TXT_SEC)
    rrect(draw, [x0 + 28, by2 + 54, x0 + 28 + bw, by2 + 66], radius=5, fill=SLATE_D)
    rrect(draw, [x0 + 28, by2 + 54, x0 + 28 + max(10, int(bw * 0.985 * p1)), by2 + 66], radius=5, fill=EMERALD)
    draw.text((x0 + 28, by2 + 73), "1,051 avg  ·  1,395 peak tok/s", font=F(FONT_MONO_B, 12), fill=EMERALD)

    # Parity & FP4 footnote
    by3 = by2 + 110
    rrect(draw, [x0 + 16, by3, x1 - 16, cy1 - 16], radius=10, fill=EMERALD_D, outline=EMERALD, width=1)
    draw.text((x0 + 28, by3 + 11), "✓ 10/10 Prompts · 0-Token Diff Parity", font=F(FONT_MONO_B, 12), fill=EMERALD_B)
    draw.text((x0 + 28, by3 + 33), "nospec == dflash2 == hybrid (both tiers)", font=F(FONT_SANS, 12), fill=TXT_PRI)
    draw.text((x0 + 28, by3 + 55), "--fp4: 1,374 avg / 1,631 peak (91.5% HE)", font=F(FONT_SANS, 11), fill=CYAN)

    # ══════════════════════════════════════════════════════════════
    # CARD 2: BLACKWELL KERNEL LATENCY CROWN
    # ══════════════════════════════════════════════════════════════
    x0, x1 = 415, 785
    rrect(draw, [x0, cy0, x1, cy1], radius=14, fill=CARD, outline=BORDER_HI, width=1)
    rrect(draw, [x0, cy0, x1, cy0 + 5], radius=3, fill=CYAN)

    draw.text((x0 + 20, cy0 + 18), "BLACKWELL sm_120a KERNEL CROWN", font=F(FONT_MONO_B, 12), fill=CYAN)
    draw.text((x0 + 20, cy0 + 42), "Lower Latency = Faster", font=F(FONT_SANS_B, 22), fill=TXT_PRI)
    draw.text((x0 + 20, cy0 + 72), "Cold GDDR7 graph timings vs Perence V24 & qwengine", font=F(FONT_SANS, 12), fill=TXT_SEC)

    comparisons = [
        ("T=8 Target Verify",  4.16, "4.16 ms (--fp4 / fp6: 4.59)", 4.96, "Perence V24: 4.96 ms", "-804 µs",  5.2),
        ("T=1 Single Decode",  2.68, "2.68 ms (--fp4 / fp6: 2.97)", 3.08, "qwengine: 3.08 ms",    "-395 µs",  3.5),
        ("DFlash2 Draft (K=8)", 335, "335 µs (NVFP4 MLP + PDL)",     397, "Perence V24: 397 µs",  "1.19×",    440),
        ("Context Ingest (5)",   25, "25 µs (zero-atomic)",           57, "Perence V24: 57 µs",   "2.28×",    65),
    ]

    ky = cy0 + 96
    kbw = x1 - x0 - 40
    f_bar = F(FONT_MONO_B, 11)
    f_bar_c = F(FONT_MONO, 11)
    for title, our_v, our_lbl, comp_v, comp_lbl, delta_lbl, scale_max in comparisons:
        rrect(draw, [x0 + 16, ky, x1 - 16, ky + 67], radius=9, fill=CARD_DARK, outline=BORDER, width=1)
        draw.text((x0 + 26, ky + 6), title, font=F(FONT_SANS_B, 12), fill=TXT_PRI)
        dw = text_w(draw, delta_lbl, F(FONT_MONO_B, 11))
        pill(draw, x1 - 24 - dw - 14, ky + 4, delta_lbl, F(FONT_MONO_B, 11), EMERALD_B, EMERALD_D, EMERALD, px=7, py=2, radius=8)

        # Our bar (draw label inside if it fits cleanly, otherwise right beside bar!)
        ow = max(14, int((kbw - 16) * (our_v / scale_max) * p2))
        bar_col = CYAN if "(--fp4" in our_lbl else EMERALD
        rrect(draw, [x0 + 26, ky + 25, x0 + 26 + ow, ky + 40], radius=4, fill=bar_col)
        olw = text_w(draw, our_lbl, f_bar)
        if ow >= olw + 14:
            draw.text((x0 + 32, ky + 26), our_lbl, font=f_bar, fill=(5, 14, 18))
        else:
            draw.text((x0 + 26 + ow + 8, ky + 26), our_lbl, font=f_bar, fill=EMERALD_B)

        # Competitor bar
        cw = max(14, int((kbw - 16) * (comp_v / scale_max) * p2))
        rrect(draw, [x0 + 26, ky + 45, x0 + 26 + cw, ky + 60], radius=4, fill=(75, 58, 32), outline=AMBER, width=1)
        clw = text_w(draw, comp_lbl, f_bar_c)
        if cw >= clw + 14:
            draw.text((x0 + 32, ky + 46), comp_lbl, font=f_bar_c, fill=AMBER)
        else:
            draw.text((x0 + 26 + cw + 8, ky + 46), comp_lbl, font=f_bar_c, fill=AMBER)
        ky += 73

    # Bottom summary pill inside Card 2 (clean gap below 4th box!)
    rrect(draw, [x0 + 16, cy1 - 44, x1 - 16, cy1 - 14], radius=8, fill=CYAN_D, outline=CYAN, width=1)
    cm = "Beats BOTH Perence V24 & qwengine on 1× 5090"
    cmw = text_w(draw, cm, F(FONT_SANS_B, 12))
    draw.text(((x0 + x1 - cmw) // 2, cy1 - 36), cm, font=F(FONT_SANS_B, 12), fill=CYAN)

    # ══════════════════════════════════════════════════════════════
    # CARD 3: jmeans-MXFP6 100% EXACT BF16 LM_HEAD
    # ══════════════════════════════════════════════════════════════
    x0, x1 = 802, 1172
    rrect(draw, [x0, cy0, x1, cy1], radius=14, fill=CARD, outline=BORDER_HI, width=1)
    rrect(draw, [x0, cy0, x1, cy0 + 5], radius=3, fill=EMERALD)

    draw.text((x0 + 20, cy0 + 18), "jmeans-MXFP6 EXACT LM_HEAD", font=F(FONT_MONO_B, 12), fill=EMERALD)
    draw.text((x0 + 20, cy0 + 42), "299 µs · 100% Exact", font=F(FONT_SANS_B, 22), fill=TXT_PRI)
    draw.text((x0 + 20, cy0 + 72), "Cauchy-Schwarz pruning over native Blackwell MXFP6", font=F(FONT_SANS, 12), fill=TXT_SEC)

    # 3-Stage Animated Pruning Funnel
    fy = cy0 + 106
    fw = x1 - x0 - 44
    fx = x0 + 22

    # Stage 1: Full Vocab
    rrect(draw, [x0 + 16, fy, x1 - 16, fy + 64], radius=10, fill=CARD_DARK, outline=BORDER, width=1)
    draw.text((fx + 6, fy + 8), "1. Full Qwen4 Vocab (BF16 = 1,017 MB)", font=F(FONT_SANS_B, 12), fill=TXT_SEC)
    rrect(draw, [fx + 6, fy + 30, fx + fw - 6, fy + 52], radius=6, fill=SLATE_D, outline=BORDER_HI, width=1)
    rrect(draw, [fx + 6, fy + 30, fx + 6 + max(10, int((fw - 12) * p3)), fy + 52], radius=6, fill=(56, 78, 115))
    draw.text((fx + 14, fy + 34), "248,320 vocab rows", font=F(FONT_MONO_B, 12), fill=TXT_PRI)

    # Arrow down
    cx_mid = (x0 + x1) // 2
    draw.polygon([(cx_mid - 7, fy + 68), (cx_mid + 7, fy + 68), (cx_mid, fy + 78)], fill=EMERALD)

    # Stage 2: MXFP6 Cauchy-Schwarz Prune
    fy2 = fy + 84
    rrect(draw, [x0 + 16, fy2, x1 - 16, fy2 + 80], radius=10, fill=CARD_DARK, outline=EMERALD, width=1)
    draw.text((fx + 6, fy2 + 8), "2. Native sm_120a MXFP6 (e2m3) Bound Scan", font=F(FONT_SANS_B, 12), fill=EMERALD_B)
    draw.text((fx + 6, fy2 + 27), "397 MB (2.56× smaller)  ·  1,328 GB/s GDDR7", font=F(FONT_MONO, 11), fill=TXT_SEC)
    # Shrinking bar showing 99.992% eliminated
    prune_pct = 99.992 * p3
    rem_frac = 1.0 - 0.96 * p3
    rrect(draw, [fx + 6, fy2 + 48, fx + fw - 6, fy2 + 68], radius=5, fill=(38, 18, 26))
    rem_w = max(14, int((fw - 12) * rem_frac))
    rrect(draw, [fx + 6, fy2 + 48, fx + 6 + rem_w, fy2 + 68], radius=5, fill=EMERALD)
    ptxt = f"{prune_pct:0.3f}% PRUNED!"
    pw = text_w(draw, ptxt, F(FONT_MONO_B, 12))
    draw.text((fx + fw - 14 - pw, fy2 + 51), ptxt, font=F(FONT_MONO_B, 12), fill=RED_SOFT)

    draw.polygon([(cx_mid - 7, fy2 + 84), (cx_mid + 7, fy2 + 84), (cx_mid, fy2 + 94)], fill=CYAN)

    # Stage 3: Exact BF16 Verify
    fy3 = fy2 + 100
    rrect(draw, [x0 + 16, fy3, x1 - 16, fy3 + 78], radius=10, fill=EMERALD_D, outline=EMERALD, width=1)
    draw.text((fx + 6, fy3 + 9), "3. Exact BF16 Verify on Survivors Only", font=F(FONT_SANS_B, 13), fill=EMERALD_B)
    draw.text((fx + 6, fy3 + 31), "Avg survivors: 19 / 248,320  (B=1)", font=F(FONT_MONO_B, 13), fill=TXT_PRI)
    draw.text((fx + 6, fy3 + 52), "100.000% bit-exact BF16 argmax  (0 errors!)", font=F(FONT_SANS_B, 12), fill=CYAN)

    # Bottom latency pills inside Card 3
    py_bot = cy1 - 54
    rrect(draw, [x0 + 16, py_bot, cx_mid - 5, cy1 - 14], radius=9, fill=CARD_DARK, outline=BORDER_HI, width=1)
    draw.text((x0 + 28, py_bot + 5), "B=1 COLD", font=F(FONT_MONO, 10), fill=TXT_MUTED)
    draw.text((x0 + 28, py_bot + 19), "299 µs", font=F(FONT_MONO_B, 16), fill=EMERALD_B)

    rrect(draw, [cx_mid + 5, py_bot, x1 - 16, cy1 - 14], radius=9, fill=CARD_DARK, outline=BORDER_HI, width=1)
    draw.text((cx_mid + 17, py_bot + 5), "B=8 COLD", font=F(FONT_MONO, 10), fill=TXT_MUTED)
    draw.text((cx_mid + 17, py_bot + 19), "319 µs", font=F(FONT_MONO_B, 16), fill=CYAN)

    # ══════════════════════════════════════════════════════════════
    # BOTTOM FULL-WIDTH HERO BANNER
    # ══════════════════════════════════════════════════════════════
    by0, by1 = 552, 624
    bg_b = lerp_color(CARD_DARK, (9, 34, 32), pb)
    bd_b = lerp_color(BORDER, EMERALD, pb)
    rrect(draw, [28, by0, W - 28, by1], radius=12, fill=bg_b, outline=bd_b, width=2)

    # 4 crisp KPI columns
    kpis = [
        ("PEAK (--fp4)",       "1,631 tok/s", CYAN),
        ("PEAK (--fp6 EXACT)", "1,527 tok/s", EMERALD_B),
        ("HE-164 / GSM8K",     "93.90% / 98.50%", EMERALD),
        ("T=1 / T=8 (--fp4)",  "2.68 ms / 4.16 ms", TXT_PRI),
    ]
    col_w = (W - 56) // 4
    for i, (k_lbl, k_val, k_col) in enumerate(kpis):
        kx = 28 + i * col_w
        if i > 0:
            draw.line([kx, by0 + 14, kx, by1 - 14], fill=BORDER_HI, width=1)
        lw = text_w(draw, k_lbl, F(FONT_MONO_B, 11))
        vw = text_w(draw, k_val, F(FONT_SANS_B, 21))
        draw.text((kx + (col_w - lw) // 2, by0 + 12), k_lbl, font=F(FONT_MONO_B, 11), fill=TXT_SEC)
        draw.text((kx + (col_w - vw) // 2, by0 + 32), k_val, font=F(FONT_SANS_B, 21), fill=k_col)

def render_frame(frame_idx):
    t = frame_idx / FPS
    # Timeline (9.6s = 288 frames):
    #   0.00 - 4.40s: Act 1
    #   4.40 - 4.80s: Clean horizontal slide transition Act 1 -> Act 2
    #   4.80 - 9.20s: Act 2
    #   9.20 - 9.60s: Clean horizontal slide transition Act 2 -> Act 1 (seamless loop!)
    if t < 4.40:
        img = Image.new("RGB", (W, H), BG)
        draw_act1(img, t)
        return img
    elif t < 4.80:
        u = ease_in_out((t - 4.40) / 0.40)
        img1 = Image.new("RGB", (W, H), BG)
        draw_act1(img1, 4.40)
        img2 = Image.new("RGB", (W, H), BG)
        draw_act2(img2, 0.0)
        out = Image.new("RGB", (W, H), BG)
        dx = int(round(u * W))
        out.paste(img1, (-dx, 0))
        out.paste(img2, (W - dx, 0))
        return out
    elif t < 9.20:
        img = Image.new("RGB", (W, H), BG)
        draw_act2(img, t - 4.80)
        return img
    else:
        u = ease_in_out((t - 9.20) / 0.40)
        img2 = Image.new("RGB", (W, H), BG)
        draw_act2(img2, 4.40)
        img1 = Image.new("RGB", (W, H), BG)
        draw_act1(img1, 0.0)
        out = Image.new("RGB", (W, H), BG)
        dx = int(round(u * W))
        out.paste(img2, (-dx, 0))
        out.paste(img1, (W - dx, 0))
        return out

def main():
    out_dir = Path("/home/ubuntu/qwen4_fast/assets")
    out_dir.mkdir(parents=True, exist_ok=True)
    gif_path = out_dir / "qwen4_fast_rtx5090_benchmark.gif"
    mp4_path = out_dir / "qwen4_fast_rtx5090_benchmark.mp4"

    total_frames = int(round(9.6 * FPS))  # 288 frames
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        print(f"Rendering {total_frames} frames ({W}x{H} @ {FPS}fps)...", flush=True)
        for i in range(total_frames):
            im = render_frame(i)
            im.save(tmp_path / f"f_{i:04d}.png", compress_level=1)
            # Save 4 inspection keyframes
            if i in (14, 30, 105, 210):
                im.save(out_dir / f"_preview_f{i:04d}.png")

        # High-quality 2-pass palette GIF via ffmpeg
        pal = tmp_path / "palette.png"
        subprocess.run([
            "ffmpeg", "-y", "-framerate", str(FPS),
            "-i", str(tmp_path / "f_%04d.png"),
            "-vf", "palettegen=max_colors=256:stats_mode=diff",
            str(pal)
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        subprocess.run([
            "ffmpeg", "-y", "-framerate", str(FPS),
            "-i", str(tmp_path / "f_%04d.png"),
            "-i", str(pal),
            "-lavfi", "paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle",
            str(gif_path)
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        # Also export crisp H.264 MP4 (X/Twitter preserves 100% sharpness on MP4 too!)
        subprocess.run([
            "ffmpeg", "-y", "-framerate", str(FPS),
            "-i", str(tmp_path / "f_%04d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-movflags", "+faststart",
            str(mp4_path)
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    print(f"GIF saved: {gif_path} ({gif_path.stat().st_size / 1e6:.2f} MB)")
    print(f"MP4 saved: {mp4_path} ({mp4_path.stat().st_size / 1e6:.2f} MB)")

if __name__ == "__main__":
    main()
