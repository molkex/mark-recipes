"""assemble_pancake_v9.py — Бесшовная сборка v9 (Chain-of-Frames: реальное замешивание + 0% скачков панкейка):
- Акт 1 (Хук, ~5.6с):
  0.00..2.10с: v9_finish_bite (разлом ТОЧНО ЭТОГО ЖЕ панкейка) + sound-off оффер «30 Г БЕЛКА · 2 МИНУТЫ В МИСКЕ»
  2.10..end:   Марк с миской и вилкой
- Акт 2 (Готовка, ~15.8с):
  Часть A: банан -> пюре -> яйцо -> творог -> овсянка + разрыхлитель (один штатив)
  Часть B:
    - v9_mix_real (ускоренная реальная физика замешивания: хлопья+желток+творог -> гладкое тесто!)
    - s5b_microwave (ставим в микроволновку)
    - m07_micro_glow (поднимается один пышный купол через стекло)
    - v9_finish_top (ОДИН непрерывный кадр без склеек: пар -> йогурт -> голубика -> мёд, 0% скачка панкейка!)
- Акт 3 (CTA, ~5.8с):
  Марк -> v9_finish_bite -> Марк.
- 1080x1920, 30 fps, -14 LUFS.
"""
import json, re, subprocess, tempfile
from pathlib import Path
import numpy as np
import soundfile as sf
import librosa
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import reel_pipe as rp

W = Path("work/pancake_v9")
V8 = Path("work/pancake_v8")
V7 = Path("work/pancake_v7")
OLD = Path("work/pancake")
MUSIC_SRC = Path("work/oats/music/take0.wav")
SCORE_OUT = W / "pancake_v9_score.wav"
OUT_MP4 = Path("out/pancake_v9.mp4")

rp.CAPTION_CASE = "upper"
FULL_VF = "scale=720:1280:flags=lanczos,setsar=1,fps=30"

LN = {
    "v7_hook": "Тридцать граммов белка за две минуты — прямо в миске, без сковороды.",
    "v7_cook_a": "Берём половину спелого банана и разминаем вилкой в пюре. Разбиваем яйцо, добавляем мягкий творог, овсянку и щепотку разрыхлителя.",
    "v7_cook_b": "Хорошо перемешиваем и ставим в микроволновку ровно на две минуты. Достаём горячий пышный панкейк, сверху йогурт, голубика и капля мёда.",
    "v7_cta": "Пиши ПАНКЕЙК в комменты за рецептом — и отправь другу, который пропускает завтрак.",
}

VOICE = (
    "highpass=f=80,equalizer=f=250:t=q:w=1:g=-2,equalizer=f=3500:t=q:w=1.2:g=2.5,"
    "acompressor=threshold=-20dB:ratio=3:attack=8:release=120:makeup=2,"
    "deesser=i=0.4:m=0.5:f=0.5,loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000"
)
ENC = ["-c:v", "libx264", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p",
       "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k"]


def run(cmd):
    rp.run(cmd)


def render_caption_png_v9(words: list[str], accent_set: set[str], style: dict, out_png: Path) -> None:
    W_px, H_px = 720, 1280
    img = Image.new("RGBA", (W_px, H_px), (0, 0, 0, 0))
    dummy = ImageDraw.Draw(img)
    joined = " ".join(words)
    fsize = 34 if len(joined) > 20 else 48
    font_bold = ImageFont.truetype(style["font_bold"], fsize)
    font_italic = ImageFont.truetype(style["font_italic"], fsize)
    accent_color = tuple(style["accent_color"])
    text_color = tuple(style["text_color"])

    tokens = []
    for w in words:
        clean = re.sub(r"[^а-яёa-z0-9]", "", w.lower())
        is_acc = clean in accent_set
        disp = re.sub(r"[^А-Яа-яЁёA-Za-z0-9\-·]", "", w).upper()
        if not disp:
            continue
        tokens.append((disp, is_acc, font_italic if is_acc else font_bold))

    space_w = 11
    total_w = sum(dummy.textbbox((0, 0), t[0], font=t[2])[2] for t in tokens) + space_w * max(0, len(tokens) - 1)

    shadow = Image.new("RGBA", (W_px, H_px), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow)
    draw = ImageDraw.Draw(img)

    x = (W_px - total_w) // 2
    y = 925
    for text, is_acc, font in tokens:
        fill = accent_color if is_acc else text_color
        sdraw.text((x + 3, y + 5), text, font=font, fill=(0, 0, 0, 200), stroke_width=5, stroke_fill=(0, 0, 0, 200))
        draw.text((x, y), text, font=font, fill=fill, stroke_width=4, stroke_fill=(15, 15, 15, 255))
        x += dummy.textbbox((0, 0), text, font=font)[2] + space_w

    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=5))
    Image.alpha_composite(shadow, img).save(out_png)


def find_word_start(words, stems, default_t, base_offset=0.0):
    for w in words:
        cl = re.sub(r"[^а-яёa-z0-9]", "", w["word"].lower())
        if any(cl.startswith(st) for st in stems):
            return max(0.0, w["start"] - base_offset)
    return default_t


def fit_timelapse(src: Path, out: Path, ss: float, src_span: float, target_dur: float, vol: float = 0.25):
    """Сжимает диапазон [ss, ss+src_span] клипа ровно в target_dur (плавный поварской таймлапс со звуком)."""
    src_dur = rp.probe_video(src)["duration"]
    span = min(src_span, max(0.3, src_dur - ss))
    speed = span / max(0.25, target_dur)
    # цепной atempo для любых speed (ffmpeg atempo поддерживает 0.5..2.0 за один фильтр)
    at = []
    rem = speed
    while rem > 2.0:
        at.append("atempo=2.0")
        rem /= 2.0
    while rem < 0.5:
        at.append("atempo=0.5")
        rem /= 0.5
    at.append(f"atempo={rem:.4f}")
    af = ",".join(at) + f",volume={vol},afade=t=in:d=0.02,afade=t=out:st={max(0.05, target_dur - 0.02):.3f}:d=0.02"
    vf = f"setpts=PTS/{speed:.5f},{FULL_VF}"
    run([
        "ffmpeg", "-y", "-ss", f"{ss:.3f}", "-t", f"{span:.3f}", "-i", str(src),
        "-vf", vf, "-af", af, "-t", f"{target_dur:.3f}", *ENC, str(out),
    ])


def make_broll_speed(src: Path, out: Path, ss: float, src_span: float, target_dur: float):
    src_dur = rp.probe_video(src)["duration"]
    span = min(src_span, max(0.3, src_dur - ss))
    speed = span / max(0.25, target_dur)
    run([
        "ffmpeg", "-y", "-ss", f"{ss:.3f}", "-t", f"{span:.3f}", "-i", str(src),
        "-vf", f"setpts=PTS/{speed:.5f},{FULL_VF}", "-an", "-t", f"{target_dur:.3f}",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p", str(out),
    ])


def build_continuous_score(hook_dur: float, cook_dur: float, outro_dur: float):
    y_mono, sr_m = librosa.load(str(MUSIC_SRC), sr=44100, mono=True)
    _, beats = librosa.beat.beat_track(y=y_mono, sr=sr_m, units="time")
    b_intro_end = float(beats[11])
    b_drop = float(beats[163])
    pov_start_t = max(0.0, b_drop - cook_dur)

    audio, sr = sf.read(str(MUSIC_SRC), always_2d=True)
    def sl(t0, t1):
        return audio[max(0, int(round(t0 * sr))):min(len(audio), int(round(t1 * sr)))].copy()

    intro_start = max(0.0, b_intro_end - hook_dur)
    xf_s = 0.060
    xf_n = int(round(xf_s * sr))
    seg1 = sl(intro_start, b_intro_end + xf_s / 2)
    seg23 = sl(pov_start_t - xf_s / 2, b_drop + outro_dur + 0.5)

    t = np.linspace(0.0, 1.0, xf_n, dtype=np.float32)[:, None]
    overlap = seg1[-xf_n:] * np.cos(t * np.pi / 2) + seg23[:xf_n] * np.sin(t * np.pi / 2)
    score = np.vstack([seg1[:-xf_n], overlap, seg23[xf_n:]])

    total_n = len(score)
    ts = np.arange(total_n, dtype=np.float32) / sr
    total_dur = total_n / sr

    g_talk, g_cook = 0.22, 0.30
    env = np.full(total_n, g_talk, dtype=np.float32)
    m_in = ts < 0.20
    env[m_in] *= (ts[m_in] / 0.20)

    r1_a, r1_b = hook_dur - 0.15, hook_dur + 0.20
    m_r1 = (ts >= r1_a) & (ts < r1_b)
    p1 = (ts[m_r1] - r1_a) / (r1_b - r1_a)
    env[m_r1] = g_talk + (g_cook - g_talk) * (0.5 - 0.5 * np.cos(np.pi * p1))
    env[(ts >= r1_b) & (ts < hook_dur + cook_dur - 0.15)] = g_cook

    r2_a, r2_b = hook_dur + cook_dur - 0.15, hook_dur + cook_dur + 0.25
    m_r2 = (ts >= r2_a) & (ts < r2_b)
    p2 = (ts[m_r2] - r2_a) / (r2_b - r2_a)
    env[m_r2] = g_cook - (g_cook - g_talk) * (0.5 - 0.5 * np.cos(np.pi * p2))

    m_out = ts > (total_dur - 1.0)
    p_out = np.clip((total_dur - ts[m_out]) / 1.0, 0.0, 1.0)
    env[m_out] *= (0.5 - 0.5 * np.cos(np.pi * p_out))

    score = score * env[:, None]
    score = score * (0.80 / (float(np.max(np.abs(score))) + 1e-9))
    sf.write(str(SCORE_OUT), score, sr, subtype="PCM_16")


def master_ig_1080(src: Path, out: Path):
    p1 = subprocess.run(
        ["ffmpeg", "-i", str(src), "-af", "loudnorm=I=-14:TP=-1:LRA=9:print_format=json", "-f", "null", "-"],
        capture_output=True, text=True,
    ).stderr
    j = json.loads(p1[p1.rindex("{"):p1.rindex("}") + 1])
    af = (
        f"loudnorm=I=-14:TP=-1:LRA=9:measured_I={j['input_i']}:measured_TP={j['input_tp']}:"
        f"measured_LRA={j['input_lra']}:measured_thresh={j['input_thresh']}:offset={j['target_offset']}:linear=true"
    )
    run([
        "ffmpeg", "-y", "-i", str(src),
        "-vf", "scale=1080:1920:flags=lanczos,unsharp=3:3:0.25:3:3:0.0,setsar=1,fps=30",
        "-af", af,
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
        str(out),
    ])


def main():
    char = json.load(open("characters/wellness_ru_v8.json"))
    whisper = rp.WhisperModel("small", device="cpu", compute_type="int8")
    rp.render_caption_png = render_caption_png_v9

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        # 1. Акт 1 (Хук) и Акт 3 (CTA)
        talk_segs, talk_durs = [], []
        for n in ("v7_hook", "v7_cta"):
            src = V7 / f"{n}.mp4"
            words = rp.transcribe_words(src, whisper, "ru", LN[n], tmp)
            s0 = max(0.0, words[0]["start"] - 0.06)
            s1 = min(rp.probe_video(src)["duration"], words[-1]["end"] + 0.14)
            seg = tmp / f"{n}_s.mp4"
            rp.fit_video_segment(src, seg, s0, s1 - s0, with_audio=True)
            o = tmp / f"{n}_raw.mp4"
            run(["ffmpeg", "-y", "-i", str(seg), "-vf", FULL_VF, "-af", VOICE, *ENC, str(o)])
            talk_segs.append(o)
            talk_durs.append(rp.probe_video(o)["duration"])

        hook_dur, outro_dur = talk_durs[0], talk_durs[1]

        # Акт 1: 0.00..2.10с разлом ТОЧНО ЭТОГО ЖЕ панкейка (v9_finish_bite: 1.2s..3.9s) -> Марк с миской
        t_open = min(2.10, hook_dur * 0.48)
        b1_open = tmp / "b1_open.mp4"
        make_broll_speed(W / "v9_finish_bite.mp4", b1_open, 1.15, 2.80, t_open)
        act1 = tmp / "act1.mp4"
        run([
            "ffmpeg", "-y", "-i", str(talk_segs[0]), "-i", str(b1_open),
            "-filter_complex",
            f"[1:v]setpts=PTS-STARTPTS[ov];[0:v][ov]overlay=0:0:enable='between(t,0,{t_open:.3f})'[v]",
            "-map", "[v]", "-map", "0:a", *ENC, str(act1),
        ])

        # 2A. Акт 2 Часть A (банан -> пюре -> яйцо -> творог -> овсянка)
        vo_a = V7 / "v7_cook_a.mp4"
        wa = rp.transcribe_words(vo_a, whisper, "ru", LN["v7_cook_a"], tmp)
        va0 = max(0.0, wa[0]["start"] - 0.05)
        va1 = min(rp.probe_video(vo_a)["duration"], wa[-1]["end"] + 0.14)
        dur_a = va1 - va0
        vo_a_aud = tmp / "cookA_vo.m4a"
        run(["ffmpeg", "-y", "-ss", f"{va0:.3f}", "-t", f"{dur_a:.3f}", "-i", str(vo_a), "-vn", "-af", VOICE, "-c:a", "aac", "-b:a", "192k", str(vo_a_aud)])

        specs_a = [
            (V7 / "m01_banana_break.mp4", 0.10, [], 0.0),
            (V8 / "c02_banana_mash.mp4",  0.10, ["размин", "вилк", "пюр"], 0.22),
            (V8 / "c03_egg_crack.mp4",    0.10, ["разби", "яйц"], 0.44),
            (V8 / "c04_tvorog.mp4",       0.10, ["добав", "мягк", "творог"], 0.64),
            (V8 / "c05_oats_powder.mp4",  0.10, ["овсян", "щепот", "разрых"], 0.80),
        ]
        st_a = [0.0]
        for _, _, stems, frac in specs_a[1:]:
            t = find_word_start(wa, stems, dur_a * frac, base_offset=va0)
            st_a.append(max(st_a[-1] + 0.70, min(dur_a - 0.60, t)))
        en_a = st_a[1:] + [dur_a]
        clips_a = []
        for idx, ((mp4_p, ss, _, _), t0, t1) in enumerate(zip(specs_a, st_a, en_a)):
            d = max(0.45, t1 - t0)
            f = tmp / f"ca_{idx}_p.mp4"
            rp.fit_video_segment(mp4_p, f, ss, d, with_audio=True)
            g = tmp / f"ca_{idx}_g.mp4"
            run(["ffmpeg", "-y", "-i", str(f), "-vf", FULL_VF,
                 "-af", f"volume=0.28,afade=t=in:d=0.02,afade=t=out:st={d - 0.02:.3f}:d=0.02", *ENC, str(g)])
            clips_a.append(g)
            print(f"  [cookA] #{idx+1} {mp4_p.name}: {t0:.2f}..{t1:.2f}s ({d:.2f}s)", flush=True)
        raw_a = tmp / "raw_a.mp4"
        cmd = ["ffmpeg", "-y"] + sum([["-i", str(g)] for g in clips_a], [])
        ins = "".join(f"[{i}:v][{i}:a]" for i in range(len(clips_a)))
        run(cmd + ["-filter_complex", f"{ins}concat=n={len(clips_a)}:v=1:a=1[v][a]", "-map", "[v]", "-map", "[a]", *ENC, str(raw_a)])
        part_a = tmp / "part_a.mp4"
        run(["ffmpeg", "-y", "-i", str(raw_a), "-i", str(vo_a_aud),
             "-filter_complex", "[0:a]volume=1.0[f];[1:a]volume=1.0[v];[f][v]amix=inputs=2:duration=shortest:normalize=0[a]",
             "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k", str(part_a)])

        # 2B. Акт 2 Часть B:
        # 1) v9_mix_real (таймлапс 1.3s..7.9s -> реальное смешивание ингредиентов в массу!)
        # 2) s5b_microwave (ставим в микроволновку)
        # 3) m07_micro_glow (поднимается через стекло)
        # 4) v9_finish_top (ОДИН непрерывный кадр 0.1s..7.9s: пар -> йогурт -> голубика -> мёд, 0% скачков!)
        vo_b = V7 / "v7_cook_b.mp4"
        wb = rp.transcribe_words(vo_b, whisper, "ru", LN["v7_cook_b"], tmp)
        vb0 = max(0.0, wb[0]["start"] - 0.05)
        vb1 = min(rp.probe_video(vo_b)["duration"], wb[-1]["end"] + 0.14)
        dur_b = vb1 - vb0
        vo_b_aud = tmp / "cookB_vo.m4a"
        run(["ffmpeg", "-y", "-ss", f"{vb0:.3f}", "-t", f"{dur_b:.3f}", "-i", str(vo_b), "-vn", "-af", VOICE, "-c:a", "aac", "-b:a", "192k", str(vo_b_aud)])

        t_micro = find_word_start(wb, ["став", "микровол"], dur_b * 0.22, base_offset=vb0)
        t_glow = find_word_start(wb, ["ровн", "две", "минут"], dur_b * 0.38, base_offset=vb0)
        t_done = find_word_start(wb, ["доста", "горяч", "пышн"], dur_b * 0.54, base_offset=vb0)
        t_micro = max(1.40, t_micro)
        t_glow = max(t_micro + 0.90, t_glow)
        t_done = max(t_glow + 1.00, min(dur_b - 2.60, t_done))

        cb_clips = []
        # #1: v9_mix_real (реальное замешивание 1.3..7.9s сжато ровно в t_micro!)
        g1 = tmp / "cb_1.mp4"
        fit_timelapse(W / "v9_mix_real.mp4", g1, 1.30, 6.60, t_micro, vol=0.25)
        cb_clips.append(g1)
        print(f"  [cookB] #1 v9_mix_real (timelapse 6.6s -> {t_micro:.2f}s): 0.00..{t_micro:.2f}s", flush=True)

        # #2: s5b_microwave
        g2 = tmp / "cb_2.mp4"
        d2 = t_glow - t_micro
        f2 = tmp / "cb_2_p.mp4"
        rp.fit_video_segment(OLD / "s5b_microwave.mp4", f2, 0.15, d2, with_audio=True)
        run(["ffmpeg", "-y", "-i", str(f2), "-vf", FULL_VF,
             "-af", f"volume=0.28,afade=t=in:d=0.02,afade=t=out:st={d2 - 0.02:.3f}:d=0.02", *ENC, str(g2)])
        cb_clips.append(g2)
        print(f"  [cookB] #2 s5b_microwave: {t_micro:.2f}..{t_glow:.2f}s ({d2:.2f}s)", flush=True)

        # #3: m07_micro_glow
        g3 = tmp / "cb_3.mp4"
        d3 = t_done - t_glow
        f3 = tmp / "cb_3_p.mp4"
        rp.fit_video_segment(V7 / "m07_micro_glow.mp4", f3, 0.15, d3, with_audio=True)
        run(["ffmpeg", "-y", "-i", str(f3), "-vf", FULL_VF,
             "-af", f"volume=0.28,afade=t=in:d=0.02,afade=t=out:st={d3 - 0.02:.3f}:d=0.02", *ENC, str(g3)])
        cb_clips.append(g3)
        print(f"  [cookB] #3 m07_micro_glow: {t_glow:.2f}..{t_done:.2f}s ({d3:.2f}s)", flush=True)

        # #4: v9_finish_top (ОДИН непрерывный кадр 0.15..7.95s: пар -> йогурт -> голубика -> мёд!)
        g4 = tmp / "cb_4.mp4"
        d4 = dur_b - t_done
        fit_timelapse(W / "v9_finish_top.mp4", g4, 0.15, 7.80, d4, vol=0.25)
        cb_clips.append(g4)
        print(f"  [cookB] #4 v9_finish_top (seamless 7.8s -> {d4:.2f}s): {t_done:.2f}..{dur_b:.2f}s", flush=True)

        raw_b = tmp / "raw_b.mp4"
        cmd = ["ffmpeg", "-y"] + sum([["-i", str(g)] for g in cb_clips], [])
        ins = "".join(f"[{i}:v][{i}:a]" for i in range(len(cb_clips)))
        run(cmd + ["-filter_complex", f"{ins}concat=n={len(cb_clips)}:v=1:a=1[v][a]", "-map", "[v]", "-map", "[a]", *ENC, str(raw_b)])
        part_b = tmp / "part_b.mp4"
        run(["ffmpeg", "-y", "-i", str(raw_b), "-i", str(vo_b_aud),
             "-filter_complex", "[0:a]volume=1.0[f];[1:a]volume=1.0[v];[f][v]amix=inputs=2:duration=shortest:normalize=0[a]",
             "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k", str(part_b)])

        act2 = tmp / "act2.mp4"
        rp.concat_with_audio_xfade([part_a, part_b], act2, xfade_s=0.02)
        cook_dur = rp.probe_video(act2)["duration"]
        print(f"Act 1: {hook_dur:.2f}s | Act 2 (Chain-of-Frames): {cook_dur:.2f}s | Act 3: {outro_dur:.2f}s", flush=True)

        # 3. Акт 3 (CTA): Марк -> v9_finish_bite (тот же самый панкейк!) -> Марк
        c_a = min(2.15, outro_dur * 0.42)
        c_b = min(outro_dur - 1.20, c_a + 1.45)
        b3_mid = tmp / "b3_mid.mp4"
        make_broll_speed(W / "v9_finish_bite.mp4", b3_mid, 1.40, 2.55, c_b - c_a)
        act3 = tmp / "act3.mp4"
        run([
            "ffmpeg", "-y", "-i", str(talk_segs[1]), "-i", str(b3_mid),
            "-filter_complex",
            f"[1:v]setpts=PTS-STARTPTS+{c_a:.3f}/TB[ov];"
            f"[0:v][ov]overlay=0:0:enable='between(t,{c_a:.3f},{c_b:.3f})'[v]",
            "-map", "[v]", "-map", "0:a", *ENC, str(act3),
        ])

        # 4. Склейка + субтитры v9 + музыка + 1080x1920 -14 LUFS
        base = tmp / "base.mp4"
        rp.concat_with_audio_xfade([act1, act2, act3], base, xfade_s=0.02)

        full_text = " ".join([LN["v7_hook"], LN["v7_cook_a"], LN["v7_cook_b"], LN["v7_cta"]])
        words_f = rp.transcribe_words(base, whisper, "ru", full_text, tmp)
        phrases = rp.group_phrases(words_f)

        rest_phrases = [p for p in phrases if p["start"] >= t_open - 0.15]
        first_end = rest_phrases[0]["start"] - 0.03 if rest_phrases else t_open
        v9_phrases = [
            {"words": ["30", "Г", "БЕЛКА", "·", "2", "МИНУТЫ", "В", "МИСКЕ"], "start": 0.0, "end": max(1.6, first_end)}
        ] + rest_phrases

        capt = tmp / "capt.mp4"
        rp.burn_captions(
            base, v9_phrases,
            {"30", "белка", "2", "минуты", "тридцать", "две", "сковороды", "банана", "яйцо", "творог", "овсянку", "микроволновку", "горячий", "панкейк", "йогурт", "голубика", "мёда", "завтрак"},
            char["caption_style"], capt, tmp, phone_grade=False, handheld=False,
        )

        build_continuous_score(hook_dur, cook_dur, outro_dur)
        mixed = tmp / "mixed.mp4"
        music_af = "aresample=48000,highpass=f=45,equalizer=f=2200:t=q:w=1.0:g=-3.5,volume=0.33"
        run([
            "ffmpeg", "-y", "-i", str(capt), "-i", str(SCORE_OUT),
            "-filter_complex",
            f"[0:a]volume=1.0[va];[1:a]{music_af}[ma];[va][ma]amix=inputs=2:duration=first:normalize=0[a]",
            "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k",
            str(mixed),
        ])
        master_ig_1080(mixed, OUT_MP4)

    info = rp.probe_video(OUT_MP4)
    print(f"DONE -> {OUT_MP4} | dur={info['duration']:.2f}s | {info['width']}x{info['height']}")


if __name__ == "__main__":
    main()
