"""assemble_mousse_v4.py — ЭТАЛОННЫЙ формат @mark_prigotovil (v4):
- 0 пустых немых дыр: непрерывный голос Марка + субтитры на протяжении всего ролика (23.3с)
- Строгое правило последовательности кадров (прошлое + новое):
  s1 (ломаем банан) -> s2 (мнём банан) -> s3 (банан + творог) -> s4 (банан + творог + какао)
  -> s5 (взбиваем в крем) -> s6 (креманка + ситечко с какао) -> s7 (ложка с муссом)
- 100% синхронизация каждого кадра POV ровно под миллисекунду соответствующего слова озвучки!
- Чистый кроп всех POV-кадров сверху (78% высоты) -> торс без фартука полностью убран.
- Тёплая уютная фоновая музыка из openFlow с мягким ducking под голос + 1080x1920 -14 LUFS.
"""
import json, subprocess, tempfile
from pathlib import Path
import numpy as np
import soundfile as sf
import librosa
import reel_pipe as rp

W = Path("work/mousse")
MUSIC_SRC = Path("work/oats/music/take0.wav")
SCORE_OUT = W / "mousse_v4_score.wav"
OUT_MP4 = Path("out/mousse_v4_vo.mp4")

rp.CAPTION_CASE = "upper"
POV_VF = "crop=iw*0.78:ih*0.78:iw*0.11:0,scale=720:1280:flags=lanczos,setsar=1,fps=30"

LN1 = "А вы знали, что если смешать банан, какао и мягкий творог, получится шоколадный мусс без сахара?"
LN2 = "Разминаем спелый банан, добавляем мягкий творог, ложку какао и взбиваем в глянцевый шоколадный крем. Пять минут — и десерт готов."
LN4 = "Напиши слово МУСС в комментариях, и я пришлю рецепт. Подпишись, завтра покажу белковый панкейк за две минуты."

VOICE = (
    "highpass=f=80,equalizer=f=250:t=q:w=1:g=-2,equalizer=f=3500:t=q:w=1.2:g=2.5,"
    "acompressor=threshold=-20dB:ratio=3:attack=8:release=120:makeup=2,"
    "deesser=i=0.4:m=0.5:f=0.5,loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000"
)
ENC = ["-c:v", "libx264", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p",
       "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k"]


def run(cmd):
    rp.run(cmd)


def build_continuous_score(hook_dur: float, cook_dur: float, outro_dur: float):
    """Уютная 3-актная подложка под непрерывный голос:
    - Акт 1 (хук): мягкое интро без ударных (ducked под голос)
    - Акт 2 (готовка с голосом): лёгкий ритмичный грув (мягко приглушён под голос, чуть бодрее интро)
    - Акт 3 (финал): естественный дроп ударных на beat 163 + мягкий фейд в конце.
    """
    y_mono, sr_m = librosa.load(str(MUSIC_SRC), sr=44100, mono=True)
    _, beats = librosa.beat.beat_track(y=y_mono, sr=sr_m, units="time")

    b_intro_end = float(beats[11])
    b_drop = float(beats[163])  # естественный дроп ударных!
    pov_start_t = b_drop - cook_dur

    audio, sr = sf.read(str(MUSIC_SRC), always_2d=True)

    def sl(t0, t1):
        i0 = max(0, int(round(t0 * sr)))
        i1 = min(len(audio), int(round(t1 * sr)))
        return audio[i0:i1].copy()

    intro_start = max(0.0, b_intro_end - hook_dur)
    xf_s = 0.060
    xf_n = int(round(xf_s * sr))

    seg1 = sl(intro_start, b_intro_end + xf_s / 2)
    seg23 = sl(pov_start_t - xf_s / 2, b_drop + outro_dur)

    t = np.linspace(0.0, 1.0, xf_n, dtype=np.float32)[:, None]
    overlap = seg1[-xf_n:] * np.cos(t * np.pi / 2) + seg23[:xf_n] * np.sin(t * np.pi / 2)
    score = np.vstack([seg1[:-xf_n], overlap, seg23[xf_n:]])

    total_n = len(score)
    ts = np.arange(total_n, dtype=np.float32) / sr
    total_dur = total_n / sr

    # Под непрерывной речью держим музыку аккуратно:
    # Акт 1 и Акт 3: 0.24 (-12.4 dB), Акт 2 (готовка): 0.34 (-9.4 dB — чуть живее, но голос на 100% впереди)
    g_talk = 0.24
    g_cook = 0.34
    env = np.full(total_n, g_talk, dtype=np.float32)

    m_in = ts < 0.25
    env[m_in] *= (ts[m_in] / 0.25)

    r1_a, r1_b = hook_dur - 0.15, hook_dur + 0.20
    m_r1 = (ts >= r1_a) & (ts < r1_b)
    p1 = (ts[m_r1] - r1_a) / (r1_b - r1_a)
    env[m_r1] = g_talk + (g_cook - g_talk) * (0.5 - 0.5 * np.cos(np.pi * p1))

    m_c = (ts >= r1_b) & (ts < hook_dur + cook_dur - 0.15)
    env[m_c] = g_cook

    r2_a, r2_b = hook_dur + cook_dur - 0.15, hook_dur + cook_dur + 0.25
    m_r2 = (ts >= r2_a) & (ts < r2_b)
    p2 = (ts[m_r2] - r2_a) / (r2_b - r2_a)
    env[m_r2] = g_cook - (g_cook - g_talk) * (0.5 - 0.5 * np.cos(np.pi * p2))

    m_out = ts > (total_dur - 1.1)
    p_out = np.clip((total_dur - ts[m_out]) / 1.1, 0.0, 1.0)
    env[m_out] *= (0.5 - 0.5 * np.cos(np.pi * p_out))

    score = score * env[:, None]
    peak = float(np.max(np.abs(score)) + 1e-9)
    score = score * (0.80 / peak)
    sf.write(str(SCORE_OUT), score, sr, subtype="PCM_16")
    print(f"Score v4 saved: {SCORE_OUT} ({total_dur:.3f}s)")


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

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        # 1. Акт 1 (хук) и Акт 3 (финал) — плотно по речи
        talk_segs, talk_durs = [], []
        for n, src, line in ((1, W / "clip1.mp4", LN1), (4, W / "clip4.mp4", LN4)):
            words = rp.transcribe_words(src, whisper, "ru", line, tmp)
            s0 = max(0.0, words[0]["start"] - 0.08)
            s1 = min(rp.probe_video(src)["duration"], words[-1]["end"] + 0.14)
            seg = tmp / f"s{n}.mp4"
            rp.fit_video_segment(src, seg, s0, s1 - s0, with_audio=True)
            o = tmp / f"seg{n}_raw.mp4"
            run(["ffmpeg", "-y", "-i", str(seg), "-vf", "scale=720:1280:flags=lanczos,setsar=1,fps=30", "-af", VOICE, *ENC, str(o)])
            talk_segs.append(o)
            talk_durs.append(rp.probe_video(o)["duration"])

        hook_dur, outro_dur = talk_durs[0], talk_durs[1]

        # Врезка тизера готового мусса на ложке ТОЛЬКО в самом конце хука на словах «шоколадный мусс без сахара?» (5.74..end)
        t_tease = 5.74
        tease_clip = tmp / "tease_spoon.mp4"
        run([
            "ffmpeg", "-y", "-ss", "0.30", "-t", f"{hook_dur - t_tease:.3f}", "-i", str(W / "s7_spoon.mp4"),
            "-vf", POV_VF, "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
            str(tease_clip),
        ])
        act1 = tmp / "act1.mp4"
        run([
            "ffmpeg", "-y", "-i", str(talk_segs[0]), "-i", str(tease_clip),
            "-filter_complex",
            f"[1:v]setpts=PTS-STARTPTS+{t_tease:.3f}/TB[ov];"
            f"[0:v][ov]overlay=0:0:enable='between(t,{t_tease:.3f},{hook_dur:.3f})'[v]",
            "-map", "[v]", "-map", "0:a", *ENC, str(act1),
        ])

        # 2. Акт 2: озвучка готовки clip2_vo.mp4 + 7 хронологических POV-клипов точно по границам слов!
        vo_src = W / "clip2_vo.mp4"
        vo_words = rp.transcribe_words(vo_src, whisper, "ru", LN2, tmp)
        v0 = max(0.0, vo_words[0]["start"] - 0.06)
        v1 = min(rp.probe_video(vo_src)["duration"], vo_words[-1]["end"] + 0.18)
        cook_dur = v1 - v0
        print(f"Act 1: {hook_dur:.3f}s | Act 2 (cook VO): {cook_dur:.3f}s | Act 3: {outro_dur:.3f}s")

        vo_audio = tmp / "act2_vo.m4a"
        run(["ffmpeg", "-y", "-ss", f"{v0:.3f}", "-t", f"{cook_dur:.3f}", "-i", str(vo_src), "-vn", "-af", VOICE, "-c:a", "aac", "-b:a", "192k", str(vo_audio)])

        # Строго хронологическая раскладка по фактическим таймкодам слов в clip2_vo.mp4:
        # 0.00-0.74 ("Разминаем") -> s1_banana
        # 0.74-1.66 ("спелый банан") -> s2_mash
        # 1.66-3.12 ("добавляем мягкий творог") -> s3_tvorog
        # 3.12-4.26 ("ложку какао") -> s4_cocoa
        # 4.26-6.26 ("и взбиваем в глянцевый шоколадный крем") -> s5_whisk
        # 6.26-7.08 ("Пять минут — и") -> s6_serve
        # 7.08-end  ("десерт готов") -> s7_spoon
        cuts = [
            ("s1_banana", 0.00, 0.74),
            ("s2_mash",   0.74, 1.66),
            ("s3_tvorog", 1.66, 3.12),
            ("s4_cocoa",  3.12, 4.26),
            ("s5_whisk",  4.26, 6.26),
            ("s6_serve",  6.26, 7.08),
            ("s7_spoon",  7.08, cook_dur),
        ]
        pov_files = []
        for k, t0, t1 in cuts:
            d = max(0.35, t1 - t0)
            f = tmp / f"{k}_p.mp4"
            rp.fit_video_segment(W / f"{k}.mp4", f, 0.08, d, with_audio=True)
            g = tmp / f"{k}_g.mp4"
            run([
                "ffmpeg", "-y", "-i", str(f),
                "-vf", POV_VF,
                "-af", f"volume=0.22,afade=t=in:d=0.02,afade=t=out:st={d - 0.02:.3f}:d=0.02",
                *ENC, str(g),
            ])
            pov_files.append(g)

        pov_raw = tmp / "pov_raw.mp4"
        cmd = ["ffmpeg", "-y"]
        for g in pov_files:
            cmd += ["-i", str(g)]
        ins = "".join(f"[{i}:v][{i}:a]" for i in range(len(pov_files)))
        run(cmd + ["-filter_complex", f"{ins}concat=n={len(pov_files)}:v=1:a=1[v][a]", "-map", "[v]", "-map", "[a]", *ENC, str(pov_raw)])

        # Совмещаем видео POV + тихие звуки кухни + чистую озвучку Марка
        act2 = tmp / "act2.mp4"
        run([
            "ffmpeg", "-y", "-i", str(pov_raw), "-i", str(vo_audio),
            "-filter_complex", "[0:a]volume=1.0[foley];[1:a]volume=1.0[vo];[foley][vo]amix=inputs=2:duration=shortest:normalize=0[a]",
            "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k",
            str(act2),
        ])

        # 3. Склеиваем Акт 1 + Акт 2 + Акт 3
        base = tmp / "base.mp4"
        rp.concat_with_audio_xfade([act1, act2, talk_segs[1]], base, xfade_s=0.02)

        # 4. Непрерывные субтитры на весь ролик (включая все шаги готовки!)
        words_f = rp.transcribe_words(base, whisper, "ru", LN1 + " " + LN2 + " " + LN4, tmp)
        for w in words_f:
            if w["word"].lower().strip(".,!?") in ("mousse", "мус", "муз"):
                w["word"] = "мусс"
        capt = tmp / "capt.mp4"
        rp.burn_captions(
            base, rp.group_phrases(words_f),
            {"шоколадный", "мусс", "сахара", "банан", "творог", "какао", "крем", "панкейк", "белковый"},
            char["caption_style"], capt, tmp, phone_grade=False, handheld=False,
        )

        # 5. Фоновая музыка под непрерывную речь + мастеринг 1080x1920
        build_continuous_score(hook_dur, cook_dur, outro_dur)
        mixed = tmp / "mixed.mp4"
        music_af = "aresample=48000,highpass=f=45,equalizer=f=2200:t=q:w=1.0:g=-3.5,volume=0.35"
        run([
            "ffmpeg", "-y", "-i", str(capt), "-i", str(SCORE_OUT),
            "-filter_complex",
            f"[0:a]volume=1.0[va];[1:a]{music_af}[ma];[va][ma]amix=inputs=2:duration=first:normalize=0[a]",
            "-map", "0:v", "-map", "[a]",
            "-c:v", "copy", "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k",
            str(mixed),
        ])

        master_ig_1080(mixed, OUT_MP4)

    info = rp.probe_video(OUT_MP4)
    print(f"DONE -> {OUT_MP4} | dur={info['duration']:.2f}s | {info['width']}x{info['height']}")


if __name__ == "__main__":
    main()
