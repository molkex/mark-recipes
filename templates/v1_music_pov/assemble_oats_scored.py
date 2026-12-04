"""assemble_oats_scored.py — сценарная сборка рилса с музыкой из openFlow (Lyria):
- Акт 1 (Хук, 0..7.80s): тихое вступление без ударных, приглушённое под голос (ducking + mid-carve)
- Акт 2 (Готовка POV, 7.80..18.84s): вступление грува ровно на сильной доле, 7 планов нарезаны точно в 4-дольные такты
- Акт 3 (Финал/CTA, 18.84..26.38s): естественный дроп ударных из того же трека (без склейки), приглушение под голос и мягкий фейд
- Финальный экспорт 1080x1920, 30 fps, H.264/AAC, -14 LUFS под Instagram Reels.
"""
import json, subprocess, tempfile
from pathlib import Path
import numpy as np
import soundfile as sf
import librosa
import reel_pipe as rp

W = Path("work/oats")
MUSIC_SRC = W / "music" / "take0.wav"
SCORE_OUT = W / "music" / "oats_score_3act.wav"
OUT_MP4 = Path("out/oats_B_scored.mp4")

rp.CAPTION_CASE = "upper"
KEYS = ["s1_oats", "s2_milk", "s3_banana", "s4_stir", "s5_spread", "s6_lid", "s7_ready"]
LN1 = "А вы знали, что если вечером смешать овсянку, банан и творог, то утром получится завтрак со вкусом булочки?"
LN4 = "Напиши слово ЗАВТРАК в комментариях, и я пришлю рецепт. Подпишись, завтра покажу новый."

VOICE = (
    "highpass=f=80,equalizer=f=250:t=q:w=1:g=-2,equalizer=f=3500:t=q:w=1.2:g=2.5,"
    "acompressor=threshold=-20dB:ratio=3:attack=8:release=120:makeup=2,"
    "deesser=i=0.4:m=0.5:f=0.5,loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000"
)
ENC = ["-c:v", "libx264", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p",
       "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k"]


def run(cmd):
    rp.run(cmd)


def build_3act_score(hook_dur: float, outro_dur: float):
    """Собрать 3-актный саундтрек из take0.wav по фактической сетке битов."""
    y_mono, sr_m = librosa.load(str(MUSIC_SRC), sr=44100, mono=True)
    _, beats = librosa.beat.beat_track(y=y_mono, sr=sr_m, units="time")

    # Проверяем ключевые сильные доли (mod4 == 3):
    # beat 11 (~8.115s): конец тихого вступления
    # beat 135..163 (7 тактов по 4 доли, ~11.04s): нарастающий грув,
    # который на beat 163 (~67.907s) сам естественно переходит в тихий брейкдаун без ударных!
    b_intro_end = float(beats[11])
    bar_beats = [float(beats[b]) for b in range(135, 164, 4)]  # 8 точек -> 7 тактов
    bar_durs = [bar_beats[i + 1] - bar_beats[i] for i in range(7)]
    pov_dur = sum(bar_durs)

    # Читаем стерео-оригинал
    audio, sr = sf.read(str(MUSIC_SRC), always_2d=True)  # shape (N, C)

    def sl(t0, t1):
        i0 = max(0, int(round(t0 * sr)))
        i1 = min(len(audio), int(round(t1 * sr)))
        return audio[i0:i1].copy()

    # Акт 1: интро ровно длины hook_dur, заканчивающееся на beat 11
    intro_start = max(0.0, b_intro_end - hook_dur)
    xf_s = 0.050  # 50 ms equal-power crossfade на стыке Акта 1 и Акта 2
    xf_n = int(round(xf_s * sr))

    seg1 = sl(intro_start, b_intro_end + xf_s / 2)
    # Акт 2 + Акт 3 — ЕДИНЫЙ НЕРАЗРЫВНЫЙ КУСОК от beat 135 до (beat 163 + outro_dur)!
    seg23 = sl(bar_beats[0] - xf_s / 2, bar_beats[-1] + outro_dur)

    # Equal-power crossfade между seg1 и seg23
    t = np.linspace(0.0, 1.0, xf_n, dtype=np.float32)[:, None]
    fade_out = np.cos(t * np.pi / 2)
    fade_in = np.sin(t * np.pi / 2)
    overlap = seg1[-xf_n:] * fade_out + seg23[:xf_n] * fade_in
    score = np.vstack([seg1[:-xf_n], overlap, seg23[xf_n:]])

    # Плавная огибающая громкости по 3 актам (автоматизация + ducking под речь)
    total_n = len(score)
    ts = np.arange(total_n, dtype=np.float32) / sr
    t_pov_start = hook_dur
    t_pov_end = hook_dur + pov_dur
    total_dur = total_n / sr

    duck_gain = 10 ** (-12.5 / 20.0)  # -12.5 dB под речью относительно грува
    env = np.full(total_n, duck_gain, dtype=np.float32)

    # Плавный вход в самом начале (0..0.25s)
    m_in = ts < 0.25
    env[m_in] *= (ts[m_in] / 0.25)

    # Подъём на входе в готовку (t_pov_start - 0.12 .. t_pov_start + 0.13)
    r1_a, r1_b = t_pov_start - 0.12, t_pov_start + 0.13
    m_r1 = (ts >= r1_a) & (ts < r1_b)
    p1 = (ts[m_r1] - r1_a) / (r1_b - r1_a)
    env[m_r1] = duck_gain + (1.0 - duck_gain) * (0.5 - 0.5 * np.cos(np.pi * p1))

    # Полный грув на готовке
    m_pov = (ts >= r1_b) & (ts < t_pov_end - 0.08)
    env[m_pov] = 1.0

    # Плавный спуск под финальный голос (t_pov_end - 0.08 .. t_pov_end + 0.32)
    r2_a, r2_b = t_pov_end - 0.08, t_pov_end + 0.32
    m_r2 = (ts >= r2_a) & (ts < r2_b)
    p2 = (ts[m_r2] - r2_a) / (r2_b - r2_a)
    env[m_r2] = 1.0 - (1.0 - duck_gain) * (0.5 - 0.5 * np.cos(np.pi * p2))

    # Мягкий естественный фейд в конце (последние 1.2s)
    m_out = ts > (total_dur - 1.2)
    p_out = np.clip((total_dur - ts[m_out]) / 1.2, 0.0, 1.0)
    env[m_out] *= (0.5 - 0.5 * np.cos(np.pi * p_out))

    score = score * env[:, None]
    # Нормализуем пик с запасом, чтобы при микшировании не было клиппинга
    peak = float(np.max(np.abs(score)) + 1e-9)
    score = score * (0.85 / peak)

    sf.write(str(SCORE_OUT), score, sr, subtype="PCM_16")
    print(f"Score saved: {SCORE_OUT} ({total_dur:.3f}s), bar_durs={[round(d, 3) for d in bar_durs]}")
    return bar_durs, total_dur


def master_ig_1080(src: Path, out: Path):
    """Двухпроходный EBU R128 (-14 LUFS) + апскейл до 1080x1920 30fps для Instagram Reels."""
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

        # 1. Вырезаем хук (Акт 1) и финал (Акт 3) точно по речи
        segs = []
        seg_durs = []
        for n, src, line in ((1, W / "clip13.mp4", LN1), (4, W / "clip43.mp4", LN4)):
            words = rp.transcribe_words(src, whisper, "ru", line, tmp)
            s0 = max(0.0, words[0]["start"] - 0.12)
            s1 = min(rp.probe_video(src)["duration"], words[-1]["end"] + 0.30)
            seg = tmp / f"s{n}.mp4"
            rp.fit_video_segment(src, seg, s0, s1 - s0, with_audio=True)
            o = tmp / f"seg{n}.mp4"
            run(["ffmpeg", "-y", "-i", str(seg), "-af", VOICE, "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", str(o)])
            segs.append(o)
            seg_durs.append(rp.probe_video(o)["duration"])

        hook_dur, outro_dur = seg_durs[0], seg_durs[1]
        print(f"Act 1 (hook): {hook_dur:.3f}s | Act 3 (outro): {outro_dur:.3f}s")

        # 2. Генерируем 3-актный саундтрек точно под тайминг видео и сетку битов
        bar_durs, score_dur = build_3act_score(hook_dur, outro_dur)

        # 3. Нарезаем 7 POV-клипов готовки точно по длительности 4-дольных тактов!
        pov_files = []
        for k, d in zip(KEYS, bar_durs):
            f = tmp / f"{k}_p.mp4"
            rp.fit_video_segment(W / f"{k}.mp4", f, 0.05, d, with_audio=True)
            g = tmp / f"{k}_g.mp4"
            run([
                "ffmpeg", "-y", "-i", str(f),
                "-vf", "scale=720:1280:flags=lanczos,setsar=1,fps=30",
                "-af", f"volume=0.55,afade=t=in:d=0.025,afade=t=out:st={d - 0.025:.3f}:d=0.025",
                *ENC, str(g),
            ])
            pov_files.append(g)

        pov_mp4 = tmp / "pov_beat.mp4"
        cmd = ["ffmpeg", "-y"]
        for g in pov_files:
            cmd += ["-i", str(g)]
        ins = "".join(f"[{i}:v][{i}:a]" for i in range(len(pov_files)))
        run(cmd + ["-filter_complex", f"{ins}concat=n={len(pov_files)}:v=1:a=1[v][a]", "-map", "[v]", "-map", "[a]", *ENC, str(pov_mp4)])

        # 4. Склеиваем 3 акта (Акт 1 + POV в бит + Акт 3)
        base = tmp / "base.mp4"
        rp.concat_with_audio_xfade([segs[0], pov_mp4, segs[1]], base, xfade_s=0.025)

        # 5. Транскрибируем чистую речь (до подмешивания музыки) и накладываем субтитры
        words_f = rp.transcribe_words(base, whisper, "ru", LN1 + " " + LN4, tmp)
        capt = tmp / "capt.mp4"
        rp.burn_captions(
            base, rp.group_phrases(words_f),
            {"завтрак", "булочки", "овсянку", "банан", "творог"},
            char["caption_style"], capt, tmp, phone_grade=False, handheld=False,
        )

        # 6. Подмешиваем сценарный саундтрек с мягким mid-carve под голос
        mixed = tmp / "mixed.mp4"
        music_af = (
            "aresample=48000,highpass=f=45,"
            "equalizer=f=2200:t=q:w=1.0:g=-3.0,"
            "volume=0.45"
        )
        run([
            "ffmpeg", "-y",
            "-i", str(capt),
            "-i", str(SCORE_OUT),
            "-filter_complex",
            f"[0:a]volume=1.0[va];[1:a]{music_af}[ma];[va][ma]amix=inputs=2:duration=first:normalize=0[a]",
            "-map", "0:v", "-map", "[a]",
            "-c:v", "copy", "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k",
            str(mixed),
        ])

        # 7. Мастеринг -14 LUFS + апскейл до 1080x1920 под Instagram Reels
        master_ig_1080(mixed, OUT_MP4)

    info = rp.probe_video(OUT_MP4)
    print(f"DONE -> {OUT_MP4} | dur={info['duration']:.2f}s | {info['width']}x{info['height']}")


if __name__ == "__main__":
    main()
