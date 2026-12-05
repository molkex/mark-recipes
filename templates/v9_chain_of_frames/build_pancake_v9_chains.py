"""build_pancake_v9_chains.py — Бесшовные видео-цепочки (Chain-of-Frames, last_frame -> i2v):
1) v9_mix_real.mp4 (abra_i2v_8s): стартует с ПОСЛЕДНЕГО кадра c05_oats_powder.mp4
   (неперемешанные овсянка + творог + желток + банан) -> венчик реально замешивает их в гладкое тесто!
2) v9_finish_top.mp4 (abra_i2v_8s): стартует с c09_baked_single.jpg (один пышный панкейк с паром)
   -> непрерывным планом без склеек: пар -> ложка йогурта -> голубика -> нить мёда!
3) v9_finish_bite.mp4 (abra_i2v_4s): стартует с ПОСЛЕДНЕГО кадра v9_finish_top.mp4
   -> вилка входит и отламывает кусочек от ТОЧНО ТОГО ЖЕ панкейка (0% скачка!).
"""
import base64, concurrent.futures
from pathlib import Path
from PIL import Image, ImageDraw
import reel_pipe as rp

W = Path("work/pancake_v9")
W.mkdir(parents=True, exist_ok=True)
V8 = Path("work/pancake_v8")

c = rp.OpenFlowClient()
b64 = lambda p: base64.b64encode(Path(p).read_bytes()).decode()


def extract_last_frame(mp4: Path, out_jpg: Path):
    dur = rp.probe_video(mp4)["duration"]
    t = max(0.0, dur - 0.12)
    rp.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-ss", f"{t:.3f}", "-i", str(mp4), "-frames:v", "1",
        "-vf", "scale=720:1280:flags=lanczos", "-q:v", "2", str(out_jpg),
    ])


def gen_video(name: str, start_img: Path, model_key: str, prompt: str):
    out = W / f"{name}.mp4"
    if out.exists() and out.stat().st_size > 150_000:
        print(f"[{name}] cached", flush=True)
        return out
    for att in range(3):
        try:
            r = c.run_job(
                "/v1/jobs/video",
                {
                    "prompt": prompt,
                    "video_model_key": model_key,
                    "aspect": "VIDEO_ASPECT_RATIO_PORTRAIT",
                    "start_image": b64(start_img),
                    "poll_timeout": 600,
                },
                label=name,
            )
            c.download(c.extract_dl(r), out)
            print(f"[{name}] saved", flush=True)
            return out
        except Exception as e:
            print(f"[{name}] retry {att+1}: {str(e)[:90]}", flush=True)
    raise RuntimeError(f"failed {name}")


def make_verify_sheet(clips: list[tuple[str, Path, list[float]]], out_jpg: Path):
    frames = []
    for tag, mp4, fracs in clips:
        dur = rp.probe_video(mp4)["duration"]
        for fr in fracs:
            t = max(0.05, min(dur - 0.08, dur * fr))
            fp = W / f"tmp_{tag}_{int(fr*100)}.jpg"
            rp.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", str(mp4), "-frames:v", "1", "-vf", "scale=220:-1", str(fp)])
            im = Image.open(fp).convert("RGB")
            d = ImageDraw.Draw(im)
            d.rectangle([4, 4, 155, 24], fill=(0, 0, 0))
            d.text((8, 7), f"{tag} {t:.1f}s", fill=(255, 255, 255))
            frames.append(im)
    cols = 4
    rows = (len(frames) + cols - 1) // cols
    w, h = frames[0].size
    pad = 4
    canvas = Image.new("RGB", (cols * w + (cols - 1) * pad, rows * h + (rows - 1) * pad), (0, 0, 0))
    for i, im in enumerate(frames):
        r, col = divmod(i, cols)
        canvas.paste(im, (col * (w + pad), r * (h + pad)))
    canvas.save(out_jpg, quality=88)
    print("SAVED", out_jpg, flush=True)


if __name__ == "__main__":
    # 1. Извлекаем последний кадр c05_oats_powder.mp4 (неперемешанные ингредиенты!)
    c05_last = W / "c05_last.jpg"
    extract_last_frame(V8 / "c05_oats_powder.mp4", c05_last)

    mix_prompt = (
        "Locked-off tripod 45-degree shot, camera never moves or zooms, kitchen background and white speckled bowl stay in the exact same spot. "
        "The right hand withdraws the small glass cup cleanly, then enters holding a stainless steel balloon whisk and vigorously whisks and stirs "
        "the separate rolled oats, white cottage cheese, raw yellow egg yolk, and banana puree inside the bowl. "
        "Visibly and smoothly over the clip, the separate ingredients blend together under the whisk into one uniform, thick, creamy pale-golden pancake batter with fine oat flecks, "
        "while the left hand steadies the bowl rim. Realistic hands with five fingers, natural kitchen ASMR whisking foley only, no voices, no music, no text."
    )

    finish_top_prompt = (
        "Locked-off tripod 45-degree shot, camera never moves or zooms, kitchen background, white speckled bowl, and the SINGLE tall fluffy golden-brown domed bowl-pancake stay 100% still and keep their exact shape and size. "
        "First: delicate wisps of hot steam rise from the plain golden domed pancake as the hands lift away. "
        "Second: the right hand enters smoothly with a metal spoon and places a thick glossy dollop of creamy white Greek yogurt right on the center of the golden dome. "
        "Third: male fingers enter from above and gently scatter fresh plump dark blueberries onto the white yogurt. "
        "Fourth: a spoon enters above and drizzles a thin glistening amber ribbon of golden honey over the blueberries and yogurt. "
        "Hands keep five fingers, natural kitchen ASMR foley only, no voices, no music, no text."
    )

    # Параллельно запускаем оба 8-секундных бесшовных клипа!
    with concurrent.futures.ThreadPoolExecutor(2) as ex:
        f_mix = ex.submit(gen_video, "v9_mix_real", c05_last, "abra_i2v_8s", mix_prompt)
        f_top = ex.submit(gen_video, "v9_finish_top", V8 / "final_c09_baked_single.jpg", "abra_i2v_8s", finish_top_prompt)
        p_mix = f_mix.result()
        p_top = f_top.result()

    # 2. Извлекаем последний кадр v9_finish_top.mp4 -> бесшовный разлом ТОЧНО ЭТОГО ЖЕ панкейка!
    top_last = W / "v9_finish_top_last.jpg"
    extract_last_frame(p_top, top_last)

    bite_prompt = (
        "Locked-off tripod 45-degree shot, camera never moves or zooms, the exact same white speckled bowl and the exact same SINGLE tall fluffy golden-brown domed pancake topped with yogurt, blueberries, and honey stay completely still. "
        "The right hand enters smoothly holding a stainless steel fork, gently presses the fork into the soft fluffy pancake, breaks off a thick airy golden-crumbed bite revealing the tender porous interior sponge crumb, "
        "and lifts the steaming bite slightly upward while the left hand steadies the bowl rim. "
        "Realistic hands with five fingers, natural kitchen ASMR foley only, no voices, no music, no text."
    )
    p_bite = gen_video("v9_finish_bite", top_last, "abra_i2v_4s", bite_prompt)

    make_verify_sheet(
        [
            ("mix", p_mix, [0.05, 0.35, 0.65, 0.95]),
            ("top", p_top, [0.05, 0.35, 0.68, 0.95]),
            ("bite", p_bite, [0.05, 0.35, 0.68, 0.95]),
        ],
        W / "sheet_v9_chains.jpg",
    )
    print("V9 CHAINS ALL DONE", flush=True)
