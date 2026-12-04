"""build_mousse.py — Ролик №2: Шоколадный мусс из 3 продуктов без сахара.
Фаза 1: говорящие клипы (хук + финал с тизером ролика №3) и 7 POV-кадров сверху на чистой столешнице (без доски).
"""
import base64, concurrent.futures, json, shutil, urllib.request
from pathlib import Path
import mcp_call as m
import reel_pipe as rp

W = Path("work/mousse")
W.mkdir(parents=True, exist_ok=True)

LN = {
    "1": "А вы знали, что если смешать банан, какао и мягкий творог, получится шоколадный мусс без сахара?",
    "4": "Напиши слово МУСС в комментариях, и я пришлю рецепт. Подпишись, завтра покажу белковый панкейк за две минуты.",
}

c = rp.OpenFlowClient()
b64 = lambda p: base64.b64encode(Path(p).read_bytes()).decode()
FACE = b64("characters/hardy_loose3_chest.jpg")
VA = json.load(open("characters/wellness_ru_v8.json"))["voice_anchor"]
whisper = rp.WhisperModel("small", device="cpu", compute_type="int8")

FRAME = (
    "Tight medium close-up, chest-up, camera at eye level straight in front of him, "
    "the kitchen island and anything on it are BELOW the frame and NOT visible; "
    "the same kitchen background as in the reference photo (window, plant). "
    "Locked-off static camera that never moves or zooms, he stays centred. "
)


def talk(name, prompt, line, tries=4):
    best = (-1.0, None)
    for i in range(1, tries + 1):
        r = m.call(
            "generate_video_with_reference",
            {
                "prompt": prompt,
                "reference_images_base64": [FACE],
                "video_model_key": "abra_r2v_8s",
                "aspect": "VIDEO_ASPECT_RATIO_PORTRAIT",
            },
        )
        if not isinstance(r, dict) or r.get("status") != "done":
            print(f"[{name}#{i}] job fail:", str(r)[:140], flush=True)
            continue
        url = [u for u in r["download_urls"] if u.split("?")[0].endswith(".mp4")][0]
        d = W / f"{name}.mp4"
        urllib.request.urlretrieve(url, d)
        sc, msg = rp.speech_score(d, line, "ru", whisper)
        print(f"[{name}#{i}] {msg}", flush=True)
        if sc > best[0]:
            best = (sc, W / f"{name}_best.mp4")
            shutil.copy(d, best[1])
        if sc >= 0.97:
            break
    if best[1] and best[1].exists():
        shutil.copy(best[1], W / f"{name}.mp4")


def hook():
    talk(
        "clip1",
        'The man looks directly into the camera and says in Russian to the viewer, naturally and calmly: "'
        + LN["1"]
        + '" Relaxed natural face and small hand gestures near his chest. '
        + FRAME
        + VA
        + " Same man, same apron, no subtitles, no text, no music.",
        LN["1"],
    )


def cta():
    talk(
        "clip4",
        "The man holds a small clear glass dessert bowl filled with glossy dark chocolate mousse dusted with cocoa powder in his left hand and a teaspoon in his right hand, both at chest height. "
        'He speaks Russian to the camera, naturally and calmly: "'
        + LN["4"]
        + '" '
        + FRAME
        + VA
        + " Same man, same apron, no subtitles, no text, no music.",
        LN["4"],
    )


# ---- 7 чистых POV-кадров сверху (без доски и лишних предметов!)
CT = (
    "Completely clean, bare, uniform matte warm-grey quartz kitchen countertop filling the entire background, "
    "NO cutting board, NO clutter, NO veins, NO glare, NO reflections. "
    "Top-down 90-degree overhead smartphone camera view, soft natural window daylight, neutral white balance, "
    "ordinary authentic smartphone photo look, no text, no watermark. "
)
HANDS = "Two male forearms in dark charcoal-grey short sleeves entering from the bottom-left and bottom-right edges, realistic hands with exactly five fingers each, no face visible."
BOWL = "a matte white speckled ceramic mixing bowl centered in the frame (about 52% of frame width)"
GLASS = "a small clear glass dessert bowl centered in the frame (about 46% of frame width)"

BASE_S1 = (
    CT
    + f"In the center sits {BOWL} containing half of a peeled ripe banana. "
    + HANDS
    + " Both hands are breaking the second half of the ripe peeled banana right above the bowl."
)

KW = (
    "Edit this exact overhead photo. Keep the camera height, 90-degree top-down angle, lens, zoom, lighting, "
    "and the completely bare uniform matte warm-grey quartz countertop IDENTICAL (no cutting board, no clutter). "
    "Ordinary smartphone photo look, no text, no watermark. Change ONLY this: "
)

SC_EDIT = [
    ("s2_mash", f"{BOWL} contains broken ripe banana pieces; {HANDS} The right hand holds a steel fork pressing down to mash the banana into a smooth pale puree, the left hand steadies the bowl."),
    ("s3_tvorog", f"{BOWL} contains smooth mashed banana puree; {HANDS} The right hand holds a tablespoon heaped with thick creamy white soft cottage cheese (quark) right above the bowl, the left hand steadies the bowl."),
    ("s4_cocoa", f"{BOWL} contains mashed banana and thick white soft cottage cheese; {HANDS} The right hand holds a tablespoon full of rich dark brown cocoa powder tilted right above the bowl so cocoa begins to fall, the left hand steadies the bowl."),
    ("s5_whisk", f"{BOWL} contains a thick glossy rich dark chocolate mousse mixture being blended; {HANDS} The right hand holds a small stainless steel whisk inside the bowl stirring the silky chocolate mousse, the left hand steadies the bowl."),
    ("s6_serve", f"Replace the ceramic bowl with {GLASS} already filled 3/4 with silky glossy dark chocolate mousse; {HANDS} The right hand holds a small fine-mesh tea strainer dusted with cocoa powder right above the glass bowl, the left hand steadies the glass."),
    ("s7_spoon", f"{GLASS} is filled with rich velvety dark chocolate mousse, lightly dusted with dark cocoa powder on top, looking irresistibly creamy and glossy; {HANDS} The right hand dips a clean teaspoon into the center of the chocolate mousse, lifting a smooth rich spoonful, the left hand rests gently near the bowl."),
]


def gen_img(k, prompt, refs=None):
    payload = {"prompt": prompt, "model": "GEM_PIX_2", "aspect": "IMAGE_ASPECT_RATIO_PORTRAIT"}
    if refs:
        payload["reference_images"] = [b64(p) for p in refs]
    for _ in range(3):
        try:
            r = c.run_job("/v1/jobs/image", payload, label=k)
            c.download(c.extract_dl(r), W / f"{k}.jpg")
            rp.run(["ffmpeg", "-y", "-i", str(W / f"{k}.jpg"), "-vf", "scale=720:1280:flags=lanczos", "-q:v", "2", str(W / f"final_{k}.jpg")])
            print("saved still", k, flush=True)
            return
        except RuntimeError as e:
            print("retry", k, str(e)[:80], flush=True)


def stills():
    gen_img("s1_banana", BASE_S1, refs=None)
    prev = "s1_banana"
    for k, desc in SC_EDIT:
        refs = [W / "s1_banana.jpg"] + ([W / f"{prev}.jpg"] if prev != "s1_banana" else [])
        gen_img(k, KW + desc, refs=refs)
        prev = k


if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(3) as ex:
        fs = [ex.submit(hook), ex.submit(cta), ex.submit(stills)]
        for f in fs:
            f.result()
    print("PHASE1 ALL DONE", flush=True)
