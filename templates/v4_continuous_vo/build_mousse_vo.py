"""build_mousse_vo.py — генерирует 8-секундную закадровую озвучку шагов готовки тем же голосом Марка (abra_r2v_8s)."""
import base64, json, shutil, urllib.request
from pathlib import Path
import mcp_call as m
import reel_pipe as rp

W = Path("work/mousse")
LN2 = "Разминаем спелый банан, добавляем мягкий творог, ложку какао и взбиваем в глянцевый шоколадный крем. Пять минут — и десерт готов."

b64 = lambda p: base64.b64encode(Path(p).read_bytes()).decode()
FACE = b64("characters/hardy_loose3_chest.jpg")
VA = json.load(open("characters/wellness_ru_v8.json"))["voice_anchor"]
whisper = rp.WhisperModel("small", device="cpu", compute_type="int8")

FRAME = (
    "Tight medium close-up, chest-up, camera at eye level straight in front of him, "
    "locked-off static camera, same kitchen background as reference photo. "
)
PROMPT = (
    'The man looks directly into the camera and says in Russian calmly and clearly, at a steady brisk pace: "'
    + LN2
    + '" '
    + FRAME
    + VA
    + " Same man, same apron, no subtitles, no text, no music."
)

best = (-1.0, None)
for i in range(1, 5):
    r = m.call(
        "generate_video_with_reference",
        {
            "prompt": PROMPT,
            "reference_images_base64": [FACE],
            "video_model_key": "abra_r2v_8s",
            "aspect": "VIDEO_ASPECT_RATIO_PORTRAIT",
        },
    )
    if not isinstance(r, dict) or r.get("status") != "done":
        print(f"[clip2_vo#{i}] job fail:", str(r)[:140], flush=True)
        continue
    url = [u for u in r["download_urls"] if u.split("?")[0].endswith(".mp4")][0]
    d = W / "clip2_vo.mp4"
    urllib.request.urlretrieve(url, d)
    sc, msg = rp.speech_score(d, LN2, "ru", whisper)
    print(f"[clip2_vo#{i}] {msg}", flush=True)
    if sc > best[0]:
        best = (sc, W / "clip2_vo_best.mp4")
        shutil.copy(d, best[1])
    if sc >= 0.96:
        break

if best[1] and best[1].exists():
    shutil.copy(best[1], W / "clip2_vo.mp4")
print("VO DONE best=", best[0], flush=True)
