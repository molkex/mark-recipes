"""build_mousse2.py — Фаза 2: 7 немых POV-клипов готовки шоколадного мусса (abra_i2v_4s)."""
import base64, concurrent.futures
from pathlib import Path
import reel_pipe as rp

W = Path("work/mousse")
c = rp.OpenFlowClient()
b64 = lambda p: base64.b64encode(Path(p).read_bytes()).decode()

HOLD = (
    "Everything else stays still, the overhead camera stays perfectly steady and locked off, "
    "hands keep exactly five fingers, objects keep their exact shape and colour, "
    "subtle natural kitchen foley sounds only, no voices, no music, no text."
)

ACT = {
    "s1_banana": "Both hands smoothly break the ripe banana pieces and drop them into the white ceramic bowl.",
    "s2_mash": "The right hand presses the steel fork down twice to mash the banana into a smooth creamy puree inside the bowl.",
    "s3_tvorog": "The right hand tilts the tablespoon to drop the thick creamy white cottage cheese smoothly onto the banana puree.",
    "s4_cocoa": "The right hand gently tilts and taps the tablespoon so rich dark cocoa powder falls in a soft cloud onto the cottage cheese.",
    "s5_whisk": "The right hand whisks the glossy dark chocolate mousse in two smooth slow circles until silky and uniform.",
    "s6_serve": "The right hand gently taps the small tea strainer so a light dusting of dark cocoa powder falls onto the chocolate mousse.",
    "s7_spoon": "The right hand slowly scoops a smooth glossy spoonful of rich velvety dark chocolate mousse upward from the glass bowl.",
}


def shot(k):
    for attempt in range(3):
        try:
            r = c.run_job(
                "/v1/jobs/video",
                {
                    "prompt": ACT[k] + " " + HOLD,
                    "video_model_key": "abra_i2v_4s",
                    "aspect": "VIDEO_ASPECT_RATIO_PORTRAIT",
                    "start_image": b64(W / f"final_{k}.jpg"),
                    "poll_timeout": 600,
                },
                label=k,
            )
            c.download(c.extract_dl(r), W / f"{k}.mp4")
            print("saved", k, flush=True)
            return
        except RuntimeError as e:
            print("retry", k, attempt + 1, str(e)[:80], flush=True)
    raise RuntimeError(f"failed {k}")


if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(4) as ex:
        fs = [ex.submit(shot, k) for k in ACT]
        for f in fs:
            f.result()
    print("PHASE2 ALL DONE", flush=True)
