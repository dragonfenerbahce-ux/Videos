"""Generate voiceover for each script segment with Microsoft Edge neural voices.

Usage: python tools/tts.py videos/<name>
Writes build/seg_XX.mp3 and build/timings.json (word timings per segment).
"""
import asyncio
import json
import os
import sys

import edge_tts

PROXY = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")


async def synth(text, voice, rate, pitch, out_path):
    comm = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch,
                                boundary="WordBoundary", proxy=PROXY)
    words = []
    with open(out_path, "wb") as f:
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                f.write(chunk["data"])
            elif chunk["type"] == "WordBoundary":
                words.append({
                    "start": chunk["offset"] / 1e7,
                    "end": (chunk["offset"] + chunk["duration"]) / 1e7,
                    "text": chunk["text"],
                })
    return words


async def main(vdir):
    spec = json.load(open(os.path.join(vdir, "script.json"), encoding="utf-8"))
    bdir = os.path.join(vdir, "build")
    os.makedirs(bdir, exist_ok=True)
    timings = []
    for i, seg in enumerate(spec["segments"]):
        out = os.path.join(bdir, f"seg_{i:02d}.mp3")
        for attempt in range(4):
            try:
                words = await synth(seg["text"], spec["voice"], spec.get("rate", "+0%"),
                                    spec.get("pitch", "+0Hz"), out)
                break
            except Exception as e:  # network hiccup
                print("retry", i, e)
                await asyncio.sleep(2 * (attempt + 1))
        else:
            raise SystemExit(f"TTS failed for segment {i}")
        timings.append({"audio": out, "words": words})
        print(f"seg {i:02d}: {len(words)} words")
    json.dump(timings, open(os.path.join(bdir, "timings.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
