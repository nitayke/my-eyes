"""Hebrew narration with Chatterbox Multilingual (MIT, open weights) on Modal; Whisper checks which take is clearest.

  modal run docs/play/video-blender/voice_modal.py::main       # a few cents
  modal volume get enay-film-out voice docs/play/video-blender/out
The vowel points are written by hand, so the model does not have to guess them.
"""
import modal

# Short sentences alone come out garbled, so neighbours are spoken as one piece and cut apart at the words Whisper finds.
# name of each sentence -> how many words it has
GROUPS = {
    "a": ("הַטֶּלֶפוֹן מָלֵא בִּדְבָרִים טוֹבִים. וְלִפְעָמִים מַגִּיעָה גַּם תְּמוּנָה שֶׁלֹּא רְצִיתֶם לִרְאוֹת.", "הטלפון מלא בדברים טובים. ולפעמים מגיעה גם תמונה שלא רציתם לראות.", ["v1", "v2"]),
    "b": ("הָאֵיי אַיי שֶׁל עֵינַיי מְזַהֶה אוֹתָהּ, וּמְכַסֶּה. רַק אוֹתָהּ.", "ה-AI של עיניי מזהה אותה, ומכסה. רק אותה.", ["v3", "v3b"]),
    "c": ("אַתֶּם בּוֹחֲרִים כַּמָּה לְסַנֵּן. הָאֵיי אַיי רָץ בְּתוֹךְ הַטֶּלֶפוֹן. שׁוּם תְּמוּנָה לֹא יוֹצֵאת מִמֶּנּוּ.", "אתם בוחרים כמה לסנן. ה-AI רץ בתוך הטלפון. שום תמונה לא יוצאת ממנו.", ["v4", "v5", "v5b"]),
    "d": ("עֵינַיי. שׁוֹמְרִים עַל הָעֵינַיִים, בְּלִי לְוַותֵּר עַל הַטֶּלֶפוֹן.", "עיניי. שומרים על העיניים, בלי לוותר על הטלפון.", ["v7"]),
}
SEEDS = {"a": [2, 5, 6], "b": [5], "c": [2, 4], "d": [0, 6]}  # takes that came out clean on 25 Dec 2026; a group that is not here gets eight tries
app = modal.App("enay-voice")
vol = modal.Volume.from_name("enay-film-out", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.11").apt_install("ffmpeg", "libsndfile1", "git").pip_install("chatterbox-tts", "openai-whisper", "setuptools<81", "soundfile")


@app.function(image=image, gpu="A10G", timeout=600, retries=0, memory=16384, volumes={"/out": vol})
def speak(groups: dict, seeds: dict):
    import difflib
    import io
    import json
    import os
    import re
    import time

    import soundfile as sf
    import torch
    import whisper
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    t0 = time.time()
    tts = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
    asr = whisper.load_model("large-v3-turbo", device="cuda")
    print(f"models ready {time.time() - t0:.0f} s", flush=True)
    # "mekhase" (covers) sounds exactly like "makhase", so either spelling counts
    clean = lambda s: re.sub(r"[^א-תa-z]", "", s.lower().replace("מחסה", "מכסה"))  # noqa: E731
    out = {}
    for k, (text, plain, names) in groups.items():
        found = []
        for s in seeds.get(k, range(8)):
            torch.manual_seed(300 + s)
            wav = tts.generate(plain if s % 4 == 3 else text, language_id="he", exaggeration=.45, cfg_weight=.5, temperature=.6).squeeze().cpu().numpy()
            sf.write("/tmp/a.wav", wav, tts.sr)
            r = asr.transcribe("/tmp/a.wav", language="he", word_timestamps=True)
            sec = len(wav) / tts.sr
            score = difflib.SequenceMatcher(None, clean(r["text"]), clean(plain)).ratio()
            print(k, s, f"{sec:.2f}s {score:.3f}", r["text"], flush=True)
            b = io.BytesIO()
            sf.write(b, wav, tts.sr, format="WAV")
            found.append((score, sec, r["text"], [(w["word"], w["start"], w["end"]) for g in r["segments"] for w in g["words"]], b.getvalue()))
        out[k] = sorted(found, key=lambda x: (-round(x[0], 2), x[1]))[:2]
        os.makedirs("/out/voice", exist_ok=True)
        for i, (score, _, _, words, wav_bytes) in enumerate(out[k]):
            open(f"/out/voice/{k}{i}.wav", "wb").write(wav_bytes)
            open(f"/out/voice/{k}{i}.json", "w").write(json.dumps({"score": score, "words": words}, ensure_ascii=False, default=float))
        vol.commit()
    print(f"total {time.time() - t0:.0f} s")
    return out


@app.function(image=image, gpu="A10G", timeout=240, retries=0, memory=16384)
def hear(audio: bytes):
    import whisper
    open("/tmp/x.mp3", "wb").write(audio)
    r = whisper.load_model("large-v3-turbo", device="cuda").transcribe("/tmp/x.mp3", language="he", condition_on_previous_text=False)
    return [(round(float(g["start"]), 1), round(float(g["end"]), 1), g["text"]) for g in r["segments"]]


@app.local_entrypoint()
def check(audio: str):
    """Is the narration still clear over the music? modal run voice_modal.py::check --audio out/check.mp3"""
    for line in hear.remote(open(audio, "rb").read()):
        print("HEARD", *line)


@app.local_entrypoint()
def main():
    for k, best in speak.remote(GROUPS, SEEDS).items():
        for i, (score, sec, heard, words, b) in enumerate(best):
            print(f"BEST {k}{i}: {score:.3f} {sec:.2f}s {heard}")
