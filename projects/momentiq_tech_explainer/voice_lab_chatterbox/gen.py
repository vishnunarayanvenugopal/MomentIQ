import sys, time, json, os, shutil
import numpy as np, soundfile as sf
from mlx_audio.tts.utils import load_model

REF = "/Users/vishnunarayanvenugopal/Desktop/VidX/assets/voice_refs/creator_youtube_1_1x/exp_ref_open_road_euphoria_1_1x.wav"
LINES = {
  "hook":      "I came home with two hundred gigabytes of three-sixty footage, and I never edited a single second of it.",
  "breakthrough": "Then a local Whisper model hears every word, and a vision model checks what is really in the frame.",
  "finale":    "If you have a hard drive full of memories you never edited, they're not lost, they're just waiting for a director.",
}
which = sys.argv[1]  # turbo | orig
OUT = "out"
if which == "turbo":
    repo, jobs = "mlx-community/chatterbox-turbo-8bit", [("turbo", None)]
else:
    repo, jobs = "mlx-community/Chatterbox-TTS-8bit", [("ex055", 0.55), ("ex080", 0.80)]
t0 = time.time(); model = load_model(repo); print("load", repo, round(time.time()-t0,1), "s", flush=True)
log = {}
for tag, ex in jobs:
    for name, text in LINES.items():
        t = time.time()
        kw = dict(text=text, ref_audio=REF)
        if ex is not None: kw.update(exaggeration=ex, cfg_weight=0.5)
        chunks = [np.array(r.audio) for r in model.generate(**kw)]
        a = np.concatenate(chunks).astype("float32").reshape(-1)
        fn = f"{OUT}/{name}_{'turbo' if which=='turbo' else 'cb_'+tag}.wav"
        sf.write(fn, a, model.sample_rate)
        dur = len(a)/model.sample_rate; el = time.time()-t
        log[fn] = dict(dur=round(dur,2), gen_s=round(el,1), rtf=round(el/dur,2), peak=round(float(np.abs(a).max()),3), exaggeration=ex)
        print(fn, log[fn], flush=True)
json.dump(log, open(f"{OUT}/log_{which}.json","w"), indent=1)
