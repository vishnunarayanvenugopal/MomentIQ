import json, subprocess, shutil, os
V3="/Users/vishnunarayanvenugopal/Desktop/VidX/projects/momentiq_tech_explainer/v3/vo_cache/"
DEST="/Users/vishnunarayanvenugopal/.gemini/antigravity/brain/f941d749-6962-4201-92f4-a667eb5ba12a/voice_lab_audio/"
os.makedirs(DEST, exist_ok=True)
m={l['id']:l['wav'] for l in json.load(open('/Users/vishnunarayanvenugopal/Desktop/VidX/projects/momentiq_tech_explainer/v3/voice_manifest.json'))['lines']}
src={"hook":m["L02"],"breakthrough":m["L10"],"finale":m["L21"]}
jobs=[]
for k,p in src.items():
    shutil.copy(p, f"out/{k}_qwen3_v3.wav")   # keep a local copy of the baseline
    jobs.append((f"out/{k}_qwen3_v3.wav", f"{k}_qwen3_v3.mp3"))
    for t in ("cb_ex055","cb_ex080","turbo"):
        jobs.append((f"out/{k}_{t}.wav", f"{k}_{t}.mp3"))
T=dict(I=-18,TP=-1.5,LRA=11)
res={}
for s,d in jobs:
    r=subprocess.run(["ffmpeg","-hide_banner","-nostats","-i",s,"-af",f"loudnorm=I={T['I']}:TP={T['TP']}:LRA={T['LRA']}:print_format=json","-f","null","-"],capture_output=True,text=True).stderr
    j,_=json.JSONDecoder().raw_decode(r[r.rindex("{"):])
    f=(f"loudnorm=I={T['I']}:TP={T['TP']}:LRA={T['LRA']}:measured_I={j['input_i']}:measured_TP={j['input_tp']}"
       f":measured_LRA={j['input_lra']}:measured_thresh={j['input_thresh']}:offset={j['target_offset']}:linear=true")
    subprocess.run(["ffmpeg","-y","-loglevel","error","-i",s,"-af",f,"-ar","44100","-ac","1","-c:a","libmp3lame","-b:a","128k",DEST+d],check=True)
    res[d]=dict(in_lufs=j['input_i'],in_tp=j['input_tp'])
    print(d,res[d])
