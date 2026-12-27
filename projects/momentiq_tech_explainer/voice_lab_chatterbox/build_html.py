import json, html
OUT="/Users/vishnunarayanvenugopal/.gemini/antigravity/brain/f941d749-6962-4201-92f4-a667eb5ba12a/chatterbox_emotion_ab_test.html"
lt=json.load(open("out/log_turbo.json")); lo=json.load(open("out/log_orig.json"))
base={"hook":7.2,"breakthrough":7.15,"finale":7.26}
L=[("hook","Hook","L02","I came home with two hundred gigabytes of three-sixty footage, and I never edited a single second of it."),
   ("breakthrough","Phase 3 breakthrough","L10","Then a local Whisper model hears every word, and a vision model checks what is really in the frame."),
   ("finale","Finale","L21","If you have a hard drive full of memories you never edited, they're not lost, they're just waiting for a director.")]
def dur(k,t):
    if t=="qwen3_v3": return base[k]
    f=f"out/{k}_{t}.wav"; return (lt if t=="turbo" else lo)[f]["dur"]
cols=[("qwen3_v3","Qwen3-TTS 1.7B (v3 baseline)","current pipeline voice","c0"),
      ("cb_ex055","Chatterbox · exaggeration 0.55","warm, natural conversational","c1"),
      ("cb_ex080","Chatterbox · exaggeration 0.80","expressive, excited, dynamic","c2"),
      ("turbo","Chatterbox-Turbo (neutral)","exaggeration not supported","c3")]
cards=""
for k,name,lid,text in L:
    cells=""
    for t,title,sub,cls in cols:
        cells+=f'''<div class="cell {cls}"><div class="ct">{title}</div><div class="cs">{sub} · {dur(k,t):.1f}s</div>
<audio controls preload="none" src="voice_lab_audio/{k}_{t}.mp3"></audio></div>'''
    cards+=f'''<section class="card"><h2>{name} <span class="id">{lid}</span></h2><p class="q">“{html.escape(text)}”</p><div class="grid">{cells}</div></section>'''
page=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Chatterbox Emotion A/B Test · MomentIQ</title><style>
:root{{--bg:#0f1115;--card:#171a21;--line:#262b36;--fg:#e8eaf0;--mut:#8b93a5;--c0:#8b93a5;--c1:#4cc2a0;--c2:#f0a04b;--c3:#7aa2f7}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;padding:32px 20px}}
main{{max-width:1180px;margin:0 auto}}h1{{font-size:24px;margin:0 0 4px}}.sub{{color:var(--mut);margin:0 0 20px}}
.note{{background:var(--card);border:1px solid var(--line);border-left:3px solid var(--c2);border-radius:8px;padding:12px 16px;margin:0 0 24px;color:#c9cedb;font-size:14px}}
.note b{{color:var(--fg)}}.card{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px 20px;margin-bottom:20px}}
h2{{font-size:17px;margin:0 0 6px}}.id{{color:var(--mut);font-weight:400;font-size:12px;margin-left:6px}}.q{{color:#c9cedb;margin:0 0 14px;font-style:italic}}
.grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}}@media(max-width:980px){{.grid{{grid-template-columns:repeat(2,1fr)}}}}@media(max-width:540px){{.grid{{grid-template-columns:1fr}}}}
.cell{{border:1px solid var(--line);border-top:3px solid var(--c);border-radius:8px;padding:10px 10px 8px;background:#12151b}}
.c0{{--c:var(--c0)}}.c1{{--c:var(--c1)}}.c2{{--c:var(--c2)}}.c3{{--c:var(--c3)}}
.ct{{font-weight:600;font-size:13px}}.cs{{color:var(--mut);font-size:12px;margin-bottom:8px}}audio{{width:100%;height:36px}}
footer{{color:var(--mut);font-size:12px;margin-top:8px}}</style></head><body><main>
<h1>Chatterbox Emotion A/B Test</h1>
<p class="sub">3 MomentIQ hero lines · same voice reference (Vishnu 1.10x “open road euphoria”) · all clips loudness-matched to −18 LUFS</p>
<div class="note"><b>Read first:</b> Chatterbox-<b>Turbo</b> has no emotion-exaggeration control (<code>emotion_adv=false</code>; mlx-audio ignores the parameter), so a 0.55 vs 0.80 test on Turbo would only compare random sampling. The two exaggeration columns therefore use the <b>original Chatterbox 8-bit</b> (<code>cfg_weight=0.5</code>), where the knob is real. Turbo is included as a single neutral take for reference. Each take is a single seed, not cherry-picked. Only one clip plays at a time.</div>
{cards}
<footer>Models: mlx-community/Chatterbox-TTS-8bit, mlx-community/chatterbox-turbo-8bit via mlx-audio 0.6.13 on Apple Silicon · baseline: v3 Qwen3-TTS raw cache take (pre-master) · loudness normalised with static two-pass loudnorm (linear), so dynamics are unchanged.</footer>
</main><script>
document.addEventListener('play',e=>{{document.querySelectorAll('audio').forEach(a=>{{if(a!==e.target)a.pause()}})}},true);
</script></body></html>'''
open(OUT,"w").write(page); print("ok",len(page))
