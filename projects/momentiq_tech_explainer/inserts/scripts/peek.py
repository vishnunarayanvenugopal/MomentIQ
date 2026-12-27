"""Debug helper: montage of N evenly spaced frames from an insert -> work/peek/<id>.jpg (not a deliverable)."""
import subprocess, sys
from pathlib import Path
from PIL import Image
OUT = Path(__file__).resolve().parents[1]
def peek(iid, n=4, cols=2, scale=0.75):
    f = OUT / "out" / f"{iid}.mp4"
    dur = float(subprocess.run(["ffprobe","-v","error","-show_entries","format=duration","-of","csv=p=0",str(f)],capture_output=True,text=True).stdout)
    ims = []
    for i in range(n):
        t = dur * (i + 0.5) / n
        raw = subprocess.run(["ffmpeg","-loglevel","error","-ss",f"{t:.3f}","-i",str(f),"-frames:v","1","-f","rawvideo","-pix_fmt","rgb24","-"],capture_output=True).stdout
        ims.append(Image.frombytes("RGB",(1280,720),raw))
    w,h = int(1280*scale), int(720*scale); rows=(n+cols-1)//cols
    sh = Image.new("RGB",(w*cols,h*rows))
    for i,im in enumerate(ims): sh.paste(im.resize((w,h)),((i%cols)*w,(i//cols)*h))
    (OUT/"work"/"peek").mkdir(exist_ok=True); o = OUT/"work"/"peek"/f"{iid}.jpg"; sh.save(o,quality=88); print(o)
if __name__=="__main__":
    peek(sys.argv[1], int(sys.argv[2]) if len(sys.argv)>2 else 4)
