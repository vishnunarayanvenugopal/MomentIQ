"""Mouth-ROI sharpness of a render relative to the source loop; prints how many frames are badly smeared."""
import sys, numpy as np, cv2
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); import timeline_lib as TL
P = TL.P; bx = np.load(P / "work" / "loop_boxes_final.npy")
of = TL.read_bgr(sys.argv[1]); lf = TL.read_bgr(P / "ref" / "vishnu_loop_pingpong.mp4"); n = len(of)
def sharp(f, b):
    x1, y1, x2, y2 = b; h = y2 - y1; w = x2 - x1
    return cv2.Laplacian(cv2.cvtColor(f[y1 + int(.62 * h):y2, x1 + int(.2 * w):x2 - int(.2 * w)], cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
sl = np.array([sharp(lf[i], bx[i]) for i in range(900)])
rel = np.array([sharp(of[i], bx[i % 900]) / sl[i % 900] for i in range(n)])
print(f"{sys.argv[1]}: rel sharpness median {np.median(rel):.2f} p10 {np.percentile(rel,10):.2f} p2 {np.percentile(rel,2):.2f} min {rel.min():.2f} | frames<0.15: {(rel<0.15).sum()} ({(rel<0.15).mean()*100:.1f}%)")
np.save(P / "work" / "rel_sharp.npy", rel)
