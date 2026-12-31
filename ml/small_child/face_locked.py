"""Right covers of the locked test that the small-child check would take off. Counts and scores only; shows and writes no picture.
python face_locked.py MAIN16.tflite FACES.tflite AGE.tflite LOCKED.jsonl ROOT OUT.json"""
import json, os, sys, time
from multiprocessing import Pool
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from face_check import Check
M, F, A, L, ROOT, OUT = sys.argv[1:7]
def start():
    global m, i, o, C
    from ai_edge_litert.interpreter import Interpreter
    cv2.setNumThreads(1); m = Interpreter(M, num_threads=1); m.allocate_tensors(); i, o = m.get_input_details()[0]["index"], m.get_output_details()[0]["index"]; C = Check(F, A)
def one(r):
    p = os.path.join(ROOT, r["path"]); im = cv2.imdecode(np.fromfile(p, np.uint8), 1) if os.path.isfile(p) else None
    if im is None: return None
    g = cv2.cvtColor(im, cv2.COLOR_BGR2RGB); k = 1080 / max(g.shape[:2]); g = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else g
    k = 320 / max(g.shape[:2]); b = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)[:320, :320]; c = np.zeros((320, 320, 3), "f4"); c[:b.shape[0], :b.shape[1]] = b
    m.set_tensor(i, (c / 255)[None]); m.invoke(); s = m.get_tensor(o)[0]
    if not (s[4] >= .1824 or (s[0] >= .4 and s[5] >= .43)): return []
    return [r["labels"].get("t_nude") == 1, r["part"] == "test", float(s[4]), *map(float, C.score(g))]
if __name__ == "__main__":
    t0 = time.time(); rows = [r for r in map(json.loads, open(L, encoding="utf-8")) if r["labels"].get("t_nude") == 1 or r["labels"].get("t_strong") == 1]
    with Pool(2, start) as p: got = p.map(one, rows, chunksize=16)
    json.dump(got, open(OUT, "w")); v = [x for x in got if x]; print("rows", len(rows), "no file", sum(x is None for x in got), "right covers at level 2", len(v), "nude", sum(x[0] for x in v), f"{time.time()-t0:.0f} s")
    for nm, px, sh, cf in (("old limits", 28, .1, .5), ("new limits", 18, .05, 0)):
        for t in (.5, .6, .7, .8, .9):
            h = [x for x in v if x[3] >= t and x[2] < .99 and x[5] >= px and x[6] >= sh and x[7] >= cf]
            print(nm, t, "taken off", len(h), "nude", sum(x[0] for x in h), "in test part", sum(x[1] for x in h))
