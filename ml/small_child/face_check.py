"""The rule of SmallChild.kt: is everybody whose face shows a small child? score(rgb) -> (P of the face that looks oldest, faces found, smallest px, largest share)."""
import cv2, numpy as np
import face as fm
from face import Faces, cut
TURNS, FAINT = (0, 1, 3), .35
class Check:
    def __init__(self, finder, age):
        from ai_edge_litert.interpreter import Interpreter
        self.f = Faces(finder); self.a = Interpreter(age, num_threads=1); self.a.allocate_tensors(); self.x, self.y = self.a.get_input_details()[0]["index"], self.a.get_output_details()[0]["index"]
    def find(self, g):
        fm.MIN_SCORE = FAINT; faint = None
        for t in TURNS:
            pic = np.ascontiguousarray(np.rot90(g, -t)) if t else g
            fs = self.f.find(pic); sure = [q for q in fs if q[0] >= .5]
            if sure: return pic, sure
            if fs and faint is None: faint = (pic, fs)
        return faint or (g, [])
    def age(self, pic, q):
        self.a.set_tensor(self.x, (cut(pic, q, 112).astype("f4") / 255)[None]); self.a.invoke(); return float(self.a.get_tensor(self.y)[0, 0])
    def score(self, g):
        pic, fs = self.find(g)
        if not fs or len(fs) > 5: return 0., len(fs), 0., 0., 0.
        z = [max(q[3] - q[1], q[4] - q[2]) for q in fs]
        return min(self.age(pic, q) for q in fs), len(fs), min(z), max(z) / max(g.shape[:2]), max(q[0] for q in fs)
