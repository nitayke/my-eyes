"""Open Images, chosen by human labels only (select_oi.py) -> features of the main model. The pictures are read into memory and dropped at once: nobody sees them, nothing but features is written.
A child picture with the slightest sign of nudity or revealing clothes for the main model is thrown away before its features are taken."""
import json,os,sys,urllib.request,zlib,numpy as np,cv2,torch,timm
from concurrent.futures import ThreadPoolExecutor
from torch import nn
from face import Faces
torch.set_num_threads(4); cv2.setNumThreads(1)
sd=torch.load(os.environ['MODEL'],map_location='cpu',weights_only=True)
bb=timm.create_model('mobilenetv4_conv_small',pretrained=False,num_classes=0,global_pool=''); bb.load_state_dict({k[9:]:v for k,v in sd.items() if k.startswith('backbone.')}); bb.eval()
head=nn.Sequential(nn.Linear(1920,256),nn.Hardswish(),nn.Dropout(.2),nn.Linear(256,15)); head.load_state_dict({k[5:]:v for k,v in sd.items() if k.startswith('head.')}); head.eval()
D={'train':'train','val':'validation','test':'test'}
def get(k):
    for _ in range(2):
        try: return cv2.cvtColor(cv2.imdecode(np.frombuffer(urllib.request.urlopen(f'https://open-images-dataset.s3.amazonaws.com/{D[k[0]]}/{k[1]}.jpg',timeout=30).read(),np.uint8),1),cv2.COLOR_BGR2RGB)
        except Exception: pass
def box(im):
    k=320/max(im.shape[:2]); im=cv2.resize(im,None,fx=k,fy=k,interpolation=cv2.INTER_AREA)[:320,:320]; c=np.zeros((320,320,3),np.uint8); c[:im.shape[0],:im.shape[1]]=im; return c
def run(ims):
    with torch.inference_mode():
        f=bb.forward_features((torch.from_numpy(np.stack(ims).astype('f4')/255).permute(0,3,1,2)-sd['mean'])/sd['std']); f=torch.cat([f.mean((2,3)),f.amax((2,3))],1); return f.numpy(),torch.sigmoid(head(f)).numpy()
faces=Faces('bf/blaze_face_full_range.tflite'); S=json.load(open('oi/sel.json'))
kind=sys.argv[1]; todo=S[kind][:int(sys.argv[2])]; F,P,I,V=[],[],[],[]; lost=undressed=0
with ThreadPoolExecutor(24) as ex:
    for a in range(0,len(todo),96):
        ks=todo[a:a+96]; got=[(k,g) for k,g in zip(ks,ex.map(get,ks)) if g is not None]; lost+=len(ks)-len(got)
        if not got: continue
        f,p=run([box(g) for _,g in got]); more=[]
        for n,(k,g) in enumerate(got):
            if kind=='child' and (p[n,4]>=.03 or p[n,5]>=.05 or p[n,2]>=.4): undressed+=1; continue
            F.append(f[n]); P.append(p[n,:6]); I.append(k[1]); V.append(0); r=np.random.RandomState(zlib.crc32(k[1].encode())); h,w=g.shape[:2]
            z=r.uniform(.55,.9); y0,x0=int(r.uniform(0,h*(1-z))),int(r.uniform(0,w*(1-z))); more.append((k[1],1,box(g[y0:y0+int(h*z),x0:x0+int(w*z)])))
            fs=faces.find(g)
            if fs and len(fs)<=2 and max(q[4]-q[2] for q in fs)>.06*max(h,w):
                m=g.copy(); y=int(min(h,max(q[4] for q in fs)+.05*h)); m[y:]=r.randint(0,255,3); more.append((k[1],2,box(m)))
        for b in range(0,len(more),64):
            f,p=run([m[2] for m in more[b:b+64]])
            for q,m in enumerate(more[b:b+64]): F.append(f[q]); P.append(p[q,:6]); I.append(m[0]); V.append(m[1])
        del got,more
np.savez(f'oi/f_{kind}.npz',f=np.array(F,'f4'),p=np.array(P),id=np.array(I),v=np.array(V)); print(kind,len(todo),'asked, not read',lost,'dropped as maybe not dressed',undressed,'views',np.bincount(V),flush=True)
