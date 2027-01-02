"""Free Kaggle CPU job (`push gpu` for a T4, which may wait in the queue): the public pictures of ml/locked_stress_v2.jsonl (from R2, prefix stress_v2/) scored by the three teachers and by phone models. Are the teachers right where the phone model is wrong? 2 Jan 2027.

    python ml/kaggle_stress.py push      # a read-only key of one hour for that prefix goes into the private job; needs access to the Cloudflare and Kaggle APIs
    python ml/kaggle_stress.py get OUT.npz
Teachers' order in `teachers`: woman, revealing, nude, strong (v10), the same as `phone` (picture, model, view: whole / 12% cut, answer).
"""
import base64
import io
import json
import os
import sys
import urllib.request
import zipfile

HERE, SLUG, ACC, BUCKET = os.path.dirname(os.path.abspath(__file__)), "modesty-stress-teachers-cpu", "7724e75ac779b49d89e226bd91ed10fe", "my-eyes-ml-us"
NETS = ["f37n.pt", "f39m.pt"]
JOB = r'''
import base64,glob,io,json,os,subprocess,sys,time,zipfile
from concurrent.futures import ThreadPoolExecutor
os.environ.update(OUTPUTS="zones",LETTERBOX="stretch",TOKENIZERS_PARALLELISM="false")
subprocess.run([sys.executable,"-m","pip","install","-q","boto3","timm","transformers"])
CODE,KEY,NETS=__ARGS__
zipfile.ZipFile(io.BytesIO(base64.b85decode(CODE))).extractall("/tmp/app");sys.path.insert(0,"/tmp/app")
import boto3,numpy as np,torch
from PIL import Image
import train_student as ts
c=boto3.client("s3",region_name="auto",**KEY)
get=lambda k:c.get_object(Bucket="my-eyes-ml-us",Key="stress_v2/"+k)["Body"].read()
M=[json.loads(l) for l in get("locked_stress_v2.jsonl").decode().splitlines() if l.strip()]
M=[r for r in M if r["slice"]!="phone_blindspots"]
with ThreadPoolExecutor(32) as ex: B=list(ex.map(lambda r:get(r["path"].removeprefix("ml/data/")),M))
import hashlib
assert all(hashlib.sha1(b).hexdigest()==r["sha1"] for b,r in zip(B,M)),"a picture differs from the manifest"
I=[Image.open(io.BytesIO(b)).convert("RGB") for b in B]
one=lambda n:glob.glob(f"/kaggle/input/**/{n}",recursive=True)[0]
D="cuda" if torch.cuda.is_available() else "cpu"
def cut(im):
    w,h=im.size;x,y=int(w*.12),int(h*.12);return im.crop((x,y,w-x,h-y))
P=np.zeros((len(I),len(NETS),2,4),np.float32);T=np.zeros((len(I),4),np.float32);E=np.zeros((len(I),3,3),np.float32)
q=np.load(one("teacher_heads_v10.npz"));mix={"ft19x6_lp1v9_raw":.4,"ft20":.3,"lp2v9":.3}
with torch.inference_mode():
    for m,f in enumerate(NETS):
        net=ts.load_net(one(f)).eval().to(D)
        for v in (0,1):
            for a in range(0,len(I),64):
                x=torch.stack([ts.to_u8(ts.letterbox(cut(i) if v else i)) for i in I[a:a+64]]).to(D).float()/255
                P[a:a+64,m,v]=torch.sigmoid(net(x,logits=True).float())[:,[0,2,4,5]].cpu()
    z=0;ask=dict(belly=0,thigh=0)
    for j,(n,w) in enumerate(mix.items()):
        t=ts.load_teacher(one(f"teacher_{n}.pt")).float().eval().to(D);H=[]
        for a in range(0,len(I),32):
            x=torch.stack([ts.to_u8(i.resize((t.size,)*2,Image.BICUBIC)) for i in I[a:a+32]]).to(D).float()
            H.append(t.enc(pixel_values=(x/255-.5)/.5).pooler_output)
        H=torch.cat(H);o=t.head(H).float().cpu().numpy().clip(-7.6,7.6);z=z+w*o;E[:,j]=1/(1+np.exp(-o[:,[0,4,6]]))
        u=torch.nn.functional.normalize(H.float(),dim=1).cpu().numpy()*float(q["scale"])
        for k in ask: ask[k]=ask[k]+(u@q[f"{k}_{n}_w"]+q[f"{k}_{n}_b"])/3
        del t
g=np.max([z[:,6],z[:,7]]+[q[f"{k}_cal"][0]*v+q[f"{k}_cal"][1] for k,v in ask.items()],0)
T=1/(1+np.exp(-np.stack([z[:,0],z[:,2],z[:,4],g],1)))
b=io.BytesIO();np.savez_compressed(b,phone=P.astype(np.float16),teachers=T.astype(np.float16),each=E.astype(np.float16),sha1=np.array([r["sha1"] for r in M]),nets=np.array(NETS))
s=base64.b64encode(b.getvalue()).decode()
for a in range(0,len(s),2000): print("DATA",s[a:a+2000],flush=True)
print("END",len(s),flush=True)
'''


def call(url, body=None):
    r = urllib.request.Request(url, data=json.dumps(body).encode() if body else None, headers={"Content-Type": "application/json", "User-Agent": "curl/8"})
    return json.load(urllib.request.urlopen(r))


def push():
    cf = f"https://api.cloudflare.com/client/v4/accounts/{ACC}"
    r = call(f"{cf}/r2/temp-access-credentials", dict(bucket=BUCKET, parentAccessKeyId=call(f"{cf}/tokens/verify")["result"]["id"], ttlSeconds=3600, permission="object-read-only", prefixes=["stress_v2/"]))["result"]
    key = dict(endpoint_url=f"https://{ACC}.r2.cloudflarestorage.com", aws_access_key_id=r["accessKeyId"], aws_secret_access_key=r["secretAccessKey"], aws_session_token=r["sessionToken"])
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
        for f in ("train_student.py", "phone_look.py", "dataset.py", "levels.py", "exp0_eval.py"):
            z.write(f"{HERE}/{f}", f)
    s = JOB.replace("__ARGS__", repr((base64.b85encode(b.getvalue()).decode(), key, NETS)))
    compile(s, "run.py", "exec")
    a = call("https://www.kaggle.com/api/v1/kernels/push", dict(slug=f"nitayke/{SLUG}", newTitle=SLUG, text=s, language="python", kernelType="script", isPrivate=True, enableGpu="gpu" in sys.argv, enableInternet=True,
                datasetDataSources=[f"nitayke/modesty-{v}" for v in ("f37-state", "teachers-v9", "f39-try")], competitionDataSources=[], kernelDataSources=[], categoryIds=[]))
    print({k: a.get(k) for k in ("versionNumber", "error", "invalidDatasetSources")})


def get(out):
    q = f"?userName=nitayke&kernelSlug={SLUG}"
    st = call(f"https://www.kaggle.com/api/v1/kernels/status{q}")
    print(st["status"], st.get("failureMessage"))
    if st["status"] in ("running", "queued"):
        return
    log = call(f"https://www.kaggle.com/api/v1/kernels/output{q}").get("log") or "[]"
    log = json.loads(log)
    text = "".join(v["data"] for v in log if v["stream_name"] == "stdout")
    s = "".join(v[5:] for v in text.splitlines() if v.startswith("DATA "))
    if f"END {len(s)}" not in text or not s:
        sys.exit("".join(v["data"] for v in log)[-1500:])
    open(out, "wb").write(base64.b64decode(s))
    print("wrote", out)


if __name__ == "__main__":
    push() if sys.argv[1] == "push" else get(sys.argv[2])
