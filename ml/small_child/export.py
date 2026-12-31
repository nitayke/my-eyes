"""The main model with its 15 outputs and the small-child output as the 16th -> out/modesty_320.tflite, compared with the app's file (app/modesty_320.tflite). Needs tensorflow, tf_keras and onnx2tf."""
import os,sys,glob,shutil,subprocess,tempfile,numpy as np,torch,timm,cv2
from torch import nn
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from export_tflite import relu6_acts
sd=torch.load(os.environ['MODEL'],map_location='cpu',weights_only=True); c=torch.load('out/child.pt')
class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.backbone=timm.create_model('mobilenetv4_conv_small',pretrained=False,num_classes=0,global_pool=''); s.head=nn.Sequential(nn.Linear(1920,256),nn.Hardswish(),nn.Dropout(.2),nn.Linear(256,15)); s.child=nn.Sequential(nn.Linear(1920,64),nn.Hardswish(),nn.Linear(64,1)); s.register_buffer('mean',sd['mean']); s.register_buffer('std',sd['std'])
    def forward(s,x):
        f=s.backbone.forward_features((x-s.mean)/s.std); h=torch.cat([f.mean((2,3)),f.amax((2,3))],1); return torch.sigmoid(torch.cat([s.head(h),s.child(h)],1))
n=Net(); m=dict(sd); m.update({'child.0.weight':c['w1'],'child.0.bias':c['b1'],'child.2.weight':c['w2'],'child.2.bias':c['b2']}); n.load_state_dict(m); n.eval()
fs=sorted(glob.glob('looks/**/*.jpg',recursive=True))[::6]; X=[]
for f in fs:
    im=cv2.cvtColor(cv2.imread(f),cv2.COLOR_BGR2RGB); k=320/max(im.shape[:2]); im=cv2.resize(im,None,fx=k,fy=k,interpolation=cv2.INTER_AREA)[:320,:320]; t=np.zeros((320,320,3),'f4'); t[:im.shape[0],:im.shape[1]]=im/255.; X.append(t)
x=np.load('cuts/val_x.npy',mmap_mode='r'); X+=[cv2.resize(x[i][34:126,34:126],(320,320)).astype('f4')/255 for i in range(0,4000,80)]
X=np.stack(X)
with torch.inference_mode(): want=np.concatenate([n(torch.from_numpy(X[i:i+16]).permute(0,3,1,2)).numpy() for i in range(0,len(X),16)])
with tempfile.TemporaryDirectory() as d:
    torch.onnx.export(relu6_acts(n),torch.from_numpy(X[:1]).permute(0,3,1,2),f'{d}/n.onnx',input_names=['image'],output_names=['scores'],opset_version=17,dynamo=False)
    r=subprocess.run([sys.executable,'-m','onnx2tf','-i',f'{d}/n.onnx','-o',f'{d}/tf','-n','-tb','tf_converter'],cwd=os.path.abspath('oi'),capture_output=True,text=True)
    if r.returncode: print(r.stdout[-1500:],r.stderr[-1500:]); sys.exit(1)
    shutil.copy(glob.glob(f'{d}/tf/*float16.tflite')[0],'out/modesty_320.tflite')
from ai_edge_litert.interpreter import Interpreter
import time
def go(p):
    i=Interpreter(p,num_threads=1); i.allocate_tensors(); a,b=i.get_input_details()[0],i.get_output_details()[0]; o=[]; T=[]
    for q in X: i.set_tensor(a['index'],q[None]); t=time.perf_counter(); i.invoke(); T.append(time.perf_counter()-t); o.append(i.get_tensor(b['index'])[0])
    return np.array(o),1000*np.median(T),sorted({d['op_name'] for d in i._get_ops_details()})
new,t1,ops=go('out/modesty_320.tflite'); old,t0,ops0=go('app/modesty_320.tflite'); new2,t1b,_=go('out/modesty_320.tflite'); _,t0b,_=go('app/modesty_320.tflite')
print('pictures',len(X),new.shape,'| to torch',np.abs(new-want).max(),'| first 15 outputs to the app model now',np.abs(new[:,:15]-old).max(),'| ms old',t0,t0b,'new',t1,t1b); print('new ops',set(ops)-set(ops0))
print(os.path.getsize('app/modesty_320.tflite'),os.path.getsize('out/modesty_320.tflite'))
