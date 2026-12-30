"""The extra output learned on feats.py's features: how many small children it finds and how many pictures of grown women (looks/, the look.tar files of ml/kaggle_women) pass as one. ml/RESULTS.md, 30 Dec 2026."""
import glob,numpy as np,torch,timm,cv2
from torch import nn
torch.manual_seed(0); torch.set_num_threads(4)
sd=torch.load('ml/out/f34/f34m.pt',map_location='cpu',weights_only=True)
bb=timm.create_model('mobilenetv4_conv_small',pretrained=False,num_classes=0,global_pool=''); bb.load_state_dict({k[9:]:v for k,v in sd.items() if k.startswith('backbone.')}); bb.eval()
F=[]
for f in sorted(glob.glob('looks/**/*.jpg',recursive=True)):
    im=cv2.cvtColor(cv2.imread(f),cv2.COLOR_BGR2RGB); k=320/max(im.shape[:2]); im=cv2.resize(im,None,fx=k,fy=k,interpolation=cv2.INTER_AREA)[:320,:320]; c=np.zeros((320,320,3),np.uint8); c[:im.shape[0],:im.shape[1]]=im
    with torch.inference_mode(): t=bb.forward_features((torch.from_numpy(c.astype('f4')/255).permute(2,0,1)[None]-sd['mean'])/sd['std']); F.append(torch.cat([t.mean((2,3)),t.amax((2,3))],1))
W=torch.cat(F).numpy()
D={(p,m):np.load(f'feat_{p}_{m}.npz') for p in('train','val') for m in(0,1)}
n=len(W)//2
for name,extra in (('faces only',None),('faces + half of the women as "not a child", the other half tested',W[:n])):
    X=np.concatenate([D['train',m]['f'] for m in(0,1)]); y=(np.concatenate([D['train',m]['y'] for m in(0,1)])<=1).astype('f4')
    if extra is not None: X=np.concatenate([X]+[extra]*8); y=np.concatenate([y,np.zeros(8*n,'f4')])
    mu,sg=X.mean(0),X.std(0)+1e-3; T=lambda a:torch.from_numpy(((a-mu)/sg).astype('f4')); X=T(X); Y=torch.from_numpy(y)
    net=nn.Sequential(nn.Dropout(.3),nn.Linear(1920,128),nn.ReLU(),nn.Dropout(.3),nn.Linear(128,1)); o=torch.optim.AdamW(net.parameters(),1e-3,weight_decay=.1)
    for e in range(12):
        for b in torch.randperm(len(X)).split(128): l=nn.functional.binary_cross_entropy_with_logits(net(X[b])[:,0],Y[b]); o.zero_grad(); l.backward(); o.step()
    net.eval()
    with torch.no_grad():
        w=torch.sigmoid(net(T(W[n:])))[:,0].numpy(); v=[(torch.sigmoid(net(T(D['val',m]['f'])))[:,0].numpy(),D['val',m]['y']) for m in(0,1)]
    print(name)
    for t in (.8,.9,.95,.98): print('  thr',t,'women passing %.1f%% of %d'%(100*(w>=t).mean(),len(w)),'| 0-2 full/pasted %.0f/%.0f%%'%tuple(100*(s[y==0]>=t).mean() for s,y in v),'| 3-9 %.0f/%.0f%%'%tuple(100*(s[y==1]>=t).mean() for s,y in v),'| 10-19 %.0f/%.0f%%'%tuple(100*(s[y==2]>=t).mean() for s,y in v),'| 20+ %.1f/%.1f%%'%tuple(100*(s[y>=3]>=t).mean() for s,y in v))
