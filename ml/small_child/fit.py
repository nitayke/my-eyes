"""The small-child output on the main model's features.   python fit.py cv (how good, five folds by picture) | go (the layers for export.py -> out/child.pt)
The children are all dressed, so a plain head learns "dressed" and lets go of nobody who shows skin: its score fell from 64% to 1% when the features were moved by what separates covered from uncovered
grown people. basis() takes those directions out of the features first ("shifted" in the printout is that check; numbers only, no picture)."""
import glob
import sys
import numpy as np,torch
from torch import nn
torch.manual_seed(0); torch.set_num_threads(4)
K=('child','adult_bare','adult','both'); D={k:dict(np.load(f'oi/f_{k}.npz')) for k in K}; FF={(p,m):np.load(f'feat_{p}_{m}.npz') for p in('train','val') for m in(0,1)}
f=np.concatenate([D[k]['f'] for k in K]); p=np.concatenate([D[k]['p'] for k in K]); v=np.concatenate([D[k]['v'] for k in K]); kd=np.concatenate([[k]*len(D[k]['v']) for k in K]); y=(kd=='child').astype('f4'); ids=np.concatenate([D[k]['id'] for k in K])
fold=np.array([int(i[:8],16)%5 for i in ids])
ffx=np.concatenate([FF['train',m]['f'] for m in(0,1)]); ffy=(np.concatenate([FF['train',m]['y'] for m in(0,1)])<=1).astype('f4')
def fit(X,Y,W,hid=256,ep=14):
    mu,sg=X.mean(0),X.std(0)+1e-3; T=lambda a:torch.from_numpy(((a-mu)/sg).astype('f4')); X,Y,W=T(X),torch.from_numpy(Y),torch.from_numpy(W.astype('f4'))
    net=nn.Sequential(nn.Dropout(.4),nn.Linear(1920,hid),nn.Hardswish(),nn.Dropout(.4),nn.Linear(hid,1)); o=torch.optim.AdamW(net.parameters(),1e-3,weight_decay=.3); sc=torch.optim.lr_scheduler.CosineAnnealingLR(o,ep)
    for e in range(ep):
        for b in torch.randperm(len(X)).split(256): l=(nn.functional.binary_cross_entropy_with_logits(net(X[b])[:,0],Y[b],reduction='none')*W[b]).mean(); o.zero_grad(); l.backward(); o.step()
        sc.step()
    net.eval(); 
    def s(a):
        with torch.no_grad(): return torch.sigmoid(net(T(a)))[:,0].numpy()
    s.net,s.mu,s.sg=net,mu,sg; return s
ad=kd!='child'
NG=np.concatenate([np.load(a)['h'] for a in sorted(glob.glob('neg_*.npz'))]).astype('f4'); NF=np.arange(len(NG))//50%5  # features of the phone and hard training pictures: the child gate passed them, so none is of a child
NX=lambda a:(NG[a]-mu)/sg
cov=(p[:,4]>=.1612)|((p[:,0]>=.4)&(p[:,5]>=.098)); mu,sg=f.mean(0),f.std(0)+1e-3; Z=(f-mu)/sg; q=np.clip(p,1e-5,1-1e-5); L=np.log(q/(1-q)); FX=(ffx-mu)/sg
def basis(tr,rounds=3):
    A=Z[tr&ad]; T=np.c_[L[tr&ad][:,[1,2,4,5]],cov[tr&ad]*4.]; T=T-T.mean(0); B=np.zeros((1920,0))
    for _ in range(rounds):
        R=A-(A@B)@B.T; R=R-R.mean(0); W=np.linalg.solve(R.T@R+300*np.eye(1920),R.T@T); C=np.c_[W,(R[cov[tr&ad]].mean(0)-R[~cov[tr&ad]].mean(0))]; C=C-B@(B.T@C); B=np.c_[B,np.linalg.qr(C)[0]]
    return B.astype('f4')
def make(tr,neg):
    B=basis(tr); P=lambda a:(a-(a@B)@B.T).astype('f4')
    return fit(np.concatenate([P(Z[tr]),P(FX),P(NX(neg))]),np.concatenate([y[tr],ffy,np.zeros(neg.sum(),'f4')]),np.concatenate([np.ones(tr.sum()),np.full(len(FX),.4),np.full(neg.sum(),.4)]),hid=64),B,P
if sys.argv[1]=='cv':
    s=np.zeros(len(y)); r=np.zeros(len(y)); shift=np.zeros(len(y)); n5=np.zeros(len(NG)); w=v==0; c=(kd=='child')&w
    for k in range(5):
        tr=fold!=k; g,B,P=make(tr,NF!=k); te=~tr; n5[NF==k]=g(P(NX(NF==k))); s[te]=g(P(Z[te])); shift[te]=g(P(Z[te]+Z[tr&ad&cov&w].mean(0)-Z[tr&ad&~cov&w].mean(0)))
    for t in(.6,.7,.8,.9): print(t,f'children {100*(s[c]>=t).mean():.0f}% shifted {100*(shift[c]>=t).mean():.0f}% head only {100*(s[(kd=="child")&(v==2)]>=t).mean():.0f}% | covered adults {(s[w&ad&cov]>=t).sum()} of {(w&ad&cov).sum()}, all views {(s[ad&cov]>=t).sum()} of {(ad&cov).sum()} | child beside adult {100*(s[w&(kd=="both")]>=t).mean():.1f}% | phone and hard pictures {(n5>=t).sum()} of {len(NG)}')
else:
    g,B,_=make(np.ones(len(y),bool),np.ones(len(NG),bool)); h=g.net.eval()
    D=np.diag(1/g.sg)@(np.eye(1920)-B@B.T); full=D.T  # ((z P) - mu')/sg'
    W=h[1].weight.detach().numpy(); b=h[1].bias.detach().numpy()
    M=W@np.diag(1/g.sg)@(np.eye(1920)-B@B.T)@np.diag(1/sg); bias=b-W@(g.mu/g.sg)-M@mu
    torch.save(dict(w1=torch.tensor(M,dtype=torch.float32),b1=torch.tensor(bias,dtype=torch.float32),w2=h[4].weight.detach(),b2=h[4].bias.detach()),'out/child.pt')
    a=torch.tensor(f[:2000]); o=torch.sigmoid(nn.functional.linear(nn.functional.hardswish(nn.functional.linear(a,torch.tensor(M,dtype=torch.float32),torch.tensor(bias,dtype=torch.float32))),h[4].weight,h[4].bias))[:,0].detach().numpy()
    P=lambda a:(a-(a@B)@B.T).astype('f4'); print('folded into one layer, largest change',np.abs(o-g(P(Z[:2000]))).max())
