"""Features of the main model (frozen) on FairFace faces, for an extra "small child" output. Run in a folder with cuts/ from prep.py and ml/out/f34/f34m.pt; writes feat_*.npz."""
import sys,numpy as np,torch,timm,cv2
torch.set_num_threads(4); rng=np.random.RandomState(0)
sd=torch.load('ml/out/f34/f34m.pt',map_location='cpu',weights_only=True)
bb=timm.create_model('mobilenetv4_conv_small',pretrained=False,num_classes=0,global_pool=''); bb.load_state_dict({k[9:]:v for k,v in sd.items() if k.startswith('backbone.')}); bb.eval()
def pic(im,mode):
    im=im[34:126,34:126]
    if mode==0: return cv2.resize(im,(320,320))
    n=int(rng.uniform(50,140)); c=np.full((320,320,3),rng.randint(0,255,3),np.uint8); a,b=rng.randint(0,320-n,2); c[a:a+n,b:b+n]=cv2.resize(im,(n,n),interpolation=cv2.INTER_AREA); return c
for part,quota in (('train',(1700,3300,2000,3500)),('val',(190,900,900,1500))):
    x=np.load(f'cuts/{part}_x.npy',mmap_mode='r'); y=np.load(f'cuts/{part}_y.npy')
    idx=np.concatenate([rng.choice(np.where((y>=a)&(y<=b))[0],q,replace=False) for (a,b),q in zip(((0,0),(1,1),(2,2),(3,8)),quota)])
    for mode in (0,1):
        F=[]
        with torch.inference_mode():
            for k in range(0,len(idx),32):
                t=torch.from_numpy(np.stack([pic(x[i],mode) for i in idx[k:k+32]]).astype('f4')/255).permute(0,3,1,2)
                f=bb.forward_features((t-sd['mean'])/sd['std']); F.append(torch.cat([f.mean((2,3)),f.amax((2,3))],1))
        np.savez(f'feat_{part}_{mode}.npz',f=torch.cat(F).numpy(),y=y[idx]); print(part,mode,len(idx),flush=True)
