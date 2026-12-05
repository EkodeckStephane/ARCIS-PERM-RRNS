"""Separate test-only cache. Original full 16-image batch grouping retained."""
from pathlib import Path
import io,json,time
import numpy as np
from PIL import Image,ImageOps
from calibration_cache import atomic,canonical,sha
from audit.channel_candidate import ATTACKS,transform
from audit.sparse_receive import SparseReceive

class TestCache:
    __test__ = False
    def __init__(self,root,contract,n,dim=64,chunk=256):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True);self.n=n;self.dim=dim;self.chunk=chunk
        self.contract=dict(identity=contract,n=n,dim=dim,chunk=chunk);self.digest=sha(canonical(self.contract));p=self.root/'CONTRACT.json';data=canonical(self.contract)
        if p.exists():
            if p.read_bytes()!=data:raise ValueError('test cache contract')
        else:
            if any(self.root.iterdir()):raise ValueError('unbound test cache')
            atomic(p,data)
    def get(self,condition,compute):
        if condition not in ATTACKS[1:]:raise ValueError('not a perturbation test condition')
        parts=[];hashes=[]
        for a in range(0,self.n,self.chunk):
            b=min(a+self.chunk,self.n);p=self.root/f'{condition}-{a:06d}-{b:06d}.bin'
            identity=dict(cache=self.digest,condition=condition,start=a,end=b)
            if p.exists():
                line,sep,raw=p.read_bytes().partition(b'\n');meta=json.loads(line)
                if not sep or meta!={**identity,'sha256':sha(raw)}:raise ValueError('corrupt test cache')
                f=io.BytesIO(raw);x=np.load(f,allow_pickle=False)
                if f.read(1):raise ValueError('unexpected extra bytes')
            else:
                x=compute(condition,a,b);f=io.BytesIO();np.save(f,x,allow_pickle=False);raw=f.getvalue();meta={**identity,'sha256':sha(raw)}
                if x.shape!=(b-a,self.dim) or not np.isfinite(x).all() or x.dtype.kind!='f':raise ValueError('invalid new descriptors')
                atomic(p,canonical(meta)+b'\n'+raw)
            if x.shape!=(b-a,self.dim) or not np.isfinite(x).all() or x.dtype.kind!='f':raise ValueError('invalid descriptors')
            parts.append(x);hashes.append(meta['sha256'])
        return np.concatenate(parts),sha(canonical(hashes))

def model_provider(model,paths,hashes):
    import torch
    from torch.nn import functional as F
    def compute(condition,a,b):
        if a%16:raise ValueError('unaligned batch')
        out=[]
        with torch.inference_mode():
            for j in range(a,b,16):
                images=[]
                for i in range(j,min(j+16,b)):
                    with Image.open(paths[i]) as im:
                        damaged=transform(im,condition,hashes[i]);x=np.asarray(ImageOps.fit(damaged,(256,256),method=Image.Resampling.BICUBIC),dtype=np.float32)/255.
                    images.append(torch.from_numpy(np.transpose(x,(2,0,1))))
                z=F.interpolate(torch.stack(images),size=(128,128),mode='bicubic',align_corners=False,antialias=True)
                out.append(model(z).cpu().numpy())
        return np.ascontiguousarray(np.concatenate(out),dtype='<f4')
    return compute
