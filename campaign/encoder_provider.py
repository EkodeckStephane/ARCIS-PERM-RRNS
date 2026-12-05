"""Adapter for the frozen encoder; calibration only, not a confirmatory runner.
Requires original narcis.model and narcis.attacks from frozen checkout.
New external-corpus noise stream is deterministic per chunk, not historical stream.
"""
from pathlib import Path
import hashlib
import numpy as np
from PIL import Image,ImageOps
from calibration_cache import CAL,BATCH,CHUNK

def file_sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def verify_paths(voc_root,rows):
    ids=set();paths=[]
    for r in rows:
        id=r['id'];p=Path(voc_root)/'JPEGImages'/f'{id}.jpg'
        if id in ids or not p.is_file() or p.stat().st_size!=r['bytes'] or file_sha(p)!=r['sha256']:raise ValueError('cover manifest mismatch')
        ids.add(id);paths.append(p)
    return tuple(paths)

def provider(paths,checkpoint,seed,checkpoint_sha,model_cls,attack_suite):
    import torch
    from torch.nn import functional as F
    if file_sha(checkpoint)!=checkpoint_sha:raise ValueError('checkpoint mismatch')
    torch.set_num_threads(1)
    model=model_cls(embedding_dim=64,base_channels=16,in_channels=3)
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True),strict=True);model.eval()
    def compute(h,a,b):
        if h not in CAL or a%CHUNK or b!=min(a+CHUNK,len(paths)):raise ValueError('unknown chunk')
        # Explicit new deterministic calibration RNG per chunk. Not the historical stateful stream.
        local_seed=int.from_bytes(hashlib.sha256(f'ARCIS-VOC-CAL-v1:{seed}:{a}'.encode()).digest()[:4],'big')
        transform=attack_suite(256,local_seed)[h]
        out=[]
        with torch.inference_mode():
            for start in range(a,b,BATCH):
                images=[]
                for path in paths[start:min(start+BATCH,b)]:
                    with Image.open(path) as im:
                        # Same RGB+ImageOps.fit pre-processing as NativeImageDataset.
                        arr=np.asarray(ImageOps.fit(im.convert('RGB'),(256,256),method=Image.Resampling.BICUBIC),dtype=np.float32)/255.
                    image=torch.from_numpy(np.transpose(arr,(2,0,1)))
                    images.append(image if h=='clean' else transform(image))
                x=F.interpolate(torch.stack(images),size=(128,128),mode='bicubic',align_corners=False,antialias=True)
                out.append(model(x).cpu().numpy())
        return np.ascontiguousarray(np.concatenate(out),dtype='<f4')
    return compute
