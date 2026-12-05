"""Candidate test channel, only exercised on generated images. No VOC execution.
Native RGB pixels are transformed before method-specific preprocessing.
Noise is deterministic per condition and file SHA, shared across methods/seeds.
Not yet frozen; no authority to open a confirmatory workload.
"""
import hashlib,io
import numpy as np
from PIL import Image,ImageFilter
ATTACKS=('clean','gaussian_8','gaussian_20','blur_0.6','blur_2.4','crop_04','crop_11','crop_16','rotate_2','rotate_8','rotate_13','jpeg_35','jpeg_45','crop_11_jpeg_45')
DOMAIN=b'ARCIS-VOC-CHANNEL-CANDIDATE-1\0'
def noise_seed(condition,image_sha):
    if condition not in ('gaussian_8','gaussian_20') or len(image_sha)!=64:raise ValueError('noise identity')
    return int.from_bytes(hashlib.sha256(DOMAIN+condition.encode()+b'\0'+bytes.fromhex(image_sha)).digest()[:16],'big')
def transform(image,condition,image_sha):
    if condition not in ATTACKS:raise ValueError('not a defined test condition')
    x=image.convert('RGB');w,h=x.size
    def crop(x,frac):
        w,h=x.size;a,b=int(w*frac),int(h*frac)
        return x.crop((a,b,w-a,h-b)).resize((w,h),Image.Resampling.BICUBIC)
    def jpeg(x,q):
        f=io.BytesIO();x.save(f,format='JPEG',quality=q,subsampling=2,optimize=False,progressive=False);f.seek(0)
        with Image.open(f) as y:return y.convert('RGB')
    if condition=='clean':return x.copy()
    if condition.startswith('gaussian_'):
        sigma=int(condition.split('_')[1]);rng=np.random.Generator(np.random.PCG64(noise_seed(condition,image_sha)))
        return Image.fromarray(np.clip(np.asarray(x,dtype=np.float64)+rng.normal(0,sigma,(h,w,3)),0,255).astype(np.uint8),'RGB')
    if condition.startswith('blur_'):return x.filter(ImageFilter.GaussianBlur(float(condition.split('_')[1])))
    if condition.startswith('rotate_'):return x.rotate(int(condition.split('_')[1]),resample=Image.Resampling.BILINEAR,expand=False,fillcolor=(0,0,0))
    if condition=='crop_11_jpeg_45':return jpeg(crop(x,.11),45)
    if condition.startswith('crop_'):return crop(x,int(condition.split('_')[1])/100)
    if condition.startswith('jpeg_'):return jpeg(x,int(condition.split('_')[1]))
    raise AssertionError('unreachable condition')
