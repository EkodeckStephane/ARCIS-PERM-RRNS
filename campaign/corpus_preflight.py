"""Provenance-only preflight. No neural inference or communication outcomes.
Run against locally obtained, checksum-verified archives; do not redistribute image bytes.
Near-duplicate test is a fixed conservative dHash heuristic, NOT a proof of independence.
"""
import argparse,hashlib,json,tarfile
from pathlib import Path,PurePosixPath
from collections import defaultdict,Counter
import numpy as np
from PIL import Image,ImageOps
from narcis.development_runner import atomic_write

VOC_MD5='6cd6e144f989b92b3379bac3b3de84fd'
CALTECH_MD5='3138e1922a9193bfa496528edbbc45d0'
SALT='ARCIS-VOC-2012-TRAINVAL-v1-20261203'
SUFFIXES={'.jpg','.jpeg','.png','.bmp','.tif','.tiff','.pgm'}

def digest(path,alg='sha256'):
    with open(path,'rb') as f:return hashlib.file_digest(f,alg).hexdigest()

def safe_extract(path,dst,expected_md5):
    if digest(path,'md5')!=expected_md5:raise ValueError('archive MD5 mismatch')
    dst=Path(dst);dst.mkdir(parents=True,exist_ok=True)
    if any(dst.iterdir()):raise ValueError('destination must be empty')
    with tarfile.open(path,'r:*') as tf:
        members=tf.getmembers()
        if any(not (m.isdir() or m.isfile()) or PurePosixPath(m.name).is_absolute() or '..' in PurePosixPath(m.name).parts for m in members):raise ValueError('unsafe archive member')
        tf.extractall(dst,members=members,filter='data')

def fingerprint(path):
    with Image.open(path) as source:
        im=ImageOps.exif_transpose(source).convert('RGB'); im.load()
        pix=hashlib.sha256(f'{im.width}x{im.height}:RGB:'.encode()+im.tobytes()).hexdigest()
        gray=np.asarray(im.convert('L').resize((9,8),Image.Resampling.LANCZOS),dtype=np.int16)
        v=0
        for bit in (gray[:,1:]>gray[:,:-1]).ravel():v=(v<<1)|int(bit)
    return {'sha256':digest(path),'pixel_sha256':pix,'dhash':v,'bytes':path.stat().st_size}

class Seen:
    """Pigeonhole candidate retrieval, exact Hamming check <=4 on 64-bit dHash.
    5 disjoint blocks: <=4 changed bits leave at least one unchanged block.
    """
    widths=(13,13,13,13,12)
    def __init__(self):self.hashes=set();self.pixels=set();self.buckets=defaultdict(set)
    @classmethod
    def blocks(cls,h):
        off=0
        for i,w in enumerate(cls.widths):
            yield i,(h>>off)&((1<<w)-1);off+=w
    def reason(self,row):
        if row['sha256'] in self.hashes:return 'exact_bytes'
        if row['pixel_sha256'] in self.pixels:return 'exact_pixels'
        h=row['dhash']; candidates=set().union(*(self.buckets[k] for k in self.blocks(h)))
        if any((x^h).bit_count()<=4 for x in candidates):return 'dhash_le_4'
        return None
    def add(self,row):
        self.hashes.add(row['sha256']);self.pixels.add(row['pixel_sha256'])
        for k in self.blocks(row['dhash']):self.buckets[k].add(row['dhash'])

def selection(excluded,voc,count=7000):
    if type(count) is not int or count<1:raise ValueError('count')
    seen=Seen()
    for row in excluded:seen.add(row)
    accepted=[];rejected=[]
    if len({r['id'] for r in voc})!=len(voc):raise ValueError('duplicate VOC ID')
    for row in sorted(voc,key=lambda x:(hashlib.sha256((SALT+'\0'+x['id']).encode()).hexdigest(),x['id'])):
        reason=seen.reason(row)
        if reason:rejected.append({'id':row['id'],'reason':reason})
        else:accepted.append(row);seen.add(row)
    if len(accepted)<count:raise ValueError(f'only {len(accepted)} eligible images; do not reduce count silently')
    return accepted[:count],rejected,len(accepted)

def preflight(voc_root,caltech_root,out):
    voc_root=Path(voc_root);caltech_root=Path(caltech_root)
    ids=(voc_root/'ImageSets/Main/trainval.txt').read_text().split()
    if len(ids)!=11540 or len(set(ids))!=11540 or any(not (len(x)==11 and x[:4].isdigit() and x[4]=='_' and x[5:].isdigit()) for x in ids):raise ValueError('wrong VOC2012 trainval split')
    old=sorted(p for p in caltech_root.rglob('*') if p.is_file() and p.suffix.lower() in SUFFIXES)
    if len(old)!=9144:raise ValueError('Caltech reference corpus size mismatch')
    exclusion=[dict(id=p.relative_to(caltech_root).as_posix(),**fingerprint(p)) for p in old]
    candidates=[dict(id=x,**fingerprint(voc_root/'JPEGImages'/f'{x}.jpg')) for x in ids]
    picked,rejected,n=selection(exclusion,candidates)
    result=dict(status='PROVENANCE_PREFLIGHT_ONLY',salt=SALT,reference_count=len(exclusion),voc_trainval_count=len(candidates),eligible=n,selected=picked,rejected=rejected,rejection_counts=dict(Counter(r['reason'] for r in rejected)),limitation='dHash <=4 heuristic; no guarantee against semantically related or heavily modified duplicates; other training corpora must be added if applicable')
    atomic_write(out,json.dumps(result,indent=2,sort_keys=True).encode());return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--voc-root',required=True);p.add_argument('--caltech-root',required=True);p.add_argument('--output',required=True);a=p.parse_args();r=preflight(a.voc_root,a.caltech_root,a.output);print(r['status'],r['eligible'],r['rejection_counts'])
