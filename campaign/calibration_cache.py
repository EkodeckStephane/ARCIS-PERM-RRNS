"""Calibration-only resumable descriptor store. Never accepts test transformations.
Single writer; content hashes protect against accidental corruption, not malicious rewrites.
Fixed row order and chunk size are numerical protocol parameters.
"""
from pathlib import Path
import hashlib,io,json,os,tempfile
import numpy as np

CAL=('clean','jpeg_80','jpeg_50','gaussian_5','gaussian_12','blur_0.8','blur_1.5','resize_075','resize_050','crop_05','crop_10','rotate_3','rotate_7')
SEEDS=(131,157,181,211,241)
BATCH=16
CHUNK=256

def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def valid_sha(s):return isinstance(s,str) and len(s)==64 and all(x in '0123456789abcdef' for x in s)
def atomic(p,b):
    p=Path(p);fd,tmp=tempfile.mkstemp(prefix=p.name+'.',dir=p.parent)
    try:
        with os.fdopen(fd,'wb') as f:f.write(b);f.flush();os.fsync(f.fileno())
        os.replace(tmp,p)
        fd=os.open(p.parent,os.O_RDONLY)
        try:os.fsync(fd)
        finally:os.close(fd)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def identity(seed,selection_sha,checkpoint_sha,profile,source_hashes,n=7000):
    if seed not in SEEDS or type(n) is not int or n<1 or not valid_sha(selection_sha) or not valid_sha(checkpoint_sha) or not source_hashes or not all(valid_sha(v) for v in source_hashes.values()) or not profile:raise ValueError('invalid provenance')
    return dict(schema='ARCIS-CALIBRATION-CHUNKS-CANDIDATE-1',seed=seed,selection_sha=selection_sha,checkpoint_sha=checkpoint_sha,profile=profile,source_hashes=source_hashes,n=n,batch=BATCH,chunk=CHUNK,conditions=list(CAL),dimension=64)

class Cache:
    def __init__(self,path,contract):
        self.path=Path(path);self.path.mkdir(parents=True,exist_ok=True);self.c=contract
        if contract!=identity(contract['seed'],contract['selection_sha'],contract['checkpoint_sha'],contract['profile'],contract['source_hashes'],contract['n']):raise ValueError('contract mismatch')
        self.digest=sha(canonical(contract));p=self.path/'CONTRACT.json'
        if p.exists():
            if p.read_bytes()!=canonical(contract):raise ValueError('different cache identity')
        else:
            if any(self.path.iterdir()):raise ValueError('unbound nonempty cache')
            atomic(p,canonical(contract))
    def spans(self):return [(a,min(a+CHUNK,self.c['n'])) for a in range(0,self.c['n'],CHUNK)]
    def path_for(self,attack,a,b):
        if attack not in CAL or (a,b) not in self.spans():raise ValueError('unknown calibration chunk')
        return self.path/f'{attack}-{a:06}-{b:06}.bin'
    def _check(self,x,a,b):
        if not isinstance(x,np.ndarray) or x.dtype!=np.dtype('<f4') or x.shape!=(b-a,64) or not np.isfinite(x).all():raise ValueError('invalid descriptor matrix')
    def read(self,attack,a,b):
        p=self.path_for(attack,a,b)
        if not p.exists():return None
        raw=p.read_bytes();line,sep,payload=raw.partition(b'\n');meta=json.loads(line)
        expected=dict(contract=self.digest,attack=attack,start=a,end=b,sha256=sha(payload))
        if not sep or meta!=expected:raise ValueError('corrupt chunk')
        f=io.BytesIO(payload);x=np.load(f,allow_pickle=False)
        if f.read(1):raise ValueError('extra array data')
        self._check(x,a,b);return x
    def save(self,attack,a,b,x):
        self._check(x,a,b);p=self.path_for(attack,a,b)
        if p.exists():raise FileExistsError('immutable committed chunk')
        f=io.BytesIO();np.save(f,x,allow_pickle=False);payload=f.getvalue();meta=dict(contract=self.digest,attack=attack,start=a,end=b,sha256=sha(payload))
        atomic(p,canonical(meta)+b'\n'+payload)
    def fill(self,compute,conditions=CAL):
        if len(set(conditions))!=len(conditions) or any(h not in CAL for h in conditions):raise ValueError('calibration only')
        reused=created=0
        for h in conditions:
            for a,b in self.spans():
                if self.read(h,a,b) is not None:reused+=1;continue
                self.save(h,a,b,compute(h,a,b));created+=1
        return dict(created=created,reused=reused)
    def assemble(self,attack):
        xs=[self.read(attack,a,b) for a,b in self.spans()]
        if any(x is None for x in xs):raise ValueError('incomplete cache')
        return np.concatenate(xs)
    def audit(self):
        valid={self.path_for(h,a,b).name for h in CAL for a,b in self.spans()};actual={p.name for p in self.path.iterdir()}-{'CONTRACT.json'}
        if actual-valid:raise ValueError('unexpected files (including interrupted temporary files; inspect before removal)')
        complete=[];missing=[]
        for h in CAL:
            for a,b in self.spans():
                p=self.path_for(h,a,b)
                if self.read(h,a,b) is None:missing.append(p.name)
                else:complete.append(dict(file=p.name,sha256=sha(p.read_bytes())))
        return dict(contract_sha=self.digest,complete=complete,missing=missing)

def quarantine_abandoned_temps(cache):
    """Single writer only. Preserve orphan temporary files outside the cache.
    Any unexpected name is still rejected by audit. Never change committed chunks.
    """
    import re,uuid
    names={'CONTRACT.json'}|{cache.path_for(h,a,b).name for h in CAL for a,b in cache.spans()}
    moved=[]
    for p in list(cache.path.iterdir()):
        if p.name in names:continue
        if p.is_file() and any(re.fullmatch(re.escape(n)+r'\.[a-z0-9_]{8}',p.name) for n in names):
            q=cache.path.parent/'orphan_temps';q.mkdir(exist_ok=True)
            dst=q/(p.name+'.'+uuid.uuid4().hex);os.replace(p,dst);moved.append(str(dst))
    return moved
