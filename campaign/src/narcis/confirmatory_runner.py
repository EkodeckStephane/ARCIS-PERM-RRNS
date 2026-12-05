"""Offline, deterministic benchmark on verified, precomputed descriptor assets.
No live key management, no fresh authorization, no extraction from image bytes.
Each case is a session simulated under a distinct public benchmark context.
The same encoded message is evaluated under multiple channel conditions offline.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib,hmac,itertools,json,math, tempfile,time
import numpy as np
from . import perm_rrns_core as c, session_v1 as s
from .development_runner import atomic_write, VARIANTS, TRAFFIC, ScientificMismatch
from .evaluation_contract import evaluate_case
from .bank_contract import validate_bank

ID='ARCIS-EXTERNAL-CANDIDATE-20261203'
SEEDS=(131,157,181,211,241)
ATTACKS=('clean','gaussian_8','gaussian_20','blur_0.6','blur_2.4','crop_04','crop_11','crop_16','rotate_2','rotate_8','rotate_13','jpeg_35','jpeg_45','crop_11_jpeg_45')
CAL=('jpeg_80','jpeg_50','gaussian_5','gaussian_12','blur_0.8','blur_1.5','resize_075','resize_050','crop_05','crop_10','rotate_3','rotate_7')
PAYLOADS=(8,32,64)
BOOK='5a4328ad58fc4885ce362cddb4c14e7c236dda417cfb6534bfb47705359fd0f7'
PUBLIC_ROOT=b'ARCIS offline benchmark only 2026-12-03'

def sha(b):return hashlib.sha256(b).hexdigest()
def file_sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def canon(obj):return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def array_sha(a):
    a=np.ascontiguousarray(a)
    return sha(canon([str(a.dtype),list(a.shape)])+a.tobytes())

def workload(messages_per_size=10):
    if type(messages_per_size) is not int or messages_per_size<1:raise ValueError('workload count')
    return tuple((i,size) for i,size in enumerate(size for size in PAYLOADS for _ in range(messages_per_size)))

def payload_for(sequence,size):
    # Identical messages across banks/methods, not real secrets.
    return hashlib.shake_256(PUBLIC_ROOT+sequence.to_bytes(8,'big')+size.to_bytes(2,'big')).digest(size)

@dataclass(frozen=True)
class Plan:
    seed:int
    bank_sha:str
    descriptor_manifest_sha:str
    attacks:tuple
    messages_per_size:int
    scope:str='development'
    def __post_init__(self):
        if self.scope!='development':raise ValueError('confirmatory authorization deliberately unavailable')
        if self.seed not in SEEDS or not s.is_digest(self.bank_sha) or not s.is_digest(self.descriptor_manifest_sha):raise ValueError('invalid plan provenance')
        if not self.attacks or len(set(self.attacks))!=len(self.attacks) or any(not x.startswith('dev_') for x in self.attacks):raise ValueError('development-only conditions')
        workload(self.messages_per_size)
    @property
    def digest(self):return sha(canon(dict(protocol=ID,codebook=BOOK,**self.__dict__)))
    @property
    def keys(self):return {(seq,size,attack) for seq,size in workload(self.messages_per_size) for attack in self.attacks}

class Store:
    """Atomic case fragments; hash binds plan, case and rows. Never silently skip a corrupt case."""
    def __init__(self,root,plan):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True);self.plan=plan
        manifest=self.root/'PLAN.json';expected=canon(dict(plan=plan.__dict__,digest=plan.digest))
        if manifest.exists():
            if manifest.read_bytes()!=expected:raise ValueError('plan mismatch')
        else:
            if any(self.root.iterdir()):raise ValueError('nonempty unbound store')
            atomic_write(manifest,expected)
    def path(self,key):
        if tuple(key) not in self.plan.keys:raise ValueError('unexpected case')
        return self.root/('case-'+sha(canon(list(key)))+'.json')
    def _validate(self,key,rows):
        if not isinstance(rows,list) or len(rows)!=len(VARIANTS) or {r['variant'] for r in rows}!=set(VARIANTS):raise ValueError('variant grid mismatch')
        seq,size,attack=key
        for r in rows:
            if (r['seed'],r['sequence'],r['payload_bytes'],r['attack'],r['plan_sha'])!=(self.plan.seed,seq,size,attack,self.plan.digest):raise ValueError('case identity mismatch')
            if r['images']!=TRAFFIC[size] or r['metadata_bytes']!=30+32*r['images'] or type(r['cover_bytes']) is not int or r['cover_bytes']<r['images']:raise ValueError('invalid traffic')
            if r['outcome']=='authenticated_mismatch':raise ScientificMismatch('authenticated mismatch')
            if r['outcome'] not in ('exact','decode_rejected','ambiguous') or type(r['success']) is not int or r['success']!=int(r['outcome']=='exact'):raise ValueError('invalid outcome')
            if r['success']!=(r['failure_reason'] is None):raise ValueError('invalid reason')
            if not math.isfinite(r['seconds']) or r['seconds']<0:raise ValueError('invalid timing')
            for name in ('tested','generated','aead_attempts'):
                if r[name] is not None and (type(r[name]) is not int or r[name]<0):raise ValueError('invalid counter')
            if r['tested'] is not None and r['generated'] is not None and r['tested']>r['generated']:raise ValueError('invalid counters')
            for h in ('crop','general'):
                v=r[h+'_block_errors'];cfg=c.plan(size+16)
                if len(v)!=len(cfg) or any(type(x) is not int or not 0<=x<=z.n for x,z in zip(v,cfg)):raise ValueError('invalid block errors')
        fields=('images','metadata_bytes','cover_bytes','cover_ids_sha','cipher_sha','crop_block_errors','general_block_errors')
        if any(any(r[k]!=rows[0][k] for k in fields) for r in rows):raise ValueError('variant mismatch')
    def load(self,key):
        p=self.path(key)
        if not p.exists():return None
        envelope=json.loads(p.read_bytes());body=envelope['body']
        if sha(canon(body))!=envelope['sha256'] or body['key']!=list(key):raise ValueError('corrupt fragment')
        self._validate(key,body['rows']);return body['rows']
    def save(self,key,rows):
        self._validate(key,rows);p=self.path(key)
        if p.exists():raise FileExistsError('immutable case already committed')
        body=dict(key=list(key),rows=rows)
        atomic_write(p,canon(dict(body=body,sha256=sha(canon(body)))))
    def aggregate(self):
        expected={self.path(k).name for k in self.plan.keys}
        actual={p.name for p in self.root.glob('case-*.json')}
        if expected!=actual:raise ValueError(f'incomplete grid: {len(expected-actual)} missing, {len(actual-expected)} unexpected')
        rows=[r for k in sorted(self.plan.keys) for r in self.load(k)]
        return rows

def bind_assets(identifiers,banks,labels,refs,received,cover_sizes,artifacts):
    """Manifest for actual loaded matrices (dtype/shape included). No provenance claim beyond inputs."""
    n=len(identifiers)
    validate_bank(identifiers,banks,116,labels=labels,require_full_partition=True)
    if set(refs)!= {'crop','general'}:raise ValueError('template hypotheses')
    for h,a in refs.items():
        if a.ndim!=3 or a.shape[0]!=n or not np.isfinite(a).all():raise ValueError('template shape/value')
    dim=refs['crop'].shape[-1]
    if refs['general'].shape[-1]!=dim or dim!=64:raise ValueError('embedding dimension')
    for attack,a in received.items():
        if a.shape!=(n,dim) or not np.isfinite(a).all():raise ValueError('received matrix shape/value')
    if len(cover_sizes)!=n or any(type(x) is not int or x<=0 for x in cover_sizes):raise ValueError('invalid cover sizes')
    bank=s.bank_digest(identifiers,banks,labels,artifacts)
    manifest=sha(canon(dict(refs={h:array_sha(a) for h,a in refs.items()},received={h:array_sha(a) for h,a in received.items()},cover_sizes=list(cover_sizes),bank=bank)))
    return bank,manifest

def emission_context(plan):
    # Never derive the cover schedule, keys, plaintext or epoch from test descriptors.
    # bank_sha must commit only calibration-built bank/assets; caller enforces provenance.
    material=canon(dict(protocol=ID,codebook=BOOK,seed=plan.seed,bank_sha=plan.bank_sha))
    epoch=hashlib.sha256(b'epoch\0'+PUBLIC_ROOT+material).digest()[:16]
    master=hashlib.sha256(b'key\0'+PUBLIC_ROOT+material).digest()
    return s.Context(epoch,'A>B',plan.bank_sha),master

def run(plan,store,*,identifiers,banks,labels,refs,received,cover_sizes,artifacts):
    """Actual session-derived key and sender state; offline visual evaluation of cached features.
    Metadata/framing tested separately: descriptor arrays do not model serialized image bodies.
    Repeated attacks on a single emission are offline, not additional transmissions.
    """
    if store.plan!=plan or sha(json.dumps(c.PERMS,separators=(',',':')).encode())!=BOOK or s.CODEBOOK_SHA!=BOOK:raise ValueError('plan/core mismatch')
    if set(received)!=set(plan.attacks):raise ValueError('attack grid mismatch')
    if bind_assets(identifiers,banks,labels,refs,received,cover_sizes,artifacts)!=(plan.bank_sha,plan.descriptor_manifest_sha):raise ValueError('asset mismatch')
    ctx,master=emission_context(plan)
    key=ctx.key(master);pos={x:i for i,x in enumerate(identifiers)}
    # A new isolated ledger for each benchmark invocation: public deterministic key, never production.
    with tempfile.TemporaryDirectory() as tmp:
        sender=s.Endpoint(ctx,master,s.EpochState.provision(Path(tmp)/'send.db',key),identifiers=identifiers,banks=banks,labels=labels,artifacts=artifacts)
        for seq,size in workload(plan.messages_per_size):
            todo=[a for a in plan.attacks if store.load((seq,size,a)) is None]
            if not todo:continue
            p=payload_for(seq,size);start=time.perf_counter();m,prot,cfg,groups=sender.encode(p,seq);enc_seconds=time.perf_counter()-start
            ids=[i for g in groups for i in g]
            if len(set(ids))!=TRAFFIC[size]:raise RuntimeError('reuse')
            # Ground truth for diagnostic scoring ONLY.
            expected=[res for _,res in c.encode_blocks(prot)];mods=tuple(m for z in cfg for m in z.moduli)
            schedule=c.prepare_schedule(seq,key,banks)
            for attack in todo:
                rx=[received[attack][[pos[x] for x in g]] for g in groups]
                start=time.perf_counter()
                lists={h:tuple(c.residue_candidates(g,mod,j,seq,key,banks,refs[h],schedule=schedule) for j,(g,mod) in enumerate(zip(rx,mods,strict=True))) for h in ('crop','general')}
                rank_seconds=time.perf_counter()-start
                errors={}
                for h,ls in lists.items():
                    off=0;vals=[]
                    for truth in expected:
                        vals.append(sum(int(v[0][0]!=w) for v,w in zip(ls[off:off+len(truth)],truth,strict=True)));off+=len(truth)
                    errors[h+'_block_errors']=vals
                rows=[]
                for v in VARIANTS:
                    if v=='dual_full':call=lambda:c.decode_embeddings(rx,size,seq,key,banks,[refs['crop'],refs['general']])
                    else:
                        mode,h=v.split('_');call=lambda:c.decode_lists(lists[h],cfg,key,seq,positions_n=0 if mode=='hard' else c.BEAM_POSITIONS)
                    result=evaluate_case(call,p)
                    row=dict(seed=plan.seed,sequence=seq,payload_bytes=size,attack=attack,variant=v,plan_sha=plan.digest,images=len(ids),cover_bytes=sum(cover_sizes[pos[i]] for i in ids),metadata_bytes=len(m)+32*len(ids),cover_ids_sha=sha(canon(ids)),cipher_sha=sha(prot),encode_seconds=enc_seconds,shared_rank_seconds=rank_seconds,**errors,**result)
                    if row['outcome']=='authenticated_mismatch':raise ScientificMismatch(canon(row).decode())
                    rows.append(row)
                store.save((seq,size,attack),rows)
    return store.aggregate()

def summarize(rows):
    """Finite workload descriptive totals; no false independence or naive CI."""
    out=[]
    for key,rs in itertools.groupby(sorted(rows,key=lambda r:(r['seed'],r['payload_bytes'],r['attack'],r['variant'])),key=lambda r:(r['seed'],r['payload_bytes'],r['attack'],r['variant'])):
        rs=list(rs);bits=sum(8*r['payload_bytes']*r['success'] for r in rs);images=sum(r['images'] for r in rs);bytes_=sum(r['cover_bytes']+r['metadata_bytes'] for r in rs)
        out.append(dict(seed=key[0],payload_bytes=key[1],attack=key[2],variant=key[3],successes=sum(r['success'] for r in rs),trials=len(rs),bits_delivered=bits,images_sent=images,wire_bytes=bytes_,bits_per_image=bits/images,bits_per_wire_byte=bits/bytes_,decode_seconds_median=float(np.median([r['seconds'] for r in rs])),decode_seconds_p95=float(np.quantile([r['seconds'] for r in rs],.95))))
    return out
