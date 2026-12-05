from __future__ import annotations
from dataclasses import dataclass
from itertools import product
import hashlib,hmac,math
from typing import Iterable,Sequence
import numpy as np
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from .protocol import keyed_permutation

PAYLOAD_ID=b'NARCIS-PAYLOAD-1'; VERSION='ARCIS-PERM-RRNS-1'; K=8; G=5; R=18
CANDIDATES=4; BEAM_WIDTH=600; BEAM_POSITIONS=12

def subkey(k,l): return hmac.new(k,l,hashlib.sha256).digest()
def nonce(k,s):
    if not 0<=s<2**64: raise ValueError('sequence must fit uint64')
    return subkey(k,b'nonce-prefix')[:4]+s.to_bytes(8,'big')
def protect(p,k,s):
    n=nonce(k,s); a=PAYLOAD_ID+s.to_bytes(8,'big')
    return AESGCM(subkey(k,b'payload-encryption')).encrypt(n,p,a)
def unprotect(c,k,s):
    n=nonce(k,s); a=PAYLOAD_ID+s.to_bytes(8,'big')
    return AESGCM(subkey(k,b'payload-encryption')).decrypt(n,c,a)

def mr_unrank(n,r):
    if r<0 or r>=math.factorial(n): raise ValueError('rank')
    p=list(range(n))
    for m in range(n,0,-1):
        j=r%m; r//=m; p[m-1],p[j]=p[j],p[m-1]
    return p
def mr_rank(p):
    p=list(p); n=len(p)
    if sorted(p)!=list(range(n)): raise ValueError('permutation')
    inv=[0]*n
    for i,v in enumerate(p): inv[v]=i
    def rec(m):
        if m<=1:return 0
        s=p[m-1]; j=inv[m-1]; p[m-1],p[j]=p[j],p[m-1]; inv[s],inv[m-1]=inv[m-1],inv[s]
        return s+m*rec(m-1)
    return rec(n)
# Frozen ordering selected by the predeclared P3 development rule.
CODEBOOK_ID="ARCIS-CYCLIC-PREFIX-64"
PERMS=((0, 1, 2, 3, 4), (1, 2, 3, 4, 0), (2, 3, 4, 0, 1), (3, 4, 0, 1, 2), (4, 0, 1, 2, 3), (0, 1, 2, 4, 3), (1, 2, 3, 0, 4), (2, 3, 4, 1, 0), (3, 4, 0, 2, 1), (4, 0, 1, 3, 2), (0, 1, 3, 2, 4), (1, 2, 4, 3, 0), (2, 3, 0, 4, 1), (3, 4, 1, 0, 2), (4, 0, 2, 1, 3), (0, 1, 3, 4, 2), (1, 2, 4, 0, 3), (2, 3, 0, 1, 4), (3, 4, 1, 2, 0), (4, 0, 2, 3, 1), (0, 1, 4, 2, 3), (1, 2, 0, 3, 4), (2, 3, 1, 4, 0), (3, 4, 2, 0, 1), (4, 0, 3, 1, 2), (0, 1, 4, 3, 2), (1, 2, 0, 4, 3), (2, 3, 1, 0, 4), (3, 4, 2, 1, 0), (4, 0, 3, 2, 1), (0, 2, 1, 3, 4), (1, 3, 2, 4, 0), (2, 4, 3, 0, 1), (3, 0, 4, 1, 2), (4, 1, 0, 2, 3), (0, 2, 1, 4, 3), (1, 3, 2, 0, 4), (2, 4, 3, 1, 0), (3, 0, 4, 2, 1), (4, 1, 0, 3, 2), (0, 2, 3, 1, 4), (1, 3, 4, 2, 0), (2, 4, 0, 3, 1), (3, 0, 1, 4, 2), (4, 1, 2, 0, 3), (0, 2, 3, 4, 1), (1, 3, 4, 0, 2), (2, 4, 0, 1, 3), (3, 0, 1, 2, 4), (4, 1, 2, 3, 0), (0, 2, 4, 1, 3), (1, 3, 0, 2, 4), (2, 4, 1, 3, 0), (3, 0, 2, 4, 1), (4, 1, 3, 0, 2), (0, 2, 4, 3, 1), (1, 3, 0, 4, 2), (2, 4, 1, 0, 3), (3, 0, 2, 1, 4), (4, 1, 3, 2, 0), (0, 3, 1, 2, 4), (1, 4, 2, 3, 0), (2, 0, 3, 4, 1), (3, 1, 4, 0, 2))

def _primes():
    return tuple(x for x in range(2,512) if all(x%d for d in range(2,int(x**.5)+1)))
PRIMES=_primes(); assert len(PRIMES)==97 and PRIMES[-1]==509

@dataclass(frozen=True)
class Config:
    source_bytes:int; k:int; r:int; moduli:tuple[int,...]
    @property
    def n(self):return len(self.moduli)
    @property
    def images(self):return 5*self.n
    @property
    def bound(self):return 1<<(8*self.source_bytes)
    @property
    def t(self):return self.r//2

def config(source_bytes,r=R):
    bits=8*source_bytes
    for k in range(1,len(PRIMES)-r+1):
        sel=PRIMES[-(k+r):]
        if math.prod(sel[:k]) >= (1 << bits):return Config(source_bytes,k,r,sel)
    raise ValueError('source block too large')
def plan(nbytes,r=R):
    avail={}
    for n in range(1,nbytes+1):
        try:avail[n]=config(n,r)
        except ValueError:pass
    inf=10**9; dp=[(0,[])]+[(inf,None)]*nbytes
    for total in range(1,nbytes+1):
        for n,c in avail.items():
            if n<=total and dp[total-n][1] is not None:
                z=dp[total-n][0]+c.images; q=dp[total-n][1]+[c]
                if z<dp[total][0] or (z==dp[total][0] and tuple(x.source_bytes for x in q)<tuple(x.source_bytes for x in (dp[total][1] or q))): dp[total]=(z,q)
    if dp[nbytes][1] is None:raise ValueError('no plan')
    return tuple(dp[nbytes][1])

def crt(res,mods):
    x=0;M=1
    for a,m in zip(res,mods,strict=True):
        a,m=int(a),int(m)
        if not 0<=a<m:raise ValueError('residue')
        x+=M*(((a-x)%m)*pow(M,-1,m)%m);M*=m
    return x,M
def dot(u,v):return sum(a*b for a,b in zip(u,v))
def det(u,v):return u[0]*v[1]-u[1]*v[0]
def gauss(u,v):
 while True:
  if dot(u,u)>dot(v,v):u,v=v,u
  d=dot(u,u);q=(2*dot(u,v)+d)//(2*d)
  if q==0:return u,v
  v=tuple(b-q*a for a,b in zip(u,v))
def ceildiv(a,b):return -((-a)//b)
def exact(res,ms,B,t=9):
 if not 0<=2*t<len(ms):raise ValueError('invalid correction radius')
 """Unique bounded-distance decoder via exact 2D lattice enumeration.
 Requires product of the n-2t smallest moduli >= B.
 """
 if math.prod(ms[:len(ms)-2*t])<B:raise ValueError('distance assumption')
 y,M=crt(res,ms)
 def good(x):return 0<=x<B and sum(x%m!=a for a,m in zip(res,ms,strict=True))<=t
 if good(y):return (y,)
 E=math.prod(ms[-t:]) if t else 1;L=B*E
 u,v=gauss((B,y),(0,M));D=det(u,v)
 if D<0:v=tuple(-z for z in v);D=-D
 # w=a*u+b*v in [1,L] x [0,L]; b=det(u,w)/D
 bs=[det(u,(x,z)) for x in (1,L) for z in (0,L)]
 out=set()
 for b in range(ceildiv(min(bs),D),max(bs)//D+1):
  # Intersect exact constraints on integer a.
  lo=None;hi=None;valid=True
  for U,V,low,high in zip(u,v,(1,0),(L,L)):
   low-=b*V;high-=b*V
   if U==0:
    if not low<=0<=high:valid=False;break
    continue
   if U<0:U,low,high=-U,-high,-low
   a0,a1=ceildiv(low,U),high//U
   lo=a0 if lo is None else max(lo,a0);hi=a1 if hi is None else min(hi,a1)
  if not valid or lo>hi:continue
  aa=[a for a in (-1,1) if lo<=a<=hi] if b==0 else range(lo,hi+1)
  for a in aa:
   if math.gcd(a,b)!=1:continue
   w=(a*u[0]+b*v[0],a*u[1]+b*v[1])
   if w[0]%B:continue
   e=w[0]//B
   if not 1<=e<=E or M%e or w[1]%e:continue
   x=w[1]//e
   if good(x):out.add(x)
 return tuple(sorted(out))


def robust(res,c:Config):
    return exact(res,c.moduli,c.bound,c.t)

def encode_blocks(data,r=R):
    ps=plan(len(data),r); out=[]; off=0
    for c in ps:
        b=data[off:off+c.source_bytes];off+=c.source_bytes;x=int.from_bytes(b,'big')
        out.append((c,tuple(x%m for m in c.moduli)))
    return tuple(out)

def group_order(k,s,label,count):
    sk=subkey(k,b'local-permutation-group-schedule-v1'); rows=[]
    for gi in range(count):
        m=b'group-order:'+s.to_bytes(8,'big')+label.to_bytes(1,'big')+gi.to_bytes(2,'big')
        rows.append((hmac.new(sk,m,hashlib.sha256).digest(),gi))
    return tuple(gi for _,gi in sorted(rows))

def mapping(k,s): return keyed_permutation(8,subkey(k,b'cluster-mapping'),s)

def encode_groups(payload,sequence,key,identifiers,banks,r=R):
    protected=protect(payload,key,sequence); blocks=encode_blocks(protected,r); total=sum(len(v) for _,v in blocks)
    if total>min(len(banks.get(i,())) for i in range(8)):raise ValueError('group bank capacity')
    mp=mapping(key,sequence); schedules={i:group_order(key,sequence,i,len(banks[i])) for i in range(8)}
    groups=[];used=set();j=0
    for _,res in blocks:
        for v in res:
            sym,rank=v>>6,v&63; label=mp[sym]; g=sorted(banks[label][schedules[label][j]]); tx=tuple(g[t] for t in PERMS[rank])
            if used.intersection(tx):raise RuntimeError('cover reuse')
            used.update(tx);groups.append(tuple(identifiers[t] for t in tx));j+=1
    return protected,tuple(c for c,_ in blocks),tuple(groups)

def normalize(x):
    x=np.asarray(x,float);return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def templates(clean,cal,attack_order):
    cn=normalize(clean); general=np.stack([cn]+[normalize(cal[a]) for a in attack_order],axis=1)
    c5=normalize(cal['crop_05']);c10=normalize(cal['crop_10']);mid=normalize(c5+c10);ext=normalize(2*c10-c5)
    return {'crop':np.stack([cn,c5,mid,c10,ext],axis=1),'general':general}

def prepare_schedule(sequence,key,banks):
    # Session-local context: never persist the key or cache it globally.
    return mapping(key,sequence), {i:group_order(key,sequence,i,len(banks[i])) for i in banks}

def residue_candidates(received,modulus,j,sequence,key,banks,refs,limit=CANDIDATES,*,schedule=None):
    mp,schedules=prepare_schedule(sequence,key,banks) if schedule is None else schedule
    arr=[]; received=np.asarray(received,float)
    for sym in range(8):
        base=sym<<6
        if base>=modulus:break
        label=mp[sym]; expected=np.asarray(sorted(banks[label][schedules[label][j]]),int)
        sim=np.max(np.einsum('id,jtd->ijt',received,refs[expected]),axis=2); scores=sim[np.arange(5)[None,:],np.asarray(PERMS)].sum(1)
        arr.extend((base+r,float(scores[r])) for r in range(min(64,modulus-base)))
    arr.sort(key=lambda z:(-z[1],z[0]));return tuple(arr[:limit])

class DecodeFailure(ValueError):
    def __init__(self, message, diagnostics=None):
        super().__init__(message)
        self.diagnostics = diagnostics or {}


def _protected_candidates(vector,configs):
    if len(vector) != sum(c.n for c in configs):
        raise ValueError('residue vector length')
    off=0; blocks=[]
    for c in configs:
        vals=robust(vector[off:off+c.n],c);off+=c.n
        if not vals:return ()
        blocks.append(tuple(x.to_bytes(c.source_bytes,'big') for x in vals))
    return tuple(b''.join(q) for q in product(*blocks))


def decode_lists(lists,configs,key,sequence,width=BEAM_WIDTH,positions_n=BEAM_POSITIONS):
    """Evaluate the frozen finite beam, not all possible candidate vectors.
    Reject distinct authenticated plaintexts in the visited set. Deduplicate
    vectors and reconstructed ciphertexts; never use ground truth.
    """
    mods=tuple(m for c in configs for m in c.moduli)
    if len(lists)!=len(mods) or not 1<=width<=BEAM_WIDTH or not 0<=positions_n<=BEAM_POSITIONS:
        raise DecodeFailure('invalid search dimensions')
    for row,m in zip(lists,mods,strict=True):
        if not 1<=len(row)<=CANDIDATES:
            raise DecodeFailure('invalid candidate list')
        if len({v for v,_ in row})!=len(row) or any(not isinstance(v,(int,np.integer)) or not 0<=v<m or not math.isfinite(score) for v,score in row):
            raise DecodeFailure('invalid residue or score')
        if list(row)!=sorted(row,key=lambda z:(-z[1],z[0])):
            raise DecodeFailure('unsorted candidate list')
    top=[x[0][0] for x in lists]
    seen=set(); protected_seen=set(); accepted={}; first=None
    diag={'tested':0,'generated':0,'aead_attempts':0,'depth':0}
    def check(v,depth):
        nonlocal first
        diag['generated']+=1
        v=tuple(v)
        if v in seen:return
        seen.add(v);diag['tested']+=1
        for c in _protected_candidates(v,configs):
            if c in protected_seen:continue
            protected_seen.add(c);diag['aead_attempts']+=1
            try:p=unprotect(c,key,sequence)
            except InvalidTag:continue
            if p not in accepted:
                accepted[p]=depth
                if first is None:first=depth
    check(top,0)
    if len(accepted)>1:raise DecodeFailure('ambiguous authenticated candidates',dict(diag,ambiguous=True))
    pos=[i for _,i in sorted((x[0][1]-x[1][1],i) for i,x in enumerate(lists) if len(x)>1)[:positions_n]]
    beam=[(0.,())]
    for depth,i in enumerate(pos,1):
        diag['depth']=depth
        nxt=[];base=lists[i][0][1]
        for cost,ch in beam:
            nxt.append((cost,ch))
            for rank in range(1,len(lists[i])):nxt.append((cost+max(0.,base-lists[i][rank][1]),ch+((i,rank),)))
        nxt.sort(key=lambda z:(z[0],len(z[1]),z[1]));beam=nxt[:width]
        for _,ch in beam:
            if not ch:continue
            v=top.copy()
            for q,rank in ch:v[q]=lists[q][rank][0]
            check(v,depth)
        if len(accepted)>1:raise DecodeFailure('ambiguous authenticated candidates',dict(diag,ambiguous=True))
    if not accepted:raise DecodeFailure('no authenticated candidate',diag)
    p=next(iter(accepted))
    return p,dict(diag,mode='hard' if first==0 else 'beam',first_success_depth=first)


def decode_embeddings(groups,payload_bytes,sequence,key,banks,hypotheses,r=R):
    configs=plan(payload_bytes+16,r);mods=tuple(m for c in configs for m in c.moduli)
    if len(groups)!=len(mods):raise DecodeFailure('group count')
    if any(np.asarray(g).ndim!=2 or np.asarray(g).shape[0]!=G or not np.isfinite(g).all() for g in groups):
        raise DecodeFailure('malformed group')
    accepted={};errors=[];diagnostics=[]
    schedule=prepare_schedule(sequence,key,banks)
    for h,refs in enumerate(hypotheses):
        lists=tuple(residue_candidates(g,m,j,sequence,key,banks,refs,schedule=schedule) for j,(g,m) in enumerate(zip(groups,mods,strict=True)))
        try:
            p,d=decode_lists(lists,configs,key,sequence)
            if len(p)!=payload_bytes:raise DecodeFailure('payload length',d)
            accepted.setdefault(p,h)
            diagnostics.append(dict(d,hypothesis=h,success=True))
        except DecodeFailure as e:
            diagnostics.append(dict(e.diagnostics,hypothesis=h,success=False))
            if e.diagnostics.get('ambiguous'):
                raise DecodeFailure(str(e),{'ambiguous':True,'hypotheses':diagnostics}) from e
            errors.append(str(e))
    total={field: (sum(d[field] for d in diagnostics) if diagnostics and all(d.get(field) is not None for d in diagnostics) else None) for field in ('tested','generated','aead_attempts')}
    total['hypotheses']=diagnostics
    if len(accepted)>1:raise DecodeFailure('ambiguous hypotheses',dict(total,ambiguous=True))
    if not accepted:raise DecodeFailure('all template hypotheses failed: '+' | '.join(errors),total)
    p,h=next(iter(accepted.items()));chosen=next(d for d in diagnostics if d['hypothesis']==h)
    return p,dict(total,mode=chosen['mode'],depth=chosen['depth'],first_success_depth=chosen['first_success_depth'],template_hypothesis=h)
