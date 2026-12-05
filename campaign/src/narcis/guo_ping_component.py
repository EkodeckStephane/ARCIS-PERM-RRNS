"""Independent, explicitly partial reimplementation of Guo & Ping (2026), eqs 12--35.
Inputs are REAL PZM feature vectors. The feature extractor and authors' native
pipeline are not certified: do not report this as replication of their full method.
DOI 10.1016/j.knosys.2026.115472.
"""
from dataclasses import dataclass
import numpy as np
from sklearn.cluster import KMeans


def quantize(features,delta=40.):
    f=np.asarray(features)
    if f.ndim!=2 or f.shape[1]==0 or np.iscomplexobj(f) or not np.isfinite(f).all() or not np.isfinite(delta) or delta<=0:raise ValueError('finite real PZM matrix required')
    r=np.mod(f,delta);bits=(r>delta/2).astype(np.uint8)
    stability=np.minimum(np.minimum(r,np.abs(r-delta/2)),delta-r).mean(axis=1)
    return bits,stability

def normalized(x):
    a=np.asarray(x,dtype=float);span=a.max()-a.min()
    # Explicit implementation choice for a zero denominator in eqs 21/24.
    return (a-a.min())/span if span else np.zeros_like(a)

@dataclass(frozen=True)
class CID:
    L:int
    representatives:tuple
    centroids:np.ndarray
    delta:float


def fit(features,L,seed=20261203,delta=40.):
    if type(L) is not int or L<1 or L>16:raise ValueError('capacity')
    b,d=quantize(features,delta);K=2**L
    if len(b)<K or len(np.unique(b,axis=0))<K:raise ValueError('insufficient distinct binary feature vectors')
    # Explicit independent implementation choices: Euclidean sklearn, 10 restarts, seed.
    km=KMeans(n_clusters=K,random_state=seed,n_init=10,algorithm='lloyd').fit(b.astype(float))
    reps=[];ds=normalized(d)
    for k in range(K):
        indices=np.flatnonzero(km.labels_==k)
        if not len(indices):raise ValueError('empty cluster')
        dist=np.square(b[indices]-km.cluster_centers_[k]).sum(axis=1)
        # Eq 21 uses squared L2 distance; checked on the rendered source page 4. tie: first canonical index, documented.
        scores=.7*(1-normalized(dist))+.3*ds[indices]
        reps.append(int(indices[np.argmax(scores)]))
    cid=CID(L,tuple(reps),km.cluster_centers_,delta)
    if tuple(decode_labels(np.asarray(features)[reps],cid))!=tuple(range(K)):raise ValueError('representatives not clean-decodable')
    return cid

def labels_for(payload,L):
    if not isinstance(payload,bytes) or not payload or type(L) is not int or L<1:raise ValueError('message or L')
    n=len(payload)*8;z=(-n)%L;x=int.from_bytes(payload,'big')<<z
    return tuple((x>>i)&((1<<L)-1) for i in range(n+z-L,-1,-L))+(z,)

def encode(payload,cid):return tuple(cid.representatives[i] for i in labels_for(payload,cid.L))

def decode_labels(features,cid):
    b,_=quantize(features,cid.delta)
    # Squared Euclidean distance; exact deterministic first-centroid tie.
    if b.shape[1]!=cid.centroids.shape[1]:raise ValueError('feature dimension')
    return np.concatenate([np.argmin(np.square(a).sum(axis=1)[:,None]+np.square(cid.centroids).sum(axis=1)[None,:]-2*a@cid.centroids.T,axis=1) for a in (b[i:i+128].astype(float) for i in range(0,len(b),128))])

def decode(features,cid):
    lab=tuple(map(int,decode_labels(features,cid)))
    if len(lab)<2 or not 0<=lab[-1]<cid.L:raise ValueError('invalid padding')
    x=0
    for v in lab[:-1]:x=(x<<cid.L)|v
    z=lab[-1];n=(len(lab)-1)*cid.L-z
    if n<=0 or n%8 or x&((1<<z)-1):raise ValueError('invalid byte stream')
    return (x>>z).to_bytes(n//8,'big')
