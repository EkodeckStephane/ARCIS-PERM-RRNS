"""Candidate native and same-AEAD Guo–Ping comparison; not an author replication.
No RRNS here; equal AEAD is not equal error protection. Public benchmark key only.
Receiver decoding does not access the known message; truth is used for scoring.
"""
import math
from cryptography.exceptions import InvalidTag
from narcis import guo_ping_component as g,perm_rrns_core as c

def encode(payload,cid,*,mode,key=None,sequence=0):
    if mode=='native':data=payload
    elif mode=='aead':data=c.protect(payload,key,sequence)
    else:raise ValueError('invalid comparison mode')
    return g.encode(data,cid),g.labels_for(data,cid.L)

def evaluate(features,cid,expected,truth,*,mode,key=None,sequence=0):
    labels=tuple(map(int,g.decode_labels(features,cid)))
    if len(labels)!=len(truth):raise ValueError('comparison length mismatch')
    segments=sum(a==b for a,b in zip(labels,truth,strict=True));outcome='decode_rejected';authenticated=None
    if mode not in ('native','aead'):raise ValueError('invalid mode')
    try:decoded=g.decode(features,cid)
    except ValueError:decoded=None
    if decoded is not None:
        if mode=='aead':
            try:decoded=c.unprotect(decoded,key,sequence)
            except InvalidTag:decoded=None;authenticated=False
            else:authenticated=True
        if decoded is not None:outcome='exact' if decoded==expected else ('authenticated_mismatch' if mode=='aead' else 'incorrect')
    if outcome=='authenticated_mismatch':raise RuntimeError('authenticated mismatch')
    return dict(mode=mode,outcome=outcome,success=int(outcome=='exact'),authenticated=authenticated,segments_correct=segments,segments_total=len(labels),images=len(labels),delivered_bits=len(expected)*8*int(outcome=='exact'))
