"""Candidate explicit transport framing, not a claim of covert transport security.
The application authenticates the reassembled message separately using AEAD.
"""
import struct
HEADER=struct.Struct('!QII') # session sequence, ordinal in sender order, body length
G=5
class FrameError(ValueError):
    pass

def frame(groups, sequence, *, max_body=16*1024*1024):
    if not 0<=sequence<2**64 or not 0<len(groups)<=175 or any(len(g)!=G for g in groups):
        raise FrameError('invalid session or groups')
    out=[]
    for i,body in enumerate(x for g in groups for x in g):
        if not isinstance(body,bytes) or not 0<len(body)<=max_body:
            raise FrameError('invalid body')
        out.append(HEADER.pack(sequence,i,len(body))+body)
    return tuple(out)

def reassemble(records,sequence,expected_groups,*,max_body=16*1024*1024):
    """Accept one bounded session; no ground truth, only public framing metadata.
    A missing or duplicate ordinal rejects the entire session. Reordering is
    restored by ordinal; this assumes records are individually delimited.
    """
    if not 0<=sequence<2**64 or not 0<expected_groups<=175:
        raise FrameError('invalid expected session')
    count=G*expected_groups; received={}
    for record in records:
        if not isinstance(record,bytes) or len(record)<HEADER.size:raise FrameError('short record')
        seq,idx,n=HEADER.unpack_from(record)
        if seq!=sequence or idx>=count:raise FrameError('foreign session or ordinal')
        if not 0<n<=max_body or len(record)!=HEADER.size+n:raise FrameError('invalid length')
        if idx in received:raise FrameError('duplicate ordinal')
        received[idx]=record[HEADER.size:]
    if len(received)!=count:raise FrameError('missing ordinal')
    return tuple(tuple(received[i+j] for j in range(G)) for i in range(0,count,G))
