import concurrent.futures, hashlib, struct
import numpy as np
import pytest
from narcis import session_v1 as s, perm_rrns_core as c
from narcis.transport_frames import FrameError, HEADER

MASTER=b'K'*32
CTX=s.Context(b'E'*16,'A>B','a'*64)
KEY=CTX.key(MASTER)

def test_domain_separation():
    others=[s.Context(b'F'*16,'A>B','a'*64),s.Context(b'E'*16,'B>A','a'*64),s.Context(b'E'*16,'A>B','b'*64)]
    assert len({KEY,*[x.key(MASTER) for x in others]})==4
    assert len({c.subkey(x,b'payload-encryption') for x in [KEY,*[a.key(MASTER) for a in others]]})==4
    assert s.CODEBOOK_SHA=='5a4328ad58fc4885ce362cddb4c14e7c236dda417cfb6534bfb47705359fd0f7'

@pytest.mark.parametrize('size',[8,32,64])
def test_framing(size):
    m=s.make_manifest(KEY,3,size); n=s.SIZES[size]
    groups=tuple(tuple(str(j).encode() for j in range(i,i+5)) for i in range(0,n,5))
    tx=s.authenticated_frames(KEY,m,groups)
    assert len(m)==30 and sum(len(x)-len(y) for x,y in zip(tx,(b for g in groups for b in g)))==32*n
    assert s.verify_frames(KEY,m,tx[::-1])==groups
    for rs in (tx[:-1],tx+(tx[0],), (tx[0][:-1],)+tx[1:]):
        with pytest.raises(FrameError):s.verify_frames(KEY,m,rs)
    with pytest.raises(FrameError):s.verify_frames(KEY,m,tx,max_total=10)
    with pytest.raises(FrameError):s.parse_manifest(b'Z'*32,m)
    # Modify ordinal and keep tag: must reject. The body itself is intentionally mutable.
    altered=HEADER.pack(3,1,len(groups[0][0]))+tx[0][HEADER.size:]
    with pytest.raises(FrameError):s.verify_frames(KEY,m,(altered,)+tx[1:])
    body=b'changed image';mutable=HEADER.pack(3,0,len(body))+tx[0][HEADER.size:HEADER.size+16]+body
    assert s.verify_frames(KEY,m,(mutable,)+tx[1:])[0][0]==body

def test_state_fail_closed(tmp_path):
    p=tmp_path/'state.db'
    with pytest.raises(s.StateError):s.EpochState(p,KEY)
    assert not p.exists()
    state=s.EpochState.provision(p,KEY);state.claim('send',0)
    with pytest.raises(FileExistsError):s.EpochState.provision(p,KEY)
    with pytest.raises(s.StateError):s.EpochState(p,b'Q'*32)
    with pytest.raises(s.StateError):s.EpochState(p,KEY).claim('send',0)
    p.unlink()
    with pytest.raises(s.StateError):state.claim('send',1)
    assert not p.exists()

def test_concurrent(tmp_path):
    state=s.EpochState.provision(tmp_path/'state.db',KEY)
    def f(_):
        try:state.claim('receive',9);return True
        except s.StateError:return False
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex: assert sum(ex.map(f,range(24)))==1

def test_bank_commitment():
    ids=[str(i) for i in range(40)];banks={i:[list(range(i*5,i*5+5))] for i in range(8)};labels=np.repeat(np.arange(8),5)
    h=s.bank_digest(ids,banks,labels,{'encoder':'0'*64}); assert s.is_digest(h)
    assert h!=s.bank_digest(ids,banks,labels,{'encoder':'1'*64})
    with pytest.raises(ValueError):s.bank_digest(ids,banks,labels,{'encoder':'x'})

def test_end_to_end(tmp_path):
    # Orthogonal synthetic descriptors: verifies actual selected core, not visual robustness.
    n=8*41*5;ids=[str(i) for i in range(n)];banks={i:[tuple(range((i*41+j)*5,(i*41+j+1)*5)) for j in range(41)] for i in range(8)}
    rng=np.random.default_rng(13);z=c.normalize(rng.normal(size=(n,64)));refs=z[:,None,:]
    labels=np.repeat(np.arange(8),41*5); artifacts={'encoder':'0'*64}; args=dict(identifiers=ids,banks=banks,labels=labels,artifacts=artifacts)
    ctx=s.Context(b'E'*16,'A>B',s.bank_digest(**args));key=ctx.key(MASTER)
    sender=s.Endpoint(ctx,MASTER,s.EpochState.provision(tmp_path/'tx.db',key),**args);receiver=s.Endpoint(ctx,MASTER,s.EpochState.provision(tmp_path/'rx.db',key),**args)
    with pytest.raises(s.StateError):s.Endpoint(ctx,MASTER,sender.state,**dict(args,artifacts={'encoder':'1'*64}))
    p=b'ABCDEFGH';m,_,_,groups=sender.encode(p,1)
    tx=sender.pack(m,tuple(tuple(i.encode() for i in g) for g in groups))
    embed=lambda gs:tuple(z[[int(x) for x in g]] for g in gs)
    with pytest.raises(FrameError):receiver.decode(m,tx[:-1],[refs,refs],embed)
    assert receiver.decode(m,tx[::-1],[refs,refs],embed)[0]==p
    with pytest.raises(s.StateError):receiver.decode(m,tx,[refs,refs],embed)
    with pytest.raises(s.StateError):sender.encode(p,1)


def test_rollback_is_not_detected(tmp_path):
    # Deliberate negative test: a valid old copy of the DB cannot be detected locally.
    import shutil
    path=tmp_path/'state.db';state=s.EpochState.provision(path,KEY);backup=tmp_path/'backup.db';shutil.copyfile(path,backup)
    state.claim('send',4);shutil.copyfile(backup,path);state.claim('send',4)
    # The test documents a limitation, NOT a security pass against rollback.

def test_manifest_mutation():
    m=s.make_manifest(KEY,8,8)
    for i in range(len(m)):
        x=bytearray(m);x[i]^=1
        with pytest.raises(FrameError):s.parse_manifest(KEY,bytes(x))

def test_context_and_size_limits():
    for seq,size in [(-1,8),(2**64,8),(1,7),(True,8)]:
        with pytest.raises(ValueError):s.make_manifest(KEY,seq,size)
    with pytest.raises(ValueError):s.Context(b'a','A>B','a'*64)
    with pytest.raises(ValueError):CTX.key(b'a')
