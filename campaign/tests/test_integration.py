import math,random,pytest,numpy as np
from cryptography.exceptions import InvalidTag
from narcis import perm_rrns_core as c
from narcis.session_state import SessionStore

@pytest.fixture(scope='module')
def bank():
    ids=[str(i) for i in range(7000)]
    banks={a:tuple(tuple(range((a*175+j)*5,(a*175+j+1)*5)) for j in range(175)) for a in range(8)}
    return ids,banks

def test_rank_and_mapping():
    assert all(c.mr_rank(c.mr_unrank(5,i))==i for i in range(120))
    assert len(set(c.PERMS))==64
    assert all(len({c.mapping(b'k'*32,s)[i] for s in range(8)})==8 for i in range(8))

@pytest.mark.parametrize('size,images',[(8,205),(32,335),(64,580)])
def test_exact_protected_recovery(size,images,bank):
    key=b'k'*32;seq=size;p=bytes(range(size));ids,banks=bank
    prot,configs,groups=c.encode_groups(p,seq,key,ids,banks)
    assert len(prot)==size+16 and len(groups)*5==images
    assert len(set(x for g in groups for x in g))==images
    rows=[]
    for cfg,vals in c.encode_blocks(prot):
        rr=list(vals)
        for i in range(cfg.n-9,cfg.n):rr[i]=(rr[i]+1)%cfg.moduli[i]
        rows.extend([(v,0.)] for v in rr)
    recovered,d=c.decode_lists(rows,configs,key,seq)
    assert recovered==p and d['mode']=='hard' and d['tested']==1
    with pytest.raises(c.DecodeFailure) as ex:c.decode_lists(rows,configs,b'Z'*32,seq)
    assert ex.value.diagnostics['tested']==1
    with pytest.raises(c.DecodeFailure):c.decode_lists(rows,configs,key,seq+1)

@pytest.mark.parametrize('b',[24,28,48,52])
def test_rrns_random(b):
    rng=random.Random(610+b);cfg=c.config(b)
    for e in range(10):
        for _ in range(50):
            x=rng.randrange(cfg.bound);r=[x%m for m in cfg.moduli]
            for i in rng.sample(range(cfg.n),e):r[i]=(r[i]+rng.randrange(1,cfg.moduli[i]))%cfg.moduli[i]
            assert c.robust(r,cfg)==(x,)

def test_beam_recovers_ten_errors():
    key=b'B'*32;seq=42;p=b'ABCDEFGH';blocks=c.encode_blocks(c.protect(p,key,seq));cfg,res=blocks[0]
    rows=[[(v,0.)] for v in res]
    for i in range(10):rows[i]=[((res[i]+1)%cfg.moduli[i],0.)]
    rows[0].append((res[0],-0.1))
    got,d=c.decode_lists(rows,(cfg,),key,seq)
    assert got==p and d['mode']=='beam' and d['tested']==2

def test_malformed():
    cfg=c.config(24);rows=[[(0,0.)] for _ in cfg.moduli]
    for bad in [rows[:-1], [[(cfg.moduli[0],0.)]]+rows[1:], [[(0,float('nan'))]]+rows[1:], [[(0,0.),(0,-1.)]]+rows[1:]]:
        with pytest.raises(c.DecodeFailure):c.decode_lists(bad,(cfg,),b'k'*32,0)

def test_ambiguity_fail_closed(monkeypatch):
    cfg=c.config(24);rows=[[(0,0.)] for _ in cfg.moduli];rows[0].append((1,-1.))
    monkeypatch.setattr(c,'_protected_candidates',lambda v,cs:(bytes([v[0]]),))
    monkeypatch.setattr(c,'unprotect',lambda v,k,s:v)
    with pytest.raises(c.DecodeFailure) as ex:c.decode_lists(rows,(cfg,),b'K'*32,0)
    assert ex.value.diagnostics['ambiguous']

def test_state_persistence(tmp_path,bank):
    path=tmp_path/'sessions.db';ids,banks=bank;key=b'k'*32
    state=SessionStore(path);state.encode(b'ABCDEFGH',3,key,ids,banks)
    state=SessionStore(path)
    with pytest.raises(ValueError,match='duplicate'):state.encode(b'12345678',3,key,ids,banks)
    state.claim('receive',key,3)
    with pytest.raises(ValueError,match='duplicate'):SessionStore(path).claim('receive',key,3)
    state.claim('send',b'Q'*32,3)
    state.claim('send',key,2**64-1)
    with pytest.raises(ValueError):state.claim('send',key,2**64)

def test_visual_pipeline_synthetic(bank,monkeypatch,tmp_path):
    # Artificial descriptors, not an image experiment. Narrow list search to
    # one candidate in this test only; separate beam test above.
    ids,banks=bank;key=b'v'*32;p=b'ABCDEFGH';seq=33
    rng=np.random.default_rng(44);clean=c.normalize(rng.normal(size=(len(ids),64)));refs=clean[:,None,:]
    _,configs,groups=c.encode_groups(p,seq,key,ids,banks)
    rx=[clean[[int(x) for x in g]] for g in groups]
    mods=[m for cfg in configs for m in cfg.moduli]
    expected=[v for _,vs in c.encode_blocks(c.protect(p,key,seq)) for v in vs]
    assert all(c.residue_candidates(g,m,j,seq,key,banks,refs)[0][0]==v for j,(g,m,v) in enumerate(zip(rx,mods,expected)))
    original=c.residue_candidates
    monkeypatch.setattr(c,'residue_candidates',lambda *a,**kw:original(*a,**kw)[:1])
    st=SessionStore(tmp_path/'v.db');got,d=st.decode(rx,8,seq,key,banks,[refs,refs]);assert got==p and len(d['hypotheses'])==2
    with pytest.raises(ValueError,match='duplicate'):st.decode(rx,8,seq,key,banks,[refs])
    with pytest.raises(c.DecodeFailure,match='group count'):c.decode_embeddings(rx[:-1],8,seq,key,banks,[refs])
    broken=rx.copy();broken[0]=broken[0][:-1]
    with pytest.raises(c.DecodeFailure,match='malformed'):c.decode_embeddings(broken,8,seq,key,banks,[refs])

def test_concurrent_sequence_claim(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    path=tmp_path/'concurrent.db';SessionStore(path)
    def claim(i):
        try:SessionStore(path).claim('send',b'K'*32,99);return True
        except ValueError:return False
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(pool.map(claim,range(24)))==1

def test_numpy_integer_residues():
    cfg=c.config(24);x=cfg.bound-1;res=np.asarray([x%m for m in cfg.moduli],dtype=np.int64)
    assert c.robust(res,cfg)==(x,)

def test_ciphertext_tamper():
    key=b'k'*32;seq=4;prot=bytearray(c.protect(b'ABCDEFGH',key,seq));prot[0]^=1
    with pytest.raises(InvalidTag):c.unprotect(bytes(prot),key,seq)

def test_ambiguous_hypotheses(monkeypatch):
    cfg=c.config(24);groups=[np.ones((5,64)) for _ in cfg.moduli]
    monkeypatch.setattr(c,'residue_candidates',lambda *a,**kw:((0,0.),))
    seq=iter([b'A'*8,b'B'*8]);monkeypatch.setattr(c,'decode_lists',lambda *a,**kw:(next(seq),{'tested':1,'mode':'hard','depth':0,'first_success_depth':0}))
    with pytest.raises(c.DecodeFailure,match='ambiguous hypotheses'):c.decode_embeddings(groups,8,2,b'k'*32,{},[None,None])
