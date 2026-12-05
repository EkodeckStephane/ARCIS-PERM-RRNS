import pytest,numpy as np
from narcis import perm_rrns_core as c
from narcis.bank_contract import validate_bank
from permutation_audit import balanced_candidate,counts
from codebook_prefix_audit import audit

def test_all_prefixes_and_moduli():
    r=audit(); assert r['summary']['prefix_count']==64 and r['summary']['candidate_no_worse_count']==224
    for m in r['moduli']:
        p=balanced_candidate(); mapping=[(v//64,p[v%64]) for v in range(m)]
        assert len(set(mapping))==m

@pytest.mark.parametrize('fault',[None,'wrong_class','wrong_length','invalid_class','incomplete'])
def test_visual_bank_contract(fault):
    ids=[str(i) for i in range(80)]; labels=np.repeat(np.arange(8),10)
    banks={a:[tuple(range(a*10,a*10+5)),tuple(range(a*10+5,a*10+10))] for a in range(8)}
    if fault=='wrong_class':banks[0][0],banks[1][0]=banks[1][0],banks[0][0]
    if fault=='wrong_length':labels=labels[:-1]
    if fault=='invalid_class':labels[0]=8
    if fault=='incomplete':banks[0].pop()
    if fault: 
        with pytest.raises(ValueError):validate_bank(ids,banks,1,labels=labels,require_full_partition=True)
    else:assert validate_bank(ids,banks,2,labels=labels,require_full_partition=True)['distinct_bank_covers']==80

@pytest.mark.parametrize('size',[8,32,64])
def test_cyclic_candidate_clean_synthetic(size,monkeypatch):
    # Separate developmental codebook; no changes to reference core on disk.
    monkeypatch.setattr(c,'PERMS',balanced_candidate())
    ids=[str(i) for i in range(7000)]; labels=np.repeat(np.arange(8),875)
    banks={a:tuple(tuple(range((a*175+j)*5,(a*175+j+1)*5)) for j in range(175)) for a in range(8)}
    validate_bank(ids,banks,116,labels=labels,require_full_partition=True)
    rng=np.random.default_rng(300+size);clean=c.normalize(rng.normal(size=(7000,64)))
    p=bytes(range(size));key=b'X'*32;seq=size
    protected,cfg,groups=c.encode_groups(p,seq,key,ids,banks)
    rx=[clean[[int(x) for x in g]] for g in groups]
    got,d=c.decode_embeddings(rx,size,seq,key,banks,[clean[:,None,:]])
    assert got==p and len(set(x for g in groups for x in g))==sum(z.images for z in cfg)
