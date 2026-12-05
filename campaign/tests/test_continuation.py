from pathlib import Path
import importlib.util,sys,struct,pytest,numpy as np
from narcis import perm_rrns_core as c
from narcis.bank_contract import validate_bank
from narcis.transport_frames import frame,reassemble,FrameError,HEADER

spec=importlib.util.spec_from_file_location('narcis.reference_p3_core',Path(__file__).resolve().parents[1]/'reference_p3_core.py')
ref=importlib.util.module_from_spec(spec);sys.modules[spec.name]=ref;spec.loader.exec_module(ref)

@pytest.fixture(scope='module')
def fixture():
    ids=[str(i) for i in range(7000)]
    banks={a:tuple(tuple(range((a*175+j)*5,(a*175+j+1)*5)) for j in range(175)) for a in range(8)}
    rng=np.random.default_rng(803);clean=c.normalize(rng.normal(size=(7000,64)))
    # Two distinct synthetic reference hypotheses; not actual image calibration.
    second=c.normalize(clean+0.02*rng.normal(size=clean.shape))
    return ids,banks,clean,[clean[:,None,:],second[:,None,:]]

@pytest.mark.parametrize('size',[8,32,64])
def test_schedule_exact(size,fixture,monkeypatch):
    monkeypatch.setattr(ref,"PERMS",c.PERMS)
    ids,banks,clean,refs=fixture;key=b'k'*32;seq=size;p=bytes(range(size))
    prot,configs,groups=c.encode_groups(p,seq,key,ids,banks)
    rp,rc,rg=ref.encode_groups(p,seq,key,ids,banks)
    assert prot==rp and groups==rg and [x.moduli for x in configs]==[x.moduli for x in rc]
    rx=[clean[[int(x) for x in g]] for g in groups]
    mods=[m for cfg in configs for m in cfg.moduli]
    schedule=c.prepare_schedule(seq,key,banks)
    for h in refs:
        for j,(g,m) in enumerate(zip(rx,mods,strict=True)):
            assert c.residue_candidates(g,m,j,seq,key,banks,h,schedule=schedule)==ref.residue_candidates(g,m,j,seq,key,banks,h)
    assert c.decode_embeddings(rx,size,seq,key,banks,refs)==ref.decode_embeddings(rx,size,seq,key,banks,refs)

@pytest.mark.parametrize('size',[8,32,64])
def test_network_integration(size,fixture):
    ids,banks,clean,refs=fixture;key=b'z'*32;seq=size;p=bytes(range(size))
    _,configs,groups=c.encode_groups(p,seq,key,ids,banks)
    bodies=tuple(tuple(s.encode() for s in g) for g in groups)
    tx=frame(bodies,seq);n=len(groups)
    assert sum(map(len,tx))-sum(len(x) for g in bodies for x in g)==16*len(tx)
    for received in (tx,tx[::-1],tx[1:2]+tx[:1]+tx[2:],tx[5:10]+tx[:5]+tx[10:]):
        restored=reassemble(received,seq,n);assert restored==bodies
        rx=[clean[[int(x) for x in g]] for g in restored]
        got,_=c.decode_embeddings(rx,size,seq,key,banks,refs);assert got==p
    for loss in [1,2,3,5]:
        with pytest.raises(FrameError,match='missing'):reassemble(tx[:10]+tx[10+loss:],seq,n)
    with pytest.raises(FrameError,match='duplicate'):reassemble(tx[:10]+(tx[9],)+tx[10:],seq,n)
    with pytest.raises(FrameError,match='duplicate'):reassemble(tx[:10]+(tx[9],)+tx[11:],seq,n)
    with pytest.raises(FrameError,match='invalid length'):reassemble((tx[0][:-1],)+tx[1:],seq,n)
    with pytest.raises(FrameError,match='foreign'):reassemble((HEADER.pack(seq+1,0,len(bodies[0][0]))+bodies[0][0],)+tx[1:],seq,n)
    with pytest.raises(FrameError,match='foreign'):reassemble((HEADER.pack(seq,len(tx),len(bodies[0][0]))+bodies[0][0],)+tx[1:],seq,n)

@pytest.mark.parametrize('fault',['missing_label','insufficient','duplicate_id','overlap','short_group','out_of_range'])
def test_bank_reject(fault,fixture):
    ids,banks,_,_=fixture;ids=list(ids);banks={a:list(g) for a,g in banks.items()}
    if fault=='missing_label':del banks[7]
    elif fault=='insufficient':banks[7]=banks[7][:115]
    elif fault=='duplicate_id':ids[1]=ids[0]
    elif fault=='overlap':banks[7][0]=banks[0][0]
    elif fault=='short_group':banks[7][0]=banks[7][0][:4]
    else:banks[7][0]=(*banks[7][0][:4],7000)
    with pytest.raises(ValueError):validate_bank(ids,banks,116)

def test_bank_pass(fixture):
    ids,banks,_,_=fixture;assert validate_bank(ids,banks,116)=={'labels':8,'required_groups':116,'minimum_groups':175,'distinct_bank_covers':7000}

from narcis.evaluation_contract import evaluate_case,validate_trial_grid

def test_outcome_accounting():
    def reject():raise c.DecodeFailure('no authenticated candidate',{'tested':75,'generated':100,'aead_attempts':3})
    def ambiguous():raise c.DecodeFailure('ambiguous',{'ambiguous':True,'tested':12})
    def unknown():raise c.DecodeFailure('invalid dimensions')
    def technical():raise RuntimeError('unexpected numerical error')
    assert evaluate_case(lambda:(b'a',{'tested':1,'generated':1}),b'a')['success']==1
    assert evaluate_case(lambda:(b'b',{}),b'a')['outcome']=='authenticated_mismatch'
    r=evaluate_case(reject,b'a');assert r['tested']==75 and r['success']==0 and r['aead_attempts']==3
    assert evaluate_case(ambiguous,b'a')['outcome']=='ambiguous'
    assert evaluate_case(unknown,b'a')['tested'] is None
    with pytest.raises(RuntimeError):evaluate_case(technical,b'a')

@pytest.mark.parametrize('fault',[None,'duplicate','missing','unexpected','protocol','false_success','bad_counter','inconsistent_counter'])
def test_grid(fault):
    keys=[(131,0,8,'dev_a','dual'),(131,1,8,'dev_a','dual')]
    fields=('seed','sequence','payload_bytes','attack','variant')
    rows=[dict(zip(fields,k),protocol_id='development-only',outcome='exact',success=1,tested=5,generated=8) for k in keys]
    if fault is None:assert validate_trial_grid(rows,keys,protocol_id='development-only')['trials']==2;return
    if fault=='duplicate':rows[1]=rows[0].copy()
    elif fault=='missing':rows.pop()
    elif fault=='unexpected':rows[1]['sequence']=9
    elif fault=='protocol':rows[1]['protocol_id']='old'
    elif fault=='false_success':rows[1]['outcome']='ambiguous'
    elif fault=='bad_counter':rows[1]['tested']=-1
    else:rows[1]['tested']=9
    with pytest.raises(ValueError):validate_trial_grid(rows,keys,protocol_id='development-only')

def test_balanced_exploratory_codebook():
    from permutation_audit import balanced_candidate,counts
    p=balanced_candidate()
    assert len(set(p))==64 and all(n in (12,13) for row in counts(p) for n in row)
    assert counts(tuple(tuple(c.mr_unrank(5,r)) for r in range(64)))[0][0]==0
    assert c.PERMS==p

def test_frame_capacity_bound():
    with pytest.raises(FrameError):frame([(b'x',)*5]*176,1)
    with pytest.raises(FrameError):reassemble([],1,176)
