import json,pytest,numpy as np
from narcis import development_runner as d,perm_rrns_core as c
@pytest.fixture(scope='module')
def data():
    ids=[str(i) for i in range(7000)];banks={a:tuple(tuple(range((a*175+j)*5,(a*175+j+1)*5)) for j in range(175)) for a in range(8)}
    rng=np.random.default_rng(55);clean=c.normalize(rng.normal(size=(7000,64)))
    return ids,banks,clean,{'crop':clean[:,None,:],'general':clean[:,None,:]}
@pytest.mark.parametrize('size',[8,32,64])
def test_complete_bridge(size,data,tmp_path):
    ids,banks,clean,refs=data;payload=bytes(range(size));key=b'k'*32;seq=size
    protected,configs,groups=d.prepare_message(payload,seq,key,ids,banks)
    rx=[clean[[int(s) for s in g]] for g in groups]
    rows=d.score_visual(seed=1,sequence=seq,payload=payload,key=key,banks=banks,configs=configs,received=rx,refs=refs,attack='dev_clean',protected=protected)
    assert len(rows)==5 and all(r['success']==1 for r in rows)
    expected=[(1,seq,size,'dev_clean',v) for v in d.VARIANTS]
    path=tmp_path/'visual.json';d.save_visual(path,rows,expected);assert d.load_visual(path,expected)==rows
    network=d.score_transport(seed=1,sequence=seq,groups=tuple(tuple(x.encode() for x in g) for g in groups),payload_bytes=size)
    assert len(network)==9 and sum(r['outcome']=='exact_order' for r in network)==4 and sum(r['outcome']=='framing_rejected' for r in network)==5
    obj=json.loads(path.read_text());obj['rows'][0]['images']=1;path.write_text(json.dumps(obj))
    with pytest.raises(ValueError,match='hash'):d.load_visual(path,expected)

def test_fail_closed(data,monkeypatch):
    ids,banks,clean,refs=data;p=b'12345678';key=b'k'*32;protected,cfg,g=d.prepare_message(p,1,key,ids,banks);rx=[clean[[int(s) for s in h]] for h in g]
    args=dict(seed=1,sequence=1,payload=p,key=key,banks=banks,configs=cfg,received=rx,refs=refs,attack='dev_clean',protected=protected)
    with pytest.raises(ValueError,match='development-only'):d.score_visual(**dict(args,attack='fresh'))
    monkeypatch.setattr(c,'decode_lists',lambda *a,**kw:(b'87654321',{}))
    with pytest.raises(d.ScientificMismatch):d.score_visual(**args)
    def broken(*a,**kw):raise RuntimeError('technical')
    monkeypatch.setattr(c,'decode_lists',broken)
    with pytest.raises(RuntimeError,match='technical'):d.score_visual(**args)

def test_rejection_diagnostics(data,monkeypatch):
    ids,banks,clean,refs=data;p=b'12345678';key=b'k'*32;protected,cfg,g=d.prepare_message(p,1,key,ids,banks);rx=[clean[[int(s) for s in h]] for h in g]
    def rejection(*a,**kw):raise c.DecodeFailure('test rejection',{'tested':3,'generated':5,'aead_attempts':1})
    monkeypatch.setattr(c,'decode_lists',rejection)
    rows=d.score_visual(seed=1,sequence=1,payload=p,key=key,banks=banks,configs=cfg,received=rx,refs=refs,attack='dev_clean',protected=protected)
    assert all(r['success']==0 and r['failure_reason'] for r in rows)
    assert all(r['tested']==3 for r in rows[:4]) and rows[4]['tested']==6

def test_unknown_counter_not_zero(data,monkeypatch):
    ids,banks,clean,refs=data;p=b'12345678';key=b'k'*32;protected,cfg,g=d.prepare_message(p,1,key,ids,banks);rx=[clean[[int(s) for s in h]] for h in g]
    def reject(*a,**kw):raise c.DecodeFailure('test unknown')
    monkeypatch.setattr(c,'decode_lists',reject)
    rows=d.score_visual(seed=1,sequence=1,payload=p,key=key,banks=banks,configs=cfg,received=rx,refs=refs,attack='dev_clean',protected=protected)
    assert all(r['tested'] is None and r['generated'] is None and r['aead_attempts'] is None for r in rows)

def test_rollback_limitation_documented():
    from audit_p3_constraints import audit
    r=audit();assert r['rollback']['duplicate_without_rollback_rejected']
    assert r['rollback']['restored_snapshot_allows_same_key_sequence']
    assert r['rollback']['old_ciphertext_rejected_under_new_key_test']
    assert r['moduli_count']==71 and r['partial_class_range']==[1,63]
