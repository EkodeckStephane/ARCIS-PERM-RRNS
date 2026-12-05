import json,hashlib
import numpy as np
import pytest
from narcis import confirmatory_runner as r, perm_rrns_core as c, guo_ping_component as g

@pytest.fixture(scope='module')
def data():
    n=8*116*5
    ids=[str(i) for i in range(n)];banks={k:[tuple(range((k*116+j)*5,(k*116+j+1)*5)) for j in range(116)] for k in range(8)}
    labels=np.repeat(np.arange(8),116*5);rng=np.random.default_rng(140);z=c.normalize(rng.normal(size=(n,64)))
    refs={'crop':z[:,None,:],'general':z[:,None,:]};received={'dev_clean':z};sizes=[200+i%101 for i in range(n)]
    args=dict(identifiers=ids,banks=banks,labels=labels,refs=refs,received=received,cover_sizes=sizes,artifacts={'synthetic':hashlib.sha256(b'test').hexdigest()})
    bank,manifest=r.bind_assets(**args);plan=r.Plan(181,bank,manifest,('dev_clean',),1)
    return args,plan

def test_plan_interlock(data):
    _,p=data
    with pytest.raises(ValueError):r.Plan(181,p.bank_sha,p.descriptor_manifest_sha,('clean',),1)
    with pytest.raises(ValueError):r.Plan(181,p.bank_sha,p.descriptor_manifest_sha,('dev_clean',),1,'confirmatory')
    assert len(r.ATTACKS)==14 and len(r.workload())==30

def test_run_resume_and_summary(data,tmp_path):
    args,p=data;s=r.Store(tmp_path,p)
    with pytest.raises(ValueError):s.aggregate()
    rows=r.run(p,s,**args);assert len(rows)==15 and all(x['success']==1 for x in rows)
    assert r.run(p,s,**args)==rows
    summary=r.summarize(rows);assert len(summary)==15
    assert all(x['bits_delivered']==8*x['payload_bytes'] for x in summary)
    key=next(iter(p.keys));path=s.path(key);original=path.read_bytes();body=json.loads(original);body['body']['rows'][0]['images']=1;path.write_text(json.dumps(body))
    with pytest.raises(ValueError):s.load(key)
    path.write_bytes(original);assert s.aggregate()==rows
    with pytest.raises(FileExistsError):s.save(key,s.load(key))
    path.rename(path.with_name('case-unexpected.json'))
    with pytest.raises(ValueError):s.aggregate()

def test_asset_change(data,tmp_path):
    args,p=data;s=r.Store(tmp_path,p);bad=dict(args,cover_sizes=[x+1 for x in args['cover_sizes']])
    with pytest.raises(ValueError):r.run(p,s,**bad)
    p2=r.Plan(181,p.bank_sha,p.descriptor_manifest_sha,('dev_clean',),2)
    with pytest.raises(ValueError):r.Store(tmp_path,p2)

def test_quantization_boundaries():
    b,d=g.quantize([[0,10,20,30,39,40,-10]])
    assert b.tolist()==[[0,0,0,1,1,0,1]] and np.isclose(d[0],31/7)

def test_guo_partial_native_padding():
    f=np.array([[10+20*((v>>j)&1) for j in range(3)] for v in range(8)],dtype=float)
    cid=g.fit(f,3)
    for payload in (b'\x00',b'\xff',b'abc',b'\x00abc'):
        tx=g.encode(payload,cid);assert len(tx)==(len(payload)*8+2)//3+1
        assert g.decode(f[list(tx)],cid)==payload
    with pytest.raises(ValueError):g.fit(f[:3],3)
    with pytest.raises(ValueError):g.quantize([[1j]])

def test_dhash_prefilter_independent_oracle():
    from corpus_preflight import Seen
    rng=np.random.default_rng(42);seen=Seen();vals=[int.from_bytes(rng.bytes(8),'big') for _ in range(100)]
    for i,v in enumerate(vals):seen.add(dict(sha256=str(i),pixel_sha256=str(i),dhash=v))
    for v in vals[:20]:
        for count in range(6):
            h=v
            for k in rng.choice(64,count,replace=False):h^=1<<int(k)
            found=seen.reason(dict(sha256='new',pixel_sha256='new',dhash=h))=='dhash_le_4'
            assert found==any((h^x).bit_count()<=4 for x in vals)

def test_corpus_selection_deterministic():
    from corpus_preflight import selection
    def row(i,h):return dict(id=str(i),sha256=str(i),pixel_sha256=str(i),dhash=h)
    old=[row('old',0)];voc=[row('near',1),row('a',2**64-1),row('b',int('10'*32,2)),row('c',int('01'*32,2))]
    a=selection(old,voc,2);b=selection(old,voc[::-1],2)
    assert a==b and a[1]==[{'id':'near','reason':'dhash_le_4'}]
    with pytest.raises(ValueError):selection(old,voc,4)

def test_image_fingerprint(tmp_path):
    from PIL import Image
    from corpus_preflight import fingerprint
    p=tmp_path/'a.png';q=tmp_path/'b.bmp';im=Image.new('RGB',(12,10),(1,2,3));im.save(p);im.save(q)
    a,b=fingerprint(p),fingerprint(q);assert a['sha256']!=b['sha256'] and a['pixel_sha256']==b['pixel_sha256'] and a['dhash']==b['dhash']

def test_pzm_rotation_and_dimensions():
    from narcis.pzm_candidate import extract,moments_order
    from PIL import Image
    assert len(moments_order())==128 and all(m%4 for n,m in moments_order())
    rng=np.random.default_rng(1);im=Image.fromarray(rng.integers(0,256,(32,32,3),dtype=np.uint8))
    a=extract([im,im.transpose(Image.Transpose.ROTATE_90)],W=32)
    assert a.shape==(2,128) and np.isfinite(a).all()
    np.testing.assert_allclose(a[0],a[1],rtol=1e-6,atol=1e-6)

def test_emission_independent_of_received_matrix_and_attack_names(data):
    args,p=data;altered=dict(args,received={'dev_changed':args['received']['dev_clean']*.9})
    bank,h=r.bind_assets(**altered);q=r.Plan(p.seed,bank,h,('dev_changed',),1)
    assert p.digest!=q.digest and r.emission_context(p)==r.emission_context(q)
    assert r.payload_for(0,8)==r.payload_for(0,8)
