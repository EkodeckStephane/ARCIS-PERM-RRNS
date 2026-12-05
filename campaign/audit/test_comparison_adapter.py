import numpy as np,pytest
from narcis import guo_ping_component as g
from comparison_adapter import encode,evaluate
@pytest.fixture(scope='module')
def cid():
    f=np.array([[10+20*((v>>j)&1) for j in range(8)] for v in range(256)],dtype=float)
    return f,g.fit(f,8)
@pytest.mark.parametrize('size',[8,32,64])
@pytest.mark.parametrize('mode',['native','aead'])
def test_roundtrip(cid,size,mode):
    f,c=cid;p=bytes(range(size));kw=dict(mode=mode,key=b'K'*32,sequence=3)
    rows,truth=encode(p,c,**kw);r=evaluate(f[list(rows)],c,p,truth,**kw)
    assert r['success']==1 and r['images']==size+1+(16 if mode=='aead' else 0)
    assert r['authenticated']==(True if mode=='aead' else None)
def test_wrong_key(cid):
    f,c=cid;p=b'12345678';rows,truth=encode(p,c,mode='aead',key=b'K'*32)
    r=evaluate(f[list(rows)],c,p,truth,mode='aead',key=b'X'*32);assert r['success']==0 and r['authenticated'] is False and r['segments_correct']==r['segments_total']
def test_altered_segment(cid):
    f,c=cid;p=b'12345678';rows,truth=encode(p,c,mode='native');rows=list(rows);rows[0]=c.representatives[(truth[0]+1)%256]
    r=evaluate(f[rows],c,p,truth,mode='native');assert r['outcome']=='incorrect' and r['segments_correct']==r['segments_total']-1
