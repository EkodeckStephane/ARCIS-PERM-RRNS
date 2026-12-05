import json
import numpy as np
import pytest
from final_runner import *

def assets():
    rng=np.random.default_rng(99);n=7000;ids=[str(i) for i in range(n)];labels=np.repeat(np.arange(8),875);banks={i:tuple(tuple(range(j,j+5)) for j in range(i*875,(i+1)*875,5)) for i in range(8)};x=c.normalize(rng.normal(size=(n,64)));arr={'crop':x[:,None,:],'general':x[:,None,:]};m=dict(seed=181,bank_sha='3'*64,identifiers=ids);return m,banks,arr,x
@pytest.fixture(scope='module')
def a():return assets()
@pytest.mark.parametrize('method,size',[('rrns',8),('joint_uncoded',8),('joint_uncoded',32),('joint_uncoded',64),('class_uncoded',8),('class_uncoded',32)])
def test_clean(a,method,size):
    m,b,arr,x=a;e=emit(m,b,0,size,method);indices=np.array(sorted(e['rows']));rx=SparseReceive(indices,x[indices].astype('<f4'),len(x));res=evaluate_emission(m,b,arr,rx,0,size,method,'dev_synthetic',emission=e);assert all(v['success']==1 for v in res)
    assert len(res)==(6 if method=='rrns' else 1)
def test_inadmissible(a):assert emit(a[0],a[1],0,64,'class_uncoded') is None
@pytest.mark.parametrize('size',[8,32,64])
def test_volume(a,size):
    m,b,_,_=a;assert len(emit(m,b,0,size,'rrns')['rows'])==s.SIZES[size]
    assert len(emit(m,b,0,size,'joint_uncoded')['rows'])==5*math.ceil((size+16)*8/9)
def test_store(tmp_path,a):
    m,b,arr,x=a;e=emit(m,b,0,8,'joint_uncoded');idx=np.array(sorted(e['rows']));rx=SparseReceive(idx,x[idx].astype('<f4'),len(x));rows=evaluate_emission(m,b,arr,rx,0,8,'joint_uncoded','dev_synthetic',emission=e);k=(181,0,8,'joint_uncoded','dev_synthetic');store=FragmentStore(tmp_path,{'a':1},[k]);assert store.load(k) is None;store.save(k,rows);assert FragmentStore(tmp_path,{'a':1},[k]).aggregate()==rows
    p=store.path(k);d=json.loads(p.read_text());d['body']['rows'][0]['success']=0;p.write_text(json.dumps(d));with_error=False
    with pytest.raises(ValueError):store.load(k)
    with pytest.raises(ValueError):FragmentStore(tmp_path,{'a':2},[k])
