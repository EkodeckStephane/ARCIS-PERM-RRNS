import numpy as np,pytest
from detector_v1 import *
def test_content_invariant():
    a=np.random.default_rng(2).normal(size=(205,33));assert np.allclose(features(a,'content'),features(a[::-1],'content'));assert not np.allclose(features(a,'order_only'),features(a[np.random.default_rng(3).permutation(len(a))],'order_only'))
def test_controls():
    a=np.arange(205);u,p=controls(a,1000,'case');assert len(set(u))==205 and set(p)==set(a);assert np.array_equal(u,controls(a,1000,'case')[0])
def test_split_and_frozen():
    a=np.random.default_rng(3).normal(size=(500,33));seq=[(str(i),np.arange(i,i+205)) for i in range(10)];b=['dev'];v=['voc']
    with pytest.raises(ValueError):fit(a,seq,b,b)
    m=fit(a,seq,b,v);assert set(m['models'])==set(CONTRASTS)
    with pytest.raises(ValueError):evaluate(m,a,seq,b)
    res=evaluate(m,a,seq,v);assert all(0<=x['auc']<=1 and len(x['rows'])==20 for x in res.values())
