import numpy as np,pytest
from steganalysis_contract import features,validate_split,fit_development,evaluate_frozen

def test_observer_features_and_order():
    rng=np.random.default_rng(2);x=rng.normal(size=(20,64));b=np.arange(1,21)*100
    f=features(x,b);assert f.shape==(7,) and np.isfinite(f).all()
    assert not np.array_equal(f,features(x[::-1].copy()[np.r_[1,0,2:20]],b))
    with pytest.raises(ValueError):features(x[:-1],b[:-1])

def test_frozen_evaluation_and_split():
    rng=np.random.default_rng(4);a=rng.normal(size=(40,7));y=np.repeat([0,1],20);a[y==1,0]+=4
    model=fit_development(a,y);saved=repr(model);b=rng.normal(size=(40,7));b[y==1,0]+=4
    r=evaluate_frozen(model,b,y);assert 0<=r['auc']<=1 and r['n']==40 and repr(model)==saved
    validate_split(['a','b'],['c'])
    with pytest.raises(ValueError):validate_split(['a','b'],['a'])
