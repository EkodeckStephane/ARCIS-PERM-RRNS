from pathlib import Path
from types import SimpleNamespace
from dataclasses import dataclass
import numpy as np,pytest
from calibration_cache import Cache,identity,CAL
from bank_preparation import publish_snapshot

@dataclass
class Diagnostic:
    label:int

def test_bank_snapshot(tmp_path):
    n=8*116*5;ids=[str(i) for i in range(n)];c=Cache(tmp_path/'cache',identity(181,'a'*64,'b'*64,{'scope':'test'},{'source':'c'*64},n));rng=np.random.default_rng(1)
    x=rng.normal(size=(n,64)).astype('f4');visual=np.zeros((n,7),'f4');labels=np.repeat(np.arange(8),116*5)
    def projection(clean,cal,visual,**kw):
        assert np.array_equal(clean,x) and set(cal)==set(CAL[1:]);assert kw['random_seed']==20260828+181
        import pandas as pd
        return SimpleNamespace(labels=labels,direction=np.ones(64),codebook=SimpleNamespace(mean=np.zeros(64),boundaries=np.arange(7)),calibration_correct=np.ones((n,12),bool),stable=np.ones(n,bool),name='synthetic fixture'),pd.DataFrame({'test':[1]})
    def banks(lab,correct,**kw):
        assert np.array_equal(lab,labels)
        return {k:[tuple(range((k*116+j)*5,(k*116+j+1)*5)) for j in range(116)] for k in range(8)},tuple(Diagnostic(k) for k in range(8))
    p=tmp_path/'bank.zip'
    with pytest.raises(ValueError,match='incomplete'):publish_snapshot(p,c,ids,visual,projection,banks)
    c.fill(lambda h,a,b:x[a:b]);m=publish_snapshot(p,c,ids,visual,projection,banks)
    assert m['bank_check']['distinct_bank_covers']==n and not m['confirmatory_authorized']
    assert publish_snapshot(p,c,ids,visual,lambda *a,**kw:pytest.fail('recomputed'),banks)==m
    with pytest.raises(ValueError,match='identity'):publish_snapshot(p,c,ids,visual+1,projection,banks)
    raw=p.read_bytes();p.write_bytes(raw[:-20]);
    with pytest.raises(Exception):publish_snapshot(p,c,ids,visual,projection,banks)
