import numpy as np,pytest
from final_assets import TestCache

def test_resume(tmp_path):
    c=TestCache(tmp_path,{'scope':'synthetic'},33,chunk=16);calls=[]
    def fn(h,a,b):calls.append((a,b));return np.full((b-a,64),a,dtype='<f4')
    x,h=c.get('gaussian_8',fn);assert len(calls)==3
    y,k=c.get('gaussian_8',lambda *args:pytest.fail('recomputed'));assert np.array_equal(x,y) and h==k
    with pytest.raises(ValueError):c.get('clean',fn)
    p=next(tmp_path.glob('gaussian*'));raw=p.read_bytes();p.write_bytes(raw[:-1]+bytes([raw[-1]^1]));
    with pytest.raises(ValueError):c.get('gaussian_8',fn)
