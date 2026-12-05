import numpy as np,pytest
from calibration_cache import Cache,identity,CAL

def contract(n=513):return identity(181,'a'*64,'b'*64,{'torch':'test'},{'model':'c'*64},n)
def compute(h,a,b):return np.full((b-a,64),a+CAL.index(h),dtype='<f4')
def test_interrupt_resume(tmp_path):
    c=Cache(tmp_path,contract());calls=[]
    def interrupted(h,a,b):
        calls.append(a)
        if a==256:raise RuntimeError('injected interruption')
        return compute(h,a,b)
    with pytest.raises(RuntimeError):c.fill(interrupted,('clean',))
    assert calls==[0,256]
    with pytest.raises(ValueError):c.assemble('clean')
    d=Cache(tmp_path,contract());assert d.fill(compute,('clean',))=={'created':2,'reused':1}
    np.testing.assert_array_equal(d.assemble('clean'),np.concatenate([compute('clean',a,b) for a,b in d.spans()]))
    assert len(d.audit()['complete'])==3
    assert d.fill(compute,('clean',))=={'created':0,'reused':3}
def test_corruption(tmp_path):
    c=Cache(tmp_path,contract(17));c.fill(compute,('clean',));p=c.path_for('clean',0,17);raw=p.read_bytes();p.write_bytes(raw[:-1]+bytes([raw[-1]^1]))
    with pytest.raises(ValueError):c.fill(compute,('clean',))
def test_identity(tmp_path):
    c=Cache(tmp_path,contract(17));c.fill(compute,('clean',))
    with pytest.raises(ValueError):Cache(tmp_path,contract(18))
def test_no_test_conditions(tmp_path):
    c=Cache(tmp_path,contract(17))
    with pytest.raises(ValueError):c.fill(compute,('gaussian_20',))
    with pytest.raises(ValueError):c.path_for('rotate_13',0,17)
def test_invalid_matrix_and_immutable(tmp_path):
    c=Cache(tmp_path,contract(17))
    for a in [np.zeros((17,64)),np.zeros((16,64),dtype='f4'),np.full((17,64),np.nan,dtype='f4')]:
        with pytest.raises(ValueError):c.save('clean',0,17,a)
    c.save('clean',0,17,compute('clean',0,17))
    with pytest.raises(FileExistsError):c.save('clean',0,17,compute('clean',0,17))
def test_unexpected_fragment(tmp_path):
    c=Cache(tmp_path,contract(17));(tmp_path/'unexpected').write_text('x')
    with pytest.raises(ValueError):c.audit()

def test_quarantine_abandoned_temps(tmp_path):
    from calibration_cache import quarantine_abandoned_temps
    c=Cache(tmp_path/'cache',contract(17));c.fill(compute,('clean',));p=c.path_for('clean',0,17);raw=p.read_bytes();temp=p.with_name(p.name+'.abcdefgh');temp.write_bytes(b'incomplete')
    assert len(quarantine_abandoned_temps(c))==1 and p.read_bytes()==raw and not temp.exists()
    assert len(c.audit()['complete'])==1
    (c.path/'unknown').write_bytes(b'unknown');assert quarantine_abandoned_temps(c)==[]
    with pytest.raises(ValueError):c.audit()
