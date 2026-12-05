import numpy as np,pytest
from sparse_receive import SparseReceive
@pytest.fixture
def sample():return SparseReceive(np.array([1,3,5,8]),np.arange(256,dtype='<f4').reshape(4,64),10)
def test_exact_and_order(sample):
    np.testing.assert_array_equal(sample.select([8,1,3,1]),sample.values[[3,0,1,0]])
    sample.require_coverage([5,3,1,8]);assert len(sample.digest)==64
@pytest.mark.parametrize('indices',[[3,1],[1,1],[-1,2],[1,10]])
def test_invalid_index(indices):
    with pytest.raises(ValueError):SparseReceive(np.array(indices),np.zeros((2,64),dtype='<f4'),10)
@pytest.mark.parametrize('rows',[[2],[9],[1,2]])
def test_missing(sample,rows):
    with pytest.raises(KeyError):sample.select(rows)
def test_no_artificial_rows(sample):
    with pytest.raises(ValueError):sample.require_coverage([1,3,5,7])
    with pytest.raises(ValueError):sample.require_coverage([1,3,5,8,9])
def test_integrity(sample):
    x=sample.values.copy();x[0,0]+=1
    assert sample.digest!=SparseReceive(sample.indices,x,10).digest
    with pytest.raises(ValueError):sample.values[0,0]=0
