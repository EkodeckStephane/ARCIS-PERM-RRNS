"""Strict sparse descriptor table; absent rows cannot be interpreted as zero.
Candidate preparation only, no confirmatory runner authorization.
"""
import hashlib,json
import numpy as np
from dataclasses import dataclass

@dataclass(frozen=True)
class SparseReceive:
    indices: np.ndarray
    values: np.ndarray
    universe: int
    def __post_init__(self):
        indices=np.asarray(self.indices);values=np.asarray(self.values)
        if type(self.universe) is not int or self.universe<1 or indices.ndim!=1 or indices.dtype.kind not in 'iu' or not len(indices):raise ValueError('invalid row indices')
        if np.any(indices<0) or np.any(indices>=self.universe) or np.any(indices[1:]<=indices[:-1]):raise ValueError('rows must be canonical and unique')
        if values.shape!=(len(indices),64) or values.dtype!=np.dtype('<f4') or not np.isfinite(values).all():raise ValueError('invalid sparse descriptors')
        idx=np.array(indices,dtype='<i8',copy=True);v=np.array(values,dtype='<f4',copy=True,order='C');idx.flags.writeable=False;v.flags.writeable=False
        object.__setattr__(self,'indices',idx);object.__setattr__(self,'values',v)
    def require_coverage(self,expected):
        if set(self.indices.tolist())!=set(expected):raise ValueError('sparse coverage mismatch')
    def select(self,rows):
        rows=np.asarray(rows)
        if rows.dtype.kind not in 'iu' or np.any(rows<0) or np.any(rows>=self.universe):raise ValueError('invalid requested row')
        pos=np.searchsorted(self.indices,rows)
        if np.any(pos>=len(self.indices)) or np.any(self.indices[pos]!=rows):raise KeyError('requested descriptor missing')
        return self.values[pos]
    @property
    def digest(self):
        h=hashlib.sha256();h.update(json.dumps({'schema':'ARCIS-SPARSE-RECEIVE-1','universe':self.universe,'shape':list(self.values.shape)},sort_keys=True,separators=(',',':')).encode());h.update(self.indices.tobytes());h.update(self.values.tobytes());return h.hexdigest()
