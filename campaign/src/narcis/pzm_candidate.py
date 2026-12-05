"""Transparent PZM feature-extraction candidate from Guo & Ping eqs 4--10.
Not certified identical to authors' implementation. Declared choices:
128x128 bicubic RGB->Y (Pillow YCbCr luminance 0..255), absolute complex moment,
n-major/m-minor enumeration, no normalization beyond equation (7).
These choices require calibration and a fidelity check BEFORE confirmatory comparison.
"""
import math
from functools import lru_cache
import numpy as np
from PIL import Image

def moments_order(N=18,J=128):
    p=tuple((n,m) for n in range(1,N+1) for m in range(1,n+1) if m%4)
    if not 1<=J<=len(p):raise ValueError('insufficient PZM coefficients')
    return p[:J]

@lru_cache(maxsize=2)
def kernel(W=128,N=18,J=128):
    if W<8:raise ValueError('resolution')
    a=(2*np.arange(W,dtype=np.longdouble)+1-W)/W
    x,y=np.meshgrid(a,a);r=np.sqrt(x*x+y*y);inside=r<=1;r=r[inside];theta=np.arctan2(y[inside],x[inside])
    rows=[]
    for n,m in moments_order(N,J):
        coeff=np.zeros(n+1,np.longdouble)
        for k in range(n-m+1):
            num=(-1)**k*math.factorial(2*n+1-k)
            den=math.factorial(k)*math.factorial(n+m+1-k)*math.factorial(n-m-k)
            coeff[n-k]=np.longdouble(num)/np.longdouble(den)
        radial=np.polynomial.polynomial.polyval(r,coeff)
        rows.append(((n+1)/np.pi*(2/W)**2*radial*np.exp(-1j*m*theta)).astype(np.complex128))
    matrix=np.stack(rows);matrix.flags.writeable=False;inside.flags.writeable=False
    return inside,matrix

def extract(images,W=128,N=18,J=128,batch=32):
    mask,k=kernel(W,N,J);buf=[];rows=[]
    def flush():
        if buf:rows.append(np.abs(np.stack(buf)@k.T));buf.clear()
    for im in images:
        y=np.asarray(im.convert('RGB').resize((W,W),Image.Resampling.BICUBIC).convert('YCbCr').getchannel('Y'),dtype=float)
        buf.append(y[mask])
        if len(buf)==batch:flush()
    flush()
    if not rows:raise ValueError('no images')
    result=np.concatenate(rows)
    if not np.isfinite(result).all():raise ValueError('nonfinite PZM')
    return result
