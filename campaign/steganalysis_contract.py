"""Defensive detector evaluation contract. No detector fitting on external evaluation data.
Natural comparator is an artificial uniform sample, NOT observed human traffic.
Use only observer-visible descriptors and sizes; no secret keys, class truth, payload,
receiver labels or bank ordering. No operational concealment claim follows from AUC.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES=('size_log_mean','size_log_std','size_log_jump_mean','adjacent_cos_mean','adjacent_cos_std','within5_cos_mean','boundary5_cos_mean')
def features(embeddings,sizes):
    a=np.asarray(embeddings,dtype=float);b=np.asarray(sizes,dtype=float)
    if a.ndim!=2 or len(a)<10 or len(a)%5 or b.shape!=(len(a),) or np.any(b<=0) or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('invalid observer input')
    norms=np.linalg.norm(a,axis=1)
    if np.any(norms<=1e-12):raise ValueError('zero descriptor')
    a=a/norms[:,None];z=np.log(b);adj=(a[:-1]*a[1:]).sum(axis=1);bound=(np.arange(1,len(a))%5==0)
    return np.array([z.mean(),z.std(),np.abs(np.diff(z)).mean(),adj.mean(),adj.std(),adj[~bound].mean(),adj[bound].mean()])

def validate_split(train_ids,test_ids):
    # identifiers here must be stable cross-corpus image hashes, not local names.
    if not train_ids or not test_ids or set(train_ids)&set(test_ids):raise ValueError('image split overlap or empty split')

def fit_development(x,y):
    x=np.asarray(x,float);y=np.asarray(y)
    if x.ndim!=2 or x.shape[1]!=len(FEATURES) or len(y)!=len(x) or set(y)!= {0,1} or not np.isfinite(x).all():raise ValueError('invalid training data')
    model=make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=1000,random_state=20261203))
    model.fit(x,y)
    # Store numeric inference state only, no pickle. Training provenance external to this function.
    scale,lr=model.steps[0][1],model.steps[1][1]
    return dict(features=list(FEATURES),mean=scale.mean_.tolist(),scale=scale.scale_.tolist(),coef=lr.coef_[0].tolist(),intercept=float(lr.intercept_[0]))

def evaluate_frozen(model,x,y):
    x=np.asarray(x,float);y=np.asarray(y)
    if model['features']!=list(FEATURES) or x.ndim!=2 or x.shape[1]!=len(FEATURES) or len(x)!=len(y) or set(y)!={0,1} or not np.isfinite(x).all():raise ValueError('invalid held-out evaluation')
    s=((x-np.asarray(model['mean']))/np.asarray(model['scale']))@np.asarray(model['coef'])+model['intercept']
    return dict(auc=float(roc_auc_score(y,s)),n=len(y),positives=int(y.sum()),negatives=int((y==0).sum()),scores=s.tolist(),scope='descriptive finite workload, no independent-trial inference')
