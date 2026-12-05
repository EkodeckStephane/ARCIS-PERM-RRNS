"""Public observer features; no decoder, keys or confidential bank labels as features."""
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from narcis.confirmatory_runner import sha,canon

CONTRASTS=('content','content_order','order_only')
def public_image_features(path):
    with Image.open(path) as im:
        x=np.asarray(im.convert('RGB').resize((64,64),Image.Resampling.BICUBIC),dtype=float)/255
    hist=np.concatenate([np.histogram(x[:,:,i],bins=8,range=(0,1))[0]/4096 for i in range(3)])
    return np.r_[np.log(path.stat().st_size),x.mean(axis=(0,1)),x.std(axis=(0,1)),np.abs(np.diff(x,axis=0)).mean(),np.abs(np.diff(x,axis=1)).mean(),hist]

def features(a,contrast):
    a=np.asarray(a,float)
    if a.ndim!=2 or a.shape[1]!=33 or len(a)<10 or len(a)%5 or not np.isfinite(a).all():raise ValueError('observer shape')
    content=np.r_[a.mean(0),a.std(0)]
    dist=np.abs(np.diff(a,axis=0));boundary=(np.arange(1,len(a))%5==0)
    order=np.r_[dist.mean(0),dist.std(0),dist[~boundary].mean(0),dist[boundary].mean(0)]
    if contrast=='content':return content
    if contrast=='content_order':return np.r_[content,order]
    if contrast=='order_only':return order
    raise ValueError('contrast')

def controls(rows,n,case):
    rows=np.asarray(rows,dtype=int)
    if len(set(rows.tolist()))!=len(rows) or np.any(rows<0) or np.any(rows>=n):raise ValueError('sequence')
    rng=np.random.default_rng(int(sha(canon(['observer-controls-v1',case]))[:16],16))
    uniform=rng.choice(n,len(rows),replace=False);permuted=rng.permutation(rows)
    return uniform,permuted

def design(observable,sequences,contrast):
    x=[];y=[];records=[]
    for case,rows in sequences:
        uniform,permuted=controls(rows,len(observable),case)
        neg=permuted if contrast=='order_only' else uniform
        for label,seq in ((1,rows),(0,neg)):
            x.append(features(observable[np.asarray(seq)],contrast));y.append(label);records.append(dict(case=case,label=label,rows_sha=sha(canon(list(map(int,seq))))))
    return np.asarray(x),np.asarray(y),records

def fit(observable,sequences,train_hashes,test_hashes):
    if not train_hashes or not test_hashes or set(train_hashes)&set(test_hashes):raise ValueError('development/external overlap')
    models={}
    for contrast in CONTRASTS:
        x,y,records=design(observable,sequences,contrast);sc=StandardScaler().fit(x);model=LogisticRegression(C=1.,max_iter=2000,random_state=20261204).fit(sc.transform(x),y)
        models[contrast]=dict(mean=sc.mean_.tolist(),scale=sc.scale_.tolist(),coef=model.coef_[0].tolist(),intercept=float(model.intercept_[0]),training_records=records,feature_count=x.shape[1])
    return dict(schema='ARCIS-OBSERVER-1',train_hashes_sha=sha(canon(sorted(train_hashes))),test_hashes_sha=sha(canon(sorted(test_hashes))),models=models,scope='synthetic uniform comparator; descriptive; no human traffic claims')

def evaluate(model,observable,sequences,test_hashes):
    if model['test_hashes_sha']!=sha(canon(sorted(test_hashes))):raise ValueError('external split mismatch')
    results={}
    for contrast in CONTRASTS:
        m=model['models'][contrast];x,y,records=design(observable,sequences,contrast)
        if x.shape[1]!=m['feature_count']:raise ValueError('feature dimension')
        scores=((x-np.asarray(m['mean']))/np.asarray(m['scale']))@np.asarray(m['coef'])+m['intercept']
        results[contrast]=dict(auc=float(roc_auc_score(y,scores)),rows=[dict(q,score=float(v)) for q,v in zip(records,scores,strict=True)])
    return results
