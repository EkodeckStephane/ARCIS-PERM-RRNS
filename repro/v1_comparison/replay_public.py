"""Replay the published ARCIS V1 comparison from archived trial outcomes.
This is an aggregate replay, not fresh extraction or decoding of VOC images.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--out', type=Path, required=True)
p.add_argument('--rs', type=Path, default=HERE.parent / 'v1_extensions/expected/equal_images/04_equal_images_by_condition.csv')
a = p.parse_args()
T = HERE / 'tables'
a.out.mkdir(parents=True, exist_ok=False)
d = pd.read_csv(T / 'harmonized_complete.csv')
keys = ['sequence', 'payload_bytes', 'attack']
assert len(d) == 8820 and d.configuration.nunique() == 17
assert set(d.scope) == {'complete'} and d.attack.nunique() == 14
assert (d.delivered_bits == 8*d.payload_bytes*d.success).all()
assert (d.success <= d.admissible).all()
assert not d.duplicated(['configuration','seed',*keys]).any()
assert d.groupby('configuration').size().to_dict()['ARCIS'] == 2100
assert all(len(g) == (2100 if k == 'ARCIS' else 420) for k,g in d.groupby('configuration'))

def summary(g):
    n=len(g); tx=g.admissible.sum(); im=g.images.sum(); b=g.cover_bytes.sum(); u=g.delivered_bits.sum(); s=g.success.sum()
    meta=g.loc[g.admissible==1,'metadata_bytes']; known=bool(tx and meta.notna().all())
    return pd.Series(dict(trials=n,admissible=int(tx),exact=int(s),representability=tx/n,exact_rate=s/n,conditional_exact=s/tx if tx else np.nan,images=int(im),cover_bytes=int(b),known_metadata_bytes=float(meta.sum()) if known else np.nan,delivered_bits=int(u),useful_bits_per_image=u/im if im else np.nan,useful_bits_per_MiB_cover=u*1048576/b if b else np.nan,useful_bits_per_MiB_cover_plus_known_meta=u*1048576/(b+meta.sum()) if known and b else np.nan,images_per_success=im/s if s else np.nan,cover_MiB_per_success=b/1048576/s if s else np.nan,mean_images_per_admissible=im/tx if tx else np.nan,segment_accuracy=g.segments_correct.sum()/g.segments_total.sum() if g.segments_total.sum()>0 else np.nan))

def check(name, df):
    expected = pd.read_csv(T/name)
    pd.testing.assert_frame_equal(df.reset_index(drop=True), expected, check_dtype=False, check_names=False, rtol=1e-10, atol=1e-12)
    df.to_csv(a.out/name,index=False)
    print('PASS',name,len(df))

total = d.groupby('configuration',sort=False).apply(summary,include_groups=False).reset_index()
check('overall.csv',total)
check('by_length.csv',d.groupby(['configuration','payload_bytes'],sort=False).apply(summary,include_groups=False).reset_index())
d.groupby(['configuration','attack'],sort=False).apply(summary,include_groups=False).reset_index().to_csv(a.out/'by_condition_complete.csv',index=False)
d[d.attack=='clean'].groupby('configuration',sort=False).apply(summary,include_groups=False).reset_index().to_csv(a.out/'clean_all_complete.csv',index=False)
rows=[]
for name,g in d.groupby('configuration',sort=False):
    for unit,caps,metric in [('images',[8,16,32,64,128,256,384,512,640,1024],'images'),('MiB_cover',[1,2,4,8,16,24,32,48,64,80],'cover_bytes')]:
        for cap in caps:
            ok=g.admissible.eq(1)&g[metric].le(cap*(1048576 if unit=='MiB_cover' else 1)); s=g.success.eq(1)&ok
            rows.append(dict(configuration=name,unit=unit,cap=cap,planned=len(g),within_cap=int(ok.sum()),exact_within_cap=int(s.sum()),exact_rate=s.mean(),admissible_within_cap=ok.mean()))
check('budget_caps.csv',pd.DataFrame(rows))
mat=d.groupby(['configuration',*keys]).success.mean().unstack('configuration')
assert mat.shape==(420,17) and not mat.isna().any().any()
check('matched_420_cells.csv',mat.reset_index())
msg=mat.groupby(['sequence','payload_bytes']).mean(); rng=np.random.default_rng(20261207)
ix=np.concatenate([rng.integers(j,j+10,(20000,10)) for j in (0,10,20)],axis=1)
v=msg.to_numpy(); boots=v[ix].mean(axis=1); arc=list(msg.columns).index('ARCIS'); stats=[]
for i,n in enumerate(msg.columns):
    delta=v[:,arc]-v[:,i]; b=boots[:,arc]-boots[:,i]
    stats.append(dict(configuration=n,mean=v[:,i].mean(),ci_low=np.quantile(boots[:,i],.025),ci_high=np.quantile(boots[:,i],.975),ARCIS_minus_candidate=delta.mean(),difference_ci_low=np.quantile(b,.025),difference_ci_high=np.quantile(b,.975),message_clusters=30,bootstrap_replicates=20000,interpretation='exploratory conditional on fixed corpus, conditions and encoder seeds'))
check('cluster_bootstrap.csv',pd.DataFrame(stats))
valid=total[total.useful_bits_per_image.notna()].copy();valid['mode']=np.where(valid.configuration.str.endswith('native'),'native','aead')
valid['pareto_within_mode']=[not ((valid['mode']==r['mode'])&(valid.exact_rate>=r.exact_rate)&(valid.useful_bits_per_image>=r.useful_bits_per_image)&((valid.exact_rate>r.exact_rate)|(valid.useful_bits_per_image>r.useful_bits_per_image))).any() for _,r in valid.iterrows()]
check('pareto.csv',valid)
rs=pd.read_csv(a.rs)
assert len(rs)==42
arc=d[d.configuration=='ARCIS'].groupby(['payload_bytes','attack']).agg(exact=('success','mean'),images=('images','mean'),cover=('cover_bytes','mean')).reset_index()
j=rs.merge(arc,on=['payload_bytes','attack']); assert len(j)==42
np.testing.assert_allclose(j.arcis_recovery,j.exact); np.testing.assert_allclose(j.image_count,j.images); np.testing.assert_allclose(j.arcis_mean_cover_bytes,j.cover)
assert (int(rs.workloads.sum()),int(round((rs.workloads*rs.guo_rs_recovery).sum())),int((rs.workloads*rs.image_count).sum()),int(round((rs.workloads*rs.guo_rs_recovery*rs.payload_bytes*8).sum())))==(420,270,156800,74880)
print('PASS RS: 420 observations, 270 exact, 156800 images, 74880 delivered bits')
print('PASS: 8820 complete archived observations, 17 configurations, 420 matched cells, 42 matched RS strata')
