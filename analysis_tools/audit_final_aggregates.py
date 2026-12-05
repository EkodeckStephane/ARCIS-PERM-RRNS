"""Read-only structural and numerical aggregate audit, not a replay of encoders or detectors."""
import json,csv,collections,math,statistics,hashlib
from pathlib import Path
import numpy as np
from audit_results import load_inputs,require,canon,sha,SEEDS,SIZES
D=Path(__file__).parent; receipt,plan,selection,cases,expected=load_inputs(D/'work');read=lambda n:json.loads((D/n).read_bytes());rows=read('ARCIS_ROWS.json');comp=read('COMPARISON_ROWS.json');det=read('STEGANALYSIS.json');summary=read('SUMMARY.json');status=read('STATUS.json')
require(status==dict(arcis_rows=16100,comparison_rows=840,detector_scope='artificial controls, descriptive',publication_authorized=False,release=sha((D/'work/FREEZE_RECEIPT.json').read_bytes()),status='RESULTS_READY_FOR_AUDIT'),'status')
# Independently verify all summary rows against raw aggregate rows.
g=collections.defaultdict(list)
for r in rows:g[tuple(r[k] for k in ('seed','payload_bytes','attack','variant'))].append(r)
seen=set()
for s in summary:
 k=tuple(s[k] for k in ('seed','payload_bytes','attack','variant'));require(k in g and k not in seen,'summary key');seen.add(k);rr=g[k];want=dict(trials=len(rr),exact=sum(r['success'] for r in rr),images=sum(r['images'] for r in rr),cover_bytes=sum(r['cover_bytes'] for r in rr),bits_delivered=sum(r['delivered_bits'] for r in rr),decode_seconds_median=statistics.median(r['seconds'] for r in rr));require(all(s[v]==x for v,x in want.items()),'summary mismatch')
require(seen==set(g),'summary incomplete'); expected_c={(i,size,h,mode) for i,size in enumerate(s for s in SIZES for _ in range(10)) for h in plan['conditions'] for mode in ('native','aead')}; seen=set();groups=collections.defaultdict(list)
for r in comp:
 k=tuple(r[x] for x in ('sequence','payload_bytes','attack','mode'));require(k in expected_c and k not in seen,'comparison key');seen.add(k);require(r['outcome'] in ('exact','decode_rejected','ambiguous','incorrect') or r['outcome']=='incorrect_plaintext','comparison outcome');require(r['success']==int(r['outcome']=='exact') and r['delivered_bits']==8*k[1]*r['success'],'comparison success');require(r['images']==k[1]+(17 if k[3]=='aead' else 1) and 0<=r['segments_correct']<=r['segments_total']==r['images'],'comparison counts');require(r['metadata_bytes'] is None and r['cover_bytes']>0 and 0<=r['repeat_covers']<r['images'],'comparison traffic');require(math.isfinite(r['seconds']) and r['seconds']>=0,'timing');require(r['authenticated'] is None if k[3]=='native' else bool(r['authenticated'])==bool(r['success']),'authentication');groups[k[2],k[3]].append(r)
require(seen==expected_c,'comparison grid');compar=[]
for (h,m),rr in sorted(groups.items()):compar.append(dict(attack=h,mode=m,trials=len(rr),exact=sum(r['success'] for r in rr),segments_correct=sum(r['segments_correct'] for r in rr),segments_total=sum(r['segments_total'] for r in rr),images=sum(r['images'] for r in rr),bits_per_image=sum(r['delivered_bits'] for r in rr)/sum(r['images'] for r in rr)))
# Reconstruct control selection identifiers using the frozen algorithm, not image features or detector scores.
aucrows=[];require(set(det)=={'8','32','64'},'size grid');require(receipt['detector_sha']==sha((D/'work/DETECTOR.json').read_bytes()),'detector hash')
for size,contrasts in det.items():
 p=int(size);require(set(contrasts)=={'content','content_order','order_only'},'contrasts')
 for contrast,value in contrasts.items():
  wanted={(s,i,p,label) for s in SEEDS for i in range(SIZES.index(p)*10,SIZES.index(p)*10+10) for label in (0,1)};seen=set();pos=[];neg=[]
  for r in value['rows']:
   case=r['case'];label=r['label'];key=tuple(case)+(label,);require(key in wanted and key not in seen,'detector grid');seen.add(key);tx=cases[tuple(case)+('rrns',)]['rows'];rng=np.random.default_rng(int(sha(canon(['observer-controls-v1',case]))[:16],16));u=rng.choice(7000,len(tx),replace=False);perm=rng.permutation(tx);expected_rows=tx if label else perm if contrast=='order_only' else u;require(r['rows_sha']==sha(canon(list(map(int,expected_rows)))),'observer cover commitment');require(math.isfinite(r['score']),'nonfinite score');(pos if label else neg).append(r['score'])
  require(seen==wanted and len(pos)==len(neg)==50,'observer counts');auc=sum((a>b)+0.5*(a==b) for a in pos for b in neg)/(len(pos)*len(neg));require(abs(auc-value['auc'])<1e-12,'AUC mismatch');aucrows.append(dict(size=p,contrast=contrast,positives=len(pos),negatives=len(neg),auc=auc))
for name,rs in [('comparison_condition',compar),('observer_auc',aucrows)]:
 with (D/(name+'.csv')).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
res=dict(status='AGGREGATE_CHECKS_PASS',summary_rows=len(summary),comparison_rows=len(comp),observer_scores=sum(100 for r in aucrows),observer_auc=aucrows,comparison_totals={m:dict(exact=sum(r['success'] for r in comp if r['mode']==m),n=sum(r['mode']==m for r in comp)) for m in ('native','aead')},sha256={f:sha((D/f).read_bytes()) for f in ['STATUS.json','SUMMARY.json','ARCIS_ROWS.json','COMPARISON_ROWS.json','STEGANALYSIS.json']},limits='Aggregate audit only. Observer controls and AUC reconstructed, not features or classifier scores. Comparison rows checked against expected structure; not independent moment extraction. Raw fragment and binary cache reconciliation pending.')
(D/'FINAL_AGGREGATES_AUDIT.json').write_text(json.dumps(res,indent=2)+'\n');print(json.dumps(res,indent=2))
