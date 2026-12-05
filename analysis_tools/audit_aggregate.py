"""Validate the aggregate against the frozen workload, not against unseen raw fragments."""
import sys,json,hashlib,collections,math,csv
from pathlib import Path
from statistics import median
ROOT=Path(__file__).parent
sys.path.insert(0,str(ROOT))
from audit_results import load_inputs,canon,sha,require,VARIANTS,PRIMARY,SEEDS,SIZES,ishash
receipt,plan,selection,cases,expected=load_inputs(ROOT/'work')
p=ROOT/'ARCIS_ROWS.json'; rows=json.loads(p.read_bytes()); seen=set(); descriptors={}; strata=collections.defaultdict(list); group=collections.defaultdict(list)
for r in rows:
 k=tuple(r[x] for x in ('seed','sequence','payload_bytes','method','attack')); v=r['variant']; require(k in expected,'unknown key'); require(v in (VARIANTS if k[3]=='rrns' else (k[3],)),'variant'); require((k,v) not in seen,'duplicate');seen.add((k,v));c=cases[k[:4]];n=len(c['rows']);require(r['cipher_sha']==c['cipher_sha'] and r['cover_rows_sha']==c['rows_sha'],'emission mismatch');require(r['images']==n and r['cover_bytes']==sum(selection[i]['bytes'] for i in c['rows']),'traffic mismatch');require(r['metadata_bytes']==(30+32*n if k[3]=='rrns' else None),'metadata');require(r['outcome'] in ('exact','decode_rejected','ambiguous') and r['success']==int(r['outcome']=='exact') and r['delivered_bits']==8*k[2]*r['success'],'outcome');require(all(math.isfinite(r[x]) and r[x]>=0 for x in ('seconds','rank_seconds')),'timing');h=(k[0],k[4]);require(ishash(r['descriptor_sha']) and descriptors.setdefault(h,r['descriptor_sha'])==r['descriptor_sha'],'descriptor');strata[k[0],k[2],k[4],v].append(r);group[k[4],v].append(r)
want={(k,v) for k in expected for v in (VARIANTS if k[3]=='rrns' else (k[3],))};require(seen==want,'incomplete grid');require(all(descriptors[s,'clean']==receipt['bank_verification'][str(s)]['clean_sha'] for s in SEEDS),'clean mismatch')
primary=[]
for (s,p,h,v),rs in sorted(strata.items()):
 require(len(rs)==10,'stratum size');
 if v=='dual_full' and h in ('clean',*PRIMARY):primary.append({'seed':s,'size':p,'attack':h,'exact':sum(r['success'] for r in rs),'criterion':10 if h=='clean' else 9,'pass':sum(r['success'] for r in rs)>=(10 if h=='clean' else 9)})
summary=[]
for (h,v),rs in sorted(group.items()):
 summary.append(dict(attack=h,variant=v,n=len(rs),exact=sum(r['success'] for r in rs),images=sum(r['images'] for r in rs),bits_per_image=sum(r['delivered_bits'] for r in rs)/sum(r['images'] for r in rs)))
for name,table in [('primary_strata',primary),('condition_variant',summary)]:
 with (ROOT/(name+'.csv')).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
res=dict(rows=len(rows),configurations=len(expected),aggregate_sha256=sha((ROOT/'ARCIS_ROWS.json').read_bytes()),primary_strata=len(primary),primary_pass=sum(r['pass'] for r in primary),primary_fail=[r for r in primary if not r['pass']],critical_outcomes=0,full_exact=sum(r['success'] for r in rows if r['variant']=='dual_full'),full_n=sum(r['variant']=='dual_full' for r in rows),full_by_condition=[r for r in summary if r['variant']=='dual_full'],limitations='Aggregate structure and frozen plan checked; not independent raw fragment or cache verification; no comparator or observer evidence in this file.')
(ROOT/'AGGREGATE_AUDIT.json').write_text(json.dumps(res,indent=2)+'\n');print(json.dumps(res,indent=2))
