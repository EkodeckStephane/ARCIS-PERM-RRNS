#!/usr/bin/env python3
"""Read-only independent P4 audit. Never launches encoder, trains, repairs or changes frozen outputs.
Usage: python audit_results.py --state <release directory> --inputs work --out <new report directory>
With --cases, audit a retrieved subset (not an estimate of performance). With --verify-cache,
check every present binary chunk and bind descriptor commitments to fragments.
"""
import argparse, collections, csv, hashlib, io, json, math, statistics
from pathlib import Path
SEEDS=(131,157,181,211,241)
SIZES=(8,32,64)
PRIMARY=('gaussian_8','blur_0.6','crop_04','rotate_2','jpeg_45')
VARIANTS=('hard_crop','hard_general','beam_crop','beam_general','dual_full','crt_no_correction')
RELEASE='4db855b87259cfb8deb02450887bd050781ad73a477b1554d6fa53b3e32d3d19'
CHECKPOINTS={131:'92ba26ed661126ef15f0a66abc79ebdd27f300005b17fd58599c1f9e5300b096',157:'32202e45e79c146ad90695276849a3cdb0351ba6ccfd94ccf3c376eba52aa0d8',181:'c9e8a82e606f2839bc3515549b7803ae15ead9c2324769409c35db02b419b4f5',211:'5648aabeeeb5e486000ed29daf7f8cca48655b93a6dc4b97cb5827c4fc96dea3',241:'e6c5a2d2712d5841c13a6c8d4216b14247f1a12d6166fe707f8e084e61471bde'}
def canon(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def digest(p):return sha(Path(p).read_bytes())
def require(x,msg):
    if not x:raise ValueError(msg)
def save(p,obj):p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def ishash(s):return isinstance(s,str) and len(s)==64 and all(c in '0123456789abcdef' for c in s)
def write_csv(path,rows):
    if rows:
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def load_inputs(inp):
    receipt=read(inp/'FREEZE_RECEIPT.json');require(digest(inp/'FREEZE_RECEIPT.json')==RELEASE,'release changed')
    for filename,key in [('FINAL_EMISSION_PLAN.json','emission_plan_sha'),('VOC_SELECTION.json','selection_sha'),('DETECTOR.json','detector_sha'),('FREEZE_PROTOCOL.md','specification_sha'),('SHA256_FINAL.json','source_manifest_sha')]:require(digest(inp/filename)==receipt[key],filename+' hash')
    plan=read(inp/'FINAL_EMISSION_PLAN.json'); selection=read(inp/'VOC_SELECTION.json')['selected'];require(len(selection)==7000,'selection size')
    require(len(plan['conditions'])==14 and plan['conditions'][0]=='clean','conditions')
    cases={}
    for c in plan['cases']:
        if c['status']!='ADMISSIBLE':continue
        k=tuple(c[x] for x in ('seed','sequence','payload_bytes','method'))
        require(k not in cases,'duplicate plan case');require(len(c['rows'])==len(set(c['rows'])) and all(0<=i<7000 for i in c['rows']),'cover reuse or invalid index');require(c['rows_sha']==sha(canon(c['rows'])),'plan rows sha')
        cases[k]=c
    require(len(cases)==400 and len(plan['cases'])==450,'plan grid')
    expected={k+(h,) for k in cases for h in plan['conditions']};require(len(expected)==5600,'expected size')
    return receipt,plan,selection,cases,expected

def check_caches(state,plan):
    import numpy as np
    result=[];commitments={}
    for seed in SEEDS:
        p=state/f'seed_{seed}'/'test_cache';identity=dict(identity=dict(release=RELEASE,seed=seed,checkpoint=CHECKPOINTS[seed]),n=7000,dim=64,chunk=256)
        if not p.exists():continue
        require((p/'CONTRACT.json').read_bytes()==canon(identity),f'cache contract {seed}')
        cache_digest=sha(canon(identity))
        for h in plan['conditions'][1:]:
            hashes=[];n=0
            for a in range(0,7000,256):
                b=min(a+256,7000);f=p/f'{h}-{a:06d}-{b:06d}.bin'
                if not f.exists():continue
                line,sep,raw=f.read_bytes().partition(b'\n');meta=json.loads(line)
                require(bool(sep) and meta==dict(cache=cache_digest,condition=h,start=a,end=b,sha256=sha(raw)),str(f)+' hash/identity')
                buf=io.BytesIO(raw);arr=np.load(buf,allow_pickle=False);require(not buf.read(1) and arr.shape==(b-a,64) and arr.dtype==np.dtype('<f4') and np.isfinite(arr).all(),str(f)+' matrix')
                hashes.append(meta['sha256']);n+=b-a
            complete=n==7000
            if complete:commitments[(seed,h)]=sha(canon(hashes))
            result.append(dict(seed=seed,attack=h,blocks=len(hashes),descriptors=n,complete=complete))
    return result,commitments

def audit(state,case_dir,inp,out,verify_cache=False):
    receipt,plan,selection,cases,expected=load_inputs(inp)
    contract=dict(release=RELEASE,scope='SCOPED_CONFIRMATORY',plan_sha=receipt['emission_plan_sha']);contract_sha=sha(canon(contract));cp=case_dir/'CONTRACT.json'
    contract_checked=cp.exists()
    if contract_checked:require(cp.read_bytes()==canon(dict(contract=contract,digest=contract_sha,expected_keys_sha=sha(canon(sorted(expected))))),'fragment-store contract')
    cache_rows=[];commitments={}
    if verify_cache:cache_rows,commitments=check_caches(state,plan)
    for s in SEEDS:commitments[(s,'clean')]=receipt['bank_verification'][str(s)]['clean_sha']
    seen=set();rows=[];manifest={};descriptors={};counts=collections.defaultdict(list)
    for p in sorted(case_dir.glob('*.json')):
        if p.name=='CONTRACT.json':continue
        raw=p.read_bytes();d=json.loads(raw);b=d['body'];k=tuple(b['key']);require(p.name==sha(canon(k))+'.json' and k in expected and k not in seen,'invalid filename or key '+p.name)
        require(d['sha256']==sha(canon(b)) and b['contract_sha']==contract_sha,'fragment hash/identity '+p.name)
        case=cases[k[:4]];v=VARIANTS if k[3]=='rrns' else (k[3],);rr=b['rows'];require(len(rr)==len(v) and {x['variant'] for x in rr}==set(v),'variant grid '+p.name)
        for r in rr:
            require(tuple(r[x] for x in ('seed','sequence','payload_bytes','method','attack'))==k,'row key')
            require(r['cipher_sha']==case['cipher_sha'] and r['cover_rows_sha']==case['rows_sha'],'emission mismatch')
            n=len(case['rows']);require(r['images']==n and r['cover_bytes']==sum(selection[i]['bytes'] for i in case['rows']),'traffic mismatch')
            require(r['metadata_bytes']==(30+32*n if k[3]=='rrns' else None),'metadata mismatch')
            require(r['outcome'] in ('exact','decode_rejected','ambiguous') and r['success']==int(r['outcome']=='exact') and r['delivered_bits']==8*k[2]*r['success'],'outcome mismatch')
            require(all(math.isfinite(r[x]) and r[x]>=0 for x in ('seconds','rank_seconds')),'timing invalid')
            h=(k[0],k[4]);require(ishash(r['descriptor_sha']),'invalid descriptor sha')
            require(descriptors.setdefault(h,r['descriptor_sha'])==r['descriptor_sha'],'descriptor commitments disagree')
            if verify_cache:require(h in commitments,'missing descriptor-cache evidence for recorded case')
            if h in commitments:require(commitments[h]==r['descriptor_sha'],'descriptor/cache commitment mismatch')
            rows.append(r);counts[(k[0],k[2],k[4],r['variant'])].append(r)
        seen.add(k);manifest[p.name]=sha(raw)
    missing=expected-seen;strata=[]
    for seed in SEEDS:
        for size in SIZES:
            for h in plan['conditions']:
                for variant in (*VARIANTS,'joint_uncoded','class_uncoded'):
                    if variant=='class_uncoded' and size==64:continue
                    rr=counts[(seed,size,h,variant)];n=len(rr);e=sum(r['success'] for r in rr);require(n<=10,'stratum too large')
                    threshold=(10 if h=='clean' else 9 if h in PRIMARY else None) if variant=='dual_full' else None
                    verdict='NOT_APPLICABLE' if threshold is None else 'FAIL_BOUND' if e+10-n<threshold else 'PASS_BOUND' if e>=threshold else 'UNRESOLVED'
                    strata.append(dict(seed=seed,payload_bytes=size,attack=h,variant=variant,observed=n,exact=e,missing=10-n,finite_grid_min=e/10,finite_grid_max=(e+10-n)/10,criterion=threshold,verdict=verdict,delivered_bits=sum(r['delivered_bits'] for r in rr),cover_bytes=sum(r['cover_bytes'] for r in rr),images=sum(r['images'] for r in rr),decode_seconds_median=statistics.median([r['seconds'] for r in rr]) if rr else None))
    primary=[s for s in strata if s['criterion'] is not None];require(len(primary)==90,'primary strata count')
    def paired():
        result=[]
        for seed in SEEDS:
            for size in SIZES:
                for h in plan['conditions']:
                    base={r['sequence']:r['success'] for r in counts[(seed,size,h,'dual_full')]}
                    for v in ('hard_crop','hard_general','beam_crop','beam_general','crt_no_correction','joint_uncoded','class_uncoded'):
                        if v=='class_uncoded' and size==64:continue
                        other={r['sequence']:r['success'] for r in counts[(seed,size,h,v)]};common=base.keys()&other.keys();wins=sum(base[i]>other[i] for i in common);losses=sum(base[i]<other[i] for i in common)
                        result.append(dict(seed=seed,payload_bytes=size,attack=h,comparator=v,matched=len(common),full_only=wins,comparator_only=losses,both_exact=sum(base[i]==other[i]==1 for i in common),both_rejected=sum(base[i]==other[i]==0 for i in common),traffic_comparison='same' if v in VARIANTS else 'different'))
        return result
    # Final aggregate comparison if already published; missing never converted to failure.
    aggregate=state/'ARCIS_ROWS.json';aggregate_match=None
    if aggregate.exists() and not missing:
        a=read(aggregate);aggregate_match=sorted(map(canon,a))==sorted(map(canon,rows));require(aggregate_match,'aggregate mismatch')
    comparison=state/'COMPARISON_ROWS.json';comparison_result=None
    if comparison.exists():
        cr=read(comparison);expected_c={(i,size,h,mode) for i,size in enumerate(s for s in SIZES for _ in range(10)) for h in plan['conditions'] for mode in ('native','aead')};got=set();groups=collections.defaultdict(list)
        for r in cr:
            k=tuple(r[x] for x in ('sequence','payload_bytes','attack','mode'));require(k in expected_c and k not in got,'comparison key');got.add(k)
            require(r['success']==int(r['outcome']=='exact') and r['outcome']!='authenticated_mismatch','comparison outcome')
            require(r['images']==k[1]+(17 if k[3]=='aead' else 1) and 0<=r['segments_correct']<=r['segments_total']==r['images'],'comparison counts')
            groups[(k[1],k[2],k[3])].append(r)
        require(got==expected_c,'comparison grid')
        comparison_result=[dict(size=k[0],attack=k[1],mode=k[2],trials=len(rr),exact=sum(x['success'] for x in rr),segments_correct=sum(x['segments_correct'] for x in rr),segments_total=sum(x['segments_total'] for x in rr)) for k,rr in sorted(groups.items())]
    det=state/'STEGANALYSIS.json';det_result=None
    if det.exists():
        ds=read(det);require(set(ds)=={'8','32','64'},'detector size grid');det_result=[]
        for size,contrasts in ds.items():
            require(set(contrasts)=={'content','content_order','order_only'},'detector contrasts')
            for contrast,value in contrasts.items():
                rr=value['rows'];pos=[r['score'] for r in rr if r['label']==1];neg=[r['score'] for r in rr if r['label']==0];require(len(rr)==100 and len(pos)==len(neg)==50 and all(math.isfinite(x) for x in pos+neg),'detector rows')
                wanted={(seed,i,int(size),label) for seed in SEEDS for i in range(SIZES.index(int(size))*10,SIZES.index(int(size))*10+10) for label in (0,1)}
                require({tuple(r['case'])+(r['label'],) for r in rr}==wanted,'detector case grid')
                auc=sum((p>n)+0.5*(p==n) for p in pos for n in neg)/(len(pos)*len(neg));require(abs(auc-value['auc'])<1e-12,'detector AUC mismatch')
                det_result.append(dict(size=int(size),contrast=contrast,positive=50,negative=50,auc=auc))
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/'strata.csv',strata);write_csv(out/'paired_ablation.csv',paired());write_csv(out/'cache_audit.csv',cache_rows)
    if comparison_result is not None:write_csv(out/'comparison.csv',comparison_result)
    if det_result is not None:write_csv(out/'detector.csv',det_result)
    save(out/'missing_keys.json',[list(k) for k in sorted(missing)]);save(out/'fragment_sha256.json',manifest)
    summary=dict(release=RELEASE,scope='full_grid' if not missing else 'partial_observation',expected_fragments=len(expected),verified_fragments=len(seen),missing_from_observed=len(missing),rows=len(rows),expected_rows=16100,exact_observed=sum(x['success'] for x in rows),store_contract_checked=contract_checked,cache_bytes_checked=verify_cache,cache_descriptors_verified=sum(r['descriptors'] for r in cache_rows),primary_strata_verdict=dict(collections.Counter(s['verdict'] for s in primary)),primary_strata_complete=sum(s['observed']==10 for s in primary),aggregate_match=aggregate_match,comparison_verified_rows=840 if comparison_result is not None else None,detector_auc_recomputed=det_result,publication_authorized=False,limitations=['Hashes establish recorded integrity, not independent replay of inference.','A missing key is absent from the audited input, not necessarily absent from Drive.','Finite-grid bounds are not confidence intervals; banks share the corpus.','Comparison and detector checks are structural, not independent reconstruction of features.'])
    save(out/'AUDIT.json',summary);return summary

def main():
    p=argparse.ArgumentParser();p.add_argument('--state',type=Path,required=True);p.add_argument('--inputs',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--cases',type=Path);p.add_argument('--verify-cache',action='store_true');a=p.parse_args();print(json.dumps(audit(a.state,a.cases or a.state/'cases',a.inputs,a.out,a.verify_cache),indent=2))
if __name__=='__main__':main()
