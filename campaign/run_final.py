"""Confirmatory execution entry point. Requires separate reviewed receipt authorization.
Not executed during preparation. Never trains or recalibrates from VOC results.
"""
import argparse,io,json,hashlib,time,zipfile
from pathlib import Path
import numpy as np
from PIL import Image
from prepare_final import read,save,profile,model,load_clean,validate_inputs
from prepare_banks import CHECKPOINTS,SELECTION
from encoder_provider import verify_paths
from final_runner import *
from final_assets import TestCache,model_provider
from audit.channel_candidate import transform
from detector_v1 import public_image_features,evaluate as evaluate_detector
from audit import comparison_adapter as comp
from narcis import pzm_candidate as pzm,guo_ping_component as guo


def validate_release(pkg,receipt_dir,authorization):
    receipt=read(receipt_dir/'FREEZE_RECEIPT.json');auth=read(authorization)
    if receipt['status']!='READY_FOR_INDEPENDENT_GATE_REVIEW' or receipt['confirmatory_authorized'] is not False:raise ValueError('invalid receipt')
    expected=dict(schema='ARCIS-P4-RELEASE-1',receipt_sha=r.file_sha(receipt_dir/'FREEZE_RECEIPT.json'),decision='GO_SCOPED_CONFIRMATORY')
    if auth!=expected:raise ValueError('missing/mismatched explicit release')
    for p,key in [(receipt_dir/'EMISSION_PLAN.json','emission_plan_sha'),(receipt_dir/'DETECTOR.json','detector_sha'),(pkg/'FREEZE_PROTOCOL.md','specification_sha'),(pkg/'SHA256_FINAL.json','source_manifest_sha')]:
        if r.file_sha(p)!=receipt[key]:raise ValueError('release asset altered')
    manifest=read(pkg/'SHA256_FINAL.json')
    if any(r.file_sha(pkg/k)!=v for k,v in manifest.items()):raise ValueError('source bundle altered')
    if read(receipt_dir/'EMISSION_PLAN.json')!=read(pkg/'FINAL_EMISSION_PLAN.json'):raise ValueError('plan changed')
    return receipt,expected['receipt_sha']


def load_cid(path,expected_sha):
    if r.file_sha(path)!=expected_sha:raise ValueError('CID archive hash')
    with zipfile.ZipFile(path) as z:
        if z.testzip() is not None:raise ValueError('CID CRC')
        data=z.read('arrays.npz');meta=json.loads(z.read('CID.json'))
        if r.sha(data)!=meta['sha256']:raise ValueError('CID data hash')
        with np.load(io.BytesIO(data),allow_pickle=False) as a:
            f=a['features'];cid=guo.CID(int(a['L']),tuple(map(int,a['representatives'])),a['centroids'],float(a['delta']))
    if f.shape!=(7000,128) or cid.L!=8 or len(set(cid.representatives))!=256 or not np.array_equal(guo.decode_labels(f[list(cid.representatives)],cid),np.arange(256)):raise ValueError('CID identity')
    return f,cid


def comparison_rows(cid,clean,paths,selection,root,release):
    # One common 30-message workload, no duplicated native trials across encoder seeds.
    reps=list(cid.representatives);key=hashlib.sha256(b'ARCIS-public-comparison-AEAD-1').digest();sizes=np.array([q['bytes'] for q in selection]);rows=[]
    cache=TestCache(root/'pzm_test',dict(release=release,method='guo_candidate',representatives=reps),256,128)
    def compute(h,a,b):
        def images():
            for i in reps[a:b]:
                with Image.open(paths[i]) as im:yield transform(im,h,selection[i]['sha256'])
        return pzm.extract(images())
    lookup={v:i for i,v in enumerate(reps)}
    for h in ATTACKS:
        if h=='clean':f=clean[reps];digest=r.array_sha(f)
        else:f,digest=cache.get(h,compute)
        for seq,size in r.workload():
            payload=r.payload_for(seq,size)
            for mode in ('native','aead'):
                tx,truth=comp.encode(payload,cid,mode=mode,key=key,sequence=seq);t=time.perf_counter();res=comp.evaluate(f[[lookup[i] for i in tx]],cid,payload,truth,mode=mode,key=key,sequence=seq)
                rows.append(dict(method='guo_ping_independent_candidate',sequence=seq,payload_bytes=size,attack=h,descriptor_sha=digest,cover_bytes=int(sizes[list(tx)].sum()),metadata_bytes=None,repeat_covers=len(tx)-len(set(tx)),seconds=time.perf_counter()-t,**res))
    if len(rows)!=840:raise ValueError('comparison grid')
    return rows


def main():
    p=argparse.ArgumentParser();p.add_argument('--pkg',type=Path,required=True);p.add_argument('--state',type=Path,required=True);p.add_argument('--voc',type=Path,required=True);p.add_argument('--receipt',type=Path,required=True);p.add_argument('--authorization',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    receipt,release=validate_release(a.pkg,a.receipt,a.authorization);prof=profile();report=read(a.pkg/'audit/raw/BANK_PREPARATION_STATUS.json');selection=read(a.pkg/'VOC_SELECTION.json')['selected'];paths=verify_paths(a.voc,selection);ids=[q['id'] for q in selection];hashes=[q['sha256'] for q in selection]
    if prof!=receipt['profile'] or prof!=report['profile'] or a.state.name!=report['preparation_id']:raise ValueError('profile/state mismatch')
    if validate_inputs(a.pkg,a.state,report,paths,selection,prof)!=receipt['bank_verification']:raise ValueError('bank evidence changed')
    plan=read(a.receipt/'EMISSION_PLAN.json');out=a.output/release;out.mkdir(parents=True,exist_ok=True)
    cases=[x for x in plan['cases'] if x['status']=='ADMISSIBLE'];expected={(x['seed'],x['sequence'],x['payload_bytes'],x['method'],h) for x in cases for h in ATTACKS};store=FragmentStore(out/'cases',dict(release=release,scope='SCOPED_CONFIRMATORY',plan_sha=receipt['emission_plan_sha']),expected)
    sizes=np.array([q['bytes'] for q in selection]);n=len(ids)
    for seed in r.SEEDS:
        rec=report['stages'][f'seed_{seed}']['result'];m,b,arr=load_bank(a.state/f'seed_{seed}'/'BANK.zip',rec,ids);ck=a.pkg/f'checkpoints/encoder_seed_{seed}.pt';net=model(ck);compute=model_provider(net,paths,hashes)
        cache=TestCache(out/f'seed_{seed}'/'test_cache',dict(release=release,seed=seed,checkpoint=CHECKPOINTS[seed]),n)
        emissions=[]
        for case in (x for x in cases if x['seed']==seed):
            seq,size,method=case['sequence'],case['payload_bytes'],case['method'];e=emit(m,b,seq,size,method)
            if e is None or list(e['rows'])!=case['rows'] or r.sha(e['protected'])!=case['cipher_sha']:raise ValueError('emission mismatch')
            emissions.append((seq,size,method,e))
        for h in ATTACKS:
            todo=[(seq,size,method,e) for seq,size,method,e in emissions if store.load((seed,seq,size,method,h)) is None]
            if not todo:continue
            if h=='clean':x=load_clean(a.state,report,seed);digest=r.array_sha(x)
            else:x,digest=cache.get(h,compute)
            rx=SparseReceive(np.arange(n,dtype=int),x.astype('<f4',copy=False),n)
            for seq,size,method,e in todo:
                rows=evaluate_emission(m,b,arr,rx,seq,size,method,h,emission=e)
                for row in rows:
                    row.update(cover_bytes=int(sizes[list(e['rows'])].sum()),metadata_bytes=30+32*len(e['rows']) if method=='rrns' else None,descriptor_sha=digest,delivered_bits=8*size*row['success'])
                store.save((seed,seq,size,method,h),rows)
            print(seed,h,'committed',len(todo),flush=True)
    rows=store.aggregate()
    if len(rows)!=16100:raise ValueError('incorrect row total')
    save(out/'ARCIS_ROWS.json',rows)
    f,cid=load_cid(a.state/'GUO_CID_L8.zip',report['stages']['guo_clean_index']['result']['snapshot_sha256']);save(out/'COMPARISON_ROWS.json',comparison_rows(cid,f,paths,selection,out,release))
    # Only inference on VOC after the release; no learning on this corpus.
    observable=np.asarray([public_image_features(p) for p in paths]);d=read(a.receipt/'DETECTOR.json');seq=[([x['seed'],x['sequence'],x['payload_bytes']],x['rows']) for x in cases if x['method']=='rrns']
    scores={str(size):evaluate_detector(d,observable,[(k,v) for k,v in seq if k[2]==size],hashes) for size in (8,32,64)};save(out/'STEGANALYSIS.json',scores)
    # Descriptive per-bank per-condition summary, no naive independent trial CI.
    summary=[]
    for k,rs in itertools.groupby(sorted(rows,key=lambda x:(x['seed'],x['payload_bytes'],x['attack'],x['variant'])),key=lambda x:(x['seed'],x['payload_bytes'],x['attack'],x['variant'])):
        rs=list(rs);summary.append(dict(seed=k[0],payload_bytes=k[1],attack=k[2],variant=k[3],trials=len(rs),exact=sum(x['success'] for x in rs),images=sum(x['images'] for x in rs),cover_bytes=sum(x['cover_bytes'] for x in rs),bits_delivered=sum(x['delivered_bits'] for x in rs),decode_seconds_median=float(np.median([x['seconds'] for x in rs]))))
    save(out/'SUMMARY.json',summary);save(out/'STATUS.json',dict(status='RESULTS_READY_FOR_AUDIT',release=release,arcis_rows=len(rows),comparison_rows=840,detector_scope='artificial controls, descriptive',publication_authorized=False));print('RESULTS_READY_FOR_AUDIT',out,flush=True)
if __name__=='__main__':main()
