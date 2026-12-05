"""Single entry point for pre-test freeze and optional separately authorized execution.
Never modifies existing calibration banks. All benchmark keys public.
"""
import argparse,hashlib,io,json,platform,time,zipfile,importlib.metadata as md
from pathlib import Path
import numpy as np
from PIL import Image
from final_runner import *
from prepare_banks import CHECKPOINTS,PINS,SELECTION
from encoder_provider import verify_paths,provider
from calibration_cache import Cache,identity,canonical,sha,atomic
from detector_v1 import public_image_features,fit as fit_detector,evaluate as evaluate_detector
from final_assets import TestCache,model_provider
from audit import comparison_adapter as comp
from narcis import pzm_candidate as pzm,guo_ping_component as guo

def read(p):return json.loads(Path(p).read_text())
def save(p,o):atomic(Path(p),r.canon(o))
def model(ck):
    import torch
    from narcis.model import RobustImageEncoder
    m=RobustImageEncoder(embedding_dim=64,base_channels=16,in_channels=3);m.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True),strict=True);m.eval();return m

def profile():
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    return {**{k:md.version(k) for k in PINS},'python':platform.python_version(),'cpu_capability':torch.backends.cpu.get_cpu_capability(),'mkldnn':bool(torch.backends.mkldnn.enabled),'threads':torch.get_num_threads(),'interop_threads':torch.get_num_interop_threads(),'machine':platform.machine(),'torch_config':sha(torch.__config__.show().encode())}

def build_dev_detector(pkg,caltech,selection):
    import torch
    from run_bossbase_campaign import NativeImageDataset,embed_dataset,dataset_statistics,attack_suite
    from narcis.group_bank_projection import select_group_bank_projection
    from narcis.group_bank import build_balanced_group_bank
    from narcis.bank_contract import validate_bank
    part=read(pkg/'DEV_PARTITION.json');paths=[caltech/q['path'] for q in part['files']];hashes=[q['sha256'] for q in part['files']]
    if len(paths)!=2000 or len(set(paths))!=2000 or any(r.file_sha(p)!=h for p,h in zip(paths,hashes,strict=True)):raise ValueError('development corpus identity')
    test_hashes=[q['sha256'] for q in selection]
    if set(hashes)&set(test_hashes):raise ValueError('development/test overlap')
    ck=pkg/'checkpoints/encoder_seed_181.pt';m=model(ck);ds=NativeImageDataset(paths,'RGB',256);ids=[str(p) for p in paths];cal={};calnames=('crop_05','crop_10','gaussian_5','rotate_3')
    with torch.inference_mode():
        clean,names,_=embed_dataset(m,ds,128,None,batch_size=16)
        if names!=ids:raise ValueError('development IDs')
        for h in calnames:
            x,names,_=embed_dataset(m,ds,128,attack_suite(256,9104)[h],batch_size=16)
            if names!=ids:raise ValueError('development IDs')
            cal[h]=x
    vis=dataset_statistics(ds,batch_size=16);choice,_=select_group_bank_projection(clean,cal,vis,clusters=8,group_size=5,principal_components=2,random_directions=2,random_seed=9104)
    banks,_=build_balanced_group_bank(choice.labels,choice.calibration_correct,label_count=8,group_size=5,seed=9104,restarts=2,swap_steps=500)
    validate_bank(ids,banks,41,labels=choice.labels,require_full_partition=True)
    stable_ids=[q['path'] for q in part['files']]
    m0=dict(seed=181,bank_sha=s.bank_digest(stable_ids,banks,choice.labels,{'partition':r.file_sha(pkg/'DEV_PARTITION.json'),'clean':r.array_sha(clean)}),identifiers=stable_ids)
    observable=np.asarray([public_image_features(p) for p in paths]);seq=[]
    for j in range(100):seq.append((f'dev-{j}',emit(m0,banks,j,8,'rrns')['rows']))
    d=fit_detector(observable,seq,hashes,test_hashes);d.update(development_bank=m0['bank_sha'],training_sequences=100,development_partition_sha=r.file_sha(pkg/'DEV_PARTITION.json'))
    return d

def load_clean(state,report,seed):
    rec=report['stages'][f'seed_{seed}']['result'];root=state/f'seed_{seed}'/'calibration';expected=identity(seed,SELECTION,CHECKPOINTS[seed],report['profile'],report['sources'],7000)
    if not (root/'CONTRACT.json').is_file():raise ValueError('missing calibration contract')
    cache=Cache(root,expected);audit_path=Path(__file__).parent/'audit/raw'/f'SEED_{seed}_CACHE_AUDIT.json';audit=read(audit_path);lookup={x['file']:x['sha256'] for x in audit['complete']}
    if cache.digest!=audit['contract_sha'] or sha(canonical(audit['complete']))!=rec['source']['cache_chunks']:raise ValueError('calibration commitment')
    for a,b in cache.spans():
        p=cache.path_for('clean',a,b)
        if r.file_sha(p)!=lookup[p.name]:raise ValueError('clean cache bytes mismatch')
    return cache.assemble('clean')

def validate_inputs(pkg,state,report,paths,selection,prof):
    if prof!=report['profile']:raise ValueError('numerical profile differs from bank profile; no mixing')
    ids=[q['id'] for q in selection];out={}
    for seed in r.SEEDS:
        ck=pkg/f'checkpoints/encoder_seed_{seed}.pt';rec=report['stages'][f'seed_{seed}']['result'];m,b,a=load_bank(state/f'seed_{seed}'/'BANK.zip',rec,ids)
        if r.file_sha(ck)!=CHECKPOINTS[seed]:raise ValueError('checkpoint hash')
        clean=load_clean(state,report,seed)
        if not np.array_equal(c.normalize(clean),a['crop'][:,0]):raise ValueError('clean/template mismatch')
        # Repeat original batch grouping on the first calibration chunk only.
        from narcis.model import RobustImageEncoder
        from narcis.attacks import attack_suite
        fn=provider(paths,ck,seed,CHECKPOINTS[seed],RobustImageEncoder,attack_suite)
        new=fn('clean',0,256)
        if not np.array_equal(new,clean[:256]):raise ValueError('numerical non-regression failed')
        out[str(seed)]=dict(snapshot_sha=rec['snapshot_sha256'],bank_sha=m['bank_sha'],clean_sha=r.array_sha(clean),recomputed_clean_rows=256,bit_exact=True)
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--pkg',type=Path,required=True);p.add_argument('--state',type=Path,required=True);p.add_argument('--voc',type=Path,required=True);p.add_argument('--caltech',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();pkg=a.pkg;state=a.state;out=a.output;out.mkdir(parents=True,exist_ok=True)
    report=read(pkg/'audit/raw/BANK_PREPARATION_STATUS.json');selection=read(pkg/'VOC_SELECTION.json')['selected'];assert r.file_sha(pkg/'VOC_SELECTION.json')==SELECTION
    prof=profile();paths=verify_paths(a.voc,selection);ids=[q['id'] for q in selection]
    assert report['preparation_id']==state.name and report['status']=='CALIBRATION_READY'
    verified=validate_inputs(pkg,state,report,paths,selection,prof);save(out/'BANK_PROFILE_VERIFICATION.json',verified)
    plan=generate_plan(state,report,selection);expected=read(pkg/'FINAL_EMISSION_PLAN.json')
    if plan!=expected:raise ValueError('emission plan differs from precommitted plan')
    save(out/'EMISSION_PLAN.json',plan)
    # Detector fit exclusively on Caltech; no VOC features/results read before freezing.
    dp=out/'DETECTOR.json'
    if dp.exists():raise ValueError('existing detector: use a new run directory to avoid unverified reuse')
    d=build_dev_detector(pkg,a.caltech,selection);save(dp,d)
    spec=r.file_sha(pkg/'FREEZE_PROTOCOL.md');bundle=read(pkg/'SHA256_FINAL.json')
    receipt=dict(schema='ARCIS-P4-PRETEST-RECEIPT-1',status='READY_FOR_INDEPENDENT_GATE_REVIEW',confirmatory_authorized=False,preparation_id=report['preparation_id'],profile=prof,bank_verification=verified,selection_sha=SELECTION,emission_plan_sha=r.file_sha(out/'EMISSION_PLAN.json'),detector_sha=r.file_sha(dp),specification_sha=spec,source_manifest_sha=r.file_sha(pkg/'SHA256_FINAL.json'),limitations=['Guo-Ping independent candidate not certified','additional SOTA baselines not reproduced','transport benchmark separate','no VOC robustness/detector evaluation performed'])
    save(out/'FREEZE_RECEIPT.json',receipt);print(json.dumps(receipt,indent=2),flush=True)
if __name__=='__main__':main()
