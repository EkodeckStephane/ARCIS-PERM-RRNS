"""Run in the verified original checkout, overlay on PYTHONPATH; no test transformations."""
import argparse,json,hashlib,importlib.metadata as md,os,sys,time,platform,traceback
from pathlib import Path
import numpy as np
from PIL import Image
from calibration_cache import Cache,CAL,identity,atomic,canonical,sha,quarantine_abandoned_temps
from encoder_provider import provider,file_sha,verify_paths
from bank_preparation import publish_snapshot

CHECKPOINTS={131:'92ba26ed661126ef15f0a66abc79ebdd27f300005b17fd58599c1f9e5300b096',157:'32202e45e79c146ad90695276849a3cdb0351ba6ccfd94ccf3c376eba52aa0d8',181:'c9e8a82e606f2839bc3515549b7803ae15ead9c2324769409c35db02b419b4f5',211:'5648aabeeeb5e486000ed29daf7f8cca48655b93a6dc4b97cb5827c4fc96dea3',241:'e6c5a2d2712d5841c13a6c8d4216b14247f1a12d6166fe707f8e084e61471bde'}
SELECTION='6044368042de359261499275cee3f0f9c8c262492ba4d217541e42385744403d'
PINS={'torch':'2.10.0+cpu','torchvision':'0.25.0+cpu','numpy':'2.4.6','Pillow':'11.3.0','scipy':'1.16.3','pandas':'2.2.3','scikit-learn':'1.6.1'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--voc-root',type=Path,required=True);p.add_argument('--pkg',type=Path,required=True);p.add_argument('--state',type=Path,required=True);p.add_argument('--report',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=list(CHECKPOINTS));a=p.parse_args()
    import torch
    from narcis.model import RobustImageEncoder
    from narcis.attacks import attack_suite
    from narcis.group_bank import build_balanced_group_bank
    from narcis.group_bank_projection import select_group_bank_projection
    from run_bossbase_campaign import NativeImageDataset,dataset_statistics
    from narcis import pzm_candidate as pzm,guo_ping_component as guo
    import inspect
    profile={k:md.version(k) for k in PINS};assert profile==PINS,profile
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    profile.update(python=platform.python_version(),cpu_capability=torch.backends.cpu.get_cpu_capability(),mkldnn=bool(torch.backends.mkldnn.enabled),threads=torch.get_num_threads(),interop_threads=torch.get_num_interop_threads(),machine=platform.machine(),torch_config=sha(torch.__config__.show().encode()))
    if profile['cpu_capability']!='AVX2' or not profile['mkldnn']:raise RuntimeError('P0 AVX2 profile required; do not mix numerical caches')
    selection=a.pkg/'VOC_SELECTION.json';assert file_sha(selection)==SELECTION
    rows=json.loads(selection.read_text())['selected'];assert len(rows)==7000
    paths=verify_paths(a.voc_root,rows);ids=[r['id'] for r in rows]
    src={name:file_sha(inspect.getfile(obj)) for name,obj in [('encoder',RobustImageEncoder),('attacks',attack_suite),('projection',select_group_bank_projection),('group_builder',build_balanced_group_bank),('native_statistics',dataset_statistics),('pzm',pzm),('guo',guo)]}
    for name in ('calibration_cache.py','encoder_provider.py','bank_preparation.py','prepare_banks.py'):src[name]=file_sha(a.pkg/name)
    for name in ('perm_rrns_core.py','session_v1.py','bank_contract.py'):src[name]=file_sha(a.pkg/'src/narcis'/name)
    src['frozen_tree']=sha(b'43989eccc28723c734b05631588eccdd0f35c071')
    a.state.mkdir(parents=True,exist_ok=True);a.report.mkdir(parents=True,exist_ok=True)
    # Isolate numerical profiles and source contracts instead of overwriting previous data.
    prep_id=sha(canonical(dict(profile=profile,sources=src,selection=SELECTION,checkpoints=CHECKPOINTS)))
    state=a.state/prep_id;state.mkdir(exist_ok=True)
    status=dict(scope='calibration_only',confirmatory_authorized=False,preparation_id=prep_id,profile=profile,sources=src,selection_sha=SELECTION,stages={})
    def record(name,result):
        status['stages'][name]=result;atomic(a.report/'BANK_PREPARATION_STATUS.json',canonical(status));print(name,json.dumps(result,default=str)[:1200],flush=True)
    def stage(name,fn):
        try:result=fn();record(name,dict(status='PASS',result=result));return True
        except Exception as e:
            record(name,dict(status='FAIL',error=str(e)));(a.report/(name+'_ERROR.log')).write_text(traceback.format_exc());return False
    # Visual statistics are derived from clean target data, not received images.
    stats=state/'VISUAL.npz'
    def visual_compute():
        expected=sha(canonical(dict(preparation_id=prep_id,source=src['native_statistics'])))
        if stats.exists():
            with np.load(stats,allow_pickle=False) as f:
                v=f['visual'];assert str(f['identity'])==expected and sha(v.tobytes())==str(f['sha'])
        else:
            v=dataset_statistics(NativeImageDataset(list(paths),'RGB',256),batch_size=16)
            import io
            f=io.BytesIO();np.savez_compressed(f,visual=v,identity=expected,sha=sha(v.tobytes()));atomic(stats,f.getvalue())
        assert v.shape==(7000,7) and np.isfinite(v).all()
        return v
    visual=visual_compute();record('visual_statistics',dict(status='PASS',sha256=file_sha(stats),shape=list(visual.shape)))
    def baseline():
        import io,zipfile
        p=state/'GUO_CID_L8.zip'
        def check():
            with zipfile.ZipFile(p) as z:
                assert z.testzip() is None and sorted(z.namelist())==['CID.json','arrays.npz']
                data=z.read('arrays.npz');m=json.loads(z.read('CID.json'))
                assert m['sha256']==sha(data) and m['preparation_id']==prep_id
                with np.load(io.BytesIO(data),allow_pickle=False) as arrays:
                    assert arrays['features'].shape==(7000,128) and arrays['centroids'].shape==(256,128) and len(set(arrays['representatives'].tolist()))==256
            return {**m,'snapshot_sha256':file_sha(p)}
        if p.exists():return check()
        def images():
            for path in paths:
                with Image.open(path) as im:yield im.copy()
        t=time.perf_counter();f=pzm.extract(images());b,_=guo.quantize(f);unique=len(np.unique(b,axis=0));cid=guo.fit(f,8)
        out=io.BytesIO();np.savez_compressed(out,features=f,centroids=cid.centroids,representatives=np.asarray(cid.representatives),L=cid.L,delta=cid.delta);data=out.getvalue();m=dict(preparation_id=prep_id,sha256=sha(data),distinct_vectors=unique,capacity_12_alphabet_feasible=bool(unique>=4096),L=8,seconds=time.perf_counter()-t,scope='independent candidate; clean index construction only');out=io.BytesIO()
        with zipfile.ZipFile(out,'w',zipfile.ZIP_STORED) as z:z.writestr('arrays.npz',data);z.writestr('CID.json',canonical(m))
        atomic(p,out.getvalue());return check()
    stage('guo_clean_index',baseline)
    for seed in a.seeds:
        if seed not in CHECKPOINTS:raise ValueError('unknown seed')
        def bank(seed=seed):
            ck=a.pkg/'checkpoints'/f'encoder_seed_{seed}.pt';assert file_sha(ck)==CHECKPOINTS[seed]
            cache=Cache(state/f'seed_{seed}'/'calibration',identity(seed,SELECTION,CHECKPOINTS[seed],profile,src,7000));fn=provider(paths,ck,seed,CHECKPOINTS[seed],RobustImageEncoder,attack_suite)
            orphans=quarantine_abandoned_temps(cache)
            if orphans:print('Preserved orphan temporary files:',orphans,flush=True)
            # Emit progress by condition. Each committed chunk is immutable.
            for h in CAL:
                t=time.perf_counter();r=cache.fill(fn,(h,));print(f'seed={seed} {h}: {r} seconds={time.perf_counter()-t:.1f}',flush=True)
            audit=cache.audit();assert not audit['missing']
            snapshot=state/f'seed_{seed}'/'BANK.zip';m=publish_snapshot(snapshot,cache,ids,visual,select_group_bank_projection,build_balanced_group_bank)
            atomic(a.report/f'SEED_{seed}_CACHE_AUDIT.json',canonical(audit));return dict(**m,snapshot_sha256=file_sha(snapshot),snapshot_path=str(snapshot),chunks=len(audit['complete']))
        stage(f'seed_{seed}',bank)
    status['status']='CALIBRATION_READY' if all(v['status']=='PASS' for v in status['stages'].values()) and set(a.seeds)==set(CHECKPOINTS) else 'PARTIAL';atomic(a.report/'BANK_PREPARATION_STATUS.json',canonical(status));print(status['status'],flush=True)
if __name__=='__main__':main()
