import sys,json,hashlib,zipfile,io
from pathlib import Path
import numpy as np
ROOT=Path(__file__).parent; PKG=ROOT/'pkg'; RAW=ROOT/'raw'
sys.path[:0]=[str(PKG),str(PKG/'src')]
from bank_preparation import verify_snapshot
from calibration_cache import CAL,canonical,sha,identity
from narcis.confirmatory_runner import array_sha
from narcis.guo_ping_component import CID,decode_labels,quantize
from prepare_banks import CHECKPOINTS,SELECTION

def read(p):return json.loads(p.read_text())
def fsha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    bundle=Path('/mnt/data/ARCIS_P4_BANKS_BUNDLE.zip');report=read(RAW/'BANK_PREPARATION_STATUS.json');status=read(RAW/'STATUS.json');manifest=read(RAW/'REPORT_SHA256.json');files=read(PKG/'SHA256.json')
    assert all(fsha(PKG/p)==h for p,h in files.items());assert fsha(bundle)==status['bundle_sha256'];assert status['stages']['calibration_banks']['result']==report
    assert report['preparation_id']==sha(canonical(dict(profile=report['profile'],sources=report['sources'],selection=SELECTION,checkpoints=CHECKPOINTS)))
    assert fsha(PKG/'VOC_SELECTION.json')==SELECTION==report['selection_sha'];ids=[r['id'] for r in read(PKG/'VOC_SELECTION.json')['selected']]
    verified_report=[]
    for p in RAW.glob('*.json'):
        if p.name in manifest:
            assert fsha(p)==manifest[p.name];verified_report.append(p.name)
    assert report['status']=='CALIBRATION_READY' and report['confirmatory_authorized'] is False
    assert fsha(RAW/'VISUAL.npz')==report['stages']['visual_statistics']['sha256']
    with np.load(RAW/'VISUAL.npz',allow_pickle=False) as a:
        visual=a['visual'];assert visual.shape==(7000,7) and np.isfinite(visual).all() and sha(visual.tobytes())==str(a['sha'])
    results=[]
    for i,(seed,ck) in enumerate(CHECKPOINTS.items(),1):
        assert fsha(PKG/'checkpoints'/f'encoder_seed_{seed}.pt')==ck
        p=RAW/('BANK.zip' if i==1 else f'BANK_{i}.zip');r=report['stages'][f'seed_{seed}']['result'];assert fsha(p)==r['snapshot_sha256'];assert r['seed']==seed
        audit=read(RAW/f'SEED_{seed}_CACHE_AUDIT.json');assert not audit['missing'];names=[x['file'] for x in audit['complete']]; expected=[f'{h}-{a:06}-{min(a+256,7000):06}.bin' for h in CAL for a in range(0,7000,256)];assert names==expected
        assert all(len(x['sha256'])==64 for x in audit['complete']);assert audit['contract_sha']==sha(canonical(identity(seed,SELECTION,ck,report['profile'],report['sources'],7000)))==r['source']['cache_contract'];assert sha(canonical(audit['complete']))==r['source']['cache_chunks'];assert array_sha(visual)==r['source']['visual']
        result=verify_snapshot(p,r['source'],ids)
        assert all(result[k]==r[k] for k in result)
        with zipfile.ZipFile(p) as z:
            m=json.loads(z.read('BANK.json'))
            with np.load(io.BytesIO(z.read('arrays.npz')),allow_pickle=False) as a:
                assert np.array_equal(a['visual_features'],visual);assert np.array_equal(a['stable'],a['calibration_correct'].all(axis=1));assert np.array_equal(a['crop'][:,0],a['general'][:,0]);assert np.isfinite(a['direction']).all();assert np.isfinite(a['boundaries']).all();assert np.all(np.diff(a['boundaries'])>0)
                errors=(~a['calibration_correct']).sum(axis=0).tolist();
                for d in m['diagnostics']:
                    groups=np.array(m['banks'][str(d['label'])]);bad=(~a['calibration_correct'][groups]).sum(axis=1)>=3;assert bad.sum(axis=0).tolist()==d['bad_groups_by_attack']
                results.append(dict(seed=seed,sha256=fsha(p),bytes=p.stat().st_size,bank_sha=r['bank_sha'],projection=m['projection'],chunks=len(names),stable_count=int(a['stable'].sum()),calibration_image_errors=errors,group_count=sum(map(len,m['banks'].values())),status='PASS'))
    p=RAW/'GUO_CID_L8.zip';r=report['stages']['guo_clean_index']['result'];assert fsha(p)==r['snapshot_sha256']
    with zipfile.ZipFile(p) as z:
        assert z.testzip() is None;meta=json.loads(z.read('CID.json'));raw=z.read('arrays.npz');assert sha(raw)==meta['sha256']==r['sha256']
        with np.load(io.BytesIO(raw),allow_pickle=False) as a:
            f=a['features'];cid=CID(int(a['L']),tuple(a['representatives']),a['centroids'],float(a['delta']));assert f.shape==(7000,128) and np.isfinite(f).all();assert len(set(cid.representatives))==256;assert np.array_equal(decode_labels(f[list(cid.representatives)],cid),np.arange(256));unique=len(np.unique(quantize(f)[0],axis=0));assert unique==r['distinct_vectors']
    evidence=dict(status='PASS',preparation_id=report['preparation_id'],bundle_sha=fsha(bundle),bundle_files=len(files),report_hashes_verified=sorted(verified_report),bank_results=results,guo=dict(sha256=fsha(p),distinct_vectors=unique,clean_representatives_verified=256),visual_sha=fsha(RAW/'VISUAL.npz'),limitations=['No independent recomputation of embeddings or cache chunk bytes; cache audit manifests checked against snapshot source commitments.','No confirmatory transformations or workload results evaluated.','No baseline fidelity certification.'])
    (ROOT/'BANK_AUDIT_EVIDENCE.json').write_text(json.dumps(evidence,indent=2));print(json.dumps(evidence,indent=2))
if __name__=='__main__':main()
