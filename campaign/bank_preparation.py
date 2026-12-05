"""Calibration-only preparation. No received/test matrices are accepted.
Bank snapshot committed as one immutable zip; hashes are verified on every resume.
The caller verifies source, corpus and checkpoint identity before invoking.
"""
import hashlib,io,json,zipfile,time
from pathlib import Path
from dataclasses import asdict
import numpy as np
from calibration_cache import Cache,CAL,atomic,canonical,sha
from narcis.bank_contract import validate_bank
from narcis.session_v1 import bank_digest
from narcis.perm_rrns_core import templates
from narcis.confirmatory_runner import array_sha

def arrays_bytes(arrays):
    f=io.BytesIO();np.savez_compressed(f,**arrays);return f.getvalue()

def publish_snapshot(path,cache,ids,visual,projection,group_builder):
    path=Path(path);audit=cache.audit()
    if audit['missing']:raise ValueError('incomplete calibration cache')
    n=cache.c['n'];visual=np.asarray(visual)
    if len(ids)!=n or len(set(ids))!=n or visual.shape!=(n,7) or not np.isfinite(visual).all():raise ValueError('invalid inputs')
    source=dict(cache_contract=cache.digest,cache_chunks=sha(canonical(audit['complete'])),visual=array_sha(visual),identifiers=sha(canonical(list(ids))))
    if path.exists():return verify_snapshot(path,source,ids)
    start=time.perf_counter();clean=cache.assemble('clean');cal={h:cache.assemble(h) for h in CAL[1:]};seed=cache.c['seed']
    choice,frame=projection(clean,cal,visual,clusters=8,group_size=5,principal_components=16,random_directions=32,random_seed=20260828+seed)
    labels=choice.labels
    banks,diagnostics=group_builder(labels,choice.calibration_correct,label_count=8,group_size=5,seed=20260830+seed,restarts=10,swap_steps=6000)
    check=validate_bank(ids,banks,116,labels=labels,require_full_partition=True)
    refs=templates(clean,cal,CAL[1:]);arrays={'labels':labels,'direction':choice.direction,'mean':choice.codebook.mean,'boundaries':choice.codebook.boundaries,'calibration_correct':choice.calibration_correct,'stable':choice.stable,'visual_features':visual,'crop':refs['crop'],'general':refs['general']}
    data=arrays_bytes(arrays);csv=frame.to_csv(index=False).encode();artifacts={**source,'arrays':sha(data),'projection_candidates':sha(csv)}
    meta=dict(schema='ARCIS-CALIBRATION-BANK-1',seed=seed,source=source,identifiers=list(ids),banks={str(k):[list(map(int,g)) for g in v] for k,v in banks.items()},bank_sha=bank_digest(ids,banks,labels,artifacts),artifacts=artifacts,projection=choice.name,diagnostics=[asdict(d) for d in diagnostics],bank_check=check,seconds=time.perf_counter()-start,confirmatory_authorized=False)
    f=io.BytesIO()
    with zipfile.ZipFile(f,'w',zipfile.ZIP_STORED) as z:
        z.writestr('BANK.json',canonical(meta));z.writestr('arrays.npz',data);z.writestr('projection_candidates.csv',csv)
    atomic(path,f.getvalue());return verify_snapshot(path,source,ids)

def verify_snapshot(path,source,ids):
    with zipfile.ZipFile(path) as z:
        if sorted(z.namelist())!=['BANK.json','arrays.npz','projection_candidates.csv'] or z.testzip() is not None:raise ValueError('invalid bank snapshot')
        m=json.loads(z.read('BANK.json'));data=z.read('arrays.npz');csv=z.read('projection_candidates.csv')
    if m['schema']!='ARCIS-CALIBRATION-BANK-1' or m['source']!=source or m['identifiers']!=list(ids) or m['confirmatory_authorized'] is not False:raise ValueError('snapshot identity mismatch')
    artifacts={**source,'arrays':sha(data),'projection_candidates':sha(csv)}
    if m['artifacts']!=artifacts:raise ValueError('snapshot checksum mismatch')
    with np.load(io.BytesIO(data),allow_pickle=False) as a:
        labels=a['labels'];n=len(ids)
        if a['crop'].shape!=(n,5,64) or a['general'].shape!=(n,13,64) or not np.isfinite(a['crop']).all() or not np.isfinite(a['general']).all():raise ValueError('invalid templates')
        if a['calibration_correct'].shape!=(n,12) or a['stable'].shape!=(n,) or array_sha(a['visual_features'])!=source['visual']:raise ValueError('invalid calibration arrays')
        banks={int(k):v for k,v in m['banks'].items()}
        check=validate_bank(ids,banks,116,labels=labels,require_full_partition=True)
        if check!=m['bank_check'] or bank_digest(ids,banks,labels,artifacts)!=m['bank_sha']:raise ValueError('bank digest mismatch')
    return {k:m[k] for k in ('seed','source','bank_sha','projection','bank_check','seconds','confirmatory_authorized')}
