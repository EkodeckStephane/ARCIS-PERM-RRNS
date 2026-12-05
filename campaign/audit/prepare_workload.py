"""Pre-test transmission plan only. Never decodes any real image.
Public benchmark keys; never operational keys. No fresh authorization.
"""
import io,json,sys,zipfile,tempfile
from pathlib import Path
import numpy as np
ROOT=Path(__file__).parent;PKG=ROOT/'pkg';RAW=ROOT/'raw'
sys.path[:0]=[str(PKG),str(PKG/'src')]
from narcis import confirmatory_runner as r,session_v1 as s
from calibration_cache import canonical,sha
from prepare_banks import CHECKPOINTS

def main():
    evidence=json.loads((ROOT/'BANK_AUDIT_EVIDENCE.json').read_text());selection=json.loads((PKG/'VOC_SELECTION.json').read_text())['selected'];sizes={v['id']:v['bytes'] for v in selection};all_cases=[];stats=[]
    for i,seed in enumerate(CHECKPOINTS,1):
        p=RAW/('BANK.zip' if i==1 else f'BANK_{i}.zip');a=evidence['bank_results'][i-1];assert r.file_sha(p)==a['sha256'] and seed==a['seed']
        with zipfile.ZipFile(p) as z:
            m=json.loads(z.read('BANK.json'))
            with np.load(io.BytesIO(z.read('arrays.npz')),allow_pickle=False) as ar:labels=ar['labels']
        banks={int(k):v for k,v in m['banks'].items()};ids=m['identifiers'];p0=r.Plan(seed,m['bank_sha'],'0'*64,('dev_plan_only',),10);ctx,master=r.emission_context(p0);key=ctx.key(master);union=set();total=0
        with tempfile.TemporaryDirectory() as tmp:
            ep=s.Endpoint(ctx,master,s.EpochState.provision(Path(tmp)/'send.db',key),identifiers=ids,banks=banks,labels=labels,artifacts=m['artifacts'])
            for seq,size in r.workload():
                payload=r.payload_for(seq,size);manifest,protected,configs,groups=ep.encode(payload,seq);flat=[x for g in groups for x in g];assert len(flat)==s.SIZES[size]==len(set(flat));assert len(manifest)==30
                union.update(flat);total+=len(flat);all_cases.append(dict(seed=seed,sequence=seq,payload_bytes=size,bank_sha=m['bank_sha'],cover_ids=flat,cover_ids_sha=sha(canonical(flat)),cipher_sha=sha(protected),payload_sha=sha(payload),image_bytes=sum(sizes[x] for x in flat),metadata_bytes=30+32*len(flat)))
        stats.append(dict(seed=seed,emissions=30,image_occurrences=total,unique_images=len(union),required_test_descriptors=len(union)*13,full_matrix_test_descriptors=7000*13))
    assert len(all_cases)==150;assert len({(r['seed'],r['sequence']) for r in all_cases})==150
    plan=dict(status='PRETEST_CANDIDATE_NOT_AUTHORIZED',preparation_id=evidence['preparation_id'],protocol=r.ID,codebook=r.BOOK,conditions=list(r.ATTACKS),cases=all_cases,stats=stats)
    data=canonical(plan);(ROOT/'EMISSION_PLAN_CANDIDATE.json').write_bytes(data);print(json.dumps(dict(sha256=sha(data),stats=stats,total_test_descriptors=sum(x['required_test_descriptors'] for x in stats),full_matrix_test_descriptors=sum(x['full_matrix_test_descriptors'] for x in stats)),indent=2))
if __name__=='__main__':main()
