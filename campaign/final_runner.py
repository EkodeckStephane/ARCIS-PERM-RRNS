"""Pre-result integration candidate. Offline scientific benchmark, not operational transport.
No external data evaluation in this module's CLI. Explicit frozen contract required by a later launcher.
"""
import hashlib, io, itertools, json, math, sys, tempfile, time, zipfile
from pathlib import Path
import numpy as np
from cryptography.exceptions import InvalidTag
from narcis import perm_rrns_core as c, confirmatory_runner as r, session_v1 as s
from narcis.evaluation_contract import evaluate_case
from narcis.development_runner import atomic_write, ScientificMismatch
from bank_preparation import verify_snapshot
from audit.sparse_receive import SparseReceive
from audit.channel_candidate import ATTACKS

METHODS=('rrns','joint_uncoded','class_uncoded')
VARIANTS=('hard_crop','hard_general','beam_crop','beam_general','dual_full','crt_no_correction')
ABLATIONS={'joint_uncoded':9,'class_uncoded':3}

def load_bank(path,record,ids):
    if r.file_sha(path)!=record['snapshot_sha256']:raise ValueError('bank archive hash')
    verified=verify_snapshot(path,record['source'],ids)
    if any(verified[k]!=record[k] for k in verified):raise ValueError('bank report mismatch')
    with zipfile.ZipFile(path) as z:
        m=json.loads(z.read('BANK.json'))
        with np.load(io.BytesIO(z.read('arrays.npz')),allow_pickle=False) as a:
            arrays={k:a[k] for k in a.files}
    return m,{int(k):tuple(map(tuple,v)) for k,v in m['banks'].items()},arrays

def key_for(seed,bank_sha,method):
    p=r.Plan(seed,bank_sha,'0'*64,('dev_plan_only',),10)
    ctx,master=r.emission_context(p);key=ctx.key(master)
    return key if method=='rrns' else c.subkey(key,b'ARCIS-offline-ablation-1/'+method.encode())

def raw_symbols(protected,width):
    n=8*len(protected);pad=(-n)%width;x=int.from_bytes(protected,'big')<<pad
    return tuple((x>>i)&((1<<width)-1) for i in range(n+pad-width,-1,-width))

def raw_decode(symbols,size,width,key,seq):
    n=8*(size+16);pad=(-n)%width
    if len(symbols)*width!=n+pad:raise c.DecodeFailure('length')
    v=0
    for x in symbols:
        if not 0<=x<1<<width:raise ValueError('invalid symbol')
        v=(v<<width)|int(x)
    if pad and v&((1<<pad)-1):raise c.DecodeFailure('nonzero padding')
    try:return c.unprotect((v>>pad).to_bytes(size+16,'big'),key,seq),{'tested':1,'generated':1,'aead_attempts':1}
    except InvalidTag as e:raise c.DecodeFailure('authentication rejected',{'tested':1,'generated':1,'aead_attempts':1}) from e

def emit(m,banks,seq,size,method):
    ids=m['identifiers'];key=key_for(m['seed'],m['bank_sha'],method);payload=r.payload_for(seq,size)
    if method=='rrns':
        protected,cfg,groups=c.encode_groups(payload,seq,key,ids,banks)
        truth=tuple(v for _,rs in c.encode_blocks(protected) for v in rs)
        mods=tuple(q for z in cfg for q in z.moduli)
    else:
        width=ABLATIONS[method];protected=c.protect(payload,key,seq);truth=raw_symbols(protected,width)
        if len(truth)>min(map(len,banks.values())):return None
        mp,order=c.prepare_schedule(seq,key,banks);groups=[]
        for j,v in enumerate(truth):
            sym,rank=(v>>6,v&63) if width==9 else (v,0)
            label=mp[sym];g=sorted(banks[label][order[label][j]])
            groups.append(tuple(ids[g[i]] for i in c.PERMS[rank]))
        cfg=();mods=tuple([512 if width==9 else 8]*len(truth))
    pos={v:i for i,v in enumerate(ids)};rows=tuple(pos[x] for g in groups for x in g)
    if len(rows)!=len(set(rows)) or len(rows)!=5*len(truth):raise ValueError('emission invariants')
    return dict(rows=rows,truth=truth,mods=mods,cfg=cfg,key=key,protected=protected,payload=payload)

def no_correction(lists,cfg,key,seq):
    top=[x[0][0] for x in lists];off=0;data=[]
    for z in cfg:
        x,_=c.crt(top[off:off+z.n],z.moduli);off+=z.n
        if x>=z.bound:raise c.DecodeFailure('CRT outside source bound',{'tested':1,'generated':1,'aead_attempts':0})
        data.append(x.to_bytes(z.source_bytes,'big'))
    try:return c.unprotect(b''.join(data),key,seq),{'tested':1,'generated':1,'aead_attempts':1}
    except InvalidTag as e:raise c.DecodeFailure('authentication rejected',{'tested':1,'generated':1,'aead_attempts':1}) from e

def class_rank(rx,j,seq,key,banks,refs,schedule):
    mp,orders=schedule;out=[]
    for sym,label in enumerate(mp):
        expected=sorted(banks[label][orders[label][j]])
        sim=np.max(np.einsum('id,jtd->ijt',rx,refs[expected]),axis=2)
        out.append((sym,float(sim[np.arange(5),np.asarray(c.PERMS[0])].sum())))
    return max(out,key=lambda q:(q[1],-q[0]))[0]

def evaluate_emission(m,banks,arrays,received,seq,size,method,condition,*,emission=None):
    e=emit(m,banks,seq,size,method) if emission is None else emission
    if e is None:raise ValueError('inadmissible emission')
    rx=received.select(np.asarray(e['rows'])).reshape(-1,5,64)
    rx=c.normalize(rx);key=e['key'];sched=c.prepare_schedule(seq,key,banks);cfg=e['cfg'];payload=e['payload'];truth=e['truth']
    start=time.perf_counter()
    if method=='class_uncoded':
        decoded={h:[class_rank(g,j,seq,key,banks,arrays[h],sched) for j,g in enumerate(rx)] for h in ('crop','general')}
        lists={h:tuple(((v,0.),) for v in vals) for h,vals in decoded.items()}
    else:
        lists={h:tuple(c.residue_candidates(g,mod,j,seq,key,banks,arrays[h],schedule=sched) for j,(g,mod) in enumerate(zip(rx,e['mods'],strict=True))) for h in ('crop','general')}
    rank_seconds=time.perf_counter()-start
    def dual(calls):
        got=set();diags=[]
        for call in calls:
            try:p,d=call();got.add(p);diags.append(d)
            except c.DecodeFailure as ex:
                if ex.diagnostics.get('ambiguous'):raise
                diags.append(ex.diagnostics)
        diag={k:sum(d[k] for d in diags) if all(d.get(k) is not None for d in diags) else None for k in ('tested','generated','aead_attempts')}
        diag['hypotheses']=diags
        if len(got)>1:raise c.DecodeFailure('ambiguous hypotheses',dict(diag,ambiguous=True))
        if not got:raise c.DecodeFailure('no authenticated candidate',diag)
        return got.pop(),diag
    if method=='rrns':
        calls={f'{mode}_{h}':(lambda mode=mode,h=h:c.decode_lists(lists[h],cfg,key,seq,positions_n=0 if mode=='hard' else c.BEAM_POSITIONS)) for mode in ('hard','beam') for h in ('crop','general')}
        calls['dual_full']=lambda:dual([calls['beam_crop'],calls['beam_general']])
        calls['crt_no_correction']=lambda:dual([lambda h=h:no_correction(lists[h],cfg,key,seq) for h in ('crop','general')])
    else:
        calls={method:lambda:dual([lambda h=h:raw_decode([x[0][0] for x in lists[h]],size,ABLATIONS[method],key,seq) for h in ('crop','general')])}
    results=[]
    block_errors={}
    if method=='rrns':
        for h,ls in lists.items():
            off=0;v=[]
            for z in cfg:
                v.append(sum(x[0][0]!=t for x,t in zip(ls[off:off+z.n],truth[off:off+z.n],strict=True)));off+=z.n
            block_errors[h]=v
    for variant,call in calls.items():
        out=evaluate_case(call,payload)
        if out['outcome']=='authenticated_mismatch':raise ScientificMismatch('authenticated mismatch')
        results.append(dict(seed=m['seed'],sequence=seq,payload_bytes=size,method=method,attack=condition,variant=variant,images=len(e['rows']),cover_rows_sha=r.sha(r.canon(list(e['rows']))),cipher_sha=r.sha(e['protected']),rank_seconds=rank_seconds,block_errors=block_errors,hard_symbol_errors={h:sum(x[0][0]!=t for x,t in zip(ls,truth,strict=True)) for h,ls in lists.items()},**out))
    return results

class FragmentStore:
    """Immutable exact key grid, resume checks content and scientific identity."""
    def __init__(self,root,contract,expected):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True);self.expected=set(expected)
        self.digest=r.sha(r.canon(contract));self.contract=contract
        p=self.root/'CONTRACT.json';data=r.canon(dict(contract=contract,digest=self.digest,expected_keys_sha=r.sha(r.canon(sorted(self.expected)))))
        if p.exists():
            if p.read_bytes()!=data:raise ValueError('contract mismatch')
        else:
            if any(self.root.iterdir()):raise ValueError('unbound store')
            atomic_write(p,data)
    def path(self,key):
        if key not in self.expected:raise ValueError('unexpected key')
        return self.root/(r.sha(r.canon(key))+'.json')
    def check(self,key,rows):
        seed,seq,size,method,cond=key
        variants=set(VARIANTS if method=='rrns' else (method,))
        if len(rows)!=len(variants) or {x['variant'] for x in rows}!=variants:raise ValueError('variant grid')
        for x in rows:
            if tuple(x[k] for k in ('seed','sequence','payload_bytes','method','attack'))!=key:raise ValueError('row identity')
            if x['outcome'] not in ('exact','decode_rejected','ambiguous') or x['success']!=int(x['outcome']=='exact'):raise ValueError('outcome')
            if not math.isfinite(x['seconds']) or x['seconds']<0:raise ValueError('timing')
    def load(self,key):
        p=self.path(key)
        if not p.exists():return None
        d=json.loads(p.read_bytes());b=d['body']
        if d['sha256']!=r.sha(r.canon(b)) or b['contract_sha']!=self.digest or b['key']!=list(key):raise ValueError('fragment integrity')
        self.check(key,b['rows']);return b['rows']
    def save(self,key,rows):
        self.check(key,rows);p=self.path(key)
        if p.exists():raise FileExistsError('immutable')
        b=dict(contract_sha=self.digest,key=list(key),rows=rows);atomic_write(p,r.canon(dict(body=b,sha256=r.sha(r.canon(b)))))
    def aggregate(self):
        expected={self.path(k).name for k in self.expected};actual={p.name for p in self.root.glob('*.json') if p.name!='CONTRACT.json'}
        if expected!=actual:raise ValueError('incomplete/unexpected grid')
        return [x for k in sorted(self.expected) for x in self.load(k)]

def generate_plan(state,report,selection):
    ids=[x['id'] for x in selection];cases=[];summary=[]
    for seed in r.SEEDS:
        rec=report['stages'][f'seed_{seed}']['result'];m,b,a=load_bank(Path(state)/f'seed_{seed}'/'BANK.zip',rec,ids);union=set()
        for seq,size in r.workload():
            for method in METHODS:
                e=emit(m,b,seq,size,method)
                if e is None:cases.append(dict(seed=seed,sequence=seq,payload_bytes=size,method=method,status='STRUCTURALLY_INADMISSIBLE'));continue
                rows=list(e['rows']);union.update(rows);cases.append(dict(seed=seed,sequence=seq,payload_bytes=size,method=method,status='ADMISSIBLE',rows=rows,rows_sha=r.sha(r.canon(rows)),cipher_sha=r.sha(e['protected'])))
        summary.append(dict(seed=seed,distinct_images=len(union),test_descriptors=13*len(union)))
    return dict(scope='PRETEST_ONLY',preparation_id=report['preparation_id'],conditions=list(ATTACKS),cases=cases,summary=summary)
