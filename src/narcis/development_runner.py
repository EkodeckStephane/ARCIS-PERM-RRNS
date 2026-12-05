"""Development-only bridge. No file/corpus access or frozen holdout execution.
Ground truth is used only for scoring, never to repair a candidate.
"""
import json, hashlib, os, tempfile
from pathlib import Path
import numpy as np
from . import perm_rrns_core as core
from .bank_contract import validate_bank
from .evaluation_contract import evaluate_case, validate_trial_grid
from .transport_frames import frame, reassemble, FrameError

PROTOCOL_ID='ARCIS-P3-DEVELOPMENT-BRIDGE-1'
VARIANTS=('hard_crop','hard_general','beam_crop','beam_general','dual_full')
TRAFFIC={8:205,32:335,64:580}
class ScientificMismatch(RuntimeError): pass

def prepare_message(payload,sequence,key,identifiers,banks):
    if len(payload) not in TRAFFIC: raise ValueError('unsupported benchmark size')
    validate_bank(identifiers,banks,TRAFFIC[len(payload)]//5)
    protected,configs,groups=core.encode_groups(payload,sequence,key,identifiers,banks)
    if len(groups)*5!=TRAFFIC[len(payload)] or len(set(x for g in groups for x in g))!=TRAFFIC[len(payload)]:
        raise RuntimeError('traffic or reuse invariant violated')
    return protected,configs,groups

def score_visual(*,seed,sequence,payload,key,banks,configs,received,refs,attack,protected):
    """Evaluate five variants; explicit development prefix is a safety interlock.
    The label is NOT proof of dataset provenance; caller must ensure independence.
    """
    if not attack.startswith('dev_'): raise ValueError('development-only bridge')
    if len(received)!=sum(c.n for c in configs):raise ValueError('incomplete input')
    moduli=tuple(m for c in configs for m in c.moduli)
    if tuple(c.moduli for c in configs)!=tuple(c.moduli for c in core.plan(len(payload)+16)):raise ValueError('planner mismatch')
    schedule=core.prepare_schedule(sequence,key,banks)
    lists={h:tuple(core.residue_candidates(g,m,j,sequence,key,banks,refs[h],schedule=schedule) for j,(g,m) in enumerate(zip(received,moduli,strict=True))) for h in ('crop','general')}
    expected=tuple(v for _,r in core.encode_blocks(protected) for v in r)
    if len(expected)!=len(moduli):raise ValueError('ground truth length')
    errors={h:sum(row[0][0]!=v for row,v in zip(ls,expected,strict=True)) for h,ls in lists.items()}
    rows=[]
    for variant in VARIANTS:
        if variant=='dual_full':
            call=lambda:core.decode_embeddings(received,len(payload),sequence,key,banks,[refs['crop'],refs['general']])
        else:
            mode,h=variant.split('_');call=lambda:core.decode_lists(lists[h],configs,key,sequence,positions_n=0 if mode=='hard' else core.BEAM_POSITIONS)
        outcome=evaluate_case(call,payload)
        row=dict(seed=int(seed),sequence=int(sequence),payload_bytes=len(payload),attack=attack,variant=variant,protocol_id=PROTOCOL_ID,images=len(received)*5,**outcome,**{f'{h}_top1_errors':n for h,n in errors.items()})
        if outcome['outcome']=='authenticated_mismatch':raise ScientificMismatch(json.dumps(row,allow_nan=False))
        rows.append(row)
    validate_trial_grid(rows,[(seed,sequence,len(payload),attack,v) for v in VARIANTS],protocol_id=PROTOCOL_ID)
    return rows

def score_transport(*,seed,sequence,groups,payload_bytes):
    """Framing-only development test; explicitly no visual robustness claim."""
    tx=frame(groups,sequence);n=len(groups)
    cases={'clean':tx,'reversed':tx[::-1],'adjacent_swap':tx[1:2]+tx[:1]+tx[2:],'group_swap':tx[5:10]+tx[:5]+tx[10:],'duplicate':tx[:10]+(tx[9],)+tx[10:]}
    cases.update({f'loss_{k}':tx[:10]+tx[10+k:] for k in (1,2,3,5)})
    rows=[]
    for name,records in cases.items():
        try: restored=reassemble(records,sequence,n)
        except FrameError as exc: outcome='framing_rejected'; reason=str(exc)
        else: outcome='exact_order' if restored==tuple(tuple(g) for g in groups) else 'wrong_order';reason=None
        rows.append(dict(seed=seed,sequence=sequence,payload_bytes=payload_bytes,stress=name,protocol_id=PROTOCOL_ID,outcome=outcome,failure_reason=reason,records_received=len(records),records_expected=len(tx),header_bytes=16*len(tx)))
    return rows

def atomic_write(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix=path.name+'.')
    try:
        with os.fdopen(fd,'wb') as f:f.write(data);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
        if os.name!='nt':
            fd=os.open(path.parent,os.O_RDONLY)
            try:os.fsync(fd)
            finally:os.close(fd)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def save_visual(path,rows,expected_keys):
    """Single atomic JSON document; no partial CSV or ambiguous null values."""
    expected=list(expected_keys)
    validate_trial_grid(rows,expected,protocol_id=PROTOCOL_ID)
    if any(r['outcome']=='authenticated_mismatch' for r in rows):raise ScientificMismatch('authenticated mismatch')
    if any(r['images']!=TRAFFIC[r['payload_bytes']] for r in rows):raise ValueError('traffic invariant')
    body=json.dumps(rows,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
    envelope={'protocol_id':PROTOCOL_ID,'sha256':hashlib.sha256(body).hexdigest(),'rows':rows}
    atomic_write(path,json.dumps(envelope,sort_keys=True,allow_nan=False).encode())

def load_visual(path,expected_keys):
    envelope=json.loads(Path(path).read_text());rows=envelope['rows']
    if envelope['protocol_id']!=PROTOCOL_ID:raise ValueError('protocol mismatch')
    body=json.dumps(rows,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
    if hashlib.sha256(body).hexdigest()!=envelope['sha256']:raise ValueError('content hash mismatch')
    validate_trial_grid(rows,expected_keys,protocol_id=PROTOCOL_ID)
    if any(r['outcome']=='authenticated_mismatch' for r in rows):raise ScientificMismatch('authenticated mismatch')
    if any(r['images']!=TRAFFIC[r['payload_bytes']] for r in rows):raise ValueError('traffic invariant')
    return rows
