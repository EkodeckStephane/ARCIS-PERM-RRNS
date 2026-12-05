"""Outcome accounting for P3. Independent of a particular holdout design.
Only expected DecodeFailure becomes a failed trial. Unexpected exceptions abort.
"""
import json,time
from .perm_rrns_core import DecodeFailure

COUNTERS=('tested','generated','aead_attempts')

def evaluate_case(decode,expected):
    start=time.perf_counter()
    try:
        payload,diag=decode()
    except DecodeFailure as exc:
        diag=exc.diagnostics
        outcome='ambiguous' if diag.get('ambiguous') else 'decode_rejected'
        reason=str(exc)
    else:
        outcome='exact' if payload==expected else 'authenticated_mismatch'
        reason=None if outcome=='exact' else 'authenticated plaintext differs from expected'
    return {'success':int(outcome=='exact'),'outcome':outcome,'failure_reason':reason,
            'seconds':time.perf_counter()-start,
            **{name:diag.get(name) for name in COUNTERS},
            'diagnostics_json':json.dumps(diag,sort_keys=True,allow_nan=False)}

def validate_trial_grid(rows,expected_keys,*,protocol_id):
    """Validate exact identity of all keys, not only number of rows.
    expected_keys: iterable of (seed, sequence, payload_bytes, attack, variant).
    """
    fields=('seed','sequence','payload_bytes','attack','variant')
    expected=list(expected_keys)
    if not expected or len(expected)!=len(set(expected)):raise ValueError('invalid expected grid')
    actual=set()
    for row in rows:
        if row['protocol_id']!=protocol_id:raise ValueError('protocol mismatch')
        key=tuple(row[f] for f in fields)
        if key in actual:raise ValueError('duplicate trial')
        actual.add(key)
        if row['outcome'] not in ('exact','decode_rejected','ambiguous','authenticated_mismatch') or row['success']!=int(row['outcome']=='exact'):raise ValueError('inconsistent outcome')
        for name in COUNTERS:
            val=row.get(name)
            if val is not None and (type(val) is not int or val<0):raise ValueError('invalid counter')
        if row.get('tested') is not None and row.get('generated') is not None and row['tested']>row['generated']:raise ValueError('inconsistent counters')
    if actual!=set(expected):raise ValueError(f'grid mismatch: missing={len(set(expected)-actual)}, unexpected={len(actual-set(expected))}')
    return {'status':'STRUCTURAL_COMPLETE','trials':len(actual),'protocol_id':protocol_id}
