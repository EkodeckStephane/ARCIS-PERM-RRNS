"""Development-only structural audit; does not read fresh data."""
import hashlib, json, sqlite3, tempfile
from pathlib import Path
from narcis import perm_rrns_core as c
from narcis.session_state import SessionStore
from cryptography.exceptions import InvalidTag
from permutation_audit import balanced_candidate,counts

def audit():
    mods=sorted({m for size in (24,48,80) for cfg in c.plan(size) for m in cfg.moduli})
    current=c.PERMS; alternative=balanced_candidate()
    partial=[{'modulus':m,'full_classes':m//64,'final_class_size':m%64,
              'current_counts':counts(current[:m%64]),'alternative_counts':counts(alternative[:m%64])} for m in mods]
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/'store.db';store=SessionStore(path);key=b'K'*32;newkey=b'J'*32;seq=42
        # Snapshot before a sequence has been claimed; restores are done with closed connections.
        snapshot=path.read_bytes()
        store.claim('send',key,seq)
        old=c.protect(b'12345678',key,seq)
        try:SessionStore(path).claim('send',key,seq)
        except ValueError:duplicate_rejected=True
        else:duplicate_rejected=False
        path.write_bytes(snapshot)
        SessionStore(path).claim('send',key,seq)
        rollback_reuse_accepted=True
        # Rotation is a mitigation conditional on external key replacement and retirement.
        SessionStore(path).claim('send',newkey,seq)
        new=c.protect(b'12345678',newkey,seq)
        try:c.unprotect(old,newkey,seq)
        except InvalidTag:old_under_new_rejected=True
        else:old_under_new_rejected=False
        assert c.unprotect(new,newkey,seq)==b'12345678'
    return {'scope':'structural development-only tests, no image/fresh outcomes','moduli_count':len(mods),'moduli_min':min(mods),'moduli_max':max(mods),'partial_class_range':[min(m%64 for m in mods),max(m%64 for m in mods)],'partial_classes':partial,'rollback':{'duplicate_without_rollback_rejected':duplicate_rejected,'restored_snapshot_allows_same_key_sequence':rollback_reuse_accepted,'old_ciphertext_rejected_under_new_key_test':old_under_new_rejected,'new_key_ciphertext_roundtrip':True,'limitation':'external durable key lifecycle must retire old key and reject old epoch; this test does not implement or prove a rollback-resistant store'}}
if __name__=='__main__':
    report=audit();Path('P3_CONSTRAINTS.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='partial_classes'},indent=2))
