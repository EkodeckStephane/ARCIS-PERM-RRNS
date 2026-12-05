"""Candidate local persistent session guard. Requires stable, non-rolled-back DB.
Not a distributed session protocol. Use one directional key per sending endpoint.
"""
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from .perm_rrns_core import subkey, encode_groups, decode_embeddings

class SessionStore:
    def __init__(self, path):
        self.path = str(Path(path))
        with self._connect() as db:
            db.execute('CREATE TABLE IF NOT EXISTS sessions (role TEXT NOT NULL, key_id BLOB NOT NULL, seq BLOB NOT NULL, PRIMARY KEY(role,key_id,seq))')
    @contextmanager
    def _connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        try:
            db.execute('PRAGMA synchronous=FULL')
            with db:
                yield db
        finally:
            db.close()
    def claim(self, role, key, sequence):
        if role not in ('send','receive') or not 0 <= sequence < 2**64:
            raise ValueError('invalid session identifier')
        # No raw key stored; domain-separated identifier.
        key_id=subkey(key,b'arcis-session-store-id')
        try:
            with self._connect() as db:
                db.execute('INSERT INTO sessions VALUES (?,?,?)',(role,key_id,sequence.to_bytes(8,'big')))
        except sqlite3.IntegrityError as exc:
            raise ValueError('duplicate session') from exc
    def encode(self,payload,sequence,key,identifiers,banks):
        # Commit before encryption. Failed encryption burns a sequence number.
        self.claim('send',key,sequence)
        return encode_groups(payload,sequence,key,identifiers,banks)
    def decode(self,groups,payload_bytes,sequence,key,banks,hypotheses):
        payload,diagnostics=decode_embeddings(groups,payload_bytes,sequence,key,banks,hypotheses)
        self.claim('receive',key,sequence)
        return payload,diagnostics
