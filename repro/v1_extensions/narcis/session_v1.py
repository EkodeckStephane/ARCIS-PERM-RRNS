"""Candidate session wrapper for ARCIS. Explicit pre-shared epoch and context.
The caller must provision fresh epochs after loss/rollback, coordinate both endpoints,
and protect state against malicious restoration. No automatic rollback detection.
Transport authenticates metadata, NOT transformable cover contents.
"""
from dataclasses import dataclass
import hashlib, hmac, json, os, sqlite3, struct
from pathlib import Path
from . import perm_rrns_core as core
from .bank_contract import validate_bank
from .transport_frames import frame, reassemble, HEADER, FrameError

PROTOCOL = 'ARCIS-PERM-RRNS-SESSION-1'
CODEBOOK_SHA = hashlib.sha256(json.dumps(core.PERMS,separators=(',',':')).encode()).hexdigest()
SIZES = {8:205,32:335,64:580}
TAG_BYTES=16
MANIFEST=struct.Struct('!QHI') # sequence, plaintext bytes, number of image records

def canonical(x):
    return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode('ascii')

def digest_hex(x):
    return hashlib.sha256(canonical(x)).hexdigest()

def is_digest(x):
    return isinstance(x,str) and len(x)==64 and all(c in '0123456789abcdef' for c in x)

def bank_digest(identifiers,banks,labels,artifacts):
    """Caller must verify file bytes against supplied artifact hashes separately.
    Commit stable ordered identifiers and groups (no absolute local path aliases).
    """
    validate_bank(identifiers,banks,1,labels=labels,require_full_partition=True)
    if not artifacts or any(not isinstance(k,str) or not is_digest(v) for k,v in artifacts.items()):
        raise ValueError('invalid artifact digest manifest')
    return digest_hex(dict(identifiers=list(identifiers),labels=list(map(int,labels)),
        banks={str(i):[list(map(int,g)) for g in banks[i]] for i in sorted(banks)},artifacts=artifacts))

@dataclass(frozen=True)
class Context:
    epoch:bytes
    direction:str
    bank_sha:str
    def __post_init__(self):
        if not isinstance(self.epoch,bytes) or len(self.epoch)!=16 or self.direction not in ('A>B','B>A') or not is_digest(self.bank_sha):
            raise ValueError('invalid context')
    def bytes(self):
        return canonical(dict(protocol=PROTOCOL,codebook=CODEBOOK_SHA,epoch=self.epoch.hex(),direction=self.direction,bank_sha=self.bank_sha))
    def key(self,master):
        if not isinstance(master,bytes) or len(master)!=32: raise ValueError('32-byte master required')
        return hmac.digest(master,b'ARCIS/session-key/1\0'+self.bytes(),'sha256')

def _tag(k,label,data):
    return hmac.digest(core.subkey(k,b'ARCIS/control/1'),label+b'\0'+data,'sha256')[:TAG_BYTES]

def _manifest(seq,payload_bytes):
    if type(seq) is not int or not 0<=seq<2**64 or type(payload_bytes) is not int or payload_bytes not in SIZES:
        raise ValueError('invalid session dimensions')
    return MANIFEST.pack(seq,payload_bytes,SIZES[payload_bytes])

def make_manifest(key,seq,payload_bytes):
    m=_manifest(seq,payload_bytes);return m+_tag(key,b'manifest',m)

def parse_manifest(key,wire):
    if not isinstance(wire,bytes) or len(wire)!=MANIFEST.size+TAG_BYTES: raise FrameError('invalid manifest size')
    m,t=wire[:-TAG_BYTES],wire[-TAG_BYTES:]
    if not hmac.compare_digest(t,_tag(key,b'manifest',m)):raise FrameError('manifest authentication failed')
    seq,payload_bytes,count=MANIFEST.unpack(m)
    if payload_bytes not in SIZES or count!=SIZES[payload_bytes]: raise FrameError('invalid manifest dimensions')
    return seq,payload_bytes,count

def authenticated_frames(key,manifest,groups,*,max_body=16*1024*1024):
    seq,_,count=parse_manifest(key,manifest)
    if len(groups)*5!=count:raise FrameError('group count mismatch')
    out=[]
    for rec in frame(groups,seq,max_body=max_body):
        _,ordinal,_=HEADER.unpack_from(rec)
        # Deliberately excludes mutable body and length: visual transformation may change bytes/size.
        tag=_tag(key,b'ordinal',manifest+struct.pack('!I',ordinal))
        out.append(rec[:HEADER.size]+tag+rec[HEADER.size:])
    return tuple(out)

def verify_frames(key,manifest,records,*,max_body=16*1024*1024,max_total=512*1024*1024):
    seq,_,count=parse_manifest(key,manifest); checked=[]; total=0; seen=set()
    for rec in records:
        if not isinstance(rec,bytes) or len(rec)<HEADER.size+TAG_BYTES:raise FrameError('short authenticated record')
        s,ordinal,n=HEADER.unpack_from(rec)
        if s!=seq or ordinal>=count or ordinal in seen:raise FrameError('foreign or duplicate ordinal')
        if not 0<n<=max_body or len(rec)!=HEADER.size+TAG_BYTES+n:raise FrameError('invalid body length')
        tag=rec[HEADER.size:HEADER.size+TAG_BYTES]
        if not hmac.compare_digest(tag,_tag(key,b'ordinal',manifest+struct.pack('!I',ordinal))):raise FrameError('ordinal authentication failed')
        total+=len(rec)
        if total>max_total:raise FrameError('session byte budget exceeded')
        seen.add(ordinal);checked.append(rec[:HEADER.size]+rec[HEADER.size+TAG_BYTES:])
    return reassemble(checked,seq,count//5,max_body=max_body)

class StateError(ValueError):pass
class EpochState:
    """One local DB per directional epoch key. Open never creates a missing DB.
    Explicit provisioning is exclusive; external key/epoch lifecycle is trusted.
    A malicious valid rollback still cannot be detected by this DB alone.
    """
    def __init__(self,path,key):
        self.path=Path(path).resolve();self.keyid=core.subkey(key,b'ARCIS/epoch-state-id/1')
        self._check()
    @classmethod
    def provision(cls,path,key):
        path=Path(path).resolve()
        fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600);os.close(fd)
        with sqlite3.connect(path) as db:
            db.execute('PRAGMA synchronous=FULL')
            db.execute('CREATE TABLE identity (id BLOB NOT NULL)')
            db.execute('INSERT INTO identity VALUES (?)',(core.subkey(key,b'ARCIS/epoch-state-id/1'),))
            db.execute('CREATE TABLE claims (role TEXT NOT NULL, seq BLOB NOT NULL, PRIMARY KEY(role,seq))')
        return cls(path,key)
    def _connect(self):
        return sqlite3.connect(self.path.as_uri()+'?mode=rw',uri=True,timeout=30)
    def _check(self):
        try:
            db=self._connect()
            try:
                if db.execute('SELECT id FROM identity').fetchall()!=[(self.keyid,)]:raise StateError('state context mismatch')
                db.execute('SELECT role,seq FROM claims LIMIT 1')
            finally:db.close()
        except sqlite3.Error as e:raise StateError('state unavailable; stop epoch') from e
    def claim(self,role,seq):
        if role not in ('send','receive') or type(seq) is not int or not 0<=seq<2**64:raise StateError('invalid claim')
        try:
            db=self._connect()
            try:
                db.execute('PRAGMA synchronous=FULL')
                with db:
                    db.execute('BEGIN IMMEDIATE')
                    if db.execute('SELECT id FROM identity').fetchall()!=[(self.keyid,)]:raise StateError('state context mismatch')
                    db.execute('INSERT INTO claims VALUES (?,?)',(role,seq.to_bytes(8,'big')))
            finally:db.close()
        except sqlite3.IntegrityError as e:raise StateError('duplicate sequence') from e
        except sqlite3.Error as e:raise StateError('state unavailable; stop epoch') from e

class Endpoint:
    """Directional local sender/receiver. Bank hashes must be verified externally.
    Decoder returns plaintext only after an atomic receive claim commits.
    """
    def __init__(self,context,master,state,*,identifiers,banks,labels,artifacts):
        if bank_digest(identifiers,banks,labels,artifacts)!=context.bank_sha:raise StateError('bank context mismatch')
        # Snapshot immutable canonical bank to prevent accidental mutation after validation.
        self.identifiers=tuple(identifiers)
        self.banks={int(i):tuple(tuple(map(int,g)) for g in groups) for i,groups in banks.items()}
        self.key=context.key(master);self.state=state
        if not hmac.compare_digest(state.keyid,core.subkey(self.key,b'ARCIS/epoch-state-id/1')):raise StateError('wrong state for context')
    def encode(self,payload,seq):
        manifest=make_manifest(self.key,seq,len(payload))
        validate_bank(self.identifiers,self.banks,SIZES[len(payload)]//5)
        self.state.claim('send',seq) # burn number before encrypting, even on failure
        protected,configs,groups=core.encode_groups(payload,seq,self.key,self.identifiers,self.banks)
        return manifest,protected,configs,groups
    def pack(self,manifest,groups,**kwargs):
        return authenticated_frames(self.key,manifest,groups,**kwargs)
    def decode(self,manifest,records,hypotheses,embed,**kwargs):
        seq,size,_=parse_manifest(self.key,manifest)
        groups=verify_frames(self.key,manifest,records,**kwargs)
        embedded=embed(groups)
        payload,diag=core.decode_embeddings(embedded,size,seq,self.key,self.banks,hypotheses)
        if len(payload)!=size:raise core.DecodeFailure('payload length mismatch')
        self.state.claim('receive',seq)
        return payload,diag
