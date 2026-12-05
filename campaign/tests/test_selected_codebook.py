import hashlib,json
from narcis import perm_rrns_core as c
from permutation_audit import balanced_candidate

def test_frozen_codebook():
    assert c.CODEBOOK_ID=="ARCIS-CYCLIC-PREFIX-64"
    assert c.PERMS==balanced_candidate()
    assert hashlib.sha256(json.dumps(c.PERMS,separators=(",",":")).encode()).hexdigest()=="5a4328ad58fc4885ce362cddb4c14e7c236dda417cfb6534bfb47705359fd0f7"

def test_every_prefix_position_balance():
    for q in range(1,65):
        for i in range(5):
            counts=[sum(p[i]==j for p in c.PERMS[:q]) for j in range(5)]
            assert min(counts)==q//5 and max(counts)==(q+4)//5
