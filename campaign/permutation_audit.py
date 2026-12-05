"""Combinatorial diagnostic, no data or fresh outcomes used. Not a codebook change."""
import json,itertools,math
from pathlib import Path
from narcis import perm_rrns_core as c

def counts(perms):return [[sum(p[i]==j for p in perms) for j in range(5)] for i in range(5)]
def balanced_candidate():
    # Orbits under cyclic relabeling: each complete orbit contributes one count
    # to every (position, item) pair. Four distinct extra cyclic shifts add 0/1.
    allp=set(itertools.permutations(range(5)));orbits=[]
    while allp:
        p=min(allp);orbit=tuple(tuple((x+j)%5 for x in p) for j in range(5))
        assert len(set(orbit))==5 and set(orbit)<=allp
        allp.difference_update(orbit);orbits.append(orbit)
    candidate=tuple(p for orbit in orbits[:12] for p in orbit)+orbits[12][:4]
    assert len(candidate)==len(set(candidate))==64
    assert all(n in (12,13) for row in counts(candidate) for n in row)
    return candidate
if __name__=='__main__':
    p=balanced_candidate();ranks=[c.mr_rank(x) for x in p]
    assert all(tuple(c.mr_unrank(5,i))==x for i,x in zip(ranks,p))
    report={'scope':'combinatorial analysis; idealized uniform permutation null, not an empirical steganalysis; alternative is NOT installed in core', 'current':counts(c.PERMS),'candidate':counts(p),'candidate_ranks':ranks,'minimum_tv_vs_uniform_S5_for_any_distribution_supported_on_64_permutations':56/120,'fixed_bits':math.floor(math.log2(120))}
    Path('PERMUTATION_AUDIT.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
