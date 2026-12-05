"""Data-free combinatorial audit of existing and candidate codebook. No holdout access."""
import json, math
from fractions import Fraction
from pathlib import Path
from narcis import perm_rrns_core as c
from permutation_audit import balanced_candidate, counts

def audit():
    old=tuple(tuple(c.mr_unrank(5,r)) for r in range(64)); new=balanced_candidate()
    configs={b:c.config(b) for b in (24,28,48,52)}
    mods=sorted({m for cfg in configs.values() for m in cfg.moduli})
    prefixes=sorted({m%64 for m in mods if m%64})
    def imbalance(p,j):
        table=counts(p[:j]); return max(max(row)-min(row) for row in table)
    def position_tv(p,j):
        return max(sum(abs(Fraction(n,j)-Fraction(1,5)) for n in row)/2 for row in counts(p[:j]))
    def exact_residue_marginal(cfg,m,p):
        # Uniform integer source on [0,B); not a claim about real ciphertexts.
        q,r=divmod(cfg.bound,m);tab=[[0]*5 for _ in range(5)]
        for v in range(m):
            weight=q+int(v<r)
            for i,x in enumerate(p[v%64]):tab[i][x]+=weight
        return max(sum(abs(Fraction(n,cfg.bound)-Fraction(1,5)) for n in row)/2 for row in tab)
    for j in range(1,65):
        assert all(n in (j//5,(j+4)//5) for row in counts(new[:j]) for n in row)
    records=[{'prefix':j,'old_gap':imbalance(old,j),'new_gap':imbalance(new,j),'old_tv':float(position_tv(old,j)),'new_tv':float(position_tv(new,j))} for j in range(1,65)]
    marginal=[]
    for b,cfg in configs.items():
        for m in cfg.moduli:
            a=exact_residue_marginal(cfg,m,old);z=exact_residue_marginal(cfg,m,new)
            marginal.append({'block_bytes':b,'modulus':m,'old_max_position_tv':float(a),'candidate_max_position_tv':float(z),'candidate_no_worse':z<=a})
    return {'scope':'exact combinatorial audit under uniform integer block model, not steganalysis or visual validation','moduli':mods,'partial_prefixes':prefixes,'all_prefixes_optimal':True,'candidate_ranks':[c.mr_rank(p) for p in new],'prefixes':records,'marginals':marginal,'summary':{'prefix_count':64,'actual_partial_prefix_count':len(prefixes),'old_max_gap':max(x['old_gap'] for x in records),'candidate_max_gap':max(x['new_gap'] for x in records),'old_full_tv':records[-1]['old_tv'],'candidate_full_tv':records[-1]['new_tv'],'modulus_configuration_count':len(marginal),'candidate_no_worse_count':sum(x['candidate_no_worse'] for x in marginal),'old_max_marginal_tv':max(x['old_max_position_tv'] for x in marginal),'candidate_max_marginal_tv':max(x['candidate_max_position_tv'] for x in marginal)}}
if __name__=='__main__':
    r=audit();Path(__file__).with_name('CODEBOOK_PREFIX_AUDIT.json').write_text(json.dumps(r,indent=2)+'\n'); print(json.dumps(r['summary'],indent=2))
