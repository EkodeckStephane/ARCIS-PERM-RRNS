"""Preflight sufficient condition for the frozen global-position schedule."""
from numbers import Integral

def validate_bank(identifiers,banks,required_groups,*,k=8,g=5,labels=None,require_full_partition=False):
    if required_groups<=0 or set(banks)!=set(range(k)):
        raise ValueError('invalid bank labels or capacity')
    if len(set(identifiers))!=len(identifiers):raise ValueError('duplicate identifier')
    if labels is not None and (len(labels)!=len(identifiers) or any(not isinstance(x,Integral) or not 0<=x<k for x in labels)):
        raise ValueError('invalid visual labels')
    seen=set()
    for label in range(k):
        if len(banks[label])<required_groups:raise ValueError('insufficient groups')
        for group in banks[label]:
            if len(group)!=g or len(set(group))!=g:raise ValueError('invalid group')
            for i in group:
                if not isinstance(i,Integral) or not 0<=i<len(identifiers):raise ValueError('invalid cover index')
                if labels is not None and labels[i]!=label:raise ValueError('cover belongs to wrong visual class')
                if i in seen:raise ValueError('overlapping groups')
                seen.add(i)
    if require_full_partition and len(seen)!=len(identifiers):raise ValueError('incomplete bank partition')
    return {'labels':k,'required_groups':required_groups,'minimum_groups':min(map(len,banks.values())),'distinct_bank_covers':len(seen)}
