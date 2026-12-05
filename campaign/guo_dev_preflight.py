"""Development-only feasibility check of independent PZM+SA-PQE reproduction.
No VOC descriptors or confirmatory outcomes computed.
"""
import json,hashlib,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
from narcis import guo_ping_component as g, pzm_candidate as p
from narcis.confirmatory_runner import payload_for
from narcis.development_runner import atomic_write

def main(caltech_root,output):
    root=Path(caltech_root);paths=sorted(x for x in root.rglob('*') if x.is_file() and x.suffix.lower() in {'.jpg','.jpeg','.png','.bmp','.tif','.tiff','.pgm'})
    if len(paths)!=9144:raise ValueError('Caltech size mismatch')
    order=np.random.default_rng(181).permutation(len(paths));ids=list(map(int,np.concatenate([order[:1500],order[8500:]])[:2000]))
    def images():
        for i in ids:
            with Image.open(paths[i]) as im:yield im.convert('RGB')
    start=time.perf_counter();feat=p.extract(images());bits,stability=g.quantize(feat);n=len(np.unique(bits,axis=0))
    report=dict(scope='development only; PZM magnitude and numerical choices independent, not authors-certified',images=len(ids),distinct_binary_vectors=n,dimensions=128,delta=40,W=128,feature_min=float(feat.min()),feature_max=float(feat.max()),stability_min=float(stability.min()),stability_max=float(stability.max()),features_sha256=hashlib.sha256(feat.tobytes()).hexdigest(),seconds=time.perf_counter()-start,rows=[])
    if n<256:report['status']='INSUFFICIENT_DISTINCT_VECTORS_AT_L8';report['reason']='Do not silently tune scale or delta on external data'
    else:
        try:cid=g.fit(feat,8)
        except ValueError as e:report.update(status='CID_REJECTED',reason=str(e))
        else:
            for i,size in enumerate((8,32,64)):
                payload=payload_for(i,size);tx=g.encode(payload,cid);out=g.decode(feat[list(tx)],cid)
                report['rows'].append(dict(payload_bytes=size,images=len(tx),exact=out==payload))
            report['status']='PASS_SCOPED_DEVELOPMENT' if all(r['exact'] for r in report['rows']) else 'CLEAN_FAILURE'
    atomic_write(output,json.dumps(report,indent=2,allow_nan=False).encode());print(json.dumps(report,indent=2));return report
if __name__=='__main__':main(*sys.argv[1:])
