from pathlib import Path
import json,pytest
from run_final import validate_release
from narcis.confirmatory_runner import file_sha

def test_gate(tmp_path):
    pkg=tmp_path/'pkg';pkg.mkdir();r=tmp_path/'receipt';r.mkdir();auth=tmp_path/'auth.json'
    for p,s in [(pkg/'FREEZE_PROTOCOL.md','spec'),(pkg/'FINAL_EMISSION_PLAN.json','{}'),(r/'EMISSION_PLAN.json','{}'),(r/'DETECTOR.json','{}')]:p.write_text(s)
    (pkg/'SHA256_FINAL.json').write_text(json.dumps({'FREEZE_PROTOCOL.md':file_sha(pkg/'FREEZE_PROTOCOL.md')}))
    rec=dict(status='READY_FOR_INDEPENDENT_GATE_REVIEW',confirmatory_authorized=False,emission_plan_sha=file_sha(r/'EMISSION_PLAN.json'),detector_sha=file_sha(r/'DETECTOR.json'),specification_sha=file_sha(pkg/'FREEZE_PROTOCOL.md'),source_manifest_sha=file_sha(pkg/'SHA256_FINAL.json'))
    (r/'FREEZE_RECEIPT.json').write_text(json.dumps(rec));auth.write_text('{}')
    with pytest.raises(ValueError):validate_release(pkg,r,auth)
    auth.write_text(json.dumps(dict(schema='ARCIS-P4-RELEASE-1',receipt_sha=file_sha(r/'FREEZE_RECEIPT.json'),decision='GO_SCOPED_CONFIRMATORY')));assert validate_release(pkg,r,auth)[0]==rec
    (r/'DETECTOR.json').write_text('{"changed":true}')
    with pytest.raises(ValueError):validate_release(pkg,r,auth)
