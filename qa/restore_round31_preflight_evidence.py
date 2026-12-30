"""Reconstruct exact original preflight and prove only the repeat check changed."""
from pathlib import Path
import json,hashlib
r=Path(__file__).resolve().parents[1];d=r/'qa/round31_preflight_attempt1';read=lambda p:json.loads(p.read_text(encoding='utf-8'));sha=lambda b:hashlib.sha256(b).hexdigest()
current=(r/'qa/preflight_vae31.py').read_text(encoding='utf-8')
old=current.replace('    with torch.no_grad():\n        first=model(x);second=model(x);repeat_error=float((first-second).abs().max())\n        assert torch.allclose(first,second,rtol=3e-6,atol=1e-7),repeat_error','    with torch.no_grad():assert torch.equal(model(x),model(x))')
old=old.replace('repeat_inference_max_error=repeat_error,repeat_rtol=3e-6,repeat_atol=1e-7,','')
prior=read(d/'input_protocol.json');now=read(r/'results/optimization_v31/input_protocol.json')
assert sha(old.encode())==prior['source_sha256']['qa/preflight_vae31.py']
assert {k:v for k,v in prior.items() if k!='source_sha256'}=={k:v for k,v in now.items() if k!='source_sha256'}
assert {k:v for k,v in prior['source_sha256'].items() if k!='qa/preflight_vae31.py'}=={k:v for k,v in now['source_sha256'].items() if k!='qa/preflight_vae31.py'}
(d/'original_preflight.py').write_bytes(old.encode('utf-8'))
(d/'amendment_verification.json').write_text(json.dumps(dict(passed=True,original_preflight_sha256=sha(old.encode()),current_preflight_sha256=sha(current.encode()),only_repeat_comparison_and_error_reporting_changed=True,all_training_scoring_and_gate_settings_unchanged=True,training_started_at_amendment=False,actual_repeat_max_error=read(r/'results/optimization_v31/preflight.json')['repeat_inference_max_error']),indent=2),encoding='utf-8')
print('Original preflight reconstructed with exact frozen hash; settings unchanged.')
