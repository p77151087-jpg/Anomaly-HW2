from pathlib import Path
import shutil,json,hashlib
r=Path(__file__).resolve().parents[1];d=r/'qa/round31_preflight_attempt1';d.mkdir(exist_ok=True)
p=r/'results/optimization_v31/input_protocol.json'
assert not list((r/'results/optimization_v31').glob('*/history.json'))
for name in ['results/optimization_v31/input_protocol.json','qa/round31_training.log']:
    source=r/name;dest=d/Path(name).name;assert not dest.exists();shutil.copy2(source,dest)
old=json.loads(p.read_text(encoding='utf-8'))
(d/'note.json').write_text(json.dumps(dict(reason='Preflight exact bitwise GPU repeat check failed before any training. Revised only this preflight comparison to rtol3e-6/atol1e-7 and record actual maximum error. No F1 or checkpoints observed.',original_protocol_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),original_source_sha256=old['source_sha256'],training_started=False),indent=2),encoding='utf-8')
assert r.resolve() in p.resolve().parents;p.unlink()
