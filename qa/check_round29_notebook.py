"""Execute three read-only result cells and retain their genuine stdout."""
from pathlib import Path
import ast
import contextlib
import hashlib
import io
import json
import os
import nbformat

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / 'submission/AD_HW2_Robust_Geometry.ipynb'
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    os.chdir(ROOT)
    verification = ROOT / 'results/optimization_v29/verification.json'
    before = sha(verification)
    n = nbformat.read(PATH, as_version=4)
    nbformat.validate(n)
    namespace = {'__name__': '__main__'}
    count = 0
    for c in n.cells:
        if c.cell_type != 'code':
            continue
        tree = ast.parse(c.source)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [node.module] if isinstance(node, ast.ImportFrom) else [x.name for x in node.names]
                assert set(names) <= {'pathlib', 'json', 'hashlib'}
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    assert node.func.id not in {'exec', 'eval', 'compile', 'open', '__import__'}
                if isinstance(node.func, ast.Attribute):
                    assert node.func.attr not in {'write_text', 'write_bytes', 'unlink', 'rename', 'replace', 'mkdir'}
        capture = io.StringIO()
        with contextlib.redirect_stdout(capture):
            exec(compile(tree, str(PATH), 'exec'), namespace)
        count += 1
        c.execution_count = count
        c.outputs = [nbformat.v4.new_output('stream', name='stdout', text=capture.getvalue())]
    assert count == 3 and before == sha(verification)
    nbformat.validate(n)
    nbformat.write(n, PATH)
    proof = dict(passed=True, code_cells_executed=count, neural_training=False, official_test_loaded=False,
                 notebook_sha256=sha(PATH), source_sha256=sha(Path(__file__)),
                 experiment_verification_sha256=sha(verification))
    (ROOT / 'qa/round29_notebook_verification.json').write_text(json.dumps(proof, indent=2), encoding='utf-8')
    print(json.dumps(proof))


if __name__ == '__main__':
    main()
