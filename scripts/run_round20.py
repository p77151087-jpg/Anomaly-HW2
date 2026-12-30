"""Execute controlled resolution/source experiments then independent audit."""
from pathlib import Path
import subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__':
    for script,args in [('qa/preflight_draem20.py',[]),('draem_v20.py',['run']),('scripts/check_round20.py',[])]:
        subprocess.run([sys.executable,str(ROOT/script),*args],check=True,cwd=ROOT)
