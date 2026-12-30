"""Fetch immutable official DRAEM sources and DTD textures into this workspace."""
from pathlib import Path
import hashlib, json, tarfile, urllib.request
ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'reference/draem_official'
CACHE=ROOT/'.cache/draem17'
FILES=['model_unet.py','loss.py','perlin.py','data_loader.py','train_DRAEM.py','test_DRAEM.py','LICENSE','README.md','requirements.txt']
def get(url):
    with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'AD-HW2-research'}),timeout=60) as r:return r.read()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    DEST.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
    manifest=DEST/'manifest.json'
    if not manifest.exists():
        commit=json.loads(get('https://api.github.com/repos/VitjanZ/DRAEM/commits/main'))['sha']
        for name in FILES:
            (DEST/name).write_bytes(get(f'https://raw.githubusercontent.com/VitjanZ/DRAEM/{commit}/{name}'))
        manifest.write_text(json.dumps(dict(repository='https://github.com/VitjanZ/DRAEM',commit=commit,sha256={n:sha(DEST/n) for n in FILES}),indent=2),encoding='utf-8')
    else:
        m=json.loads(manifest.read_text());assert all(sha(DEST/n)==d for n,d in m['sha256'].items())
    archive=CACHE/'dtd-r1.0.1.tar.gz'
    if not archive.exists():
        url='https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz'
        with urllib.request.urlopen(url,timeout=60) as r,archive.with_suffix('.part').open('wb') as f:
            count=0
            while block:=r.read(4*1024*1024):
                f.write(block);count+=len(block)
                if count%(64*1024*1024)==0:print('DTD downloaded MB',count//1024//1024,flush=True)
        archive.with_suffix('.part').replace(archive)
    images=CACHE/'dtd/images'
    if not images.exists():
        with tarfile.open(archive) as t:
            for member in t:
                if not member.isfile() or not member.name.startswith('dtd/images/') or not member.name.endswith('.jpg'):continue
                target=(CACHE/member.name).resolve()
                assert target.is_relative_to(CACHE.resolve())
                target.parent.mkdir(parents=True,exist_ok=True)
                with t.extractfile(member) as src,target.open('wb') as dst:dst.write(src.read())
    paths=sorted(images.glob('*/*.jpg'));assert len(paths)==5640
    (CACHE/'dtd_manifest.json').write_text(json.dumps(dict(url='https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz',archive_sha256=sha(archive),image_count=len(paths),images=[dict(path=p.relative_to(CACHE).as_posix(),sha256=sha(p)) for p in paths]),indent=2),encoding='utf-8')
    print('Official sources and 5640 DTD images ready',flush=True)
if __name__=='__main__':main()
