"""Repeat our authored notebook in an empty workspace before publishing it."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import argparse,hashlib,json,subprocess,sys,shutil
from cp22_data import BUILD,ROOT,sha,dump
from replay_cp24 import txt_hash


def check(name):
    package=ROOT/'work/review'/name;expected=BUILD/name
    original=expected/'results.zip';manifest=json.loads((expected/'manifest.json').read_text())
    archive=package/(name+'-source.zip');notebook=package/'main.ipynb'
    cells=json.loads(notebook.read_text(encoding='utf8'))['cells']
    assert [c['cell_type'] for c in cells]==['markdown','code']
    code=''.join(cells[-1]['source'])
    assert sha(archive) in code and 'wevis/src/replay_' in code
    with ZipFile(archive) as shared:
        assert shared.testzip() is None
        assert len(shared.namelist())==len(set(shared.namelist()))
        for n in shared.namelist():
            p=Path(n)
            if p.is_absolute() or '..' in p.parts or p.suffix in {'.pt','.pth','.pem','.key','.zip'}:raise ValueError(n)
    with TemporaryDirectory(dir=package.parent,prefix='verify-'+name+'-') as d:
        d=Path(d);shutil.copyfile(archive,d/archive.name);shutil.copyfile(notebook,d/notebook.name)
        subprocess.run([sys.executable,'-I','-X','utf8','-c',code],cwd=d,check=True)
        rebuilt=d/(name+'-replay')/'wevis/build/results.zip'
        with ZipFile(rebuilt) as a,ZipFile(original) as b:
            assert sorted(a.namelist())==sorted(b.namelist()) and len(a.namelist())==1000
            assert all(a.read(n)==b.read(n) for n in a.namelist())
            assert txt_hash(a)==manifest['submission_txt']
        assert sha(rebuilt)==sha(original)==manifest['result_sha']
        status=dict(version=name,notebook=sha(notebook),source=sha(archive),results=sha(original),txt=manifest['submission_txt'],images=1000)
        dump(package/'verified.json',status);print('OK',json.dumps(status),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name');check(p.parse_args().name)
