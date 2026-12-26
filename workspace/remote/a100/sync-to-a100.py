"""Upload an explicit source snapshot without overwriting changed remote files."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[3]
HOST = 'fdu-a100-80g'
REMOTE = '/inspire/hdd/project/fdu-llm-26-fall/public/junyii37/llm-26-fall'
SUFFIXES = {'.py', '.ipynb', '.json', '.jsonl', '.toml', '.lock', '.txt',
            '.md', '.yaml', '.yml', '.sh', '.csv'}
SKIP = {'.venv', '.git', '__pycache__', '.pytest_cache', 'outputs', 'runs', 'build', 'downloads'}
names = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().split('\0')
selected = {n for n in names if n and (Path(n).suffix in SUFFIXES or
            Path(n).name in {'.python-version', '.gitignore', '.gitattributes'})}
for directory in ('workspace/assignments', 'workspace/remote/a100'):
    for p in (ROOT / directory).rglob('*'):
        rel = p.relative_to(ROOT)
        if p.is_file() and not p.is_symlink() and not (set(rel.parts) & SKIP):
            if p.suffix in SUFFIXES or p.name in {'.python-version', '.gitignore', '.gitattributes'}:
                selected.add(str(rel))
selected = sorted(n for n in selected if (ROOT / n).is_file() and not (ROOT / n).is_symlink())
manifest = {n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest() for n in selected}
out = ROOT / 'workspace/remote/a100/build'
out.mkdir(parents=True, exist_ok=True)
archive = out / 'source.tar.gz'
with tarfile.open(archive, 'w:gz') as tar:
    for n in selected:
        tar.add(ROOT / n, arcname=n, recursive=False)
    data = json.dumps(manifest, indent=2).encode()
    item = tarfile.TarInfo('.a100-source-manifest.json')
    item.size, item.mode = len(data), 0o600
    tar.addfile(item, io.BytesIO(data))
subprocess.run(['ssh', HOST, 'umask 077; mkdir -p /home/junyii37; chmod 700 /home/junyii37'], check=True)
subprocess.run(['scp', str(archive), HOST + ':/home/junyii37/a100-source.tar.gz'], check=True)
remote_script = r'''
import hashlib, json, tarfile
from pathlib import Path
root = Path('/inspire/hdd/project/fdu-llm-26-fall/public/junyii37/llm-26-fall')
old_path = root / '.a100-source-manifest.json'
old = json.loads(old_path.read_text()) if old_path.exists() else {}
with tarfile.open('/home/junyii37/a100-source.tar.gz', 'r:gz') as tar:
    manifest = json.load(tar.extractfile('.a100-source-manifest.json'))
    conflicts = [n for n, h in manifest.items() if (root/n).exists() and
                 hashlib.sha256((root/n).read_bytes()).hexdigest() not in (h, old.get(n))]
    if conflicts:
        raise SystemExit('Remote edits preserved; upload blocked: ' + ', '.join(conflicts[:10]))
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    tar.extractall(root)
    for n, h in manifest.items():
        assert hashlib.sha256((root/n).read_bytes()).hexdigest() == h, n
print('Uploaded and SHA-256 verified:', len(manifest), 'files')
print('Remote workspace:', root)
'''
subprocess.run(['ssh', HOST, 'umask 077; python3 -'], input=remote_script.encode(), check=True)
print('Source archive bytes:', archive.stat().st_size)
