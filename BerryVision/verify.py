from pathlib import Path
import hashlib
root=Path(__file__).resolve().parent
items=(root/'SHA256SUMS').read_text(encoding='utf-8').splitlines()
for line in items:
    digest,path=line.split('  ',1)
    p=(root/path).resolve()
    if not p.is_relative_to(root) or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:
        raise SystemExit('Checksum mismatch: '+path)
print('Verified',len(items),'files.')
