from pathlib import Path
import hashlib
from huggingface_hub import hf_hub_download
ROOT=Path(__file__).resolve().parent.parent
DEST=ROOT/'weights/lingbot-vision-vit-small'; DEST.mkdir(parents=True,exist_ok=True)
SHA='dca36562cb6b0b34504df6edc18fa282c5ef06fb375c3e91d5487247a1096f9d'
p=DEST/'model.pt'
if not p.is_file():
    p=Path(hf_hub_download(repo_id='robbyant/lingbot-vision-vit-small',filename='model.pt',local_dir=str(DEST),token=False))
with p.open('rb') as f: actual=hashlib.file_digest(f,'sha256').hexdigest()
if actual!=SHA: raise RuntimeError('Checkpoint hash differs. Copy the exact checkpoint used for original training; do not silently replace it.')
(DEST/'sha256.txt').write_text(actual+'\n')
print('Verified checkpoint:',p)
