"""Download public official checkpoint anonymously; no access request or token."""
from pathlib import Path
import argparse, hashlib
from huggingface_hub import hf_hub_download

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='weights/lingbot-vision-vit-small');p.add_argument('--revision',default=None);a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    path=Path(hf_hub_download(repo_id='robbyant/lingbot-vision-vit-small',filename='model.pt',local_dir=str(out),token=False,revision=a.revision))
    with path.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
    (out/'sha256.txt').write_text(digest+'\n',encoding='utf-8')
    print(f'Checkpoint: {path.resolve()}\nSHA256: {digest}\nNo login required. Keep this file for offline use.')
if __name__=='__main__':main()
