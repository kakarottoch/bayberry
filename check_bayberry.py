# -*- coding: utf-8 -*-
"""Read-only Bayberry-LingBot B01 installation audit."""
import csv, hashlib, json, re, sys
from pathlib import Path
from collections import Counter, defaultdict
EXPECTED = {'docs/index.html': '725a80ebe1d67e7aaf30af698cd6b440be6d0827d40a2235e1d578fa2753c287', '.gitignore': 'f72075a7aa3444d417d2948a7d6f6c2ca5d6367d438b526f7ea1f9e8d127c17b', 'data/qc_audit.csv': '52a31d332289a8c9ebc1957747dd24ff6f7e657cdf367fd44232a994645c39ce', 'data/features_B01.pt': '2f91905dd5e660fb74be3a06260e5579de89c1681807ea7303dad5494fa02778', 'data/summary.json': '29eb89deb792fa1e3be27b879d459bdba54b9ec613cea7299cce15a81ec49205', 'data/grade_reversal_review.csv': 'ddee8a6dc83c708e3091d1c014732b0728e0bc00018a7524613fe059ee358527', 'data/track_summary.csv': '97f651f0a4c8dfff5ec6b735bf6a9801b6c42342cd0c8d0e9e0553595fbd406c', 'data/frame_quality_summary.csv': '75df7d061825781d60e8d7ccae5e38b78c0cfdf5424fe2e79d787a7e1d03b24e', 'data/frames.csv': '41fb2690f9a36e27c9f2f1ea632cd16b0caa1db0a52d07dd1faeb1cef592ec97', 'data/baseline_split.csv': 'd1e923a72451983798eca784d91aaaf1c0d6d8b1ff3078740049762915cf188c', 'data/fruit_timeseries.csv': '65841a97ce1f9d8134b81872e14011dca3b58d26217893620207d3942d7677a2', 'tests/test_gallery.py': 'f7aa22a879b919d82c7e8e1bae955fa0a0cf45ec8b17227dee60e5680b3e4fd4', 'setup_windows.bat': 'a4641963739a8df447461fcfefaf19ddb4f60af5080dbee2f32000f820106a99', 'README.md': '89e932ed76925cdf30570427364c502a3df38acd6fd08f3fe15b462677c53890', 'results/B01_retrain/history.csv': 'cb1f1af319168f66e4980737f154c2dbd34232aeeb3aa235fa1e4955eee79794', 'results/B01_retrain/training_manifest.json': '85ad2ff51f1de482462aafa07b960f81bf3946f47ad4a19f6f988c2a480788de', 'results/B01_retrain/pred_internal_test.csv': '1c8268b6cab5d4e781a0ff6e9377c139f047ec3a12aaf13e40ac6daef9d8a792', 'results/B01_retrain/calibration_config.json': 'ddfcff063638147163327d4fc3c3f88e9e9f3da8e2e8cff469449af88ce25ab7', 'results/B01_retrain/pred_val.csv': 'acc40dbe4dab339c66c2263a3151eed61233492770cc9f7cf0322c030030d436', 'results/B01_retrain/metrics.json': 'f04b7651575e3b072c94217a1b1de5c902662456005ad075114709cd7c07d59f', 'results/B01_retrain/calibrated_metrics.json': '30444f40034650878681e298fab331641a9a8f43aa10a59c8ca6839036c9fa4f', 'results/B01_retrain/pred_train.csv': '0597970c62947a6ced95fd2bb49eec72f0fc5a480de055e2adde04142c17d354', 'upgrade_existing.ps1': '5a0a4b59dc3157b7b164ef9e79b086173e607a4ee46dd7d72be3722e2332765d', 'examples/README.md': 'ff6e51ce4ff5521ac44b45f0baf31ec2489865bcaa9b55eb5e0c245bf6234090', 'run_lan_windows.bat': 'f69a814ad178b9cc5a4045c1808aca7942a6759ac90c98db69b627801c74249f', 'src/get_weights.py': 'd9f98e2ce56cbeb0908288baf8afd6819eeb1d805d0be4854ad3bd95625d0a88', 'src/build_examples.py': '18ff91a97781673ac28b9d09f5ff8954b5e3ca154e162646bdfa8aaa443cdcf0', 'src/review_images.py': 'ff1e130f46d2e9719a1c4f4a3d91e03a3b58b3006a8c812c87c4c51f4b1ecef0', 'src/train.py': '50ec15eb45a0285962aef60770bd00589f40f581c0370a79cee2e5446f15b53f', 'src/download_weights.py': '0e208f16f98d5913791e93a887df7aaba29d589ab01cd9e82e4a48504748f523', 'src/calibrate_b01.py': '150bfa83cd0f6467850249a2478c4457d045e1e7be82ebfb92694a3b00de0c62', 'bayberry_app/gallery.py': 'a064bca51d2ecfe4ef5cbaaf21afcc12de0a604e4612368e3c7a21568607333b', 'bayberry_app/gallery.html': 'dfb21aa21da595e3e57b4f6f13b5a2b06b3be925d404fdb94af93c33fd9f389f', 'bayberry_app/app.py': '5926ce524bd1d6e06de29446735a16d3e21614cb3d89e938bfc3a2646855d3f6', 'bayberry_app/model_core.py': '50ec15eb45a0285962aef60770bd00589f40f581c0370a79cee2e5446f15b53f', 'bayberry_app/index.html': '9242d512f10913e971ddd89438b2fdf2a196550e23a6abc78a69e4d4b6485919', 'bayberry_app/data/history.csv': 'cb1f1af319168f66e4980737f154c2dbd34232aeeb3aa235fa1e4955eee79794', 'bayberry_app/data/calibration_config.json': 'ddfcff063638147163327d4fc3c3f88e9e9f3da8e2e8cff469449af88ce25ab7', 'bayberry_app/data/metrics.json': 'f04b7651575e3b072c94217a1b1de5c902662456005ad075114709cd7c07d59f', 'bayberry_app/data/replay.csv': '0fdf321bb0c2deb79f72f475bf16d05bd36ba5a257894668631796bd57b0b2ec', 'bayberry_app/data/calibrated_metrics.json': '30444f40034650878681e298fab331641a9a8f43aa10a59c8ca6839036c9fa4f', 'bayberry_app/data/best_heads.pt': '1d03839bbc3bfed8a3bd58e2b24c01a4f0e351244bc77752107a1cb3213f28a4', 'bayberry_app/README.md': '89e932ed76925cdf30570427364c502a3df38acd6fd08f3fe15b462677c53890', 'run_windows.bat': '7b28e7bfddc7580f8adabd1e2d8f6d821861e0844f2358d37cddb32b24d91620', 'models/README.md': '320cbac278fc4480ee41583cdd9b1f4ac9184c09c167b5fd6e3232607993bbca', 'predict.py': 'ab9a61faaf5aad7573e1298dc48fb1427502b88c5ff345fd432cf0841a0e9c9b', 'requirements.txt': 'adb635a7d82700e402e45ac3ff3add44214fcb5e956142bec012a7aa87411fba', 'configs/decision_thresholds.json': 'ddfcff063638147163327d4fc3c3f88e9e9f3da8e2e8cff469449af88ce25ab7', '.vscode/launch.json': '2f888361ff0cd0eb9df5eb730fe65185785eaba25e7008deb5d061988a2f949c', '.vscode/extensions.json': 'ae8fb4cbb19675b8140ae7dd25e16331a963e5e03fbf23eddd6fc26404711565', '.vscode/settings.json': 'bd5584cae263725ee1d2316ab7378143b678c7dfbba1c42f9194f38c9c066975'}
BACKBONE = 'dca36562cb6b0b34504df6edc18fa282c5ef06fb375c3e91d5487247a1096f9d'
root = Path(sys.argv[1]).expanduser().resolve() if len(sys.argv)>1 else Path(__file__).resolve().parent
images = Path(sys.argv[2]).expanduser().resolve() if len(sys.argv)>2 else root/'images'
lines=[]
def log(s):
    lines.append(str(s));print(s)
def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
log('Bayberry-LingBot B01 read-only audit')
log('Project: '+str(root));log('Image folder: '+str(images))
if not root.is_dir():
    log('ERROR: Project folder does not exist.');sys.exit(2)
missing=[];changed=[];ok=0
for name,sha in EXPECTED.items():
    p=root/name
    if not p.is_file(): missing.append(name)
    elif digest(p)!=sha: changed.append(name)
    else: ok+=1
log(f'Package files: {ok}/{len(EXPECTED)} exact matches; missing={len(missing)}; changed={len(changed)}')
for n in missing:log('MISSING '+n)
for n in changed:log('CHANGED (may be intentional) '+n)
for name,sha in [('weights/lingbot-vision-vit-small/model.pt',BACKBONE),('bayberry_app/data/best_heads.pt',EXPECTED['bayberry_app/data/best_heads.pt'])]:
    p=root/name
    log(('OK ' if p.is_file() and digest(p)==sha else 'MISSING OR HASH MISMATCH ')+name)
log('Windows virtual environment: '+('present' if (root/'.venv/Scripts/python.exe').is_file() else 'MISSING'))
for name in ['data/frames.csv','data/fruit_timeseries.csv','data/baseline_split.csv','bayberry_app/data/replay.csv']:
    p=root/name
    if not p.is_file():continue
    with p.open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    log(f'{name}: {len(rows)} rows; batch={dict(Counter(r.get("batch_id","unknown") for r in rows))}; split={dict(Counter(r["split"] for r in rows if "split" in r))}')
    if name=='data/frames.csv':frames=rows
if (root/'data/frames.csv').is_file():
    idx=defaultdict(list);fallback=defaultdict(list)
    def stripped(name):return re.sub(r'^[a-f0-9]{8}-','',name,flags=re.I).lower()
    if images.is_dir():
        for p in images.rglob('*'):
            if p.is_file() and p.suffix.lower() in {'.jpg','.jpeg','.png','.bmp','.webp','.tif','.tiff'}:
                idx[p.name.lower()].append(p);fallback[stripped(p.name)].append(p)
    try:from PIL import Image
    except ImportError:Image=None
    matched=0;ambiguous=[];absent=[];sizes=Counter();bad=[]
    for row in frames:
        name=row['image_name']; hits=idx[name.lower()] or fallback[stripped(name)]
        if len(hits)==1:
            matched+=1
            if Image:
                try:
                    with Image.open(hits[0]) as im:sizes[str(im.size)]+=1
                    if im.size!=(3840,2160):bad.append(name)
                except Exception as e:bad.append(name+' '+str(e))
        elif hits:ambiguous.append(name)
        else:absent.append(name)
    log(f'Original images: {matched}/{len(frames)} unique matches, {len(absent)} missing, {len(ambiguous)} ambiguous')
    log(f'Image dimensions: {dict(sizes)}' if Image else 'Pillow unavailable; image dimensions not checked')
    for n in absent[:20]:log('IMAGE MISSING '+n)
    for n in ambiguous[:20]:log('IMAGE AMBIGUOUS '+n)
    for n in bad[:20]:log('IMAGE DIMENSION/READ WARNING '+n)
    if Image:log(f'Image dimension/read warnings: {len(bad)}')
log('Runtime imports (current interpreter):')
for name in ('torch','torchvision','lingbot_vision','pandas','numpy','PIL'):
    try:
        mod=__import__(name);log(f'OK {name}: {getattr(mod,"__version__", "installed")}')
        if name=='torch':log(f'CUDA available: {mod.cuda.is_available()}')
    except Exception as e:log(f'FAIL {name}: {e}')
log('Audit checks files, hashes, image names/dimensions and imports; not full real-image inference.')
