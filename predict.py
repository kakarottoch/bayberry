"""Independent inference: no browser, no retraining, no access token."""
import argparse, json, sys, math, csv
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'bayberry_app'))
from app import Engine, Replay, validate_mode
from gallery import image_for, sample

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image',type=Path);p.add_argument('--box',nargs=4,type=float,action='append',help='Normalized x1 y1 x2 y2; repeat for multiple fruits')
    p.add_argument('--sample',nargs=3,metavar=('BATCH','FRAME_ZERO_BASED','FRUIT_ID'));p.add_argument('--images',type=Path);p.add_argument('--mode',choices=['v1','v11'],default='v11');p.add_argument('--device',default='auto');p.add_argument('--out',type=Path,default=ROOT/'runs/predict');a=p.parse_args()
    if bool(a.image)==bool(a.sample):p.error('Choose exactly one of --image or --sample')
    meta={}
    if a.sample:
        if a.box:p.error('--sample uses original annotation; do not supply --box')
        b,f,fruit=a.sample;f=int(f);r=Replay(ROOT,a.images);_,row=sample(r,b,f,fruit,a.mode);im=image_for(r,b,f);boxes=[row['box']];meta={'sample':a.sample,'truth':row['truth'],'truth_defects':row['truth_defects'],'defect_mask':row['defect_mask'],'cached_grade':row['grade']}
    else:
        with Image.open(a.image) as raw:im=ImageOps.exif_transpose(raw).convert('RGB')
        boxes=a.box or [[0,0,1,1]]
        if not a.box:print('Whole image treated as ONE fruit. Use a tight crop or --box for multiple fruits.')
    if not 1<=len(boxes)<=24 or any(not all(math.isfinite(x) for x in b) or not(0<=b[0]<b[2]<=1 and 0<=b[1]<b[3]<=1) for b in boxes):p.error('Invalid normalized boxes')
    e=Engine(ROOT,a.device);rows=e.predict(im,boxes,a.mode);a.out.mkdir(parents=True,exist_ok=True)
    result=dict(source='fresh_local_inference',mode=a.mode,device=str(e.device),source_size=list(im.size),note='Research prototype, not a commercial grade or safety determination.',**meta,rows=rows)
    (a.out/'prediction.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    with (a.out/'prediction.csv').open('w',encoding='utf-8-sig',newline='') as f:
        cols=['fruit_id','grade','bqi','defects','box','roi_px']+['grade_'+k for k in rows[0]['grade_scores']]+['defect_'+k for k in rows[0]['defect_scores']];w=csv.DictWriter(f,fieldnames=cols);w.writeheader()
        for r in rows:w.writerow({**{k:r[k] for k in cols[:6]},**{'grade_'+k:v for k,v in r['grade_scores'].items()},**{'defect_'+k:v for k,v in r['defect_scores'].items()}})
    preview=im.copy();preview.thumbnail((1600,1200));d=ImageDraw.Draw(preview);W,H=preview.size
    for r in rows:
        x,y,u,v=[t*(H if i%2 else W) for i,t in enumerate(r['box'])];d.rectangle((x,y,u,v),outline='#19ce93',width=max(2,W//400));d.text((x,max(0,y-14)),f"{r['fruit_id']}  BQI {r['bqi']:.1f}",fill='white',stroke_width=2,stroke_fill='black')
    preview.save(a.out/'annotated.jpg',quality=92);print(json.dumps(result,ensure_ascii=False,indent=2));print('Saved:',a.out.resolve())
if __name__=='__main__':main()
