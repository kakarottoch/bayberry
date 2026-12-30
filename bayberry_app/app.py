"""Bayberry-LingBot local research demo. Uses the real frozen backbone and trained head.
No automatic fruit detection. Phone photo input uses the OS file/camera picker.
"""
import argparse, base64, hashlib, io, json, math, re, threading, webbrowser
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit, parse_qs
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
from gallery import image_for, box_crop, jpeg, sample, search
from model_core import Heads, grade_probs, load_visual_model, pooled_features, GRADES, DEFECTS

HERE=Path(__file__).resolve().parent
DATA=HERE/'data'
CAL=json.loads((DATA/'calibration_config.json').read_text(encoding='utf-8'))
CUTS=np.asarray(CAL['grade_cutpoints']); TH=np.asarray([CAL['defect_thresholds'][d] for d in DEFECTS])
MEAN=np.asarray([.485,.456,.406],dtype=np.float32); STD=np.asarray([.229,.224,.225],dtype=np.float32)
MAX_BODY=35*1024*1024
Image.MAX_IMAGE_PIXELS=40_000_000

def result(p,q,mode):
    p=np.asarray(p,dtype=float);q=np.asarray(q,dtype=float)
    e=float(p@np.arange(4)); grade=int(np.searchsorted(CUTS,e,side='right')) if mode=='v11' else int(p.argmax())
    thresholds=TH if mode=='v11' else np.full(6,.5)
    return dict(grade=GRADES[grade],grade_scores=dict(zip(GRADES,p.tolist())),bqi=100*(1-e/3),defect_scores=dict(zip(DEFECTS,q.tolist())),defects=[d for d,s,t in zip(DEFECTS,q,thresholds) if s>=t],thresholds=dict(zip(DEFECTS,thresholds.tolist())))

def crop_tensor(im,box,size):
    W,H=im.size; x1,y1,x2,y2=box
    coords=(max(0,math.floor(x1*W)),max(0,math.floor(y1*H)),min(W,math.ceil(x2*W)),min(H,math.ceil(y2*H)))
    if coords[2]-coords[0]<8 or coords[3]-coords[1]<8: raise ValueError('单果框太小，至少8×8像素；建议尽量近距离拍摄。')
    crop=ImageOps.pad(im.crop(coords),(size,size),method=Image.Resampling.BICUBIC,color=tuple(int(v*255) for v in MEAN))
    a=np.asarray(crop,dtype=np.float32)/255.
    return torch.from_numpy(((a-MEAN)/STD).transpose(2,0,1)),[coords[2]-coords[0],coords[3]-coords[1]]

class Engine:
    def __init__(self,root,device):
        self.root=root; self.device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if device=='auto' else device)
        self.checkpoint=torch.load(DATA/'best_heads.pt',map_location='cpu',weights_only=True)
        if self.checkpoint.get('scope')!='B01_only':raise ValueError('Expected B01-only retrained head')
        if self.checkpoint['grade_names']!=GRADES or self.checkpoint['defect_names']!=DEFECTS: raise ValueError('模型标签不一致')
        self.head=Heads(self.checkpoint['dim']).eval();self.head.load_state_dict(self.checkpoint['heads']);self.head.to(self.device)
        self.model=None;self.dtype=None;self.lock=threading.Lock()
    def load(self):
        folder=self.root/'weights/lingbot-vision-vit-small'; file=folder/'model.pt'
        if not file.is_file(): raise FileNotFoundError('未找到原工程 weights/lingbot-vision-vit-small/model.pt，请保留已有权重。')
        with file.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
        if digest!=self.checkpoint['weight_sha256']: raise ValueError('骨干权重SHA256与训练记录不一致，请使用原训练权重。')
        self.model,self.dtype=load_visual_model(folder,self.device)
    @torch.inference_mode()
    def predict(self,im,boxes,mode):
        with self.lock:
            if self.model is None:self.load()
            crops=[crop_tensor(im,b,self.checkpoint['size']) for b in boxes]
            feats=torch.cat([pooled_features(self.model,torch.stack([c[0] for c in crops[i:i+4]]),self.device,self.dtype) for i in range(0,len(crops),4)])
            g,d=self.head(feats.to(self.device));p=grade_probs(g).cpu().numpy();q=d.sigmoid().cpu().numpy()
            return [dict(result(pi,qi,mode),fruit_id=f'ROI-{i+1:02}',box=b,roi_px=crops[i][1]) for i,(pi,qi,b) in enumerate(zip(p,q,boxes))]

class Replay:
    def __init__(self,root,images=None):
        self.df=pd.read_csv(DATA/'replay.csv',low_memory=False).fillna('')
        assert self.df.batch_id.eq('B01').all() and len(self.df)==12735, 'B01-only replay required'
        self.groups={(b,int(f)):g for (b,f),g in self.df.groupby(['batch_id','frame_index'],sort=False)}
        self.image_index={};self.fallback={}
        images=Path(images).expanduser().resolve() if images else root/'images'
        self.images=images
        if images.is_dir():
            for p in images.rglob('*'):
                if p.is_file() and p.suffix.lower() in {'.jpg','.jpeg','.png','.webp','.tif','.tiff'}:
                    self.image_index.setdefault(p.name.lower(),[]).append(p);self.fallback.setdefault(re.sub(r'^[a-f0-9]{8}-','',p.name,flags=re.I).lower(),[]).append(p)
    def frame(self,b,f,mode):
        g=self.groups[b,f]; a=g.iloc[0]; rows=[]
        for r in g.to_dict('records'):
            out=result([r['prob_grade_'+x] for x in GRADES],[r['prob_'+x] for x in DEFECTS],mode)
            rows.append(dict(out,fruit_id=r['fruit_id'],box=[r[x]/100 for x in ['x1_pct','y1_pct','x2_pct','y2_pct']],truth=r['grade'],truth_defects=r['raw_defects'],defect_mask=int(r['defect_mask']),split=r['split']))
        return dict(batch=b,frame=f,elapsed_min=float(a.elapsed_min),capture_time=str(a.capture_time),image_name=str(a.image_name),source_size=[int(a.source_width_px),int(a.source_height_px)],has_image=self.path(b,f) is not None,rows=rows)
    def path(self,b,f):
        name=str(self.groups[b,f].iloc[0].image_name);hits=self.image_index.get(name.lower(),[]) or self.fallback.get(re.sub(r'^[a-f0-9]{8}-','',name,flags=re.I).lower(),[])
        return hits[0] if len(hits)==1 else None
    def trajectory(self,b,fruit,mode):
        g=self.df[self.df.batch_id==b]
        if fruit!='all':g=g[g.fruit_id==fruit]
        if g.empty:raise ValueError('未找到轨迹')
        scores=g[['prob_grade_'+x for x in GRADES]].to_numpy(float);expected=scores@np.arange(4);pred=np.searchsorted(CUTS,expected,side='right') if mode=='v11' else scores.argmax(1)
        out=g.assign(pred=pred,truth=g.grade.map({s:i for i,s in enumerate(GRADES)}),bqi=100*(1-expected/3)).groupby('frame_index',sort=True).agg(hours=('elapsed_min','mean'),bqi=('bqi','mean'),truth=('truth','mean'),pred=('pred','mean')).reset_index();out.hours/=60
        return out.round(4).to_dict('records')

def validate_mode(mode):
    if mode not in ['v1','v11']:raise ValueError('未知判定规则')
    return mode

def make_handler(engine,replay):
    class Handler(BaseHTTPRequestHandler):
        def send_bytes(self,content,kind,status=200):
            self.send_response(status);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(content)));self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.end_headers();self.wfile.write(content)
        def j(self,obj,status=200):self.send_bytes(json.dumps(obj,ensure_ascii=False,allow_nan=False).encode(),'application/json; charset=utf-8',status)
        def do_GET(self):
            u=urlsplit(self.path); a=parse_qs(u.query);v=lambda k,default: a.get(k,[default])[0]
            try:
                if u.path=='/':return self.send_bytes((HERE/'index.html').read_bytes(),'text/html; charset=utf-8')
                if u.path=='/gallery':return self.send_bytes((HERE/'gallery.html').read_bytes(),'text/html; charset=utf-8')
                if u.path=='/api/gallery':
                    filters={k:vals[0] for k,vals in a.items()};validate_mode(filters.get('mode','v11'));return self.j(search(replay,filters,GRADES,DEFECTS,CUTS,TH))
                if u.path=='/api/image-status':
                    counts={b:dict(total=sum(k[0]==b for k in replay.groups),matched=sum(k[0]==b and replay.path(*k) is not None for k in replay.groups)) for b in ['B01']}
                    return self.j(dict(counts=counts,folder=str(replay.images)))
                if u.path=='/api/info':return self.j(dict(device=str(engine.device),counts={'B01':1415},model='LingBot-Vision Small · B01-only retrain',weights_present=(engine.root/'weights/lingbot-vision-vit-small/model.pt').is_file()))
                if u.path=='/api/metrics':return self.j(dict(original=json.loads((DATA/'metrics.json').read_text(encoding='utf-8')),calibrated=json.loads((DATA/'calibrated_metrics.json').read_text(encoding='utf-8')),history=pd.read_csv(DATA/'history.csv').to_dict('records')))
                b=v('batch','B01');f=int(v('frame','0'));mode=validate_mode(v('mode','v1'))
                if u.path=='/api/frame':return self.j(replay.frame(b,f,mode))
                if u.path=='/api/trajectory':return self.j(replay.trajectory(b,v('fruit','all'),mode))
                if u.path=='/api/sample-image':
                    _,r=sample(replay,b,f,v('fruit',''),mode);return self.send_bytes(jpeg(box_crop(image_for(replay,b,f),r['box'])),'image/jpeg')
                if u.path=='/api/image':
                    return self.send_bytes(jpeg(image_for(replay,b,f),(1600,1000)),'image/jpeg')
                return self.j({'error':'Not found'},404)
            except FileNotFoundError as e:return self.j({'error':str(e)},404)
            except (ValueError,KeyError) as e:return self.j({'error':str(e)},400)
            except Exception as e:return self.j({'error':str(e)},500)
        def do_POST(self):
            if self.path not in ['/api/infer','/api/sample-infer']:return self.j({'error':'Not found'},404)
            try:
                origin=self.headers.get('Origin')
                if origin and urlsplit(origin).netloc!=self.headers.get('Host'):raise ValueError('跨来源请求已拒绝。')
                n=int(self.headers.get('Content-Length',0))
                if not 0<n<=MAX_BODY:raise ValueError('请求过大；请选择小于约25MB的图片。')
                a=json.loads(self.rfile.read(n));mode=validate_mode(a.get('mode','v1'))
                if self.path=='/api/sample-infer':
                    b,f,fruit=a['batch'],int(a['frame']),a['fruit'];_,r=sample(replay,b,f,fruit,mode)
                    out=engine.predict(image_for(replay,b,f),[r['box']],mode)[0]
                    return self.j(dict(prediction=out,truth=r['truth'],truth_defects=r['truth_defects'],defect_mask=r['defect_mask'],cached=r,source='fresh_local_inference'))
                boxes=a['boxes']
                if not isinstance(boxes,list) or not 1<=len(boxes)<=24:raise ValueError('请手动框选1–24个果实区域。')
                for b in boxes:
                    if len(b)!=4 or not all(isinstance(x,(int,float)) and math.isfinite(x) for x in b) or not (0<=b[0]<b[2]<=1 and 0<=b[1]<b[3]<=1):raise ValueError('无效果实框')
                raw=base64.b64decode(a['image'].split(',',1)[1],validate=True)
                with Image.open(io.BytesIO(raw)) as r:
                    if r.width*r.height>40_000_000:raise ValueError('图片像素过多，请缩小后重试。')
                    im=ImageOps.exif_transpose(r).convert('RGB')
                rows=engine.predict(im,boxes,mode)
                return self.j(dict(rows=rows,source_size=list(im.size)))
            except Exception as e:return self.j({'error':str(e)},400)
        def log_message(self,fmt,*args):print(fmt%args,flush=True)
    return Handler

def main():
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,default=HERE.parent);p.add_argument('--images',type=Path,help='Existing image folder; no copying required');p.add_argument('--device',default='auto');p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=8765);p.add_argument('--no-browser',action='store_true');p.add_argument('--self-test',action='store_true');a=p.parse_args(); root=a.project.resolve()
    e=Engine(root,a.device);r=Replay(root,a.images)
    if a.self_test:
        f=r.frame('B01',0,'v11');assert len(f['rows'])==9;assert len(r.trajectory('B01','B01_F01','v1'))==1415;assert len(r.groups)==1415
        x=torch.zeros(2,768,device=e.device)
        with torch.inference_mode():g,d=e.head(x);assert grade_probs(g).shape==(2,4) and d.shape==(2,6)
        t,wh=crop_tensor(Image.new('RGB',(320,180)),[.1,.1,.5,.5],336);assert t.shape==(3,336,336)
        print('PASS: real head loaded, replay data, crop preprocessing. Not a real-image backbone test.');return
    server=ThreadingHTTPServer((a.host,a.port),make_handler(e,r));print(f'Bayberry-LingBot research demo: http://127.0.0.1:{a.port}',flush=True)
    if a.host!='127.0.0.1':print('LAN mode: trusted private network only; no authentication or HTTPS. Do not expose to internet.',flush=True)
    if not a.no_browser:threading.Timer(.5,lambda:webbrowser.open(f'http://127.0.0.1:{a.port}')).start()
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()
if __name__=='__main__':main()
