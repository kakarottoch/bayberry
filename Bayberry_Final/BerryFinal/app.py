"""Read-only loopback companion. Original project files are not modified."""
import os,sys,json,io,hashlib,threading,webbrowser,base64,re,mimetypes
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from engine import predict,np
HERE=Path(__file__).resolve().parent
ROOT=next((p for p in (HERE.parent,Path.home()/'Desktop'/'Bayberry-LingBot') if (p/'bayberry_app'/'model_core.py').is_file()),HERE.parent)
BACK=ROOT/'weights'/'lingbot-vision-vit-small'
DIGEST='dca36562cb6b0b34504df6edc18fa282c5ef06fb375c3e91d5487247a1096f9d'
FRAMES=json.loads((HERE/'frames.json').read_text(encoding='utf-8'))
def key(n):return re.sub('^[a-f0-9]{8}-','',n.lower())
images={}
for path in (ROOT/'images').rglob('*'):
    if path.is_file() and path.suffix.lower() in {'.jpg','.jpeg','.png','.webp'}:
        n=key(path.name);images[n]=None if n in images else path
lock=threading.Lock()
visual=None
def ready():
    return (BACK/'model.pt').is_file() and (ROOT/'bayberry_app'/'model_core.py').is_file()
def single(data,hour):
    global visual
    if not ready():raise ValueError('未发现本地骨干或原工程模块')
    from PIL import Image, ImageOps
    import torch
    sys.path.insert(0,str(ROOT/'bayberry_app')) if str(ROOT/'bayberry_app') not in sys.path else None
    from model_core import pooled_features,load_visual_model
    with Image.open(io.BytesIO(base64.b64decode(data,validate=True))) as im:
        if min(im.size)<32 or im.width*im.height>40000000:raise ValueError('请调整裁剪范围')
        mean=np.array([.485,.456,.406],dtype=np.float32)
        roi=ImageOps.pad(im.convert('RGB'),(336,336),method=Image.Resampling.BICUBIC,color=tuple(int(t*255) for t in mean))
        a=(np.asarray(roi,dtype=np.float32)/255.-mean)/np.array([.229,.224,.225],dtype=np.float32)
    with lock,torch.inference_mode():
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if visual is None:
            with open(BACK/'model.pt','rb') as s:
                if hashlib.file_digest(s,'sha256').hexdigest()!=DIGEST:raise ValueError('视觉骨干与训练记录不匹配')
            visual=load_visual_model(BACK,device)
        model,dtype=visual
        feats=pooled_features(model,torch.from_numpy(a.transpose(2,0,1)[None]),device,dtype).numpy()[0]
        p,v,z,w=predict(final,feats,hour)
    return dict(grade=int(p.argmax()),scores=p.tolist(),review=w,visual=int(v.argmax()),defects=z.tolist() if z is not None else None)
def explain(slot,k):
    from engine import softmax, gated
    if not (1<=slot<=9 and 0<=k<1415):raise ValueError('记录超出范围')
    cfg=folds[slot-1]
    pos=k*9+slot-1
    t=final['hours'];x=final['ref'][pos]
    i=np.flatnonzero((abs(t-t[pos])<=3)&(np.arange(len(t))%9!=slot-1))
    sim=final['ref'][i]@x
    w=softmax(cfg['beta']*sim-.5*(t[i]-t[pos])**2)
    v=x@heads['b'+str(slot)]+heads['c'+str(slot)]
    p=w@final['labels'][i]
    z=gated(p,v,cfg['cut'])
    totals=np.bincount(i%9,weights=w,minlength=9)
    top=totals.argsort()[::-1][:3]
    return dict(grade=int(z.argmax()),refgrade=int(p.argmax()),score=float(softmax(6*v)[3]),cut=cfg['cut'],n=len(i),
        top=[dict(slot=int(j)+1,weight=float(totals[j]),grade=int((w[i%9==j]@final['labels'][i[i%9==j]]).argmax())) for j in top])

class Handler(BaseHTTPRequestHandler):
    def send(self,data,kind='application/json',code=200):
        if isinstance(data,dict):data=json.dumps(data,allow_nan=False).encode()
        self.send_response(code);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(data)))
        self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.end_headers();self.wfile.write(data)
    def valid(self):return self.headers.get('Host')==addr
    def do_GET(self):
        if not self.valid():return self.send({},code=403)
        if self.path=='/':return self.send((HERE/'展示.html').read_bytes(),'text/html;charset=utf-8')
        if re.fullmatch('/why/[1-9]/[0-9]{1,4}',self.path):
            slot,k=map(int,self.path.split('/')[2:])
            if k<1415:return self.send(explain(slot,k))
        if self.path=='/status' :return self.send(dict(ready=ready()))
        if re.fullmatch('/frame/[0-9]{1,4}',self.path):
            i=int(self.path.split('/')[-1])
            if i<len(FRAMES):
                p=images.get(key(FRAMES[i]))
                if p and p.is_file():return self.send(p.read_bytes(),mimetypes.guess_type(p.name)[0] or 'image/jpeg')
        return self.send({},code=404)
    def do_POST(self):
        if not self.valid() or self.path!='/predict' or self.headers.get('Origin')!='http://'+addr:return self.send({},code=403)
        try:
            n=int(self.headers.get('Content-Length',0))
            if not 0<n<45000000:raise ValueError('请缩小图片')
            d=json.loads(self.rfile.read(n))
            return self.send(single(d['img'],d.get('hour')))
        except Exception as e:return self.send(dict(error=str(e)),code=400)
    def log_message(self,*args):pass
if __name__=='__main__':
    with np.load(HERE/'final.npz',allow_pickle=False) as data:final=dict(data)
    with np.load(HERE/'folds.npz',allow_pickle=False) as data:heads=dict(data)
    folds=json.loads((HERE/'evidence'/'summary.json').read_text(encoding='utf-8'))['folds']
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    addr='127.0.0.1:'+str(server.server_port);print('http://'+addr,flush=True)
    if '--no-browser' not in sys.argv:webbrowser.open('http://'+addr)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()
