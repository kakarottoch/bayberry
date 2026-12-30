"""Local desktop app + opt-in, time-limited phone endpoint. No uploads stored."""
import base64,hashlib,io,ipaddress,json,math,os,secrets,socket,sys,threading,time,webbrowser
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import numpy as np
from PIL import Image, ImageOps
from engine import predict
BASE=Path(__file__).resolve().parent
ROOT=BASE.parent
BACK=next((p/'weights'/'lingbot-vision-vit-small' for p in [BASE,ROOT] if (p/'weights'/'lingbot-vision-vit-small'/'model.pt').is_file()),BASE/'weights'/'lingbot-vision-vit-small')
SHA='dca36562cb6b0b34504df6edc18fa282c5ef06fb375c3e91d5487247a1096f9d'
from engine import unit
with np.load(BASE/'trained.npz',allow_pickle=False) as data:model=dict(data)
with np.load(BASE/'data'/'mean384.npz',allow_pickle=False) as db:
    model['ref']=unit(unit(db['features'])).transpose(1,0,2).reshape(-1,384)

with np.load(BASE/'folds.npz',allow_pickle=False) as data:heads=dict(data)
summary=json.loads((BASE/'summary.json').read_text(encoding='utf-8'))
MAX=24
LIMIT=24*1024*1024
busy=threading.BoundedSemaphore(1)
lock=threading.RLock()
visual=None
mobile=None
def ready():
    return (BACK/'model.pt').is_file() and (BASE/'vision.py').is_file()
def ips():
    try:addrs=socket.gethostbyname_ex(socket.gethostname())[2]
    except OSError:addrs=[]
    nets=[ipaddress.ip_network(s) for s in ['192.168.0.0/16','10.0.0.0/8','172.16.0.0/12']]
    return list(dict.fromkeys(i for net in nets for i in addrs if ipaddress.ip_address(i) in net))
def validate(d):
    h=d.get('hour')
    if h is not None and (type(h) not in (int,float) or not 0<=h<=235.68):raise ValueError('采集时长须在 0 至 235.68 小时之间，未知请留空')
    boxes=d.get('boxes')
    if not isinstance(boxes,list) or not 1<=len(boxes)<=MAX:raise ValueError('请框选 1 至 24 颗果实')
    for b in boxes:
        if (not isinstance(b,list) or len(b)!=4 or not all(type(x) in (float,int) and 0<=x<=1 for x in b)
            or b[0]>=b[2] or b[1]>=b[3]):raise ValueError('框选坐标有误')
    return h,boxes
def prepare(raw,boxes):
    with Image.open(io.BytesIO(raw)) as img:
        if img.format not in ('JPEG','PNG','WEBP') or img.width*img.height>20000000:raise ValueError('请选择不超过 2000 万像素的 JPG、PNG 或 WebP')
        im=ImageOps.exif_transpose(img).convert('RGB')
    w,h=im.size
    mean=np.array([.485,.456,.406],dtype=np.float32);std=np.array([.229,.224,.225],dtype=np.float32)
    crops=[]
    for x,y,u,v in boxes:
        r=im.crop((math.floor(w*x),math.floor(h*y),math.ceil(w*u),math.ceil(h*v)))
        if min(r.size)<32:raise ValueError('存在小于 32 像素的果框，请重新框选')
        r=ImageOps.pad(r,(336,336),method=Image.Resampling.BICUBIC,color=tuple(int(t*255) for t in mean))
        crops.append(((np.asarray(r,dtype=np.float32)/255.-mean)/std).transpose(2,0,1))
    return np.stack(crops)
def extract(crops):
    global visual
    if not ready():raise ValueError('电脑未找到原工程的 vision.py 或本地骨干 model.pt')
    import torch
    from vision import pooled_features,load_visual_model
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    with torch.inference_mode():
        if visual is None:
            with open(BACK/'model.pt','rb') as fp:
                if hashlib.file_digest(fp,'sha256').hexdigest()!=SHA:raise ValueError('本地骨干权重与原始缓存不匹配')
            visual=load_visual_model(BACK,device)
        net,dtype=visual
        batches=[pooled_features(net,torch.from_numpy(crops[j:j+4]),device,dtype).cpu().numpy() for j in range(0,len(crops),4)]
        return np.concatenate(batches)
def result(m,x,h):
    p,v,q,flag=predict(m,x,h)
    return dict(grade=int(p.argmax()),scores=p.tolist(),visual=int(v.argmax()),review=flag,defects=None if q is None else q.tolist())
def batch(d):
    h,boxes=validate(d)
    raw=base64.b64decode(d['photo'],validate=True)
    feats=extract(prepare(raw,boxes))
    if feats.shape!=(len(boxes),768) or not np.isfinite(feats).all():raise ValueError('视觉特征异常')
    return dict(rows=[result(model,x,h) for x in feats],hour=h)
def replay(k):
    if type(k)!=int or not 0<=k<1415:raise ValueError('帧号超出范围')
    h=float(model['hours'][9*k]);rows=[]
    for j,c in enumerate(summary['folds']):
        # Sorted reference data, chronological with slots 1..9 within each time point.
        i=k*9+j
        idx=(np.abs(model['hours']-h)<=3)&(np.arange(12735)%9!=j)
        m={a:model[a][idx] for a in ('ref','labels','valid','defects','hours')}
        m.update(beta=c['beta'],cut=c['cut'],b=heads['b'+str(j+1)],c=heads['c'+str(j+1)])
        row=result(m,model['ref'][i],h)
        row['truth']=int(model['labels'][i].argmax());rows.append(row)
    return dict(rows=rows,hour=h)
class Server(ThreadingHTTPServer):
    daemon_threads=True
    def __init__(self,ip,phone=False):
        self.phone=phone
        self.secret=secrets.token_urlsafe(24)
        self.until=time.monotonic()+1800
        super().__init__((ip,0),Request)
        self.addr='%s:%d'%self.server_address
        self.origin='http://'+self.addr
def close_mobile(old=None):
    global mobile
    with lock:
        if mobile and (old is None or mobile is old):
            s=mobile;mobile=None
            s.secret='';s.shutdown();s.server_close()
def pairing(ip):
    global mobile
    with lock:
        if ip not in ips():raise ValueError('未找到该局域网地址，请连接私人 Wi-Fi 后刷新')
        close_mobile()
        mobile=Server(ip,True)
        threading.Thread(target=mobile.serve_forever,daemon=True).start()
        timer=threading.Timer(1800,close_mobile,[mobile]);timer.daemon=True;timer.start()
        return dict(url=mobile.origin+'/#'+mobile.secret)
class Request(BaseHTTPRequestHandler):
    def setup(self):
        super().setup();self.connection.settimeout(35)
    def log_message(self,*args):pass
    def send(self,data,status=200,kind='application/json'):
        if isinstance(data,dict):data=json.dumps(data,allow_nan=False).encode()
        self.send_response(status)
        for key,val in [('Content-Type',kind),('Content-Length',str(len(data))),('Cache-Control','no-store'),('X-Content-Type-Options','nosniff'),('Referrer-Policy','no-referrer'),('Content-Security-Policy',"default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'")]:self.send_header(key,val)
        self.end_headers();self.wfile.write(data)
    def valid(self):
        s=self.server
        return self.headers.get('Host')==s.addr and (not s.phone or (s.secret and time.monotonic()<s.until))
    def do_GET(self):
        if not self.valid():return self.send({},403)
        routes={'/':('index.html','text/html; charset=utf-8'),'/ui.js':('ui.js','text/javascript; charset=utf-8'),'/detect.js':('detect.js','text/javascript; charset=utf-8'),'/qr.js':('qr.js','text/javascript; charset=utf-8')}
        if not self.server.phone:
            if self.path=='/status':return self.send(dict(ips=ips(),ready=ready()))
            routes.update({'/results/':('results/index.html','text/html; charset=utf-8'),'/results/results.js':('results/results.js','text/javascript; charset=utf-8'),'/results/main.js':('results/main.js','text/javascript; charset=utf-8')})
        if self.path not in routes:return self.send({},404)
        file,mime=routes[self.path]
        self.send((BASE/file).read_bytes(),kind=mime)
    def do_POST(self):
        s=self.server
        if (not self.valid() or self.headers.get('Origin')!=s.origin or self.headers.get_content_type()!='application/json'
        or (s.phone and (self.path!='/predict' or not secrets.compare_digest(self.headers.get('X-Session','').encode(),s.secret.encode())))):
            return self.send(dict(error='会话失效，请重新扫码'),403)
        if self.path not in ['/predict','/pair','/close','/replay']:return self.send({},404)
        try:n=int(self.headers.get('Content-Length','0'))
        except ValueError:n=0
        if not 0<n<=(LIMIT if self.path=='/predict' else 256):return self.send(dict(error='请求过大或内容为空'),413)
        work=self.path in ['/predict','/replay']
        if work and not busy.acquire(False):return self.send(dict(error='电脑正在识别另一张照片，请稍后重试'),429)
        try:
            d=json.loads(self.rfile.read(n))
            if not isinstance(d,dict):raise ValueError('请求格式异常')
            if self.path=='/pair':v=pairing(d['ip'])
            elif self.path=='/close':close_mobile();v=dict(ok=True)
            elif self.path=='/replay':v=replay(d['frame'])
            else:v=batch(d)
            self.send(v)
        except (ValueError,TypeError,KeyError,Image.UnidentifiedImageError) as exc:self.send(dict(error=str(exc)[:150]),400)
        except Exception as exc:
            print(type(exc).__name__,str(exc)[:200],flush=True)
            self.send(dict(error='本机处理失败，请查看电脑窗口中的提示'),500)
        finally:
            if work:busy.release()
if __name__=='__main__':
    app=Server('127.0.0.1')
    print(app.origin,flush=True)
    if '--no-browser' not in sys.argv:webbrowser.open(app.origin)
    try:app.serve_forever()
    except KeyboardInterrupt:pass
    finally:close_mobile();app.server_close()
