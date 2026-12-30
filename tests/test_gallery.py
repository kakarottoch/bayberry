"""Offline regression test: real replay/head, temporary synthetic image fixture only for plumbing."""
import sys,tempfile,threading,json,urllib.request,urllib.parse,urllib.error
from pathlib import Path
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'bayberry_app'))
from app import Engine, Replay,make_handler
from http.server import ThreadingHTTPServer
with tempfile.TemporaryDirectory() as t:
    base=Path(t);r=Replay(ROOT,base);f=r.frame('B01',0,'v11');name=f['image_name'];Image.new('RGB',(3840,2160),'gray').save(base/name);r=Replay(ROOT,base);e=Engine(ROOT,'cpu');server=ThreadingHTTPServer(('127.0.0.1',0),make_handler(e,r));threading.Thread(target=server.serve_forever,daemon=True).start();url='http://127.0.0.1:'+str(server.server_port)
    def get(path):
        with urllib.request.urlopen(url+path,timeout=20) as h:return h.read()
    def j(path):return json.loads(get(path))
    try:
        assert len(j('/api/frame?batch=B01&frame=0')['rows'])==9
        assert j('/api/image-status')['counts']['B01']['matched']==1
        assert j('/api/gallery?available=1&sort=time')['total']==9
        assert j('/api/gallery?batch=B02&available=1')['total']==0
        assert j('/api/gallery?batch=B02&grade='+urllib.parse.quote('等外'))['total']==0
        assert j('/api/gallery?batch=B01&split=internal_test&errors=1')['total']>0
        assert get('/api/sample-image?batch=B01&frame=0&fruit=B01_F01').startswith(b'\xff\xd8')
        assert get('/api/image?batch=B01&frame=0').startswith(b'\xff\xd8')
        assert len(j('/api/trajectory?batch=B01&fruit=B01_F01'))==1415
        assert b'api/sample-infer' in get('/gallery')
        try:get('/api/sample-image?batch=B02&frame=0&fruit=B02_F01');raise AssertionError('missing photo should fail')
        except urllib.error.HTTPError as ex:assert ex.code in (400,404)
        print('PASS: real replay and head, gallery filters, missing-image handling, JPEG crop/full frame, trajectory, HTML. Temporary synthetic image used ONLY for HTTP/crop checks; no backbone/camera inference tested.')
    finally:server.shutdown();server.server_close()
