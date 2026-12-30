"""Image library backed exclusively by local experiment images and cached predictions."""
import io, math
from PIL import Image
import numpy as np


def image_for(replay,b,f):
    p=replay.path(b,f)
    if p is None: raise FileNotFoundError('原图缺失或名称重复，请核查图片目录。')
    with Image.open(p) as raw:
        row=replay.groups[b,f].iloc[0]
        if raw.size!=(int(row.source_width_px),int(row.source_height_px)):
            raise ValueError('图片尺寸与历史推理记录不一致，请勿直接使用原标注框。')
        if raw.getexif().get(274,1) not in (1,None):raise ValueError('图片EXIF方向异常，请先核查原标注。')
        return raw.convert('RGB')


def box_crop(im,box):
    w,h=im.size;x1,y1,x2,y2=box
    return im.crop((max(0,math.floor(x1*w)),max(0,math.floor(y1*h)),min(w,math.ceil(x2*w)),min(h,math.ceil(y2*h))))


def jpeg(im,max_size=(420,420)):
    im.thumbnail(max_size);buf=io.BytesIO();im.save(buf,'JPEG',quality=90);return buf.getvalue()


def sample(replay,b,f,fruit,mode):
    a=replay.frame(b,f,mode)
    for r in a['rows']:
        if r['fruit_id']==fruit:return a,r
    raise KeyError('未找到果实编号')


def search(replay,filters,grades,defects,cuts,thresholds):
    d=replay.df
    for key,col in [('batch','batch_id'),('grade','grade'),('split','split'),('fruit','fruit_id')]:
        if filters.get(key):d=d[d[col]==filters[key]]
    if filters.get('defect'):
        label=filters['defect']
        if label not in defects+['无缺陷']:raise ValueError('未知缺陷')
        d=d[(d.defect_mask==1)&d.raw_defects.astype(str).str.contains(label,regex=False)]
    mode=filters.get('mode','v11');p=d[['prob_grade_'+g for g in grades]].to_numpy(float)
    e=p@np.arange(4);idx=np.searchsorted(cuts,e,side='right') if mode=='v11' else p.argmax(1)
    d=d.assign(_pred=np.array(grades)[idx],_bqi=100*(1-e/3))
    if filters.get('errors')=='1':d=d[d.grade!=d._pred]
    if filters.get('available')=='1':d=d.loc[np.array([replay.path(b,int(f)) is not None for b,f in zip(d.batch_id,d.frame_index)],dtype=bool)]
    total=len(d);page=max(1,int(filters.get('page','1')));size=12
    if filters.get('sort')=='spread' and total:
        # Interleave evenly spaced observations for the initial representative browsing view.
        pick=np.linspace(0,total-1,min(size,total),dtype=int);d=d.iloc[pick];page=1
    else:d=d.iloc[(page-1)*size:page*size]
    rows=[]
    for r in d.to_dict('records'):
        b,f,fruit=r['batch_id'],int(r['frame_index']),r['fruit_id']
        q=[float(r['prob_'+x]) for x in defects];ts=thresholds if mode=='v11' else [.5]*len(defects)
        rows.append(dict(batch=b,frame=f,fruit=fruit,grade=r['grade'],pred=r['_pred'],bqi=r['_bqi'],truth_defects=r['raw_defects'],pred_defects=[n for n,s,t in zip(defects,q,ts) if s>=t],defect_mask=int(r['defect_mask']),split=r['split'],hours=float(r['elapsed_min'])/60,has_image=replay.path(b,f) is not None))
    return dict(total=total,page=page,page_size=size,rows=rows)
