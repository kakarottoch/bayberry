"""Frozen LingBot-Vision ViT-S/16 + ordinal grade + masked six-defect baseline.
B01-only training on original images or a verified frozen-feature cache.
"""
import argparse, json, math, random, re, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score, accuracy_score, cohen_kappa_score, average_precision_score, mean_absolute_error

DEFECTS=['霉变','碰伤','褐变','冷害','皱缩','软烂']; GRADES=['特级','一级','二级','等外']
MODEL='weights/lingbot-vision-vit-small'

def seed(n):
    random.seed(n);np.random.seed(n);torch.manual_seed(n)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(n)

class Heads(nn.Module):
    def __init__(self,dim):
        super().__init__(); self.shared=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,256),nn.GELU(),nn.Dropout(.15));self.rank=nn.Linear(256,1);self.first=nn.Parameter(torch.tensor(-1.));self.delta=nn.Parameter(torch.zeros(2));self.defect=nn.Linear(256,6)
    def forward(self,x):
        h=self.shared(x);thresholds=torch.cat([self.first.reshape(1),self.first+F.softplus(self.delta).cumsum(0)]);return self.rank(h)-thresholds,self.defect(h)

def grade_probs(logits):
    q=logits.sigmoid();return torch.stack([1-q[:,0],q[:,0]-q[:,1],q[:,1]-q[:,2],q[:,2]],1)

def losses(g,d,y,z,gm,dm,gw,pw):
    targets=(y[:,None]>torch.arange(3,device=y.device)).float()
    w=gw[y.clamp(0,3)]*gm
    gl=(F.binary_cross_entropy_with_logits(g,targets,reduction='none').mean(1)*w).sum()/w.sum().clamp_min(1)
    dl=(F.binary_cross_entropy_with_logits(d,z.clamp_min(0).float(),pos_weight=pw,reduction='none').mean(1)*dm).sum()/dm.sum().clamp_min(1)
    return gl+dl,gl,dl

def find_images(root,df):
    root=Path(root); assert root.is_dir(),f'Images directory missing: {root}'
    index={};original={}
    for p in root.rglob('*'):
        if p.is_file() and p.suffix.lower() in ('.jpg','.jpeg','.png','.webp','.tif','.tiff'):
            index.setdefault(p.name.lower(),[]).append(p)
            original.setdefault(re.sub(r'^[a-f0-9]{8}-','',p.name,flags=re.I).lower(),[]).append(p)
    paths={};bad=[]
    for name in df.image_name.unique():
        hits=index.get(name.lower(),[]) or original.get(re.sub(r'^[a-f0-9]{8}-','',name,flags=re.I).lower(),[])
        if len(hits)!=1:bad.append((name,len(hits)))
        else:paths[name]=hits[0]
    if bad:raise RuntimeError(f'Missing or ambiguous images: {len(bad)}; first 15: {bad[:15]}')
    return paths

def audit_image_dimensions(df, paths, report, allow_resized_b02=False):
    """Audit every image before feature extraction. B01 always requires original dimensions.
    An explicit opt-in permits smaller same-aspect B02 images for pressure testing only.
    Equal aspect ratio is not evidence of identical image content: inspect overlays first.
    """
    rows=[]
    for name,group in df.groupby('image_name',sort=False):
        batch=str(group.batch_id.iloc[0]); ew=int(group.width_px.iloc[0]); eh=int(group.height_px.iloc[0])
        W=H=0; reason=''; status='exact'
        try:
            with Image.open(paths[name]) as im:
                W,H=im.size
                orientation=im.getexif().get(274,1)
                if orientation not in (None,1):
                    status='blocked'; reason=f'EXIF orientation {orientation}: verify image/annotation coordinate convention'
                elif (W,H)!=(ew,eh):
                    if batch=='B02' and W*eh==H*ew and W<=ew and H<=eh:
                        status='resized_B02' if allow_resized_b02 else 'blocked'
                        reason='Downscaled same-aspect B02; use only after visual overlay review' if allow_resized_b02 else 'Downscaled B02; obtain originals or opt in explicitly'
                    else:
                        status='blocked'; reason='Dimensions differ: original image required (or aspect ratio differs)'
        except Exception as e:
            status='blocked'; reason=f'Image read error: {e}'
        rows.append(dict(image_name=name,batch_id=batch,expected_width=ew,expected_height=eh,actual_width=W,actual_height=H,status=status,reason=reason,image_path=str(paths[name]),min_roi_width_px=float((group.x2_pct-group.x1_pct).min()*W/100),min_roi_height_px=float((group.y2_pct-group.y1_pct).min()*H/100)))
    result=pd.DataFrame(rows)
    report=Path(report);report.parent.mkdir(parents=True,exist_ok=True)
    result.to_csv(report,index=False,encoding='utf-8-sig')
    print(result.groupby(['batch_id','actual_width','actual_height','status'],dropna=False).size().to_string(),flush=True)
    print(f'Image dimension report: {report}',flush=True)
    return result

def load_visual_model(model_dir, device):
    from lingbot_vision import load_pretrained_backbone
    folder=Path(model_dir).resolve()
    if not (folder/'model.pt').is_file():
        raise FileNotFoundError(f'Expected local checkpoint {folder / "model.pt"}. Run src/download_weights.py first.')
    dtype=torch.bfloat16 if device.type=='cuda' and torch.cuda.is_bf16_supported() else torch.float32
    model,dim=load_pretrained_backbone(repo_id_or_path=str(folder),variant='small',device=str(device),dtype=dtype,local_files_only=True)
    if dim!=384 or model.patch_size!=16:
        raise ValueError(f'Expected LingBot-Vision Small (384, patch 16), got {dim}, {model.patch_size}')
    return model.eval(),dtype

@torch.no_grad()
def pooled_features(model,x,device,dtype):
    from lingbot_vision import extract_patch_tokens
    tokens,grid=extract_patch_tokens(model,x,str(device),dtype)
    if tokens.ndim!=3 or tokens.shape[1]!=grid[0]*grid[1] or tokens.shape[2]!=384:
        raise RuntimeError(f'Unexpected patch token shape: {tokens.shape}, grid={grid}')
    tokens=tokens.float()
    # Pool normalized patch tokens: mean for global information, max for salient local features.
    f=torch.cat([tokens.mean(1),tokens.amax(1)],dim=1)
    if not torch.isfinite(f).all():raise RuntimeError('Non-finite backbone features')
    return f.cpu()

@torch.no_grad()
def extract(df,paths,model_name,device,size,batch_size,dimensions):
    model,dtype=load_visual_model(model_name,device)
    mean=np.asarray([.485,.456,.406],dtype=np.float32);std=np.asarray([.229,.224,.225],dtype=np.float32)
    pending=[];idx=[];features=[];indices=[]
    def flush():
        if not pending:return
        x=torch.from_numpy(np.stack(pending));features.append(pooled_features(model,x,device,dtype));indices.extend(idx);pending.clear();idx.clear()
    for i,(name,group) in enumerate(df.groupby('image_name',sort=False)):
        with Image.open(paths[name]) as raw:
            im=raw.convert('RGB');W,H=im.size
            if (W,H)!=dimensions[name]:raise ValueError(f'Image dimensions changed after audit: {name}: {im.size}')
            for j,r in group.iterrows():
                box=(max(0,math.floor(r.x1_pct*W/100)),max(0,math.floor(r.y1_pct*H/100)),min(W,math.ceil(r.x2_pct*W/100)),min(H,math.ceil(r.y2_pct*H/100)))
                crop=im.crop(box);crop=ImageOps.pad(crop,(size,size),method=Image.Resampling.BICUBIC,color=tuple(int(v*255) for v in mean));a=np.asarray(crop,dtype=np.float32)/255.;pending.append(((a-mean)/std).transpose(2,0,1));idx.append(j)
                if len(pending)>=batch_size:flush()
        if (i+1)%100==0:print(f'Features: {i+1}/{len(paths)} frames',flush=True)
    flush();out=torch.cat(features);order=np.argsort(indices);return out[torch.as_tensor(order)]

def make_splits(df):
    # Crop-level within-B01 position holdout (same experiment, NOT independent). B02 never used for training/selection.
    return {'train':np.where((df.batch_id=='B01')&df.slot_id.isin([1,2,4,5,7,8]))[0], 'val':np.where((df.batch_id=='B01')&(df.slot_id==3))[0], 'internal_test':np.where((df.batch_id=='B01')&df.slot_id.isin([6,9]))[0]}

def tensor_labels(df):
    return (torch.tensor(df.grade_id.values,dtype=torch.long),torch.tensor(df[[f'defect_{d}' for d in DEFECTS]].values,dtype=torch.float32),torch.tensor(df.grade_mask.values,dtype=torch.float32),torch.tensor(df.defect_mask.values,dtype=torch.float32))

def loader(features,labels,ix,batch,shuffle):return DataLoader(TensorDataset(features[ix],*(x[ix] for x in labels)),batch_size=batch,shuffle=shuffle)

@torch.no_grad()
def evaluate(net,dl,device):
    net.eval();pp=[];qq=[];yy=[];zz=[];gg=[];dd=[]
    for x,y,z,gm,dm in dl:
        a,b=net(x.to(device));pp.append(grade_probs(a).cpu().numpy());qq.append(b.sigmoid().cpu().numpy());yy.append(y.numpy());zz.append(z.numpy());gg.append(gm.numpy());dd.append(dm.numpy())
    p,q,y,z,gm,dm=map(np.concatenate,(pp,qq,yy,zz,gg,dd));valid=gm.astype(bool);dv=dm.astype(bool);yp=p.argmax(1);pred=(q>=.5).astype(int)
    yg=y[valid];pg=yp[valid];present=np.unique(yg).tolist();res={'n':len(y),'grade_n':int(valid.sum()),'grade_support':{GRADES[i]:int((yg==i).sum()) for i in range(4)},'grade_accuracy':float(accuracy_score(yg,pg)), 'grade_mae':float(mean_absolute_error(yg,pg)), 'grade_macro_f1_present':float(f1_score(yg,pg,labels=present,average='macro',zero_division=0)), 'grade_macro_f1_four_classes':float(f1_score(yg,pg,labels=list(range(4)),average='macro',zero_division=0)) if len(present)==4 else None,'grade_qwk':float(cohen_kappa_score(yg,pg,weights='quadratic')) if len(present)>1 else None,'defect_n':int(dv.sum()),'defects':{}}
    for j,d in enumerate(DEFECTS):
        target=z[dv,j].astype(int);pr=pred[dv,j];pos=int(target.sum());neg=len(target)-pos;res['defects'][d]={'positive':pos,'negative':neg,'f1':float(f1_score(target,pr,zero_division=0)) if pos else None,'auprc':float(average_precision_score(target,q[dv,j])) if pos and neg else None}
    both=[v['f1'] for v in res['defects'].values() if v['positive'] and v['negative']];res['defect_macro_f1_both_classes']=float(np.mean(both)) if both else None
    return res,p,q

def smoke():
    seed(42);net=Heads(768);x=torch.randn(8,768);y=torch.arange(8)%4;z=torch.randint(0,2,(8,6)).float();gm=torch.ones(8);dm=torch.ones(8);dm[-1]=0;z[-1]=-1;a,b=net(x);l,_,_=losses(a,b,y,z,gm,dm,torch.ones(4),torch.ones(6));l.backward();p=grade_probs(a);assert torch.all(p>=0) and torch.allclose(p.sum(1),torch.ones(8));assert torch.isfinite(l);print('Synthetic head/loss/backprop smoke test PASS. No LingBot-Vision or real image training performed.')

def main(a):
    if a.size%16:raise ValueError('Input size must be a multiple of 16')
    if min(a.size,a.feature_batch,a.batch,a.epochs)<=0:raise ValueError('Size, batches, epochs must be positive')
    torch.set_num_threads(4);seed(a.seed);device=torch.device(a.device if a.device!='auto' else ('cuda' if torch.cuda.is_available() else 'cpu'));out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(a.manifest,low_memory=False);df=df[df.batch_id.eq("B01")].reset_index(drop=True);assert len(df)==12735 and df.image_name.nunique()==1415;assert (df.identity_status=='position_candidate').all();assert len(df)==len(df.drop_duplicates(['batch_id','frame_index','slot_id']))
    if a.features:
        cache=torch.load(a.features,map_location='cpu',weights_only=True)
        assert cache['backbone']=='lingbot-vision-vit-small' and cache['pooling']=='patch_mean_max' and cache['size']==a.size==336
        index={(int(t),str(r)):i for i,(t,r) in enumerate(zip(cache['task_id'],cache['region_id']))};assert len(index)==len(cache['features'])
        feats=cache['features'][[index[(int(t),str(r))] for t,r in zip(df.task_id,df.region_id)]].float();assert feats.shape==(12735,768) and torch.isfinite(feats).all()
        weight_hash=cache['weight_sha256'];assert weight_hash=='dca36562cb6b0b34504df6edc18fa282c5ef06fb375c3e91d5487247a1096f9d'
        assert df.width_px.eq(3840).all() and df.height_px.eq(2160).all()
        audit=df[['image_name']].drop_duplicates().assign(actual_width=3840,actual_height=2160,status='cached_B01');dimensions={n:(3840,2160) for n in audit.image_name}
        print('Verified 12735 B01 frozen features by task/region ID; original image dimensions from prior audit.',flush=True)
    else:
        paths=find_images(a.images,df);audit=audit_image_dimensions(df,paths,out/'image_dimensions.csv',False)
        if (audit.status=='blocked').any():raise RuntimeError('Image audit failed')
        dimensions={r.image_name:(int(r.actual_width),int(r.actual_height)) for r in audit.itertuples()}
        weight_hash=hashlib.file_digest((Path(a.model)/'model.pt').open('rb'),'sha256').hexdigest()
        feats=extract(df,paths,a.model,device,a.size,a.feature_batch,dimensions)
    torch.save({'features':feats,'task_id':df.task_id.tolist(),'region_id':df.region_id.tolist(),'checkpoint':a.model,'weight_sha256':weight_hash,'backbone':'lingbot-vision-vit-small','pooling':'patch_mean_max','size':a.size},out/'features.pt')
    labs=tensor_labels(df);splits=make_splits(df);tr=splits['train'];va=splits['val'];y,z,gm,dm=labs
    gcount=torch.bincount(y[tr][gm[tr].bool()],minlength=4).float();gw=(gcount.sum()/gcount.clamp_min(1)).sqrt();gw=(gw/gw.mean()).to(device)
    ztr=z[tr][dm[tr].bool()];pos=ztr.sum(0);neg=len(ztr)-pos;pw=(neg/pos.clamp_min(1)).clamp(.25,10).to(device)
    net=Heads(feats.shape[1]).to(device);opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.01);best=float('inf');history=[]
    for ep in range(a.epochs):
        net.train();train_losses=[]
        for x,y0,z0,g0,d0 in loader(feats,labs,tr,a.batch,True):
            x,y0,z0,g0,d0=[t.to(device) for t in (x,y0,z0,g0,d0)];opt.zero_grad();g,d=net(x);l,_,_=losses(g,d,y0,z0,g0,d0,gw,pw);l.backward();opt.step();train_losses.append(l.item())
        net.eval();vl=[]
        with torch.no_grad():
            for x,y0,z0,g0,d0 in loader(feats,labs,va,a.batch,False):
                x,y0,z0,g0,d0=[t.to(device) for t in (x,y0,z0,g0,d0)];g,d=net(x);l,_,_=losses(g,d,y0,z0,g0,d0,gw,pw);vl.append(l.item())
        v=float(np.mean(vl));history.append({'epoch':ep+1,'train_loss':float(np.mean(train_losses)),'val_loss':v});print(history[-1],flush=True)
        if v<best:best=v;torch.save({'heads':net.state_dict(),'dim':feats.shape[1],'model':a.model,'weight_sha256':weight_hash,'backbone':'lingbot-vision-vit-small','pooling':'patch_mean_max','size':a.size,'grade_names':GRADES,'defect_names':DEFECTS,'seed':a.seed,'threshold':.5,'scope':'B01_only','best_epoch':ep+1},out/'best_heads.pt')
    net.load_state_dict(torch.load(out/'best_heads.pt',map_location=device,weights_only=True)['heads']);metrics={}
    for key,ix in splits.items():
        metrics[key],p,q=evaluate(net,loader(feats,labs,ix,a.batch,False),device);
        subset_audit=audit[audit.image_name.isin(df.iloc[ix].image_name.unique())];metrics[key]['source_resolution_counts']={f'{w}x{h}':int(n) for (w,h),n in subset_audit.groupby(['actual_width','actual_height']).size().items()};metrics[key]['contains_resized_images']=bool((subset_audit.status=='resized_B02').any());
        pred=df.iloc[ix][['batch_id','fruit_id','frame_index','task_id','region_id','grade','raw_defects']].copy();pred['pred_grade']=[GRADES[i] for i in p.argmax(1)];pred['BQI']=100*(1-(p*np.arange(4)).sum(1)/3)
        pred['source_width_px']=[dimensions[n][0] for n in df.iloc[ix].image_name];pred['source_height_px']=[dimensions[n][1] for n in df.iloc[ix].image_name]
        for j,g in enumerate(GRADES):pred[f'prob_grade_{g}']=p[:,j]
        for j,d in enumerate(DEFECTS):pred[f'prob_{d}']=q[:,j]
        pred.to_csv(out/f'pred_{key}.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(history).to_csv(out/'history.csv',index=False);(out/'metrics.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');print(json.dumps(metrics,ensure_ascii=False,indent=2,allow_nan=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',default='data/fruit_timeseries.csv');p.add_argument('--images');p.add_argument('--features',help='Existing frozen-feature cache (B01 subset matched by task and region ID)');p.add_argument('--out',default='runs/lingbot_baseline');p.add_argument('--model',default=MODEL);p.add_argument('--size',type=int,default=336);p.add_argument('--feature-batch',type=int,default=4);p.add_argument('--batch',type=int,default=128);p.add_argument('--epochs',type=int,default=25);p.add_argument('--lr',type=float,default=.001);p.add_argument('--seed',type=int,default=42);p.add_argument('--device',default='auto');p.add_argument('--allow-resized-b02',action='store_true',help='Explicit opt-in: same-aspect downscaled B02 for pressure test only, after overlay review');p.add_argument('--smoke-test',action='store_true');p.add_argument('--backbone-test',action='store_true');a=p.parse_args()
    if a.smoke_test:smoke()
    elif a.backbone_test:
        device=torch.device(a.device if a.device!='auto' else ('cuda' if torch.cuda.is_available() else 'cpu'))
        model,dtype=load_visual_model(a.model,device)
        f=pooled_features(model,torch.zeros(1,3,a.size,a.size),device,dtype)
        assert f.shape==(1,768)
        print(f'LingBot-Vision backbone smoke test PASS: {tuple(f.shape)}; {device}; {dtype}. Synthetic input only.')
    elif not a.images and not a.features:p.error('--images is required: original RGB images, not JSON paths')
    else:main(a)
