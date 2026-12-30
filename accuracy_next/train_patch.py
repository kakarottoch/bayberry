'''Local-only next experiment: spatial patch pooling + grade/defect task queries. Does not require future frames. Run from existing Bayberry project.''' 
import argparse,json,sys,math,hashlib,pathlib,random
import numpy as np,pandas as pd,torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader,TensorDataset
from PIL import Image,ImageOps
from sklearn.metrics import accuracy_score,f1_score,mean_absolute_error,average_precision_score
G=['特级','一级','二级','等外'];D=['霉变','碰伤','褐变','冷害','皱缩','软烂'];ROOT=pathlib.Path(__file__).resolve().parent.parent
class PatchNet(nn.Module):
 def __init__(self):
  super().__init__();self.project=nn.Sequential(nn.LayerNorm(384),nn.Linear(384,96),nn.GELU());self.pos=nn.Parameter(torch.zeros(1,49,96));self.queries=nn.Parameter(torch.randn(1,7,96)*.02);self.attn=nn.MultiheadAttention(96,4,dropout=.15,batch_first=True);self.norm=nn.LayerNorm(96);self.dropout=nn.Dropout(.25);self.grade=nn.Linear(96,4);self.defect=nn.Parameter(torch.randn(6,96)*.02);self.bias=nn.Parameter(torch.zeros(6))
 def forward(self,x):
  h=self.project(x.float())+self.pos;q=self.queries.expand(len(x),-1,-1);z,_=self.attn(q,h,h,need_weights=False);z=self.dropout(self.norm(z+q));return self.grade(z[:,0]),(z[:,1:]*self.defect).sum(-1)+self.bias

def loss(g,d,y,z,gm,dm,gw,pw):
 p=g.softmax(-1);target=F.one_hot(y,4).float();ce=F.cross_entropy(g,y,reduction='none',label_smoothing=.04);cdf=(p.cumsum(1)[:,:3]-target.cumsum(1)[:,:3]).square().mean(1);w=gw[y]*gm;gl=((ce+.7*cdf)*w).sum()/w.sum().clamp_min(1);dl=F.binary_cross_entropy_with_logits(d,z.clamp(0,1),pos_weight=pw,reduction='none').mean(1);return gl+.5*(dl*dm).sum()/dm.sum().clamp_min(1)

def smoke():
 x=torch.randn(4,49,384);net=PatchNet();g,d=net(x);l=loss(g,d,torch.arange(4),torch.zeros(4,6),torch.ones(4),torch.tensor([1.,1.,0.,1.]),torch.ones(4),torch.ones(6));l.backward();assert g.shape==(4,4) and d.shape==(4,6) and torch.isfinite(l);print('PASS: synthetic PatchNet forward/backward. No real backbone or image training.')

@torch.inference_mode()
def extract(df,paths,core,model_dir,device,bs,size,out):
 from lingbot_vision import extract_patch_tokens
 model,dtype=core.load_visual_model(model_dir,device);mean=np.array([.485,.456,.406],np.float32);std=np.array([.229,.224,.225],np.float32);features=np.lib.format.open_memmap(out/'patch_features.npy',mode='w+',dtype=np.float16,shape=(len(df),49,384));pending=[];ids=[]
 def flush():
  if not pending:return
  x=torch.from_numpy(np.stack(pending));t,grid=extract_patch_tokens(model,x,str(device),dtype)
  if t.ndim!=3 or t.shape[1]!=grid[0]*grid[1] or t.shape[2]!=384:raise ValueError(f'Unexpected token shape {t.shape}')
  t=t.float().transpose(1,2).reshape(len(x),384,*grid);t=F.adaptive_avg_pool2d(t,(7,7)).flatten(2).transpose(1,2);assert torch.isfinite(t).all();features[ids]=t.cpu().numpy().astype(np.float16);pending.clear();ids.clear()
 for i,(name,group) in enumerate(df.groupby('image_name',sort=False)):
  with Image.open(paths[name]) as raw:
   im=raw.convert('RGB');W,H=im.size
   for j,r in group.iterrows():
    crop=im.crop((max(0,math.floor(r.x1_pct*W/100)),max(0,math.floor(r.y1_pct*H/100)),min(W,math.ceil(r.x2_pct*W/100)),min(H,math.ceil(r.y2_pct*H/100))));crop=ImageOps.pad(crop,(size,size),method=Image.Resampling.BICUBIC,color=tuple(int(v*255) for v in mean));x=(np.asarray(crop,dtype=np.float32)/255-mean)/std;pending.append(x.transpose(2,0,1));ids.append(j)
    if len(pending)>=bs:flush()
  if (i+1)%100==0:print(f'Patch features: {i+1}/{len(paths)} frames',flush=True)
 flush();features.flush();return features

class Data(torch.utils.data.Dataset):
 def __init__(self,f,d,idx):self.f=f;self.y=d.grade_id.to_numpy();self.z=d[['defect_'+s for s in D]].to_numpy();self.gm=d.grade_mask.to_numpy();self.dm=d.defect_mask.to_numpy();self.idx=np.asarray(idx)
 def __len__(self):return len(self.idx)
 def __getitem__(self,i):
  j=self.idx[i];return torch.from_numpy(np.array(self.f[j],copy=True)),torch.tensor(self.y[j],dtype=torch.long),torch.tensor(self.z[j],dtype=torch.float32),torch.tensor(self.gm[j],dtype=torch.float32),torch.tensor(self.dm[j],dtype=torch.float32)
@torch.inference_mode()
def evaluate(net,dl,device):
 net.eval();P=[];Q=[];Y=[];Z=[];GM=[];DM=[]
 for x,y,z,gm,dm in dl:
  g,d=net(x.to(device));P.append(g.softmax(1).cpu().numpy());Q.append(d.sigmoid().cpu().numpy());Y.append(y.numpy());Z.append(z.numpy());GM.append(gm.numpy());DM.append(dm.numpy())
 p,q,y,z,gm,dm=map(np.concatenate,(P,Q,Y,Z,GM,DM));v=gm==1;vd=dm==1;pred=p.argmax(1);r={'n':len(y),'grade_n':int(v.sum()),'accuracy':float(accuracy_score(y[v],pred[v])) if v.any() else None,'macro_f1':float(f1_score(y[v],pred[v],labels=[0,1,2,3],average='macro',zero_division=0)) if len(np.unique(y[v]))==4 else None,'mae':float(mean_absolute_error(y[v],pred[v])) if v.any() else None,'defects':{}}
 for i,k in enumerate(D):
  zz=z[vd,i];r['defects'][k]={'positive':int(zz.sum()),'f1':float(f1_score(zz,q[vd,i]>=.5,zero_division=0)) if zz.sum()>0 else None,'auprc':float(average_precision_score(zz,q[vd,i])) if len(np.unique(zz))==2 else None}
 return r,p,q

def main():
 a=argparse.ArgumentParser();a.add_argument('--manifest',default='data/fruit_timeseries.csv');a.add_argument('--split',default='data/baseline_split.csv');a.add_argument('--images',default='images');a.add_argument('--model',default='weights/lingbot-vision-vit-small');a.add_argument('--device',default='cuda');a.add_argument('--out',type=pathlib.Path,default=pathlib.Path('runs/patch_attention'));a.add_argument('--size',type=int,default=336);a.add_argument('--feature-batch',type=int,default=4);a.add_argument('--batch',type=int,default=64);a.add_argument('--epochs',type=int,default=20);a.add_argument('--seed',type=int,default=42);a.add_argument('--smoke-test',action='store_true');a=a.parse_args()
 if a.smoke_test:smoke();return
 sys.path.insert(0,str(ROOT/'bayberry_app'));import model_core as core
 torch.set_num_threads(4);torch.manual_seed(a.seed);np.random.seed(a.seed);random.seed(a.seed);device=torch.device(a.device);assert a.size%16==0 and min(a.feature_batch,a.batch,a.epochs)>0
 if a.out.exists() and any(a.out.iterdir()):raise ValueError('Use a new output directory to avoid mixing runs')
 a.out.mkdir(parents=True,exist_ok=True)
 d=pd.read_csv(a.manifest,low_memory=False).merge(pd.read_csv(a.split)[['task_id','region_id','baseline_split']],on=['task_id','region_id'],validate='one_to_one');assert d.grade_id.isin(range(4)).all();d=d[d.batch_id.eq('B01')].reset_index(drop=True);assert len(d)==12735 and d.image_name.nunique()==1415 and d.fruit_id.nunique()==9;assert d.width_px.eq(3840).all() and d.height_px.eq(2160).all();d.to_csv(a.out/'manifest_used.csv',index=False,encoding='utf-8-sig');paths=core.find_images(a.images,d);audit=core.audit_image_dimensions(d,paths,a.out/'image_dimensions.csv',False);assert not audit.status.eq('blocked').any(),'Image audit blocked; see CSV';f=extract(d,paths,core,a.model,device,a.feature_batch,a.size,a.out)
 idx={k:np.where(d.baseline_split.eq(k))[0] for k in d.baseline_split.unique()};assert set(idx)=={'train','val','internal_test'};assert [len(idx[k]) for k in ('train','val','internal_test')]==[8490,1415,2830];assert d.groupby('fruit_id').baseline_split.nunique().eq(1).all();assert set(d.loc[d.baseline_split.eq('internal_test'),'fruit_id'])=={'B01_F06','B01_F09'};tr=idx['train'];val=idx['val'];y=d.iloc[tr];gcount=np.bincount(y.loc[y.grade_mask.eq(1),'grade_id'],minlength=4);gw=torch.tensor((gcount.sum()/np.maximum(gcount,1))**.5,dtype=torch.float32,device=device);gw/=gw.mean();z=y.loc[y.defect_mask.eq(1),['defect_'+k for k in D]].to_numpy();pos=z.sum(0);pw=torch.tensor(np.clip((len(z)-pos)/np.maximum(pos,1),.25,5),dtype=torch.float32,device=device)
 net=PatchNet().to(device);opt=torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=.05);loader=lambda k,sh=False:DataLoader(Data(f,d,idx[k]),batch_size=a.batch,shuffle=sh,num_workers=0);best=-1.;history=[];patience=0
 for e in range(a.epochs):
  net.train();ls=[]
  for x,yy,zz,gm,dm in loader('train',True):
   x,yy,zz,gm,dm=[u.to(device) for u in (x,yy,zz,gm,dm)];opt.zero_grad();g,dp=net(x);l=loss(g,dp,yy,zz,gm,dm,gw,pw);l.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();ls.append(l.item())
  r,_,_=evaluate(net,loader('val'),device);score=r['macro_f1'];score=-r['mae'] if score is None else score;history.append({'epoch':e+1,'loss':float(np.mean(ls)),**{k:r[k] for k in ['accuracy','macro_f1','mae']}});print(history[-1],flush=True)
  if score>best:
   best=score;patience=0;torch.save({'heads':net.state_dict(),'grid':[7,7],'size':a.size,'grade_names':G,'defect_names':D,'seed':a.seed,'architecture':'PatchNet_7x7','weight_sha256':hashlib.file_digest((pathlib.Path(a.model)/'model.pt').open('rb'),'sha256').hexdigest()},a.out/'best_patch_head.pt')
  else:patience+=1
  if patience>=5:break
 pd.DataFrame(history).to_csv(a.out/'history.csv',index=False,encoding='utf-8-sig');net.load_state_dict(torch.load(a.out/'best_patch_head.pt',map_location=device,weights_only=True)['heads']);report={}
 for k in idx:
  r,p,q=evaluate(net,loader(k),device);report[k]=r;df=d.iloc[idx[k]][['batch_id','task_id','region_id','fruit_id','frame_index','grade','raw_defects']].copy();df['pred_grade']=np.array(G)[p.argmax(1)];df['BQI']=100*(1-(p@np.arange(4))/3);df['source_width_px']=3840;df['source_height_px']=2160;
  for i,n in enumerate(G):df['prob_grade_'+n]=p[:,i]
  for i,n in enumerate(D):df['prob_'+n]=q[:,i]
  df.to_csv(a.out/f'pred_{k}.csv',index=False,encoding='utf-8-sig')
 (a.out/'metrics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
