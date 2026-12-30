"""Reproduce the B01 fitted classifier and nested evaluation. Optional --pairs for the matched study."""
import os,sys
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from features import *
import features, json
from sklearn.metrics import confusion_matrix,f1_score,cohen_kappa_score,classification_report
root=Path(__file__).resolve().parent;out=root/'reproduced';out.mkdir(exist_ok=True)
def stat(y,p):
 e=np.abs(y-p);cm=np.bincount(4*y+p,minlength=16).reshape(4,4)
 return dict(n=len(y),correct=int((e==0).sum()),accuracy=float((e==0).mean()),macro_f1=float(np.mean(2*cm.diagonal()/(cm.sum(1)+cm.sum(0)).clip(1))),mae=float(e.mean()),large=int((e>=2).sum()),miss=int(((y==3)&(p!=3)).sum()))
def scores(t,tr):
 i=rows(t);v=visual(tr,i)
 res={}
 for b in [50,100,200]:
  p,_=vote(B[b],t,tr)
  for c in [.8,.9,.95]:
   res[b,c]=gated(p,v,c)
 return res,v
def select(train):
 folds=[]
 for g in train:
  tr=sorted(set(train)-{g});a,_=scores([g],tr)
  folds.append(a)
 yy=Y[rows(train)]
 r={k:stat(yy,np.vstack([u[k] for u in folds]).argmax(-1)) for k in folds[0]}
 return max(r,key=lambda k:r[k]['accuracy']+r[k]['macro_f1']),r
B=cache()
best,ab=select(list(A));print('final',best,ab,flush=True)
args=[];preds=[];vis=[];aux=[];base=[];fix=[];plain=[];excl=[]
drop={b:features.bank(b,True) for b in [50,100,200]}
for g in A:
 tr=sorted(set(A)-{g})
 (b,c),r=select(tr)
 a,v=scores([g],tr)
 p=a[b,c]
 z,q=vote(B[b],[g],tr)
 preds.append(p);vis.append(v);aux.append(q);base.append(vote(B[0],[g],tr)[0]);fix.append(a[best]);plain.append(z)
 excl.append(gated(vote(drop[b],[g],tr)[0],v,c))
 args.append(dict(fruit='B'+str(g),beta=b,cut=c,**stat(Y[G==g],p.argmax(-1))))
 print(args[-1],flush=True)
P,V,Q,H,L,Z0,E=map(np.vstack,[preds,vis,aux,base,fix,plain,excl])
W=review(P,V)
def summary(p):
 y=p.argmax(-1);return dict(**stat(Y,y),qwk=float(cohen_kappa_score(Y,y,weights='quadratic')),matrix=confusion_matrix(Y,y).tolist())
stats={name:summary(p) for name,p in zip(['nested','image','time','fixed','without_gate','exclude_same_frame'],[P,V,H,L,Z0,E])}
stats['accept']=stat(Y[~W],P[~W].argmax(1));stats['review']=stat(Y[W],P[W].argmax(1))
stats['defects']={s:dict(positive=int(Z[M==1,j].sum()),f1=float(f1_score(Z[M==1,j],Q[M==1,j]>=.5))) for j,s in enumerate(DEFECTS)}
print('Nested',stats['nested'],flush=True)
stats['selection']=best;stats['folds']=args
pd.DataFrame(args).to_csv(out/'folds.csv',index=False,encoding='utf-8-sig')
df=f[['elapsed_min','frame_index','slot_id','grade','grade_id','review_status','defect_mask']].copy()
df['prediction']=np.take(GRADES,P.argmax(1));df['pred_id']=P.argmax(1);df['image_only']=V.argmax(1);df['time_only']=H.argmax(1);df['review']=W
for j,n in enumerate(GRADES):df['score_'+n]=P[:,j]
for j,n in enumerate(DEFECTS):df['ref_'+n]=Q[:,j];df['label_'+n]=Z[:,j]
df.to_csv(out/'predictions.csv',index=False,encoding='utf-8-sig')
np.savez(out/'oof.npz',P=P,V=V,Q=Q,H=H,W=W)
model=features.fit(X,T,Y,Z,M);model.update(beta=best[0],cut=best[1])
np.savez_compressed(out/'final.npz',**model)

heads={}
for g in A:
 train=G!=g
 heads[f'b{g}'],heads[f'c{g}']=ridge(X[train],F[train])
np.savez(out/'folds.npz',**heads)
t=np.load(root/'trained.npz',allow_pickle=False)
assert all(np.allclose(t[k],model[k]) for k in t.files)
assert np.array_equal(df.pred_id,pd.read_csv(root/'evaluation/predictions.csv').pred_id)
(out/'summary.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')
print('Verified all 12,735 held-out grades and fitted coefficients.',flush=True)
if '--pairs' not in sys.argv:sys.exit(0)
old=pd.read_csv(root/'evaluation/matched252.csv').rename(columns={'old':'test_fixed_accuracy'})
allpairs=[]
for hold in itertools.combinations(A,3):
 tr=sorted(set(A)-set(hold));best,_=select(tr);ii=rows(hold);v=visual(tr,ii)
 p=vote(B[best[0]],hold,tr)[0]
 y=gated(p,v,best[1]).argmax(1)
 t=vote(B[0],hold,tr)[0].argmax(1)
 for val in hold:
  mask=G[ii]!=val
  h='H'+''.join(map(str,hold));row=old[(old.fit==h)&(old.validation=='B'+str(val))].iloc[0]
  allpairs.append(dict(fit=h,beta=best[0],cut=best[1],train=row.train,validation=row.validation,test=row.test,old=row.test_fixed_accuracy,time=(t[mask]==Y[ii][mask]).mean(),visual=(v.argmax(1)[mask]==Y[ii][mask]).mean(),**stat(Y[ii][mask],y[mask])))
r=pd.DataFrame(allpairs);r.to_csv(out/'matched252.csv',index=False,encoding='utf-8-sig')
print('Matched 252 mean:',r.accuracy.mean())

stats['matched']=dict(r[['old','time','visual','accuracy','macro_f1']].mean());stats['improved']=int((r.accuracy>r.old).sum())
(out/'summary.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')
