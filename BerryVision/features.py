import sys,itertools,pandas as pd,numpy as np

from engine import *
f=pd.read_csv(Path(__file__).parent/'data/labels.csv',low_memory=False)
X=unit(np.load(Path(__file__).parent/'data/mean384.npz',allow_pickle=False)['features'].reshape(12735,-1)); T=f.elapsed_min.values/60
Y=f.grade_id.values
Z=f[['defect_'+d for d in DEFECTS]].values
M=f.defect_mask.values
G=f.slot_id.values
A=range(1,10)
F=np.eye(4)[Y]
def sums(g):
 ix=G==g
 return (X[ix].T@X[ix],X[ix].T@F[ix],X[ix].sum(0),F[ix].sum(0),ix.sum())
sx={g:sums(g) for g in A}
def visual(train,idx):
 a,b,c,d,n=[sum(x) for x in zip(*[sx[i] for i in train])]
 u=np.linalg.solve(a-np.outer(c,c)/n+10*np.eye(len(c)),b-np.outer(c,d)/n)
 return (X[idx]-c/n)@u+d/n
def pre():
 # ±18 nominal frames, checked against timestamps
 H=T[:1415];assert np.array_equal(T,np.tile(H,9))
 j=np.arange(1415)[:,None]+np.arange(-18,19);k=j.clip(0,1414)
 diff=H[k]-H[:,None];good=(abs(diff)<=3)&(j==k)
 idx=k[None,None,:,:]+np.arange(9)[None,:,None,None]*1415
 d=np.zeros((9,9,1415,37))
 for g in range(9):
  for m in range(9):
   b=X[m*1415:(m+1)*1415];q=X[g*1415:(g+1)*1415]
   for l,off in enumerate(range(-18,19)):
    d[g,m,:,l]=np.einsum('ij,ij->i',q,b[k[:,l]])
 return d,idx,diff,good
def bank(beta,drop=False):
 w=np.exp(beta*(D-1)-.5*diff**2)*good
 if drop:w[:,:,:,18]=0
 def agg(U):
  return np.einsum('ijtl,jtlk->ijtk',w,U[idx[0]],optimize=True)
 return agg(F),agg(M[:,None]*Z),agg(M[:,None])
def vote(B,test,train):
 r=[a[np.array(test)-1][:,np.array(train)-1].sum(1).reshape(-1,a.shape[-1]) for a in B]
 return r[0]/r[0].sum(-1,keepdims=True),r[1]/r[2]
def rows(test):return np.where(np.isin(G,test))[0]
def cache():
 global D,idx,diff,good
 D,idx,diff,good=pre()
 return {b:bank(b) for b in [0,50,100,200]}
