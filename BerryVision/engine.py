"""B01 research classifier. No torch needed for cached features."""
import numpy as np
from pathlib import Path
GRADES=['特级','一级','二级','等外']
DEFECTS=['碰伤','褐变','冷害','皱缩','软烂']
def unit(x):
    x=np.asarray(x,dtype=np.float64)[...,:384]
    n=np.linalg.norm(x,axis=-1,keepdims=True)
    if x.shape[-1]!=384 or not np.isfinite(n).all() or (n<1e-9).any():raise ValueError('无效视觉向量')
    return x/n
def softmax(s):
    a=np.exp(s-s.max(-1,keepdims=True))
    return a/a.sum(-1,keepdims=True)
def ridge(x,y):
    a=x-x.mean(0)
    b=np.linalg.solve(a.T@a+10*np.eye(x.shape[1]),a.T@(y-y.mean(0)))
    return b,y.mean(0)-x.mean(0)@b
def fit(x,h,y,z,valid):
    x=unit(x);y=np.eye(4)[y]; b,c=ridge(x,y)
    order=np.argsort(h,kind='stable')
    return dict(ref=x[order],hours=h[order],labels=y[order],defects=z[order],valid=valid[order],b=b,c=c)
def gated(p,v,cut):
    s=softmax(6*v)
    return np.where(s[...,3:4]>=cut,s,p)
def review(p,v):
    return (p.argmax(-1)!=v.argmax(-1))|(p.max(-1)<.65)
def predict(model,feature,hour=None):
    x=unit(np.asarray(feature).reshape(-1))
    v=x@model['b']+model['c']
    if hour is None:
        return softmax(6*v),v,None,True
    h=model['hours']
    if not np.isfinite(hour) or not 0<=hour<=h.max()+1e-6:raise ValueError('时间超出实测范围')
    ii=np.flatnonzero(abs(h-hour)<=3)
    if not len(ii):raise ValueError('无相近时段的参照记录')
    w=softmax(float(model['beta'])*(model['ref'][ii]@x)-.5*(h[ii]-hour)**2)
    p=gated(w@model['labels'][ii],v,float(model['cut']))
    w=w*model['valid'][ii]
    z=w@model['defects'][ii]/w.sum() if w.sum()>0 else None
    return p,v,z,bool(review(p,v))
