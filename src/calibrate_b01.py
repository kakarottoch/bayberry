"""Validation-only calibration and replay creation for B01; no test-based fitting."""
import argparse,itertools,json,shutil
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import f1_score,accuracy_score,mean_absolute_error,cohen_kappa_score,confusion_matrix
G=['特级','一级','二级','等外'];D=['霉变','碰伤','褐变','冷害','皱缩','软烂'];S=['train','val','internal_test']
def main(a):
    folder=Path(a.run);manifest=pd.read_csv(a.manifest,low_memory=False);manifest=manifest[manifest.batch_id.eq('B01')];assert len(manifest)==12735
    data={k:pd.read_csv(folder/f'pred_{k}.csv',low_memory=False).merge(manifest[['task_id','region_id','image_name','elapsed_min','capture_time','x1_pct','y1_pct','x2_pct','y2_pct','grade_mask','defect_mask']+['defect_'+d for d in D]],on=['task_id','region_id'],validate='one_to_one') for k in S}
    assert all(x.batch_id.eq('B01').all() for x in data.values()) and sum(map(len,data.values()))==12735
    v=data['val'];v=v[v.grade_mask.eq(1)];y=v.grade.map({g:i for i,g in enumerate(G)}).to_numpy();e=v[['prob_grade_'+g for g in G]].to_numpy()@np.arange(4);best=(-1,-1e9);cuts=None
    for t in itertools.product(np.arange(.2,1.21,.1),np.arange(.9,2.11,.1),np.arange(1.8,2.91,.1)):
        if not t[0]<t[1]<t[2]:continue
        yp=np.digitize(e,t);cm=np.bincount(y*4+yp,minlength=16).reshape(4,4);f=(2*cm.diagonal()/np.maximum(cm.sum(0)+cm.sum(1),1)).mean();key=(f,-sum((np.array(t)-[.5,1.5,2.5])**2))
        if key>best:best=key;cuts=list(map(float,t))
    v=data['val'];v=v[v.defect_mask.eq(1)];ts={}
    for d in D:
        target=v['defect_'+d].to_numpy();score=v['prob_'+d].to_numpy();ts[d]=.5
        if min(int(target.sum()),int(len(target)-target.sum()))>=20:ts[d]=float(max(np.arange(.025,.976,.025),key=lambda t:(f1_score(target,score>=t,zero_division=0),-abs(t-.5))))
    cal=dict(grade_names=G,grade_cutpoints=cuts,defect_thresholds=ts,note='B01 validation fruit only; exploratory calibration. No B02 used.')
    m={};replay=[]
    for k,v in data.items():
        mask=v.grade_mask.eq(1);yy=v.loc[mask,'grade'].map({g:i for i,g in enumerate(G)}).to_numpy();yp=np.digitize(v[['prob_grade_'+g for g in G]].to_numpy()@np.arange(4),cuts);pg=yp[mask];dv=v[v.defect_mask.eq(1)];dm={}
        for d in D:
            target=dv['defect_'+d].to_numpy();pos=int(target.sum());neg=len(target)-pos;dm[d]=dict(positive=pos,negative=neg,f1=float(f1_score(target,dv['prob_'+d].to_numpy()>=ts[d],zero_division=0)) if pos else None)
        m[k]=dict(grade_accuracy=float(accuracy_score(yy,pg)),grade_macro_f1=float(f1_score(yy,pg,labels=range(4),average='macro',zero_division=0)),grade_mae=float(mean_absolute_error(yy,pg)),grade_qwk=float(cohen_kappa_score(yy,pg,weights='quadratic')),confusion=confusion_matrix(yy,pg,labels=range(4)).tolist(),defects=dm,defect_macro_f1_both_classes=float(np.mean([x['f1'] for x in dm.values() if x['positive'] and x['negative']])))
        v['split']=k;replay.append(v.drop(columns=['defect_'+d for d in D]))
    for name,obj in [('calibration_config.json',cal),('calibrated_metrics.json',m)]: (folder/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    pd.concat(replay).sort_values(['frame_index','fruit_id']).to_csv(folder/'replay.csv',index=False,encoding='utf-8-sig')
    print(json.dumps(m,ensure_ascii=False,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',default='runs/B01_retrain');p.add_argument('--manifest',default='data/fruit_timeseries.csv');main(p.parse_args())
