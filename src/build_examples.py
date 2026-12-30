"""Export local real crops, selected by manual labels, with provenance. No fake images."""
import argparse,csv,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'bayberry_app'))
from app import Replay,GRADES,DEFECTS
from gallery import image_for,box_crop

def main():
    p=argparse.ArgumentParser();p.add_argument('--images',type=Path);p.add_argument('--out',type=Path,default=ROOT/'examples/local');p.add_argument('--per-category',type=int,default=3);a=p.parse_args();r=Replay(ROOT,a.images);a.out.mkdir(parents=True,exist_ok=True);d=r.df;rows=[];errors=[]
    for kind,label in [('grade',g) for g in GRADES]+[('defect',g) for g in DEFECTS]+[('defect','无缺陷')]:
        subset=d[d.grade.eq(label)] if kind=='grade' else d[d.defect_mask.eq(1)&d.raw_defects.astype(str).str.contains(label,regex=False)]
        # Select one time point per distinct fruit before selecting additional observations.
        subset=subset.assign(_preferred=~subset.split.isin(['internal_test','external_B02'])).sort_values(['_preferred','elapsed_min'])
        used=set();count=0
        for row in subset.itertuples():
            if count>=max(1,min(a.per_category,20)):break
            if row.fruit_id in used:continue
            if r.path(row.batch_id,int(row.frame_index)) is None:continue
            try:im=image_for(r,row.batch_id,int(row.frame_index));crop=box_crop(im,[row.x1_pct/100,row.y1_pct/100,row.x2_pct/100,row.y2_pct/100]);name=f'{kind}_{label}_{row.fruit_id}_{int(row.frame_index):04d}.jpg';crop.save(a.out/name,quality=95)
            except (OSError,ValueError) as e:errors.append(str(e));continue
            used.add(row.fruit_id);count+=1;rows.append(dict(file=name,category=kind,label=label,fruit_id=row.fruit_id,batch=row.batch_id,frame_index=row.frame_index,elapsed_min=row.elapsed_min,source_image=row.image_name,grade=row.grade,defects=row.raw_defects,split=row.split,roi_width=crop.width,roi_height=crop.height))
    cols=['file','category','label','fruit_id','batch','frame_index','elapsed_min','source_image','grade','defects','split','roi_width','roi_height']
    with (a.out/'manifest.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rows)
    print(f'Exported {len(rows)} real crops to {a.out}; {len(errors)} unreadable candidates. No synthetic photos. Review before sharing.')
if __name__=='__main__':main()
