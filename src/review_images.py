"""Verify paths/dimensions and build annotated contact sheets for identity review."""
import argparse
from pathlib import Path
import pandas as pd
from PIL import Image,ImageDraw,ImageOps
from train import find_images, audit_image_dimensions

def main(a):
    df=pd.read_csv(a.manifest,low_memory=False);df=df[df.batch_id.eq("B01")];paths=find_images(a.images,df);out=Path(a.out);out.mkdir(parents=True,exist_ok=True);n=0
    # Inspect all files' headers; contact sheets sample first, last and periodic frames plus maximum position shift and all QC tasks.
    audit=audit_image_dimensions(df,paths,out/'image_dimensions.csv',False)
    if a.audit_only:return
    if (audit.status=='blocked').any():raise RuntimeError('Image audit failed. Inspect image_dimensions.csv before continuing.')
    dimensions={r.image_name:(int(r.actual_width),int(r.actual_height)) for r in audit.itertuples()}
    for batch,dd in df.groupby('batch_id'):
        chosen=set(dd.frame_index.unique()[::a.step]);chosen.update([dd.frame_index.min(),dd.frame_index.max()]);chosen.update(dd.nlargest(8,'step_distance_pct').frame_index);chosen.update(dd.loc[dd.qc_flags.notna(),'frame_index'])
        canvas=None
        for i,f in enumerate(sorted(chosen)):
            rows=dd[dd.frame_index==f];name=rows.image_name.iloc[0];
            with Image.open(paths[name]) as im:thumb=im.convert('RGB').resize((480,270),Image.Resampling.LANCZOS)
            draw=ImageDraw.Draw(thumb)
            for _,r in rows.iterrows():
                rect=(r.x1_pct*4.8,r.y1_pct*2.7,r.x2_pct*4.8,r.y2_pct*2.7);draw.rectangle(rect,outline='#00ff66',width=2);draw.text((rect[0]+3,rect[1]+3),str(r.fruit_id),fill='white',stroke_width=2,stroke_fill='black')
            if i%8==0:canvas=Image.new('RGB',(960,4*296),'white')
            x=i%2*480;y=(i%8)//2*296;canvas.paste(thumb,(x,y));ImageDraw.Draw(canvas).text((x+6,y+274),f'{batch} frame {f:04} / {rows.elapsed_min.iloc[0]:.1f} min / {dimensions[name][0]}x{dimensions[name][1]}',fill='black')
            if i%8==7 or i==len(chosen)-1:canvas.save(out/f'{batch}_{i//8+1:02}.jpg',quality=90);n+=1
    print(f'{len(paths)} image paths and dimensions verified; {n} contact sheets generated. Identity still requires human confirmation.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',default='data/fruit_timeseries.csv');p.add_argument('--images',required=True);p.add_argument('--out',default='review');p.add_argument('--step',type=int,default=100);p.add_argument('--audit-only',action='store_true');p.add_argument('--allow-resized-b02',action='store_true');main(p.parse_args())
