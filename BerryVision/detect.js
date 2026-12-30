// Generate editable proposals for separated red or purple fruit on a light neutral surface.
function locate(data,w,h){
 const mask=new Uint8Array(w*h),stack=new Int32Array(w*h),boxes=[];
 for(let i=0;i<mask.length;i++){
  let r=data[4*i],g=data[4*i+1],b=data[4*i+2];
  mask[i]=+(r>=26&&r>g*1.17&&r-g>13&&r>b*.89&&r<253&&g<190)
 }
 for(let i=0;i<mask.length;i++){
  if(!mask[i])continue;
  stack[0]=i;mask[i]=0;let count=0,top=1,x0=w,y0=h,x1=0,y1=0;
  while(top){
   let a=stack[--top],x=a%w,y=(a/w)|0;count++;
   x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y);
   for(let u=Math.max(y-1,0);u<=Math.min(y+1,h-1);u++)for(let v=Math.max(x-1,0);v<=Math.min(x+1,w-1);v++){
    let k=u*w+v;if(mask[k]){mask[k]=0;stack[top++]=k}
   }
  }
  let a=x1-x0+1,b=y1-y0+1;
  if(count<w*h*.0015||Math.min(a,b)<9||a/b<.52||a/b>1.92||count/(a*b)<.27||a*b>.93*w*h)continue;
  let dx=.045*a,dy=.045*b;
  boxes.push({count,box:[Math.max(0,(x0-dx)/w),Math.max(0,(y0-dy)/h),Math.min(1,(1+x1+dx)/w),Math.min(1,(1+y1+dy)/h)]})
 }
 return boxes.sort((a,b)=>b.count-a.count).slice(0,24).map(o=>o.box).sort((a,b)=>a[1]-b[1]||a[0]-b[0])
}
