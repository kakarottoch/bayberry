'use strict';
const $=id=>document.getElementById(id),desk=location.hostname==='127.0.0.1',g=['特级','一级','二级','等外'],def=['碰伤','褐变','冷害','皱缩','软烂'],pct=v=>(100*v).toFixed(1)+'%';
const c=$('pic'),source=document.createElement('canvas'),v=$('stream'),msg=s=>$('message').textContent=s;
let session=location.hash.slice(1),boxes=[],hist=[],drag=null,stream=null,res=null,generation=0,busy=false,expiry,version=0;
if(!desk){$('take').hidden=false;$('info').textContent=session?'已打开手机端。拍照或选择图片，确认果框后提交。':'请扫描电脑端生成的临时二维码。'}
else{
 $('desktop').hidden=$('webcam').hidden=false;
 fetch('/status').then(r=>r.json()).then(o=>{
  $('info').textContent=o.ready?'已找到本地视觉骨干文件。新图首次识别需要加载模型。':'未找到原视觉骨干或 vision.py。仍可运行九果示例。';
  for(let s of o.ips)$('ip').add(new Option(s,s));
  if(!o.ips.length){$('open').disabled=true;$('link').textContent='未找到私人网络地址，连接个人热点或路由器后刷新。'}
 }).catch(()=>msg('本地服务已断开，请重新启动程序。'))
}
async function post(url,d){
 let r=await fetch(url,{method:'POST',headers:{'Content-Type':'application/json','X-Session':session},body:JSON.stringify(d)});
 let o=await r.json();if(!r.ok)throw Error(o.error||'请求失败');return o
}
function qr(url){
 let q=new BerryQR(5,0);q.addData(url);q.make();
 let n=q.getModuleCount(),a=$('qr');a.width=a.height=(n+8)*9;let t=a.getContext('2d');t.fillStyle='white';t.fillRect(0,0,a.width,a.height);t.fillStyle='black';
 for(let y=0;y<n;y++)for(let x=0;x<n;x++)if(q.isDark(y,x))t.fillRect((x+4)*9,(y+4)*9,9,9);
 a.hidden=false
}
$('pair').onclick=()=>$('pairing').hidden=!$('pairing').hidden;
$('open').onclick=async()=>{try{let o=await post('/pair',{ip:$('ip').value});qr(o.url);$('link').textContent='临时扫码入口已启用。若扫码后无法连接，请确认两台设备能在同一网络互访。';clearTimeout(expiry);expiry=setTimeout(()=>{$('qr').hidden=true;$('link').textContent='已到期，请重新生成。'},1800000)}catch(e){$('link').textContent=e.message}};
$('close').onclick=async()=>{try{await post('/close',{});clearTimeout(expiry);$('qr').hidden=true;$('link').textContent='手机连接已关闭。'}catch(e){$('link').textContent=e.message}};
function enabled(){ $('infer').disabled=busy||!boxes.length||(!desk&&!session);$('runSample').disabled=busy }
function invalidate(){generation++;res=null;$('items').textContent='等待识别';$('counts').textContent='';$('export').hidden=true;msg('');enabled()}
function paint(tmp=null){
 if(c.hidden)return;
 let a=c.getContext('2d'),W=c.width,H=c.height,sz=Math.round(W/(innerWidth<650?23:35));a.drawImage(source,0,0);a.font='bold '+sz+'px sans-serif';a.lineWidth=Math.max(2,sz*.16);
 let visible=res&&!res.sample;
 (tmp?boxes.concat([tmp]):boxes).forEach(([x,y,u,z],i)=>{
  let row=visible?res.rows[i]:null,label=(i+1)+(row?' '+g[row.grade]:'');
  a.strokeStyle=row&&row.review?'#fbad30':'#45ffd0';a.strokeRect(x*W,y*H,(u-x)*W,(z-y)*H);
  let w=a.measureText(label).width+sz*.6,h=sz*1.48,l=Math.min(x*W,W-w),t=Math.max(0,y*H-h);
  a.fillStyle='#142538';a.fillRect(l,t,w,h);a.fillStyle=a.strokeStyle;a.fillText(label,l+sz*.3,t+sz*1.07)
 });
 $('count').textContent=boxes.length+' 个框';enabled()
}
function edit(b){hist.push(boxes);if(hist.length>60)hist.shift();boxes=b;invalidate();paint()}
function auto(){
 let m=document.createElement('canvas'),s=Math.min(1,560/Math.max(c.width,c.height));m.width=Math.max(1,Math.round(c.width*s));m.height=Math.max(1,Math.round(c.height*s));
 let x=m.getContext('2d');x.drawImage(source,0,0,m.width,m.height);
 edit(locate(x.getImageData(0,0,m.width,m.height).data,m.width,m.height));
 msg(boxes.length?'已生成 '+boxes.length+' 个候选框，请检查漏框和重叠。':'没有找到合适的候选区域，请在图中拖动框选。')
}
$('auto').onclick=auto;$('undo').onclick=()=>{if(hist.length){boxes=hist.pop();invalidate();paint()}};$('clear').onclick=()=>edit([]);
function point(e){let b=c.getBoundingClientRect();return [(e.clientX-b.x)/b.width,(e.clientY-b.y)/b.height].map(v=>Math.max(0,Math.min(1,v)))}
function rect(e){let [x,y]=drag,[u,z]=point(e);return [Math.min(x,u),Math.min(y,z),Math.max(x,u),Math.max(y,z)]}
c.onpointerdown=e=>{if(e.isPrimary){drag=point(e);c.setPointerCapture(e.pointerId)}};
c.onpointermove=e=>{if(e.isPrimary&&drag)paint(rect(e))};
c.onpointercancel=()=>{drag=null;paint()};
c.onpointerup=e=>{
 if(!e.isPrimary||!drag)return;let b=rect(e),[x,y,u,z]=b;drag=null;
 if(Math.max((u-x)*c.clientWidth,(z-y)*c.clientHeight)<7){
  let i=boxes.map(([l,t,r,d])=>l<=x&&r>=x&&t<=y&&d>=y).lastIndexOf(true);
  if(i>=0)edit(boxes.filter((_,j)=>j!==i))
 }else if(Math.min((u-x)*c.width,(z-y)*c.height)<32)msg('请圈住完整的杨梅，框不能太小。');
 else if(boxes.length>=24)msg('每张照片最多 24 颗。');else edit(boxes.concat([b]));
 paint()
};
function stop(){if(stream)stream.getTracks().forEach(t=>t.stop());stream=null;v.srcObject=null;v.hidden=$('snap').hidden=true;$('webcam').textContent='打开摄像头'}
window.addEventListener('pagehide',stop);
function reset(){stop();version++;boxes=[];hist=[];drag=null;source.width=c.width=1;c.hidden=$('edit').hidden=true;$('idle').hidden=false;$('hours').value='';invalidate()}
$('reset').onclick=reset;
function load(im,w,h){
 if(!w||!h||Math.min(w,h)<32){msg('图片过小，无法识别');return}
 let s=Math.min(1,3840/Math.max(w,h));c.width=source.width=Math.round(w*s);c.height=source.height=Math.round(h*s);
 source.getContext('2d').drawImage(im,0,0,c.width,c.height);boxes=[];hist=[];c.hidden=$('edit').hidden=false;$('idle').hidden=true;$('hours').value='';auto()
}
$('upload').onchange=$('camera').onchange=e=>{
 let f=e.target.files[0];if(!f)return;e.target.value='';reset();let epoch=version,im=new Image();im.onload=()=>{URL.revokeObjectURL(im.src);if(version===epoch)load(im,im.width,im.height)};im.onerror=()=>{URL.revokeObjectURL(im.src);msg('浏览器无法读取此照片，请选择 JPEG 或 PNG 格式。')};im.src=URL.createObjectURL(f)
};
$('webcam').onclick=async()=>{if(stream)return stop();try{stream=await navigator.mediaDevices.getUserMedia({video:{width:{ideal:3840},height:{ideal:2160}}});v.srcObject=stream;v.hidden=$('snap').hidden=false;$('webcam').textContent='关闭摄像头'}catch{msg('无法使用摄像头，可改为选择照片。')}};
$('snap').onclick=()=>{if(v.videoWidth){version++;load(v,v.videoWidth,v.videoHeight);stop()}};
$('hours').oninput=()=>{invalidate();paint()};
function display(o,sample){
 res={...o,sample};let rows=o.rows,counts=g.map((n,j)=>n+' '+rows.filter(r=>r.grade===j).length);
 $('counts').textContent=counts.join(' · ')+' ｜ '+rows.filter(r=>r.review).length+' 颗建议复核';
 $('items').innerHTML='<p class="hint">'+(sample?'历史特征逐果留出 · '+o.hour.toFixed(2)+' h':o.hour===null?'纯图像分级':'图像与时间融合 · '+o.hour+' h')+'</p>'+rows.map((r,j)=>'<details><summary><b>'+(sample?'B':'#')+(j+1)+'　'+g[r.grade]+'</b>'+(sample?'人工 '+g[r.truth]:'最高分 '+pct(Math.max(...r.scores)))+(r.review?' <span class="warning">复核</span>':'')+'</summary><p class="hint">'+g.map((n,i)=>n+' '+pct(r.scores[i])).join(' · ')+'</p><p>纯图像判断　'+g[r.visual]+'</p>'+(r.defects?'<p class="hint">参照阳性比例　'+def.map((n,i)=>n+' '+pct(r.defects[i])).join(' · ')+'</p>':'')+'</details>').join('');
 $('export').hidden=false;paint();msg(sample?'九果历史推理完成。':'已识别 '+rows.length+' 颗，点开结果查看详情。')
}
async function run(sample){
 if(busy)return;
 let h=$('hours'),j=$('at');
 if(sample&&(!j.value||!j.checkValidity()))return msg('请输入 1 至 1415 的整数');
 if(!sample&&(!boxes.length||!h.checkValidity()))return msg('请检查果框和时间范围');
 if(sample)reset();
 busy=true;invalidate();paint();const epoch=generation;msg('正在电脑端处理，请稍候…');
 try{
  let d=sample?{frame:+j.value-1}:{photo:source.toDataURL('image/jpeg',.97).split(',')[1],boxes,hour:h.value===''?null:+h.value};
  let o=await post(sample?'/replay':'/predict',d);
  if(generation===epoch)display(o,sample)
 }catch(e){if(generation===epoch)msg(e.message+'。请确认电脑服务已打开。')}
 finally{busy=false;enabled()}
}
$('infer').onclick=()=>run(false);$('example').onclick=()=>$('sample').hidden=!$('sample').hidden;$('runSample').onclick=()=>run(true);
$('export').onclick=()=>{
 if(!res)return;
 let rows=[['来源','编号','小时','预测等级','人工等级','纯图像','预警',...g,...def,'左','上','右','下']];
 res.rows.forEach((r,j)=>rows.push([res.sample?'历史留出':'新图',j+1,res.hour??'',g[r.grade],g[r.truth]||'',g[r.visual],r.review?'是':'否',...r.scores,...(r.defects||Array(5).fill('')),...(res.sample?Array(4).fill(''):boxes[j])]));
 let a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['\uFEFF'+rows.map(r=>r.join(',')).join('\r\n')],{type:'text/csv;charset=utf-8'}));a.download='BerryVision_'+Date.now()+'.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),10000)
};
