const $=s=>document.getElementById(s),names=['特级','一级','二级','等外'],colors=['#268978','#94c9ad','#edbc71','#af4263'];
let mode='p',frame=538,timer=null;
$('legend').innerHTML=names.map((n,j)=>'<span class="key"><i style="background:'+colors[j]+'"></i>'+n+'</span>').join('');
const canvas=data.p.map((_,i)=>{let r=document.createElement('div');r.className='series';r.innerHTML='<span>B'+(i+1)+'</span><canvas width="1415" height="2"></canvas>';$('plot').appendChild(r);return r.lastChild});
function plot(){canvas.forEach((c,i)=>{let ctx=c.getContext('2d');for(let t=0;t<1415;t++){ctx.fillStyle=colors[data[mode][i][t]];ctx.fillRect(t,0,1,2)}})}
function draw(){
 $('seek').value=frame;$('hour').textContent=(data.minutes[frame]/60).toFixed(2)+' h';$('num').textContent='第 '+(frame+1)+' 帧';
 $('marker').style.left='calc(42px + (100% - 42px) * '+(frame/1414)+')';
 const m=mode==='y'?'p':mode;
 $('head').textContent={p:'融合',t:'时间',v:'图像'}[m];let match=0;
 $('compare').innerHTML=data[m].map((row,i)=>{let pred=row[frame],truth=data.y[i][frame];match+=+(pred===truth);return '<tr><td>B'+(i+1)+'</td><td class="'+(pred===truth?'':'diff')+'">'+names[pred]+'</td><td>'+names[truth]+'</td></tr>'}).join('');
 $('hit').textContent=match+' / 9 一致';
 let special=m==='p'&&(frame===538||frame===228);
 $('tip').textContent=special?(frame===538?'B1 的人工等级为等外，融合模型判为一级。纯图像判断为等外，触发复核预警。':'B9 的人工等级为二级，融合模型判为特级。点击“跨级误判”切换另一次记录。'):'拖动时间轴查看同一时刻的九条记录。浅红色单元格表示与人工标签不同。'+(mode==='y'?'色带显示人工等级，表格保留融合结果供对照。':'');
}
function stop(){clearInterval(timer);timer=null;$('play').textContent='播放'}
function move(j){stop();frame=Math.max(0,Math.min(1414,j));draw()}
function choose(m){mode=m;document.querySelectorAll('[data-id]').forEach(b=>{b.classList.toggle('active',b.dataset.id===m);b.setAttribute('aria-pressed',b.dataset.id===m)});plot();draw()}
$('modes').onclick=e=>{if(e.target.dataset.id)choose(e.target.dataset.id)};
$('play').onclick=()=>{if(timer)return stop();if(frame>=1414)frame=0;$('play').textContent='暂停';timer=setInterval(()=>{frame=Math.min(1414,frame+6);draw();if(frame===1414)stop()},320)};
$('prev').onclick=()=>move(frame-1);$('next').onclick=()=>move(frame+1);$('err').onclick=()=>{move(frame===538?228:538);choose('p')};
$('seek').oninput=e=>move(+e.target.value);
function point(e){let r=canvas[0].getBoundingClientRect();move(Math.round((e.clientX-r.left)*1414/r.width))}
$('plot').onpointerdown=e=>{$('plot').setPointerCapture(e.pointerId);point(e)};$('plot').onpointermove=e=>{if(e.buttons)point(e)};
let cm=Array.from({length:4},()=>[0,0,0,0]);
for(let i=0;i<9;i++)for(let j=0;j<1415;j++)cm[data.y[i][j]][data.p[i][j]]++;
$('cm').innerHTML='<tr><th>人工 / 预测</th>'+names.map(n=>'<th>'+n+'</th>').join('')+'</tr>'+cm.map((r,i)=>'<tr><th>'+names[i]+'</th>'+r.map((n,j)=>'<td class="'+(i===j?'diag':n>400?'hot':'')+'">'+n+'</td>').join('')+'</tr>').join('');
$('bars').innerHTML=[['纯图像','v'],['纯时间','t'],['图像与时间','p']].map(([n,m])=>{let a=0;for(let i=0;i<9;i++)for(let j=0;j<1415;j++)a+=+(data[m][i][j]===data.y[i][j]);let s=(100*a/12735).toFixed(2)+'%';return '<div class="bar"><span>'+n+'</span><div><i style="width:'+s+(m==='p'?';background:#97254e':'')+'"></i></div><b>'+s+'</b></div>'}).join('');
choose(mode)
