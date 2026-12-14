'use strict';
const $=id=>document.getElementById(id);
const movie=$('cinema').querySelector('video'),v=$('spin'),slider=$('frame');
$('watch').onclick=()=>{v.pause();$('cinema').showModal();movie.play().catch(()=>{});};
$('close').onclick=()=>$('cinema').close();
$('cinema').addEventListener('close',()=>movie.pause());
const phase={approach:'双臂接近',stabilize:'夹持瓶身',grasp:'夹盖',turn_1:'第一次旋转',open:'松开右爪',reset:'空爪回腕',regrasp:'重新夹紧',turn_2:'第二次旋转',lift:'向上提盖',clear_right:'向右移开',hold:'保持'};
const pts=timeline.map((row,i)=>[7+i*486/365,107-row[2]*.45]);
$('curve').setAttribute('points',pts.map(p=>p.join(',')).join(' '));
function update(i){
 const [src,p,a,l,r,engaged]=timeline[i], [x,y]=pts[i];
 slider.value=i;
 $('num').textContent='F '+String(i).padStart(3,'0')+' / 365';
 $('angle').textContent=a.toFixed(1)+'°';
 $('gap').textContent='对应源帧 '+src+'。左爪开度 '+l.toFixed(1)+' mm，右爪 '+r.toFixed(1)+' mm。';
 $('phase').textContent=phase[p]+' · '+(engaged?'螺纹接合':'已经脱扣');
 $('cursor').setAttribute('d','M'+x+' 0v115');$('dot').setAttribute('cx',x);$('dot').setAttribute('cy',y);
}
function seek(){const i=+slider.value;update(i);if(v.readyState>=1)v.currentTime=(i+.25)/30;}
slider.oninput=()=>{v.pause();seek();};
v.addEventListener('loadedmetadata',seek,{once:true});seek();
function follow(){if(v.paused)return;update(Math.min(365,Math.floor(v.currentTime*30)));requestAnimationFrame(follow);}
v.onplay=()=>{$('toggle').textContent='Ⅱ 暂停';follow();};
v.onpause=()=>{$('toggle').textContent='▶ 播放';};
v.onended=()=>update(365);
$('toggle').onclick=()=>{if(!v.paused){v.pause();return;}if(+slider.value===365||+slider.value===175)v.currentTime=0;v.play().catch(()=>{});};
let selection;
const cells=new Map(),key=(s,w)=>s+'-'+w;
function choose(){
 let s=+$('space').value,w=+$('width').value;
 const [node,d,ms,pass]=cells.get(key(s,w));
 $('s').textContent=s+' mm';$('w').textContent=w+' mm';
 $('dist').textContent=(d>0?'+':'')+d.toFixed(3)+' mm';$('ms').textContent=(+ms.toFixed(2))+' ms';
 $('verdict').textContent=pass?'通过':'碰撞';$('verdict').style.color=pass?'var(--green)':'var(--red)';
 if(selection)selection.classList.remove('picked');
 selection=node;node.classList.add('picked');
}
for (const [s,w,d,ms,pass] of grid.slice().sort((a,b)=>b[0]-a[0]||a[1]-b[1])){
 const node=document.createElement('button');node.type='button';node.tabIndex=-1;
 node.title='中心距 '+s+' mm · 开度 '+w+' mm · '+(pass?'通过':'碰撞');node.setAttribute('aria-label',node.title);
 if(!pass)node.classList.add('fail');
 node.onclick=()=>{$('space').value=s;$('width').value=w;choose();};
 cells.set(key(s,w),[node,d,ms,pass]);$('matrix').append(node);
}
$('space').oninput=$('width').oninput=choose;choose();
