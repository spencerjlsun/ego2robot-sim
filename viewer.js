// Ego2Robot. The robot presentation timestamp drives the paired player.
// External YouTube excerpts have their own native transport and source clock.
'use strict';
const $=id=>document.getElementById(id), r=$('robot'), h=$('human'), viewer=$('viewer'), movie=$('movie'), seek=$('seek');
const pad=n=>String(n).padStart(2,'0'), clock=t=>Math.floor(t/60)+':'+pad(Math.floor(t%60)), short=n=>pad(n+1);
const reduced=matchMedia('(prefers-reduced-motion: reduce)');
const make=(tag,text,css='')=>{const e=document.createElement(tag);e.textContent=text;e.className=css;return e};
const link=(title,url)=>{const e=make('a',title);e.href=url;e.target='_blank';e.rel='noopener';return e};
let current, idx, camera, kuka, active, playing=false, epoch=0, hold=false, tickId=0, selected='All', pausedForScroll=false;
let length=0,n=0,events=[],stored=0,last=-1;
const speed=()=>Number($('speed').value);
const rate=()=>active.forEach(v=>v.playbackRate=speed());
function icon(){
 $('toggle').setAttribute('aria-label',playing?'Pause':'Play');
 $('toggle').innerHTML='<svg viewBox="0 0 20 20" fill="currentColor" width="18" height="18"><path d="'+(playing?'M4 3h4v14H4zM12 3h4v14h-4z':'M5 2l13 8-13 8z')+'"/></svg>';
}
function display(t){
 const f=Math.min(n-1,Math.floor(t*current.fps+1e-4));
 if(f===last)return;
 last=f;seek.value=t;$('at').textContent=clock(t);$('frame').textContent='F '+String(f).padStart(4,'0')+'  /  '+current.fps+' Hz';
 let low=0,high=events.length;
 while(low+1<high){let m=(low+high)>>1;if(events[m][0]<=f)low=m;else high=m}
 $('phase').textContent=events[low][1];
 if(current.id==='close')$('timing').textContent=f>=410?'Held frame':'Aligned footage';
}
function jump(t){
 stored=Math.min(Math.max(t,0),length-1/current.fps);
 last=-1;display(stored);
 for(const v of active){if(v.readyState>=1)v.currentTime=stored}
}
function stop(){playing=false;cancelAnimationFrame(tickId);r.pause();h.pause();icon()}
function fail(t){stop();$('alert').hidden=false;$('alert').textContent=t}
function tick(){
 if(!playing)return;
 if(!hold && r.readyState>=2 && !r.seeking && !r.dataset.loading){
  const t=r.currentTime;stored=t;display(t);
  if(!current.yt && h.readyState>=2 && !h.seeking && !r.seeking){
   const delta=h.currentTime-t;
   if(Math.abs(delta)>.105){h.currentTime=t;h.playbackRate=speed()}
   else if(Math.abs(delta)>.028)h.playbackRate=speed()*(delta>0?.95:1.05);
   else if(h.playbackRate!==speed())h.playbackRate=speed();
   if(h.paused && !r.paused && !r.ended && length-t>.13)h.play().catch(()=>{});
  }
 }
 tickId=requestAnimationFrame(tick);
}
function start(){
 if(playing)return;
 if(r.ended||stored>=length-.5/current.fps)jump(0);
 const seq=epoch;playing=true;pausedForScroll=false;$('alert').hidden=true;rate();icon();
 Promise.all(active.map(v=>v.play())).catch(e=>{
  if(seq===epoch && playing && e.name!=='AbortError')fail(e.name==='NotAllowedError'?'Press play to begin.':'Playback failed. Check your connection and try again.');
 });
 tickId=requestAnimationFrame(tick);
}
function toggle(){pausedForScroll=false;if(playing)stop();else start()}
for(const v of [r,h]){
 v.onclick=toggle;v.muted=true;
 v.onloadedmetadata=()=>{delete v.dataset.loading;if(active.includes(v)){v.playbackRate=speed();if(stored>0)v.currentTime=stored}};
 v.onerror=()=>{if(active.includes(v)&&v.getAttribute('src'))fail('Could not load '+v.getAttribute('src')+'. Reload this page to retry.')};
}
r.onended=()=>{if(playing && !r.dataset.loading){stop();jump(0);start()}};
$('toggle').onclick=toggle;$('speed').onchange=rate;
seek.oninput=()=>jump(Number(seek.value));seek.onpointerdown=()=>{hold=playing;if(hold)stop()};
function release(){if(hold){hold=false;start()}}
window.addEventListener('pointerup',release);window.addEventListener('pointercancel',release);
function cams(x){
 if(x.id==='nav')return {ego:'Room cameras',sim_onboard:'Onboard',wide:'Wide map'};
 return {ego:x.yt?'Tool view':x.id==='pick'?'Onboard':'Source view',wide:'Wide view'}
}
function setVideo(v,file){file+="?v=5";if(v.getAttribute('src')!==file){v.dataset.loading="true";v.src=file;v.load()}}
function sourceFrame(x){
 const e=$('external');
 if(!x.yt){if(e.childElementCount)e.replaceChildren();return}
 const [id,a,b]=x.yt;
 if(e.firstChild?.dataset.id===id)return;
 const f=document.createElement('iframe');f.title=x.source[0]+' · YouTube';f.allowFullscreen=true;f.dataset.id=id;
 f.referrerPolicy='strict-origin-when-cross-origin';f.allow='encrypted-media; picture-in-picture; fullscreen';
 f.src='https://www.youtube-nocookie.com/embed/'+id+'?start='+Math.floor(a)+'&end='+Math.ceil(b)+'&playsinline=1&rel=0';
 e.replaceChildren(f);
}
function render(i,cam,second=false,time=0,run=true,save=true){
 epoch++;stop();pausedForScroll=false;hold=false;idx=i;current=cases[i];let x=current;
 kuka=second && x.twin;camera=x.views.includes(cam)?cam:(x.id==='tray'?'wide':'ego');
 const prefix=x.id+(kuka?'-k':''),key=prefix+'-'+camera;
 n=kuka?x.nK:x.n;length=n/x.fps;events=phases[key];stored=Math.max(0,Math.min(length-1/x.fps,time));
 active=x.yt?[r]:[r,h];last=-1;$('alert').hidden=true;
 $('task').textContent=x.title;$('number').textContent=short(i)+' / '+cases.length;
 $('model').hidden=!x.twin;$('model').value=kuka?'k':'';
 $('views').replaceChildren(...Object.entries(cams(x)).map(([v,title])=>{
  const b=make('button',title);b.setAttribute('aria-pressed',String(camera===v));
  b.onclick=()=>{if(camera!==v)render(i,v,kuka,stored,playing)};return b
 }));
 $('timing').textContent=x.id==='nav'?'Ego footage':'Aligned footage';
 $('machine').textContent=(kuka?'KUKA iiwa':x.robot)+' · Simulation';
 $('goal').textContent=x.goal;$('note').textContent=x.note;
 const [credit,url,license]=x.source;
 $('source').replaceChildren(url?link((x.yt?'Open YouTube at '+clock(x.yt[1])+' · ':'')+credit+' ↗',url):credit,'  /  '+license);
 if(x.yt)$('note').textContent='YouTube plays on its own clock. The controls below the videos operate the robot. '+x.note;
 viewer.classList.toggle('youtube',!!x.yt);h.hidden=!!x.yt;$('external').hidden=!x.yt;sourceFrame(x);
 $('panels').style.setProperty('--ar',2*Math.max(1.26,x.ratio));
 seek.max=length-1/x.fps;seek.step=1/x.fps;$('until').textContent=clock(length);
 if(!x.yt)setVideo(h,(x.id==='cycle'?prefix:x.id)+'-human.mp4');
 else if(h.hasAttribute('src')){h.removeAttribute('src');h.load()}
 setVideo(r,key+'.mp4');jump(stored);rate();
 document.querySelectorAll('#cards a').forEach(a=>{if(a.dataset.id===x.id)a.setAttribute('aria-current','true');else a.removeAttribute('aria-current')});
 if(save){const u=new URL(location.href);u.hash='';u.search='';u.searchParams.set('task',x.id);u.searchParams.set('view',camera);if(kuka)u.searchParams.set('arm','kuka');try{history.replaceState(null,'',u)}catch{}}
 if(run)start();
}
$('model').onchange=e=>{const k=e.target.value==='k';render(idx,camera,k,stored/length*(k?current.nK:current.n)/current.fps,playing)};
function advance(d){render((idx+d+cases.length)%cases.length,null,false,0,true)}
$('prev').onclick=()=>advance(-1);$('next').onclick=()=>advance(1);
function expand(){
 const on=viewer.classList.toggle('expanded');document.body.classList.toggle('lock',on);
 $('full').setAttribute('aria-label',on?'Collapse comparison':'Expand comparison');$('full').title=$('full').getAttribute('aria-label');
}
$('full').onclick=expand;
window.onkeydown=e=>{
 if(movie.open)return;
 if(e.key==='Escape'&&viewer.classList.contains('expanded'))expand();
 if(e.target.matches('select,input,button,a,iframe')||e.ctrlKey||e.metaKey||e.altKey)return;
 if(viewer.getBoundingClientRect().bottom<80)return;
 if(e.code==='Space'){e.preventDefault();toggle()}
 if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();stop();jump((last+(e.key==='ArrowLeft'?-1:1))/current.fps)}
};
$('watch').onclick=()=>{stop();movie.showModal();movie.querySelector('video').play().catch(()=>{})};
$('dismiss').onclick=()=>movie.close();movie.onclose=()=>{movie.querySelector('video').pause();if(location.hash==='#film')history.replaceState(null,'',location.pathname+location.search)};
movie.onclick=e=>{if(e.target===movie)movie.close()};
const refined=new Set(['drawer','insert','pick','redcap']);
function filter(name){
 selected=name;
 for(const b of $('filters').children)b.setAttribute('aria-pressed',String(b.dataset.name===name));
 for(const a of $('cards').children)a.hidden=name==='Refined'?!refined.has(a.dataset.id):name!=='All'&&name!==a.dataset.group
}
for(const g of ['All','Refined','Mobile','Bimanual','Tabletop','Long horizon','Assembly','Cooking']){
 const b=make('button',g+'  '+cases.filter(x=>g==='All'||x.group===g||(g==='Refined'&&refined.has(x.id))).length);b.dataset.name=g;b.onclick=()=>filter(g);$('filters').append(b)
}
cases.forEach((x,i)=>{
 const a=make('a','');a.dataset.group=x.group;a.dataset.id=x.id;a.href='?task='+x.id;
 const t=make('div','','thumbnail');t.style.backgroundPosition=(i%3*50)+'% '+Math.floor(i/3)*25+'%';
 t.append(make('span','▶  '+clock(x.n/x.fps)+(x.yt?'  ·  YouTube':'')+(x.twin?'  ·  2 robots':''),'index'));
 a.append(t,make('small',short(i)+'  /  '+x.group+'  ·  '+x.robot),make('h3',x.title));
 a.onclick=e=>{if(e.ctrlKey||e.metaKey||e.shiftKey||e.altKey)return;e.preventDefault();render(i,null,false,0,true);viewer.scrollIntoView({behavior:'instant',block:'start'});$('toggle').focus({preventScroll:true})};
 $('cards').append(a)
});
for(const name of new Set(cases.map(x=>x.source[0]))){
 const group=cases.filter(x=>x.source[0]===name),[credit,url,license]=group[0].source;
 const p=make('div','');p.append(url?link(credit,url):credit,' · '+license+' · '+group.map(x=>short(cases.indexOf(x))).join(', '));$('sources').append(p)
}
filter('All');
function initial(){
 const q=new URLSearchParams(location.search),i=Math.max(0,cases.findIndex(x=>x.id===(q.get('task')||'insert')));
 render(i,q.get('view'),q.get('arm')==='kuka',0,!reduced.matches,false)
}
initial();if(location.hash==='#film'){$('watch').click()}window.onpopstate=()=>{if(new URLSearchParams(location.search).get('task')!==current.id)initial()};
new IntersectionObserver(([e])=>{
 if(!e.isIntersecting && playing){stop();pausedForScroll=true}
 else if(e.isIntersecting && pausedForScroll && !movie.open)start()
},{threshold:0}).observe(viewer);
