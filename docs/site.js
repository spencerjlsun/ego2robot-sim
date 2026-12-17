'use strict'
const $=s=>document.getElementById(s), put=(id,t)=>$(id).textContent=t, vid=$('bot'), human=$('human')
let chosen='All', limit=9, list=cases, active, camera='ego', last=-1,yt=null
const clock=t=>Math.floor(t/60)+':'+String(Math.floor(t%60)).padStart(2,'0'),root=()=> 'media/'+active.id+'/'
const groups=['All',...new Set(cases.map(t=>t.name))]
function report(){
 const i=Math.max(0,Math.min(active.n-1,Math.floor((vid.currentTime||0)*active.hz+.001)))
 if(i===last)return
 last=i;$('seek').value=i;put('time',clock(i/active.hz)+' / '+clock(active.n/active.hz))
 const p=active.phase.find(x=>i>=x[0]&&i<=x[1])
 put('clock','SOURCE '+active.src[i]+'  /  ROBOT '+i)
 put('phase',p[2].replaceAll('_',' ')+(p[3].some(Boolean)?'  •  CONTACT':''))
 put('tcp',active.xyz[i].map((a,j)=>(active.arms===1?'TCP':j?'R':'L')+'  '+a.join(' ')).join('   /   ')+' mm')
 if(!active.video&&human.readyState>=1&&!human.seeking){
  const delta=vid.currentTime-human.currentTime
  if(Math.abs(delta)>.085)human.currentTime=vid.currentTime
  else if(!vid.paused&&human.readyState>=2){
   const target=vid.playbackRate*(1+Math.max(-.08,Math.min(.08,1.25*delta)))
   if(Math.abs(target-human.playbackRate)>.008)human.playbackRate=target
  }
 }
}
function pause(){vid.pause();human.pause();put('play','▶')}
function play(){vid.play().catch(()=>{});if(!active.video)human.play().catch(()=>{})}
function go(s){
 vid.currentTime=s;if(!active.video&&human.readyState>=1)human.currentTime=s;last=-1;report()
}
function mode(name,first=false){
 const time=first ? .001 : vid.currentTime,run=!first&&!vid.paused;pause();camera=name
 for(const id of ['sourceView','wideView','other'])$(id).setAttribute('aria-pressed',String(({sourceView:'ego',wideView:'wide',other:'iiwa'})[id]===name))
 put('rightTitle',name==='iiwa'?'iiwa · 200 mm back':active.arms===2?'Dual Panda':'Panda')
 vid.poster=name==='ego'?root()+'main.webp':'';vid.src=root()+name+'.mp4';vid.playbackRate=human.playbackRate=+$('rate').value
 vid.onloadedmetadata=()=>{go(time);if(run)play()};vid.load()
}
function select(t,start=false){
 if(!t)return;pause();active=t;last=-1
 $('other').hidden=t.id!=='hoyer_reorient-03060';put('sourceView',t.video?'Tool view':'Source view')
 $('seek').max=t.n-1
 put('ordinal',String(cases.indexOf(t)+1).padStart(2,'0')+' / '+cases.length)
 put('title',t.title);put('goal',t.goal)
 put('details',t.note+' '+t.mode+'. '+t.n+' frames at '+t.hz+' Hz. Source window '+t.first+'–'+t.last+'. Positions use the base of each arm.'+(t.video?' The robot views use a rendered countertop and granular material.':''))
 if(results.photo?.[t.id]!=null)$('details').append(' Unmasked source area '+results.photo[t.id].toFixed(1)+'% on average.')
 $('provenance').replaceChildren();const label=document.createElement(t.link?'a':'span');label.textContent=t.source+(t.link?' ↗':'')
 if(t.link){label.href=t.link;label.target='_blank';label.rel='noopener'}
 $('provenance').append(label,'   /   '+t.sourceId+'   /   '+t.license)
 $('download').href='data/'+t.id+'.npz';$('download').download=t.id+'.npz'
 $('openSingle').href=root()+'ego.mp4'
 $('embed').replaceChildren();human.hidden=Boolean(t.video);$('embed').hidden=!t.video
 $('leftTitle').hidden=Boolean(t.video)
 if(t.video){
  human.removeAttribute('src');human.load()
  const f=document.createElement('iframe');f.src='https://www.youtube-nocookie.com/embed/'+t.video+'?start='+Math.floor(t.offset+t.first/t.rawFPS)+'&end='+Math.ceil(t.offset+(t.last+1)/t.rawFPS)+'&playsinline=1&rel=0';f.title=t.source;f.allowFullscreen=true
  $('embed').append(f);$('provenance').append(' · Play the original separately at source speed.')
 }else{human.poster=root()+'source.webp';human.src=root()+'human.mp4';human.load()}
 mode(camera==='iiwa'?'wide':camera,true);report()
 document.querySelectorAll('.card').forEach(el=>el.setAttribute('aria-current',el.dataset.key===t.id))
 if(start){
  const u=new URL(location.href);u.searchParams.set('task',t.id);u.hash='viewer';history.replaceState(null,'',u)
  $('viewer').scrollIntoView({block:'start'});play()
 }
}
function find(){
 const term=$('search').value.toLowerCase().trim()
 list=cases.filter(t=>(chosen==='All'||t.name===chosen)&&[t.id,t.name,t.title,t.goal,t.source,t.sourceId].join(' ').toLowerCase().includes(term))
 $('cards').replaceChildren()
 document.querySelectorAll('#filters button').forEach(b=>b.setAttribute('aria-pressed',String(b.textContent===chosen)))
 for(const t of list.slice(0,limit)){
  const b=document.createElement('button');b.className='card';b.dataset.key=t.id;b.setAttribute('aria-current',t.id===active?.id)
  const img=new Image();img.src='media/'+t.id+'/main.webp';img.alt='';img.loading='lazy'
  const a=document.createElement('strong'),d=document.createElement('span'),n=document.createElement('span')
  a.textContent=t.title;d.className='minor';d.textContent=t.sourceId+' · '+(t.n/t.hz).toFixed(1)+' s';n.className='num';n.textContent=t.arms===2?'DUAL':'SINGLE'
  b.append(img,n,a,d);b.onclick=()=>select(t,true);$('cards').append(b)
 }
 put('count',Math.min(list.length,limit)+' of '+list.length+' trajectories');$('more').hidden=list.length<=limit
 if(!list.length)put('cards','No matching episodes. Try a different task or source.')
}
for(const g of groups){let b=document.createElement('button');b.textContent=g;b.onclick=()=>{chosen=g;limit=9;find()};$('filters').append(b)}
$('search').oninput=()=>{limit=9;find()};$('more').onclick=()=>{limit+=12;find()}
function step(d){const group=list.includes(active)?list:cases;select(group[(group.indexOf(active)+group.length+d)%group.length],true)}
$('next').onclick=()=>step(1);$('prev').onclick=()=>step(-1)
vid.onwaiting=()=>{if(!active.video)human.pause()}
vid.onplaying=()=>{
 if(!active.video&&!vid.paused){
  if(human.readyState>=1&&Math.abs(human.currentTime-vid.currentTime)>.04)human.currentTime=vid.currentTime
  human.play().catch(()=>{})
 }
}
vid.ontimeupdate=report;vid.onseeked=report;vid.onplay=()=>{put('play','Ⅱ');if(!active.video)human.play().catch(()=>{})};vid.onpause=()=>{put('play','▶');human.pause()};vid.onended=()=>{go(0);play()}
$('play').onclick=vid.onclick=human.onclick=()=>vid.paused?play():pause()
$('seek').oninput=()=>go(+$('seek').value/active.hz)
$('rate').onchange=()=>human.playbackRate=vid.playbackRate=+$('rate').value
$('expand').onclick=()=>{if(document.fullscreenElement)document.exitFullscreen();else if($('viewer').requestFullscreen)$('viewer').requestFullscreen();else vid.webkitEnterFullscreen?.()}
$('contact').onclick=()=>{pause();const p=active.phase.find(a=>a[3].some(Boolean));go((p[0]+.1)/active.hz)}
$('sourceView').onclick=()=>mode('ego');$('wideView').onclick=()=>mode('wide');$('other').onclick=()=>mode('iiwa')
function showFilm(t){
 pause()
 document.querySelectorAll('#archive video').forEach(v=>v.pause())
 const v=$('film'), modal=$('movie')
 if(!modal.open)modal.showModal()
 v.preload='auto'
 if(v.dataset.mutedFallback && navigator.userActivation?.isActive){
  v.muted=false
  delete v.dataset.mutedFallback
 }
 if(v.error)v.load()
 function position(){
  if(!modal.open)return
  const when=Math.max(0, Math.min(t, Number.isFinite(v.duration)?v.duration-.1:t))
  if(Math.abs(v.currentTime-when)>.05)v.currentTime=when
 }
 v.onloadedmetadata=position
 position()
 v.play().catch(error=>{
  if(!modal.open || error.name!=='NotAllowedError' || v.onloadedmetadata!==position)return
  // A link opened directly has no playback gesture. Native controls allow unmuting.
  v.muted=true
  v.dataset.mutedFallback='1'
  v.play().catch(()=>{})
 })
}
$('watch').onclick=()=>showFilm(0)
for(const b of document.querySelectorAll('[data-clip]'))b.onclick=()=>showFilm(+b.dataset.clip)
for(const id of ['block-27082','dice-15494','stapler-8135','tape_measure-15517','suz_011']){
 const t=cases.find(c=>c.id===id),b=document.createElement('button')
 b.className='button';b.textContent=t.title+' ↗'
 b.onclick=()=>{chosen='All';$('search').value='';limit=9;find();select(t,true)}
 $('quick').append(b)
}
$('close').onclick=()=>$('movie').close();$('movie').onclose=()=>{$('film').onloadedmetadata=null;$('film').pause()}
if('requestVideoFrameCallback'in vid){const tick=()=>{report();vid.requestVideoFrameCallback(tick)};vid.requestVideoFrameCallback(tick)}
function study(i){
 const s=results.studies[i];$('plot').src='assets/plot'+(i+1)+'.png?v=15';$('plot').alt=s.title;put('legend',s.caption)
 document.querySelectorAll('#studies button').forEach((el,k)=>{el.setAttribute('aria-pressed',k===i);el.nextSibling.hidden=k!==i})
}
results.studies.forEach((s,i)=>{const b=document.createElement('button'),n=document.createElement('span'),text=document.createElement('p');n.textContent='0'+(i+1);b.append(n,s.title);b.onclick=()=>study(i);text.textContent=s.copy;$('studies').append(b,text)})
for (const s of results.cost){const p=document.createElement('p');p.textContent=s;$('cost').append(p)}
let embedded=false
$('mobile').ontoggle=()=>{
 if(embedded||!$('mobile').open)return;embedded=true
 for (const [k,s]of [['nav','TurtleBot3 Burger · indoor navigation'],['pick','Ridgeback and Panda · mobile manipulation']]){
  const box=document.createElement('div');$('archive').append(s,box)
  for (const name of ['human','ego','wide']){const v=document.createElement('video');v.preload='metadata';v.src='v6/'+k+'-'+name+'.mp4';v.controls=true;v.playsInline=true;v.muted=true;v.title=name;box.append(v)}
  const vs=[...box.children], programmatic=new WeakSet()
  let driver=null,raf=0
  function align(v,force=false){
   for(const u of vs){
    if(u===v||u.readyState<1||u.seeking)continue
    const delta=v.currentTime-u.currentTime
    if(Math.abs(delta)>(force ? .008 : .085)){
     programmatic.add(u);u.currentTime=v.currentTime
    }else if(!u.paused&&u.readyState>=2){
     const target=v.playbackRate*(1+Math.max(-.08,Math.min(.08,delta*1.25)))
     if(Math.abs(target-u.playbackRate)>.008)u.playbackRate=target
    }
   }
  }
  function tick(){
   if(!driver||driver.paused)return
   align(driver);raf=requestAnimationFrame(tick)
  }
  for(const v of vs){
   v.onplay=()=>{
    if(driver||v.paused)return
    pause();driver=v
    for(const u of $('archive').querySelectorAll('video'))if(!vs.includes(u))u.pause()
    align(v,true)
    for(const u of vs)if(v!==u&&u.paused)u.play().catch(()=>{})
    tick()
   }
   v.onplaying=()=>{if(driver)align(driver)}
   v.onpause=()=>{
    if(!v.paused||!driver)return
    const source=driver;driver=null;cancelAnimationFrame(raf)
    for(const u of vs){u.pause();u.playbackRate=source.playbackRate}
    align(source,true)
   }
   v.onseeked=()=>{
    if(programmatic.delete(v))return
    if(!driver||v===driver)align(v,true)
    else if(Math.abs(v.currentTime-driver.currentTime)>.15)driver.currentTime=v.currentTime
   }
  }

 }
}
const key=new URL(location.href).searchParams.get('task')
select(cases.find(t=>t.id===key||t.sourceId===key)||cases[0]);find();study(0)
if(new URL(location.href).searchParams.has('chapter'))showFilm(Math.min(113.9,Math.max(0,Number(new URL(location.href).searchParams.get('chapter'))||0)))
if(key==='nav'||key==='pick'){$('mobile').open=true;$('mobile').scrollIntoView()}
