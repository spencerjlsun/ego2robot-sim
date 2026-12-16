'use strict';
const by = id => document.getElementById(id);
const all = selector => Array.from(document.querySelectorAll(selector));
const icon = name => '<svg aria-hidden="true"><use href="#'+name+'"/></svg>';
const esc = text => String(text).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'})[c]);
const robotNames = {
  iiwa:'KUKA iiwa', ur5e:'UR5e', panda:'Franka Panda', precision_panda:'Panda · precision',
  dual_panda:'Dual Panda', mobile_panda:'Mobile Panda', mobile_bimanual:'Mobile dual Panda',
  dexterous_allegro:'Panda + Allegro'
};
const families = {
  mobile_bimanual:'Mobile dual-arm', bimanual:'Dual-arm', tabletop_rigid:'Tabletop', articulated:'Mechanisms & tools',
  mobile_nav_manip:'Mobile manipulation', precision:'Precision', dexterous:'Reorientation', internet_wild:'Everyday tasks'
};
const labels = ['Object-centric replay', 'Agent architecture', 'Cross-robot transfer', 'Physical traces', 'Agent costs', 'Policy rollouts','Held-out object positions and source area'];
const figureNumber=key=>[1,2,7,3,4,5,6].indexOf(Number(key))+1;
function activate(b, txt) { b.title=txt; b.setAttribute('aria-label',txt); }
function copyButton(el, getValue) {
  let t, label = el.innerHTML;
  el.onclick = async () => {
    try { await navigator.clipboard.writeText(getValue()); }
    catch {
      const text=document.createElement('textarea');
      text.value=getValue(); document.body.append(text);
      text.select();
      let copied=false;
      try { copied=document.execCommand('copy'); } catch {}
      text.remove();
      if(!copied) { window.prompt('Copy this text',getValue()); return; }
    }
    clearTimeout(t); el.textContent='Copied';
    t=setTimeout(()=>el.innerHTML=label,1500);
  };
}

const clips=window.EPISODES;
const params=new URLSearchParams(location.search);
const player=document.querySelector('.player');
const screens=document.querySelector('.screens');
const videos=all('.screens video');
const urlFor=(clip,view,ext)=>'media/'+clip.id+'/'+view+'.'+ext;
const pad=x=>String(x).padStart(2,'0');
const linkTo=()=>'?case='+encodeURIComponent(current.id)+(mode==='wide'?'&view=wide':'')+'#gallery';
const saveLocation=()=>{
  if(location.protocol!=='file:') history.replaceState(null,'',linkTo());
};
let mode=params.get('view')==='wide'?'wide':'ego';
let current, filtered, frame=0, playing=false, generation=0, raf=0;
let inSight=false, wantsPlay=!matchMedia('(prefers-reduced-motion: reduce)').matches;
let yt=null, ytReady=false, ytLast=0;
const externalTime=()=>current.offset+(current.sourceMs?.[frame]/1000||frame/current.fps);
function externalMessage(allow=true) {
  by('external').innerHTML='<a href="'+esc(current.url)+'" target="_blank" rel="noopener">Source on YouTube ↗</a>'+
    (allow?'<button id="embed">Load excerpt</button>':'');
  if(allow) by('embed').onclick=loadExternal;
}
function loadExternal(){
  const cur=current;
  const valid=()=>current===cur;
  const create=()=>{
    if(!valid()) return;
    by('external').innerHTML='<div id="yt"></div>';
    yt=new YT.Player('yt',{host:'https://www.youtube-nocookie.com',videoId:cur.videoId,
      playerVars:{start:Math.floor(externalTime()),playsinline:1,controls:1,rel:0},events:{
        onReady:e=>{
          if(!valid())return;
          ytReady=true; e.target.mute(); e.target.seekTo(externalTime(),true);
          if(playing)e.target.playVideo();
        },
        onError:()=>{if(valid()){ytReady=false;externalMessage(false);}}
      }});
  };
  if(window.YT?.Player)return create();
  by('embed').textContent='Loading…'; by('embed').disabled=true;
  window.onYouTubeIframeAPIReady=create;
  const script=document.createElement('script');
  script.src='https://www.youtube.com/iframe_api';
  script.onerror=()=>{if(valid())externalMessage(false);};
  document.head.append(script);
}
function syncControl(){
  by('toggle').innerHTML=icon(playing?'pause':'play');
  activate(by('toggle'),playing?'Pause':'Play');
}
function stop(){
  playing=false; ++generation; cancelAnimationFrame(raf);
  videos.forEach(v=>v.pause()); if(ytReady) yt.pauseVideo(); syncControl();
}
function updateFrame(n,force=false){
  n=Math.max(0,Math.min(current.frames-1,n));
  if(n===frame&&!force)return;
  frame=n;
  by('seek').value=n;
  by('seek').style.setProperty('--progress',100*n/(current.frames-1)+'%');
  by('time').textContent=(n/current.fps).toFixed(2)+' / '+(current.frames/current.fps).toFixed(2)+'s';
  let out='<span>Frame '+(n+1)+' / '+current.frames+'</span>';
  const lines=current.trace?.slice(n*current.arms,(n+1)*current.arms)||[];
  for(const [i,[x,y,z,touch,phase]] of lines.entries()){
    const name=current.arms>1?'Arm '+(i+1):'EEF';
    out+='<span><b>'+name+' XYZ</b> ['+[x,y,z].join(', ')+'] mm <i class="'+(touch?'on':'')+'">'+
      esc(current.phases[phase].replaceAll('_',' '))+'</i></span>';
  }
  by('pose').innerHTML=out;
}
const active=()=>videos.filter(v=>!v.hidden);
function seek(n){
  loadActive();updateFrame(n);
  for(const v of active()) v.currentTime=(frame+.01)/current.fps;
  if(ytReady)yt.seekTo(externalTime(),true);
}
function tick(){
  if(!playing)return;
  const lead=by(mode), t=lead.currentTime;
  if(lead.ended||t>=current.frames/current.fps-.003){ stop(); seek(0); start(); return; }
  updateFrame(Math.floor(t*current.fps+.0001));
  const human=by('human');
  if(!human.hidden && human.readyState>=2 && !human.seeking && Math.abs(human.currentTime-t)>.045){
    human.currentTime=t;
  }
  if(ytReady&&performance.now()-ytLast>450){
    ytLast=performance.now();
    if(Math.abs(yt.getCurrentTime()-externalTime())>.36)yt.seekTo(externalTime(),true);
  }
  raf=requestAnimationFrame(tick);
}
async function start(){
  if(playing || document.hidden || by('modal').open || library.open)return;
  loadActive();const key=++generation;
  playing=true; syncControl(); by('warn').hidden=true;
  if(frame>=current.frames-1)seek(0);
  if(ytReady)yt.playVideo();
  const tracks=active();
  for(const v of tracks){
    if(Math.abs(v.currentTime-frame/current.fps)>.046)v.currentTime=(frame+.01)/current.fps;
    v.playbackRate=Number(by('speed').value);
  }
  const result=await Promise.allSettled(tracks.map(v=>v.play()));
  if(generation!==key||!playing)return;
  if(result.some(r=>r.status==='rejected')){
    stop(); wantsPlay=false;
    if(tracks.some(v=>v.error)){
      by('warn').textContent='Could not open the video. Press play to retry.';
      by('warn').hidden=false;
    }
    return;
  }
  tick();
}
function auto(){
  if(inSight&&!document.hidden&&!by('modal').open&&!library.open){
    loadActive();
    if(wantsPlay)start();
  }else stop();
}
function toggle(){
  wantsPlay=!playing;
  if(wantsPlay){
    for(const v of active())if(v.error)v.load();
    start();
  }else stop();
}
function step(n){wantsPlay=false; stop(); seek(n);}
function view(){
  by('ego').hidden=mode!=='ego'; by('wide').hidden=mode!=='wide';
  all('[data-view]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.view===mode)));
  const ratio=current.dimensions[0]/current.dimensions[1];
  screens.classList.toggle('portrait',mode==='ego'&&ratio<1.3);
  screens.style.setProperty('--ratio',Math.max(.85,ratio)*2);
}
for(const b of all('[data-view]'))b.onclick=()=>{
  if(mode===b.dataset.view)return;
  stop(); mode=b.dataset.view; view(); seek(frame); saveLocation(); auto();
};
by('toggle').onclick=toggle;
for(const v of videos)v.onclick=toggle;
by('forward').onclick=()=>step(frame+1);
by('backward').onclick=()=>step(frame-1);
by('seek').oninput=()=>step(Number(by('seek').value));
by('speed').onchange=()=>{
  videos.forEach(v=>v.playbackRate=Number(by('speed').value));
  if(ytReady)yt.setPlaybackRate(Number(by('speed').value));
};
by('expand').onclick=async()=>{
  if(document.fullscreenElement)return document.exitFullscreen();
  if(player.classList.contains('full')){player.classList.remove('full');return;}
  try{await player.requestFullscreen();}catch{player.classList.add('full');}
};
document.addEventListener('keydown',e=>{
  if(e.key==='Escape'){player.classList.remove('full');closeMenu();}
  if(library.open||!inSight||e.altKey||e.ctrlKey||e.metaKey||by('modal').open||e.target.matches('select,button,input,a,summary'))return;
  if(e.key===' '){e.preventDefault();toggle();}
  if(e.key==='ArrowLeft'){e.preventDefault();step(frame-1);}
  if(e.key==='ArrowRight'){e.preventDefault();step(frame+1);}
});
function reflectSelection(){
  const strip=by('strip');
  for(const b of all('#strip button')){
    const selected=b.dataset.id===current.id;
    b.setAttribute('aria-pressed',String(selected));
    if(!selected) continue;
    const x=b.offsetLeft;
    if(x<strip.scrollLeft||x+b.offsetWidth>strip.scrollLeft+strip.clientWidth)
      strip.scrollLeft=Math.max(0,x-(strip.clientWidth-b.offsetWidth)/2);
  }
  by('pick').value=current.id;
  by('idx').textContent=pad(filtered.indexOf(current)+1)+' / '+pad(filtered.length);
}
function choose(clip,action=false){
  stop(); current=clip; frame=-1; by('warn').hidden=true;
  if(yt){yt.destroy();yt=null;} ytReady=false;
  by('external').replaceChildren();
  by('external').hidden=!clip.external;by('human').hidden=clip.external;
  if(clip.external)externalMessage();
  by('clipTitle').textContent=clip.title;
  by('pick').title=clip.title;
  by('seek').max=clip.frames-1;refreshReport();
  by('action').textContent=clip.action.replace(/;\s+([a-z])/gi,(_,letter)=>'. '+letter.toUpperCase());
  by('tag').textContent=(families[clip.family]||clip.family)+'  /  '+(robotNames[clip.robot]||clip.robot);
  by('robotName').textContent=robotNames[clip.robot];
  let name=esc(clip.source);
  if(clip.url)name='<a target="_blank" rel="noopener" href="'+esc(clip.url)+'">'+name+' ↗</a>';
  by('credit').innerHTML='Source &nbsp;'+name+' &nbsp;·&nbsp; <small>'+esc(clip.license)+'</small>';
  for(const ext of ['csv','json']){
    by(ext).href='data/'+clip.id+'.'+ext;
    by(ext).download=clip.id+'-motion.'+ext;
  }
  view();
  for(const v of videos){
    v.pause();v.removeAttribute('src');v.removeAttribute('poster');v.preload='none';v.load();
    if(v.id==='human'&&clip.external)continue;
    v.muted=true;
    if(!v.hidden)v.poster=urlFor(clip,v.id,'webp');
  }
  updateFrame(0); reflectSelection();
  if(action){
    saveLocation();
    const rect=screens.getBoundingClientRect();
    if(rect.y<5||rect.bottom>innerHeight)by('gallery').scrollIntoView({block:'start'});
  }
  auto();
}
function family(val){
  filtered=clips.filter(c=>val==='all'||c.family===val);
  by('familyText').textContent=val==='all'?'All tasks':families[val];
  by('family').value=val;
  stripImages.disconnect();by('strip').replaceChildren();by('pick').replaceChildren();
  for(const [i,c] of filtered.entries()){
    by('pick').add(new Option(pad(i+1)+'  /  '+c.title+'  ·  '+c.id,c.id));
    const b=document.createElement('button');
    b.dataset.id=c.id;
    b.innerHTML='<div><img alt="" loading="lazy" data-src="'+urlFor(c,'tile','webp')+'"><span>'+pad(i+1)+'</span></div><strong>'+esc(c.title)+'</strong>';
    b.onclick=()=>choose(c,true);by('strip').append(b);stripImages.observe(b.querySelector('img'));
  }
  by('strip').scrollLeft=0; updateScroll();
}
function updateScroll(){
  const el=by('strip');
  by('scrollBack').disabled=el.scrollLeft<1;
  by('scrollMore').disabled=el.scrollLeft+el.clientWidth>=el.scrollWidth-1;
}
by('strip').onscroll=updateScroll;
new ResizeObserver(updateScroll).observe(by('strip'));
for(const [btn,dir] of [['scrollBack',-1],['scrollMore',1]]){
  by(btn).onclick=()=>by('strip').scrollBy({left:dir*by('strip').clientWidth*.9,behavior:'smooth'});
}
const clipIndex=new Map(clips.map(c=>[c.id,c]));
const outcomes=c=>window.STUDY?.episodes?.[c.id]||{};
const library=by('library');
const report=by('episodeInfo');
const loadingTrace=new Set();
window.attachTrace=([id,trace,times])=>{
  const clip=clipIndex.get(id);
  if(!clip)return;
  clip.trace=trace;clip.sourceMs=times;
  loadingTrace.delete(id);
  if(clip===current)updateFrame(frame,true);
};
function loadActive(){
  for(const v of active())if(!v.getAttribute('src')){
    v.preload='auto';
    v.src=urlFor(current,v.id,'mp4');
    if(frame>0)v.currentTime=(frame+.01)/current.fps;
  }
  if(current.trace||loadingTrace.has(current.id))return;
  const id=current.id,script=document.createElement('script');
  loadingTrace.add(id);
  script.src=urlFor(current,'trace','js');
  script.onerror=()=>{loadingTrace.delete(id);script.remove();};
  script.onload=()=>script.remove();
  document.head.append(script);
}
function detail(label,value){
  return '<span><small>'+esc(label)+'</small><strong>'+esc(value)+'</strong></span>';
}
function refreshReport(){
  const scores=outcomes(current);
  const score=(key)=>scores[key]===undefined?'Pending':scores[key]?'Passed':'Review';
  const err=scores.ik_error_mm??current.error;
  report.innerHTML=detail('Episode ID',current.id)+detail('Source frames',current.first+'–'+current.last)+
    detail('Replay clock',current.frames+' frames · '+current.fps+' Hz')+
    detail('Peak position error',Number.isFinite(err)?err.toFixed(3)+' mm':'—')+
    (scores.video_action?detail('Video action',scores.video_action.replaceAll('_',' '))+detail('Dynamics test',scores.dynamics_test.replaceAll('_',' ')):'')+
    detail('Native motion',score('motion_check'))+detail('Physical task',score('physics_post'))+
    detail('Strict acceptance',score('strict_post'))+
    (Number.isFinite(scores.preserved)?detail('Original image area',(100*scores.preserved).toFixed(1)+'% on average'):'')+
    (Number.isFinite(scores.median_pct)?detail('Held-out median offset',scores.median_pct.toFixed(2)+'% of diagonal'):'')+
    (Number.isFinite(scores.api_usd)?detail('Conversion API','$'+scores.api_usd.toFixed(4)+' · '+scores.api_tokens.toLocaleString('en-US')+' tokens'):'')+
    '<p>Native motion evaluates the displayed joint track. Physical and strict outcomes come from the corresponding MuJoCo task trial. <a href="#results">See the criteria '+icon('arrow')+'</a></p>';
}
by('recordButton').onclick=()=>{
  report.hidden=!report.hidden;
  by('recordButton').setAttribute('aria-expanded',String(!report.hidden));
};
function observeImages(root){
  return new IntersectionObserver(entries=>{
    for(const entry of entries)if(entry.isIntersecting){
      const img=entry.target;
      if(!img.getAttribute('src'))img.src=img.dataset.src;
    }
  },{root,rootMargin:'180px 240px'});
}
const stripImages=observeImages(by('strip')), gridImages=observeImages(by('libGrid'));
function fillLibrary(){
  const f=by('taskFilter').value,bot=by('robotFilter').value,quality=by('qualityFilter').value;
  const q=by('keyword').value.toLowerCase().trim().split(/\s+/).filter(Boolean);
  const entries=clips.filter(c=>{
    if(f!=='all'&&c.family!==f||bot!=='all'&&c.robot!==bot)return false;
    const measured=outcomes(c);
    if(quality==='motion'&&!measured.motion_check||quality==='review'&&measured.motion_check!==false||
      quality==='strict'&&!measured.strict_post||quality==='physics'&&!measured.physics_post)return false;
    const text=[c.id,c.title,c.action,c.subject,c.family,c.source,c.robot,robotNames[c.robot],families[c.family]].join(' ').toLowerCase();
    return q.every(term=>text.includes(term));
  });
  const grid=by('libGrid');
  gridImages.disconnect();grid.replaceChildren();grid.scrollTop=0;
  by('libTotal').textContent=entries.length+' / '+clips.length;
  if(!entries.length)grid.innerHTML='<p class="empty">No matching episodes. Try another task or clear the filters.</p>';
  for(const c of entries){
    const b=document.createElement('button');
    b.dataset.id=c.id;b.setAttribute('aria-pressed',String(c.id===current.id));
    b.innerHTML='<div><img alt="" loading="lazy" data-src="'+urlFor(c,'tile','webp')+'"><span>'+esc(robotNames[c.robot]||c.robot)+
      '</span><i>'+(c.frames/c.fps).toFixed(1)+' s</i></div><strong>'+esc(c.title)+'</strong><small>'+esc(c.id)+'</small>';
    b.onclick=()=>{
      library.close();
      if(!filtered.includes(c))family('all');
      choose(c,true);
      if(!document.fullscreenElement)by('gallery').scrollIntoView({block:'start'});
    };
    grid.append(b);gridImages.observe(b.querySelector('img'));
  }
}
by('taskFilter').add(new Option('All task families','all'));
by('robotFilter').add(new Option('All robot configurations','all'));
for(const fam of new Set(clips.map(c=>c.family)))by('taskFilter').add(new Option(families[fam]||fam,fam));
for(const id of new Set(clips.map(c=>c.robot)))by('robotFilter').add(new Option(robotNames[id]||id,id));
for(const id of ['taskFilter','robotFilter','qualityFilter'])by(id).onchange=fillLibrary;
by('keyword').oninput=fillLibrary;
by('clearFilters').onclick=()=>{
  by('keyword').value='';
  for(const id of ['taskFilter','robotFilter','qualityFilter'])by(id).value='all';
  fillLibrary();
};
for(const b of all('[data-library]'))b.onclick=()=>{
  closeMenu();stop();library.showModal();fillLibrary();
};
by('closeLibrary').onclick=()=>library.close();
library.onclose=auto;
library.onclick=e=>{if(e.target===library)library.close();};

by('family').add(new Option('All tasks','all'));
for(const [id,f] of Object.entries(families))if(clips.some(c=>c.family===id))by('family').add(new Option(f+' ('+clips.filter(c=>c.family===id).length+')',id));
by('family').onchange=()=>{family(by('family').value);choose(filtered.includes(current)?current:filtered[0],true);};
by('pick').onchange=()=>choose(filtered.find(c=>c.id===by('pick').value),true);
by('nextCase').onclick=()=>choose(filtered[(filtered.indexOf(current)+1)%filtered.length],true);
by('prevCase').onclick=()=>choose(filtered[(filtered.indexOf(current)+filtered.length-1)%filtered.length],true);
by('count').textContent=clips.length;
family('all'); choose(clips.find(c=>c.id===params.get('case'))||clips[0]);
new IntersectionObserver(([entry])=>{inSight=entry.isIntersecting;auto();},{threshold:0.01}).observe(screens);
document.addEventListener('visibilitychange',auto);
copyButton(by('share'),()=>new URL(linkTo(),location.protocol==='file:'?'https://spencerjlsun.github.io/ego2robot-sim/':location.href).href);
copyButton(by('copyBib'),()=>by('bib').textContent);

const example=clips.find(c=>c.family==='bimanual'&&!c.external)||clips.find(c=>!c.external);
for(const [track,label] of [['human','Human'],['ego','Ego view'],['wide','Wide view']]){
  by('triptych').insertAdjacentHTML('beforeend','<figure><img alt="'+label+' of '+esc(example.title)+'" src="'+urlFor(example,track,'webp')+'" loading="lazy"><figcaption>'+label+'</figcaption></figure>');
}

function closeMenu(){by('links').classList.remove('visible');by('menuBtn').setAttribute('aria-expanded','false');}
by('menuBtn').onclick=()=>by('menuBtn').setAttribute('aria-expanded',String(by('links').classList.toggle('visible')));
document.addEventListener('click',e=>{
  if(!e.target.closest('#menuBtn'))closeMenu();
  const b=e.target.closest('[data-fig],[data-film]');
  if(b)openMedia(b.dataset.fig);
});
function openMedia(fig){
  stop();
  const src=fig?'assets/fig'+fig+'.webp':'film.mp4';
  by('modalTitle').textContent=fig?'Fig. '+figureNumber(fig)+' · '+labels[fig-1]:'Ego2Robot · Project film';
  by('save').href=src;
  by('modalBody').innerHTML=fig?'<img src="'+src+'" alt="'+labels[fig-1]+'">':'<video controls playsinline autoplay src="'+src+'"></video>';
  by('modal').showModal();
}
by('closeModal').onclick=()=>by('modal').close();
by('modal').onclick=e=>{if(e.target===by('modal'))by('modal').close();};
by('modal').onclose=()=>{
  by('modalBody').querySelector('video')?.pause();by('modalBody').replaceChildren();auto();
};
if(location.hash==='#film')openMedia();
