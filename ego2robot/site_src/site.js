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
const labels = ['Object-centric replay', 'Agent architecture', 'Cross-robot transfer', 'Physical traces', 'Agent costs', 'Policy rollouts'];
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

const spotlight=['gridai_01-05756','hoyer_tray-05640','gridai_04-00720','galafinger_04-02640','hoyer_reorient-03780','v6_open_drawer','gridai_06-02220','humyn_terminal-00150','galafinger_00-00630','gridai_05-01290','hoyer_pick-03060','humyn_af7435b8-00240'];
const rank=c=>spotlight.includes(c.id)?spotlight.indexOf(c.id):spotlight.length;
const clips=window.EPISODES.sort((a,b)=>rank(a)-rank(b));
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
const externalTime=()=>42.16+frame/current.fps;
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
    yt=new YT.Player('yt',{host:'https://www.youtube-nocookie.com',videoId:'DHpQOhQhW3A',
      playerVars:{start:42,end:51,playsinline:1,controls:1,rel:0},events:{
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
function updateFrame(n){
  n=Math.max(0,Math.min(current.frames-1,n));
  if(n===frame) return;
  frame=n;
  by('seek').value=n;
  by('seek').style.setProperty('--progress',100*n/(current.frames-1)+'%');
  by('time').textContent=(n/current.fps).toFixed(2)+' / '+(current.frames/current.fps).toFixed(2)+'s';
  let out='<span>Frame '+(n+1)+' / '+current.frames+'</span>';
  const lines=current.trace.slice(n*current.arms,(n+1)*current.arms);
  for(const [i,[x,y,z,touch,phase]] of lines.entries()){
    const name=current.arms>1?'Arm '+(i+1):'EEF';
    out+='<span><b>'+name+' XYZ</b> ['+[x,y,z].join(', ')+'] mm <i class="'+(touch?'on':'')+'">'+
      esc(current.phases[phase].replaceAll('_',' '))+'</i></span>';
  }
  by('pose').innerHTML=out;
}
const active=()=>videos.filter(v=>!v.hidden);
function seek(n){
  updateFrame(n);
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
  if(playing || document.hidden || by('modal').open)return;
  const key=++generation;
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
function auto(){if(inSight&&wantsPlay&&!document.hidden&&!by('modal').open)start();else stop();}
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
  if(!inSight||e.altKey||e.ctrlKey||e.metaKey||by('modal').open||e.target.matches('select,button,input,a,summary'))return;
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
  by('seek').max=clip.frames-1;
  by('action').textContent=clip.action;
  by('tag').textContent=families[clip.family]+'  /  '+robotNames[clip.robot];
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
    if(v.id==='human'&&clip.external){v.removeAttribute('src');v.removeAttribute('poster');v.load();continue;}
    v.muted=true;v.preload=v.hidden?'metadata':'auto';
    v.poster=urlFor(clip,v.id,'webp');
    v.src=urlFor(clip,v.id,'mp4');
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
  by('strip').replaceChildren(); by('pick').replaceChildren();
  for(const [i,c] of filtered.entries()){
    by('pick').add(new Option(pad(i+1)+'  /  '+c.title,c.id));
    const b=document.createElement('button');
    b.dataset.id=c.id;
    b.innerHTML='<div><img alt="" loading="lazy" src="'+urlFor(c,'ego','webp')+'"><span>'+pad(i+1)+'</span></div><strong>'+esc(c.title)+'</strong>';
    b.onclick=()=>choose(c,true); by('strip').append(b);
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
by('family').add(new Option('All tasks','all'));
for(const [id,f] of Object.entries(families))by('family').add(new Option(f+' ('+clips.filter(c=>c.family===id).length+')',id));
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

const example=clips.find(c=>c.id==='galafinger_04-02640');
for(const [track,label] of [['human','Human'],['ego','Ego view'],['wide','Wide view']]){
  by('triptych').insertAdjacentHTML('beforeend','<figure><img alt="'+label+' of cup stacking" src="'+urlFor(example,track,'webp')+'" loading="lazy"><figcaption>'+label+'</figcaption></figure>');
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
  by('modalTitle').textContent=fig?'Fig. '+fig+' · '+labels[fig-1]:'Ego2Robot · Project film';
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
