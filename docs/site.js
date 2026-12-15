'use strict';
const $=id=>document.getElementById(id), all=sel=>[...document.querySelectorAll(sel)], icon=id=>'<svg aria-hidden="true"><use href="#'+id+'"/></svg>';
const {cases,cross,ablation,family,policy,stress}=window.STUDY;
const heroes=cases.filter(d=>d.hero);
const families=Object.fromEntries(heroes.map(d=>[d.family,d.familyLabel]));
const names=Object.fromEntries(heroes.map(d=>[d.robot,d.robotLabel]));
const reduced=matchMedia('(prefers-reduced-motion:reduce)').matches;
function makeButton(parent,txt,action,pressed){
 const b=document.createElement('button');b.textContent=txt;b.onclick=action;
 if(pressed!==undefined)b.setAttribute('aria-pressed',String(pressed));
 $(parent).append(b);return b
}
function watch(elem,cb,margin='0px'){const obs=new IntersectionObserver(entries=>cb(entries[0].isIntersecting),{rootMargin:margin});obs.observe($(elem))}
const modal=$('modal');
const figures=['','Overview','Selective reconstruction','Cross-embodiment transfer','Contact mechanics','Cost and repair','Perturbations and closed-loop policies'];
function popup(n=0){
 stop();$('content').replaceChildren();$('label').textContent=n?'Fig. '+n+' · '+figures[n]:'Ego2Robot  /  Project film';
 const el=document.createElement(n?'img':'video');
 if(n){el.src='assets/f'+n+'.webp';el.alt=figures[n];el.onclick=()=>el.classList.toggle('big')}
 else{el.src='film.mp4';el.controls=true;el.playsInline=true;el.poster='assets/social.jpg'}
 $('content').append(el);$('save').href=el.src;modal.showModal();updateWall();if(!n)el.play().catch(()=>{})
}
modal.onclose=()=>{$('content').replaceChildren();updateWall()};
$('dismiss').onclick=()=>modal.close();modal.onclick=e=>{if(e.target===modal)modal.close()};
all('[data-film]').forEach(el=>el.onclick=()=>popup());
let inWall=false,wallRuns=!reduced;
heroes.forEach((x,i)=>{
 const b=makeButton('wall','',()=>{setFamily(x.family,x.id,true);$('gallery').scrollIntoView()});
 b.setAttribute('aria-label','View '+x.title+' with '+x.robotLabel);
 b.innerHTML='<video loop muted playsinline preload="none" poster="'+x.posters.compare+'"></video><span>'+x.robotLabel+icon('up')+'</span>';
 const v=b.firstChild;v.muted=true;v.dataset.src=x.media.compare;
});
function updateWall(){
 const run=wallRuns&&inWall&&!document.hidden&&!modal.open;
 for(const v of all('#wall video')){
  if(run){if(!v.src)v.src=v.dataset.src;v.play().catch(()=>{})}
  else v.pause();
 }
 $('togglewall').innerHTML=wallRuns?icon('pause')+'Pause loops':icon('play')+'Play loops'
}
watch('wall',yes=>{inWall=yes;updateWall()});
$('togglewall').onclick=()=>{wallRuns=!wallRuns;updateWall()};
document.addEventListener('visibilitychange',()=>{updateWall();if(document.hidden)stop()});
// The render clock is shared by all panes and the end-effector table.
let scene,items=cases,mode='ego',playing=false,loaded=false,generation=0,key=0,ra=0,frame=0;
const views=['human','ego','wide'],videos=views.map(x=>$(x)),scrub=$('scrub'),fps=25;
const pad=n=>String(n).padStart(2,'0'),pct=(v,d=1)=>(v*100).toFixed(d)+'%';
const master=()=>mode==='wide'?$('wide'):$('ego');
const active=()=>videos.filter(v=>!v.hidden&&!v.parentElement.hidden);
const offlineExcerpt=false;if(offlineExcerpt){const d=cases.find(x=>x.sourceTimes);d.media.human='media/'+d.id+'/human.mp4';d.posters.human='media/'+d.id+'/human.webp'}
let yt=null,ytReady=false,lastYT=0;
function loadYouTube(){
 if(!scene.sourceTimes||offlineExcerpt)return;
 const cur=scene;
 $('youtube').innerHTML='<div id="embedded"></div>';
 function create(){
  if(scene!==cur||!$('embedded'))return;
  yt=new YT.Player('embedded',{host:'https://www.youtube-nocookie.com',videoId:'DHpQOhQhW3A',playerVars:{start:42,end:51,playsinline:1,controls:1,rel:0},events:{
   onReady:e=>{if(scene!==cur)return;ytReady=true;e.target.mute();e.target.seekTo(cur.sourceTimes[frame],true);if(playing)e.target.playVideo()},
   onError:()=>{if(cur===scene){ytReady=false;showExternal('Open original on YouTube',false)}}
  }});
 }
 if(window.YT&&YT.Player)return create();
 window.onYouTubeIframeAPIReady=create;
 const js=document.createElement('script');js.src='https://www.youtube.com/iframe_api';js.onerror=()=>{if(scene===cur)showExternal('Open original on YouTube',false)};document.head.append(js);
}
function showExternal(msg,offer=true){
 $('youtube').innerHTML='<a href="https://www.youtube.com/watch?v=DHpQOhQhW3A&t=42s" target="_blank" rel="noopener">'+msg+' ↗</a>';
 if(offer) makeButton('youtube','Load YouTube excerpt',loadYouTube).className='btn'
}
function loadMedia(){
 if(loaded)return;loaded=true;
 for(const v of videos){
  if(v.hidden)continue;
  v.src=v.dataset.src;v.muted=true;v.preload='auto';v.playbackRate=Number($('rate').value);
  if(frame)v.currentTime=frame/scene.fps;
 }
}
function updateButtons(){
 $('playpause').innerHTML=icon(playing?'pause':'play');$('playpause').setAttribute('aria-label',playing?'Pause':'Play')
}
function stop(){
 playing=false;++key;cancelAnimationFrame(ra);videos.forEach(v=>v.pause());if(ytReady)yt.pauseVideo();updateButtons()
}
function showFrame(f){
 frame=Math.max(0,Math.min(scene.frames-1,f));scrub.value=frame;
 $('timer').textContent=(frame/scene.fps).toFixed(2)+' / '+scene.duration.toFixed(2)+'s';
 $('frame').textContent='FRAME '+(frame+1)+' / '+scene.frames;
 const coords=scene.eef[frame];
 $('pos').textContent='EEF XYZ  ['+coords.slice(0,3).join(', ')+']'+(coords.length>3?'  ·  ['+coords.slice(3).join(', ')+']':'')+' mm';
}
function seek(f){
 loadMedia();showFrame(f);for(const v of videos)if(!v.hidden)v.currentTime=frame/scene.fps+.0001;
 if(ytReady)yt.seekTo(scene.sourceTimes[frame],true)
}
function tick(){
 if(!playing)return;
 const lead=master();
 if(lead.ended||lead.currentTime>=scene.duration-.009){seek(0);start();return}
 const t=lead.currentTime;showFrame(Math.floor(t*scene.fps+.00001));
 for(const v of active()){
  if(v===lead||v.seeking||v.readyState<2)continue;
  if(Math.abs(t-v.currentTime)>.047)v.currentTime=t;
 }
 if(ytReady&&performance.now()-lastYT>350){
  lastYT=performance.now();if(Math.abs(yt.getCurrentTime()-scene.sourceTimes[frame])>.36)yt.seekTo(scene.sourceTimes[frame],true)
 }
 ra=requestAnimationFrame(tick)
}
async function start(){
 loadMedia();const id=++key;playing=true;updateButtons();cancelAnimationFrame(ra);
 if(frame>=scene.frames-1)seek(0);
 if(ytReady)yt.playVideo();
 const panes=active();const t=frame/scene.fps;
 for(const v of panes){if(Math.abs(v.currentTime-t)>.045)v.currentTime=t;v.playbackRate=Number($('rate').value)}
 const responses=await Promise.allSettled(panes.map(v=>v.play()));
 if(id!==key||!playing)return;
 if(responses.some(x=>x.status==='rejected')){stop();$('timer').textContent='Tap play to retry';return}
 tick();
}
function toggle(){if(playing)stop();else start()}
$('playpause').onclick=toggle;videos.forEach(v=>v.onclick=toggle);
$('rate').onchange=()=>videos.forEach(v=>v.playbackRate=Number($('rate').value));
scrub.oninput=()=>{stop();seek(+scrub.value)};
$('expand').onclick=async()=>{
 if(document.fullscreenElement){await document.exitFullscreen();return}
 if($('viewer').classList.contains('full')){$('viewer').classList.remove('full');return}
 try{await $('viewer').requestFullscreen()}catch{$('viewer').classList.add('full')}
};
function layout(){
 all('#view button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.view===mode)));
 $('screens').classList.toggle('triple',mode==='all');$('ego-screen').hidden=mode==='wide';$('wide-screen').hidden=mode==='ego';
}
all('#view button').forEach(b=>b.onclick=()=>{
 if(mode===b.dataset.view)return;
 const running=playing;stop();mode=b.dataset.view;layout();seek(frame);if(running)start();
});
function setFamily(fam,id,play=false){
 items=cases.filter(x=>fam==='all'||x.family===fam);
 all('#filters button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.family===fam)));
 $('rail').replaceChildren();$('case-select').replaceChildren();
 for(const x of items){
  $('case-select').add(new Option(pad(cases.indexOf(x)+1)+'  /  '+x.title,x.id));
  const button=makeButton('rail','',()=>choose(x,true));
  button.dataset.id=x.id;button.innerHTML='<img loading="lazy" alt="" src="'+x.posters.ego+'">'+x.title;
 }
 choose(items.find(x=>x.id===id)||items[0],play)
}
function choose(x,play,initial=false){
 stop();scene=x;loaded=false;generation++;const uid=generation;
 if(yt&&yt.destroy)yt.destroy();yt=null;ytReady=false;
 $('case-select').value=x.id;
 const ext=!!x.sourceTimes&&!offlineExcerpt;
 $('human').hidden=ext;$('youtube').hidden=!ext;$('youtube').replaceChildren();if(ext)showExternal('Original at 00:42');
 for(const v of videos){
  v.removeAttribute('src');v.preload='none';v.load();if(v.hidden)continue;
  v.poster=x.posters[v.id];v.dataset.src=x.media[v.id];
 }
 layout();scrub.max=x.frames-1;showFrame(0);
 $('motion').href='data/'+x.id+'.json';
 $('robot').textContent=x.robotLabel+'  /  '+x.familyLabel;
 $('case-name').textContent=x.title;
 $('description').textContent=x.proxy;
 const link=x.url&&x.url.startsWith('https://')?'<a href="'+x.url+'" target="_blank" rel="noopener">'+x.source+' ↗</a>':x.source;
 $('source').innerHTML=link+' · '+x.license+(ext?' · Crouton Crackerjacks · external playback, approximate sync':'')+' · '+x.id;
 $('metrics').innerHTML='<div>Strict check<b class="'+(x.pass?'pass':'fail')+'">'+(x.pass?'Passed':'Failed · reach')+'</b></div><div>Real pixels<b>'+pct(x.background,2)+'</b></div><div>IK success<b>'+pct(x.ik)+'</b></div><div>Reprojection error<b>'+x.reprojection.toFixed(2)+' px</b></div>';
 for(const b of all('#rail button')){
  b.setAttribute('aria-current',String(b.dataset.id===x.id));
  if(b.dataset.id===x.id)$('rail').scrollLeft=b.offsetLeft-$('rail').offsetLeft-10
 }
 if(play){
  if(location.protocol!=='file:')history.replaceState(null,'','?case='+encodeURIComponent(x.id)+'#gallery');
  start()
 }
}
for(const [k,t]of Object.entries({all:'All 32',...families}))makeButton('filters',t,()=>setFamily(k,null,true)).dataset.family=k;
const initial=cases.find(x=>x.id===new URLSearchParams(location.search).get('case'));
setFamily('all',initial?.id);watch('viewer',yes=>{if(yes)loadMedia();else stop()},'120px');
function step(n){choose(items[(items.indexOf(scene)+items.length+n)%items.length],true)}
$('prev-case').onclick=()=>step(-1);$('next-case').onclick=()=>step(1);
$('case-select').onchange=e=>choose(items.find(x=>x.id===e.target.value),true);
document.addEventListener('keydown',e=>{
 if(e.key==='Escape')$('viewer').classList.remove('full');
 if(modal.open||e.target.matches('select,button,input,a')||e.ctrlKey||e.metaKey||e.altKey)return;
 const pos=$('viewer').getBoundingClientRect();if(pos.bottom<100||pos.top>innerHeight-100)return;
 if(e.code==='Space'){e.preventDefault();toggle()}
 if(['ArrowRight','ArrowLeft'].includes(e.key)){e.preventDefault();stop();seek(frame+(e.key==='ArrowRight'?1:-1))}
});
// Matched scenes use the scored transfer table. The precision shot is an Exp. 1 reference.
const matches=['Cup rotation','Drawer','Tabletop pick','Tray carry','Table clearing','Insertion'];
function displayScene(id){
 all('#scenes button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.scene===id)));
 $('targets').replaceChildren();
 function target(k){
  all('#targets button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.robot===k)));
  const prefix='assets/cross/'+id+'__'+k+'__';$('same-ego').src=prefix+'ego.webp';$('same-wide').src=prefix+'wide.webp';
  const hit=cross[id][k];$('test').innerHTML='<b>'+names[k]+'</b> &nbsp;·&nbsp; '+(hit?'Physics '+(hit[0]?'passed':'failed')+' &nbsp;·&nbsp; IK '+pct(hit[1])+' &nbsp;·&nbsp; Contact '+pct(hit[2]):'Experiment 1 reference, excluded from the transfer count')
 }
 const robots=Object.keys(cross[id]);robots.forEach(k=>makeButton('targets',names[k],()=>target(k)).dataset.robot=k);
 target(robots[0])
}
Object.keys(cross).forEach((id,i)=>makeButton('scenes',matches[i],()=>displayScene(id)).dataset.scene=id);
displayScene(Object.keys(cross)[0]);
const strategies=['Medium · single pass','High · single pass','Max · single pass','Medium → Max critic','High → Max critic','Max + critic'];
const tableData={
 family:['Strict acceptance by task family','exp1_full_135.csv',['Family','Clips','Before','After','Repair rounds','Real pixels'],Object.keys(families).map(k=>{
 const d=family[k];return[families[k],d.episodes,d.initial_task_success,d.final_task_success,d.repair_rounds,pct(d.mean_background_preservation_ratio,2)]}),
 'Before and after count strict passes. Across 135 clips, acceptance rose from 42.96% to 57.78% (+14.81 percentage points, calculated before rounding). The largest remaining failure class was reprojection error, with 22 cases.'],
 expense:['Inference on 30 matched episodes','exp4_agent_ablation.csv',['Strategy','Physics','Strict','Tokens / ep.','API $ / ep.','$/1k frames · 1×','$/1k frames · 10×'],ablation.map((r,i)=>[strategies[i],pct(+r.physics_success_rate),pct(+r.strict_pass_rate),Math.round(+r.mean_total_tokens).toLocaleString('en-US'),(+r.mean_usd_per_episode).toFixed(3),(+r.usd_per_1k_frames_1x).toFixed(3),(+r.usd_per_1k_frames_10x).toFixed(3)]),
 'Each strategy used prompt caching. Single-pass High cost $0.212 per episode with 6.7% strict acceptance. The 10× column projects API cost when ten variants reuse a scene without new model calls. Simulation and rendering costs are excluded.'],
 stress:['Open-loop perturbations in MuJoCo','exp5_robustness.csv',['Configuration','Draws','Pass rate','Mean contact','Most frequent failure'],stress.map(v=>{
 const a=Object.entries(JSON.parse(v.failure_modes)).sort((a,b)=>b[1]-a[1])[0];
 return [names[v.embodiment],v.draws,(+v.pass_rate_pct).toFixed(1)+'%',pct(+v.mean_contact_continuity),a?a[0].replaceAll('_',' ')+' ('+a[1]+')':'None']}),
 '720 draws across eight configurations. Fixed commands were replayed with up to ±10 mm of planar displacement, 0.8–1.2× inertia and 0.65–1.4× friction. The precision socket had only 1 mm of radial clearance.'],
 policy:['Closed-loop behavior cloning','exp5_policy.csv',['Task','Direct 1×','Corrected 1×','Cousins 10×','Cousins 25×'],['Tabletop pick','Drawer','Dual-pin insertion','Cup rotation','Mobile tray'].map((v,i)=>[v,...policy.slice(i*4,i*4+4).map(r=>pct(+r.mean_success_rate))]),
 'Each entry averages three seeds and 50 unseen configurations per seed. These 3,000 held-out MuJoCo rollouts use privileged simulator state. Digital Cousins are verified variations of a reconstructed scene.']
};
function setTable(id){
 all('[data-table]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.table===id)));
 const [title,csv,cols,raw,note]=tableData[id];$('tabtitle').textContent=title;$('raw').href='data/'+csv;$('footnote').textContent=note;
 const tbl=$('table');tbl.innerHTML='<thead><tr>'+cols.map(c=>'<th scope="col"><button>'+c+'</button></th>').join('')+'</tr></thead><tbody></tbody>';tbl.setAttribute('aria-label',title);
 const draw=rows=>{tbl.tBodies[0].innerHTML=rows.map(row=>'<tr>'+row.map(c=>'<td>'+c+'</td>').join('')+'</tr>').join('')};
 draw(raw);const collator=new Intl.Collator('en',{numeric:true});
 all('th button').forEach((b,i)=>b.onclick=()=>{
  const up=b.parentNode.getAttribute('aria-sort')!=='ascending';all('th').forEach(t=>t.removeAttribute('aria-sort'));b.parentNode.setAttribute('aria-sort',up?'ascending':'descending');
  const f=x=>Number(String(x).replace(/[,%]/g,''));
  draw([...raw].sort((a,z)=>(up?1:-1)*(isNaN(f(a[i]))?collator.compare(a[i],z[i]):f(a[i])-f(z[i]))));
 })
}
all('[data-table]').forEach(b=>b.onclick=()=>setTable(b.dataset.table));setTable('family');
document.querySelector('.figures').innerHTML=[
 ['Contact mechanics','Pre-alignment reduced peak rim load from 424.3 N to 0.0 N at 9.96 mm engagement. The cap twist used a controlled fixture. The oven test used a reversed cabinet clip.'],
 ['Cost and acceptance','The six matched strategies trade API cost for stricter verification. At 10× scene reuse, projected inference costs range from $0.061 to $0.929 per 1,000 frames.'],
 ['Closed-loop evaluation','With 25 verified variants, insertion reached 100% in simulation. Cup rotation and mobile tray transport reached 33.3% and 31.3%, respectively.']
].map(([name,txt],i)=>'<article><button class="diagram" data-fig="'+(i+4)+'"><img loading="lazy" src="assets/f'+(i+4)+'.webp" alt="'+name+'">'+icon('zoom')+'</button><h3>'+name+'</h3><p>'+txt+'</p></article>').join('');
all('[data-fig]').forEach(b=>b.onclick=()=>popup(+b.dataset.fig));
$('bib').textContent="@techreport{sun2026ego2robot,\n  title = {{Ego2Robot}: Selective Code-World Reconstruction and Embodiment-Aware Retargeting from Egocentric and Internet Video},\n  author = {Sun, Jianli},\n  institution = {Institute of Automation, Chinese Academy of Science},\n  year = {2026},\n  url = {https://spencerjlsun.github.io/ego2robot-sim/}\n}";
$('copybib').onclick=async()=>{
 let ok=false;
 try{await navigator.clipboard.writeText($('bib').textContent);ok=true}
 catch{const r=document.createRange();r.selectNodeContents($('bib'));const s=getSelection();s.removeAllRanges();s.addRange(r);ok=document.execCommand('copy')}
 $('copybib').textContent=ok?'Copied':'Selected';setTimeout(()=>$('copybib').innerHTML=icon('copy')+'Copy',1800)
};
if(location.hash==='#film')popup();
