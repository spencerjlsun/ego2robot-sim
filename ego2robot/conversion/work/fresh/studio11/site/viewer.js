'use strict';
const {stats,tasks,cost}=window.edition;
const get=id=>document.getElementById(id), put=(id,t)=>get(id).textContent=t, video=get('player');
const href=(id,file)=>get(id).href=active.id+'/'+file;
const prettify=t=>t.replaceAll('_',' '), number=x=>x.toLocaleString('en-US');
let active=tasks[0],chosen='All',shown=tasks;
function refresh(){
 const frame=Math.min(active.frames-1,Math.max(0,Math.floor(video.currentTime*active.hz+.0001)));
 const seg=active.segments.find(row=>row[0]<=frame&&row[1]>=frame);
 put('timeline','Source '+active.source_frames[frame]+' / Robot '+frame);
 put('phase',prettify(seg[2]));
 const on=active.arms.filter((a,i)=>seg[3][i]);
 put('contact',on.length===0?'Free motion':active.arms.length===1?'Contact':on.length===2?'Both in contact':on[0]+' in contact');
}
function select(t,play=false){
 active=t;video.pause();video.poster=t.id+'/pair.jpg';video.src=t.id+'/comparison_orig_vs_robot.mp4';video.load();
 put('heading',t.id==='hoyer_reorient-03060'?'Turn a bottle upright':t.title);put('goal',t.goal);put('counter',(tasks.indexOf(t)+1).toString().padStart(2,'0')+' / '+tasks.length);
 put('robot','02   '+(t.arms.length===2?'Dual Panda':'Panda')+' replay');
 put('source',(t.sources.length>1?'GalaFinger · 6 clips':t.sources[0])+'   /   '+t.hz+' Hz   /   '+t.mode);
 put('note',t.notes);
 href('rgb','robot_reconstructed.mp4');href('pair','comparison_orig_vs_robot.mp4');href('state','motion.npz');get('state').download=t.id+'.npz';
 document.querySelectorAll('.tile').forEach(el=>el.setAttribute('aria-current',el.dataset.key===t.id));
 refresh();if(play){window.scrollTo({top:0,behavior:'auto'});video.play().catch(()=>{});}
}
function go(t){
 if(!t)return;
 if(location.hash!=='#watch/'+t.id)history.replaceState(null,'','#watch/'+t.id);
 select(t,true);
}
function move(by){const group=shown.includes(active)?shown:tasks;go(group[(group.indexOf(active)+group.length+by)%group.length]);}
function draw(){
 const term=get('query').value.trim().toLowerCase();
 shown=tasks.filter(t=>(chosen==='All'||t.family===chosen)&&[t.id,t.title,t.family,t.goal,t.mode,...t.sources,t.family==='Whisking'?'YouCook2':''].join(' ').toLowerCase().includes(term));
 get('grid').replaceChildren();put('total',shown.length+' of '+tasks.length);
 document.querySelectorAll('#filters button').forEach(b=>{b.classList.toggle('active',b.innerText===chosen);b.setAttribute('aria-pressed',b.innerText===chosen);});
 if(shown.length===0)get('grid').textContent='No matching clips. Try another task or clear the search.';
 for(const t of shown){
  const card=document.createElement('button');card.className='tile';card.dataset.key=t.id;card.setAttribute('aria-current',t.id===active.id);
  const image=new Image();image.loading='lazy';image.alt='';image.src=t.id+'/thumb.jpg';
  const title=document.createElement('strong'),desc=document.createElement('span');desc.className='meta';
  title.textContent=t.title;desc.textContent=t.id+' · '+t.time_s.toFixed(1)+' s · '+(t.arms.length===2?'Dual':'Single');
  card.append(image,title,desc);card.onclick=()=>go(t);get('grid').append(card);
 }
}
for(const label of ['All',...new Set(tasks.map(t=>t.family))]){
 const b=document.createElement('button');b.textContent=label;b.onclick=()=>{chosen=label;draw();};get('filters').append(b);
}
get('query').oninput=draw;get('prev').onclick=()=>move(-1);get('next').onclick=()=>move(1);
get('jump').onclick=()=>{video.pause();video.currentTime=(active.contact_marks[0]+.2)/active.hz;};
video.addEventListener('timeupdate',refresh);video.addEventListener('seeked',refresh);
if('requestVideoFrameCallback'in video){function tick(){refresh();video.requestVideoFrameCallback(tick)}video.requestVideoFrameCallback(tick);}
put('coverage',number(stats.input_frames)+' frames were decoded across '+stats.input_clips+' clips. '+stats.accepted_source_clips+' clips contributed to '+tasks.length+' trajectories, including 51 new reconstructions and eight checked replays. Six adjacent factory clips form one long run. Two YouCook2 clips yield three continuous shots. The whisk contacts a planar particle model. Its surface appearance is illustrative.');
put('cost','Astra Max generated '+cost.programs+' source programs. Metered generation used '+number(cost.total_tokens)+' tokens at an estimated $'+cost.est_cost_usd.toFixed(2)+'. Batch production took '+(cost.production_wall_s/60).toFixed(1)+' minutes of wall time with concurrent workers. The source programs propose interactions. Source landmarks and simulation checks determine the final motion.');
draw();select(tasks.find(t=>location.hash==='#watch/'+t.id)||tasks[0]);
