'use strict';
(() => {
const data=window.STUDY;
const number=x=>Number(x).toLocaleString('en-US');
const decimal=(x,p=2)=>Number(x).toFixed(p);
const pct=(x,p=2)=>decimal(100*Number(x),p)+'%';
const usd=(x,p=4)=>'$'+decimal(x,p);
const yes=x=>['true','1'].includes(String(x).toLowerCase());
const robot=x=>robotNames[x]||x;
const sum=(arr,key)=>arr.reduce((a,b)=>a+Number(b[key]),0);
const unique=(arr,key)=>[...new Set(arr.map(r=>r[key]))];
const metric=(val,label)=>'<div><b>'+val+'</b><span>'+label+'</span></div>';
const download=(path,label='CSV')=>'<a href="data/'+path+'" download>'+label+' '+icon('down')+'</a>';
const figure=i=>'<figure><button class="figure" aria-label="Enlarge '+labels[i-1]+'" data-fig="'+i+'"><img alt="'+
  labels[i-1]+'" src="assets/fig'+i+'.webp" loading="lazy">'+icon('zoom')+'</button><figcaption>Fig. '+i+' &nbsp; '+labels[i-1]+'</figcaption></figure>';
const table=(name,filename,headers,rows,note='')=>'<div class="tableBlock"><div class="tableHeading"><h3>'+name+'</h3>'+
  download(filename,filename.endsWith('.json')?'JSON':'CSV')+'</div><div class="scroller" tabindex="0" aria-label="'+name+'"><table><thead><tr>'+
  headers.map(h=>'<th scope="col">'+esc(h)+'</th>').join('')+'</tr></thead><tbody>'+
  rows.map(r=>'<tr>'+r.map((text,i)=>i?'<td>'+esc(text)+'</td>':'<th scope="row">'+esc(text)+'</th>').join('')+'</tr>').join('')+
  '</tbody></table></div>'+(note?'<p class="foot">'+note+'</p>':'')+'</div>';
const experiment=(fig,title,content)=>'<div class="experiment"><div class="copy"><h3>'+title+'</h3>'+content+'</div>'+figure(fig)+'</div>';

const native=window.TRANSFERS;
let target='panda';
const scene=by('transferScene');
function updateTransfer() {
  const id=scene.value;
  const row=native.find(x=>x.episode_id===id&&x.target_embodiment===target);
  by('transferName').textContent=scene.selectedOptions[0].textContent;
  for(const b of all('#targets button')) b.setAttribute('aria-pressed',String(b.dataset.target===target));
  const root='media/transfer/'+id+'__'+target+'__';
  by('targetEgo').src=root+'ego.webp'; by('targetWide').src=root+'wide.webp';
  const why={ik:'inverse kinematics',velocity:'velocity',speed:'speed',workspace:'workspace',joint_limits:'joint limits',geometry:'geometry',limits:'joint limits',penetration:'contact'};
  const status=row.motion_check?'Motion passed':'Failed checks — '+row.failures.split('|').map(f=>why[f]||f.replaceAll('_',' ')).join(', ');
  by('transferState').textContent=(row.reference?'Reference':'Transfer')+'  ·  '+status;
  by('transferState').classList.toggle('success',row.motion_check);
  by('transferNumbers').innerHTML=['Frame '+(row.still_index+1)+' / '+row.frames,'IK '+pct(row.ik_rate),
    'Peak error '+decimal(row.ik_error_mm,3)+' mm',decimal(row.max_linear_m_s,3)+' m/s'].map(s=>'<span>'+s+'</span>').join('');
}
for(const id of unique(native,'episode_id')){
  const c=clips.find(x=>x.id===id);
  scene.add(new Option(c.title,id));
}
for(const id of unique(native,'target_embodiment')){
  const b=document.createElement('button');
  b.innerHTML=esc(robot(id))+' '+icon('next'); b.dataset.target=id;
  b.onclick=()=>{target=id;updateTransfer();};by('targets').append(b);
}
scene.onchange=updateTransfer;
scene.value='galafinger_04-00450';
updateTransfer();

if(!data)return;
const s=data;
const transfer=s.exp2_native.transfers;
const refs=s.exp2_native.references;
by('transferStats').innerHTML='All '+refs.passed+' reference trajectories passed. Across '+transfer.n+' new robot assignments, '+transfer.perfect_ik+
  ' reached every target pose and '+transfer.passed+' passed every motion check. <a href="#results" id="seeTransfer">Compare physical outcomes</a>.';
for(const el of all('[data-number]'))el.textContent=number(s[el.dataset.number]);
by('motionMetrics').innerHTML=[
  metric(number(s.motion_frames),'Gallery frames at '+clips[0].fps+' Hz'),
  metric(pct(s.motion_ik,s.motion_ik===1?0:2),'Frames with valid IK on all arms'),
  metric(decimal(s.ik_mm,3)+' <small>mm</small>','Peak tool position error'),
  metric(decimal(s.speed,3)+' <small>m/s</small>','Peak linear speed')
].join('');
by('summary').textContent='Across '+s.n+' clips, repair increased strict acceptance from '+pct(s.strict_pre/s.n)+' to '+pct(s.strict_post/s.n)+'. The physical task succeeded in '+s.physics_post+' clips.';
function conversion(){
  const m=s.native_scale;
  let txt='<p>The agent evaluates whether the object reaches the required state. Strict acceptance also checks inverse kinematics, workspace, contacts, image alignment and orientation.</p>';
  txt+='<p>On average, '+decimal(s.photo_percent)+'% of the rendered image came from the original camera frames.</p>';
  const pair=(name,pre,post,n)=>[name,pre+' / '+n,post+' / '+n,pct(post/n),'+'+decimal(100*(post-pre)/n)+' pp'];
  return experiment(1,'Which demonstrations pass?',txt)+
    table('Conversion and repair','exp1_full_135.csv',['Criterion','Initial','After repair','Final rate','Change'],
      [pair('Physical task',s.physics_pre,s.physics_post,s.n),pair('Strict acceptance',s.strict_pre,s.strict_post,s.n)],
      'Each rate counts source clips. Changes are in percentage points.')+
    table('Motion on native robot models','native_scale.csv',['Check','Initial','After retiming','Final rate','Change'],
      [pair('Velocity bounds',m.before_speed_ok,m.speed_ok,m.n),pair('All motion checks',m.initial_pass,m.passed,m.n)],
      'A separate pass retimed command tracks on the original robot hands. '+number(m.ik_ok)+' of '+number(m.frames)+' frames met the inverse kinematics tolerances.');
}
function transferTable(){
  const rows=s.exp2.map(r=>[r.group,robot(r.target_embodiment),r.n,pct(r.means.compiled_ok),pct(r.means.ik_success_rate),pct(r.means.continuous_contact_rate),pct(r.means.task_success)]);
  const prompt='<p>In '+sum(s.exp2,'n')+' controlled trials, each group shares a set of object interactions across robot models. The simulator scores the final object state for each target.</p><p>In the stationary single-arm gallery, the transfer test holds tool positions and timing fixed to isolate the effect of the robot geometry.</p><a href="#transfer">Inspect the native motions</a>';
  return experiment(3,'How much transfers across arms?',prompt)+
    table('Controlled transfer','exp2_cross_embodiment.csv',['Group','Target','Trials','Compiled','IK','Contact','Task success'],rows,
      'Success is the fraction of trials meeting the physical predicate. IK and contact report mean per-trial frame fractions.')+
    table('New robot assignments','exp2_native_transfer.csv',['Target','Trials','Every pose reached','All checks passed','Frame IK'],
      Object.entries(s.exp2_native.targets).map(([name,r])=>[robot(name),r.n,r.perfect_ik,r.passed,pct(r.ik_rate)]),
      'The transfer rows exclude reference runs. '+download('exp2_cap_supplement.csv','Cap supplement'));
}
function mechanismTable(){
  const names={insertion:'Dual-pin insertion',cap:'Cap rotation',drawer:'Drawer pull',oven_door:'Oven door',board_wipe:'Board wipe',bore_polish:'Bore polishing',mobile_tray:'Mobile tray'};
  const groups=unique(s.exp3,'mechanism');
  const paths=groups.map(mech=>{
    const rows=s.exp3.filter(r=>r.mechanism===mech);
    const variants=mech==='cap'?['closed_reset','open_reset','tripod_twist']:['direct_1to1','gaussian_smooth','astra_corrected'];
    return [names[mech]||mech,...variants.map(k=>rows.find(r=>r.variant===k)).map(v=>v?yes(v.task_success)?'Pass':'Fail':'—')];
  });
  const count=paths.filter(r=>r[3]==='Pass').length;
  const prompt='<p>Corrected plans passed '+count+' of '+paths.length+' mechanism tests. For dual-pin insertion, the planner aligns both pins to the fixture before advancing along its axis. The drawer follows a single rail.</p><p>The cap test compares three ways of turning and resetting the grasp.</p>';
  return experiment(4,'Which motions need correction?',prompt)+
    table('Physical outcomes by mechanism','exp3_correction.csv',['Mechanism','Direct','Smoothed','Corrected'],paths,
      'For the cap, the three columns show closed reset, open reset and tripod twist. '+download('exp3_traces.csv','Physical traces'));
}
function ablation(){
  const labels=['Medium','High','Max','Medium → Max','High → Max','Max + critic'];
  const prompt='<p>Each configuration uses the same '+s.exp4[0].episodes+' clips. The adaptive variants run the full Max pipeline after a failed first pass. The full agent starts with Max and applies the same verification rules.</p><p>Costs use recorded conversion tokens for each configuration.</p>';
  return experiment(5,'When does the critic help?',prompt)+
    table('Matched agent configurations','exp4_agent_ablation.csv',['Configuration','Physical','Strict','Mean error','Tokens / clip','USD / clip'],
      s.exp4.map((r,i)=>[labels[i]||r.variant,pct(r.physics_success_rate),pct(r.strict_pass_rate),decimal(r.mean_reprojection_err_px,1)+' px',number(Math.round(r.mean_total_tokens)),usd(r.mean_usd_per_episode)]),
      'Mean error is the image reprojection error. Configurations reuse conversion calls, so the rows overlap.');
}
function policy(){
  const policy=s.exp5_policy, stress=s.exp5_robustness, sensitivity=s.native_sensitivity;
  const txt='<p>Behavior cloning uses four training sets for each task. Closed-loop evaluation measures object outcomes on '+number(sum(policy,'rollouts'))+' held-out MuJoCo rollouts.</p><p>A separate test perturbs scene parameters across '+number(sum(stress,'draws'))+' open-loop trials.</p>';
  const regimes=unique(policy,'regime');
  const tasks=unique(policy,'episode_id');
  const names={'hoyer_pick-00156':'Tabletop transfer',v6_open_drawer:'Drawer pull','humyn_terminal-00150':'Insertion','hoyer_reorient-01620':'Reorientation','humyn_36258d50-01260':'Mobile manipulation'};
  const rows=tasks.map(id=>[names[id]||id,...regimes.map(g=>pct(policy.find(r=>r.episode_id===id&&r.regime===g).mean_success_rate))]);
  let out=experiment(6,'What do the policies learn?',txt)+
    table('Closed-loop success','exp5_policy.csv',['Task','Direct ×1','Corrected ×1','Variants ×10','Variants ×25'],rows,'Each cell averages three training seeds. The expanded sets use verified scene variants.')+
    table('Open-loop perturbations','exp5_robustness.csv',['Robot','Clips','Trials','Contact','Success'],stress.map(r=>[robot(r.embodiment),r.episodes,r.draws,pct(r.mean_contact_continuity),decimal(r.pass_rate_pct)+'%']));
  if(sensitivity){
    const r=sensitivity;
    out+=table('Sensitivity to scene alignment','native_sensitivity.csv',['Method','Shifts','Passes','Pass rate','Median RMS error'],
      [['Fixed joints',r.fixed_q],['Recomputed IK',r.retarget_ik]].map(([label,x])=>[label,x.draws,x.motion_pass,pct(x.motion_pass/x.draws),decimal(x.median_path_rms_mm,3)+' mm']),
      'Each paired trial shifts the object and tool paths by up to 10 mm per horizontal axis. The outcome requires all frames to meet the motion checks.');
  }
  return out;
}
function chart(rows,kind,markers){
  if(!rows?.length)return '';
  const route=kind==='route', x0=route?87:45, y0=195, width=route?302:402, height=151;
  const xmax=route?5:Math.ceil(rows[rows.length-1][0]/10)*10;
  const ymax=route?2.5:.5;
  const sx=x=>x0+x*width/xmax, sy=y=>y0-y*height/ymax;
  const line=(ax,ay,bx,by,dashed=false)=>'<path stroke="#ccdad5" d="M'+ax+' '+ay+' L'+bx+' '+by+'" '+(dashed?'stroke-dasharray="4 4"':'')+'/>';
  const text=(x,y,t,c='#405557',anchor='middle')=>'<text x="'+x+'" y="'+y+'" fill="'+c+'" text-anchor="'+anchor+'">'+t+'</text>';
  const path=(ix,iy,color,dash='')=>'<polyline points="'+rows.map(r=>sx(r[ix]).toFixed(2)+','+sy(r[iy]).toFixed(2)).join(' ')+'" fill="none" stroke="'+color+'" stroke-width="2.5" stroke-dasharray="'+dash+'"/>';
  let contents='';
  for(let i=0;i<=5;i++)contents+=text(sx(i*xmax/5),y0+23,i*xmax/5);
  for(let i=0;i<=5;i++){
    const y=route?i/2:i/10;
    contents+=line(x0,sy(y),x0+width,sy(y))+text(x0-10,sy(y)+5,y,'#405557','end');
  }
  contents+=text(x0+width*.5,244,route?'Room X (m)':'Time (s)');
  if(route)contents+=text(x0,24,'Room Y (m)','#405557','start')+text(299,24,'Aria head','#98652e')+text(410,24,'Robot','#006e5a')+path(0,1,'#b67b3c','5 4')+path(2,3,'#007563');
  else{
    contents+=text(x0,24,'Base speed (m/s)','#405557','start')+path(0,1,'#007563');
    for(const [j,i]of markers.entries()){
      const x=sx(rows[i][0]);contents+=line(x,y0,x,y0-height+24,true)+text(x+4,64,'+'+(j+1),'#006e5a','start');
    }
  }
  return '<svg role="img" aria-label="'+(route?'Recorded head and integrated robot paths':'Base speed with glass placement events')+'" viewBox="0 0 468 258">'+contents+'</svg>';
}
function supplement(){
  const {mobile:m,controls:c,transfer:t,usage:u}=s.legacy;
  const {navigation:n,pickup:p,native:v}=m;
  const input=window.MOBILE_PLOTS;
  const plots='<div class="charts"><figure><figcaption>TurtleBot3 Burger</figcaption>'+
    chart(input.route,'route')+'<p>Wheel integration recovered the '+decimal(n.path_m,2)+' m path at '+number(n.step_hz)+' Hz. <a href="v6/?task=nav">Watch navigation ↗</a></p></figure>'+
    '<figure><figcaption>Ridgeback + Panda</figcaption>'+chart(input.pickup,'pick',p.placement_frames)+
    '<p>The robot placed '+p.cups+' glasses on the tray and carried them '+decimal(p.loaded_m,3)+' m. Dashed lines mark placements. <a href="v6/?task=pick">Watch pickup ↗</a></p></figure></div>';
  const key={packing:'Packing',fruit:'Fruit',erase:'Board marker',close:'Drawer block',insert:'Insertion'};
  return '<div class="protocol"><div class="heading"><h3>Earlier protocol</h3><p>This separate evaluation covers '+m.cases+' cases from '+m.recordings+
    ' recordings. It preserves the original clocks across '+m.tracks+' trajectories and '+m.views+' camera views.</p></div>'+plots+
    table('Camera registration','legacy_mobile_landmarks.csv',['Scene','Role','Points','Initial error','After registration'],
      m.landmarks.map(r=>[key[r.case],r.role,r.n,decimal(r.initial_px)+' px',decimal(r.registered_px)+' px']),
      'The registration audit checked '+number(m.samples)+' primary samples. On the current Panda models, '+number(v.passed)+' of '+number(v.arm_samples)+' arm samples met the position, orientation and arm joint limits.')+
    table('Mechanism and transfer checks','legacy_controls.json',['Experiment','Outcome'],
      [['Cap reset with closed jaws',decimal(c.closed_deg)+'°'],['Open, reset and regrasp',decimal(c.open_deg)+'°'],['Aligned insertion',decimal(c.aligned_mm,3)+' mm'],
       ['Packing under perturbations',c.packing_passed+' / '+c.packing_n+' complete sequences'],['Frozen cap routine',t.passed+' passed · '+t.manual_review+' sent to review']],
      'The motion audit and mobile replays took '+decimal(m.wall_s,1)+' s. Fixture and packing controls took '+decimal(c.wall_s,1)+' s. The frozen routine took '+decimal(t.wall_s,1)+' s.')+
    '<p class="foot">The earlier protocol recorded '+number(u.tokens)+' tokens across '+u.calls+' metered API calls ('+usd(u.usd)+'). Its conversion costs are separate from the five experiments.</p>'+
    '<div class="extraLinks">'+download('legacy_mobile.json','Mobile results')+download('legacy_mobile_native.csv','Panda poses')+download('legacy_transfer.csv','Cap transfer')+download('earlier_calls.csv','API ledger')+'</div></div>';
}
const experiments=[['Conversion',conversion],['Transfer',transferTable],['Correction',mechanismTable],['Agent cost',ablation],['Policies',policy]];
function showTable(i){
  by('resultsDetail').innerHTML=experiments[i][1]();
  all('#tabs button').forEach((b,j)=>b.setAttribute('aria-pressed',String(i===j)));
}
for(const [i,[name]] of experiments.entries()){
  const b=document.createElement('button');b.innerHTML='<small>'+pad(i+1)+'</small>'+name;b.onclick=()=>showTable(i);
  by('tabs').append(b);
}
if(s.legacy){
  const b=document.createElement('button');
  b.dataset.supplement=''; b.textContent='+ Earlier protocol';
  b.onclick=()=>{
    all('#tabs button').forEach(item=>item.setAttribute('aria-pressed',String(item===b)));
    by('resultsDetail').innerHTML=supplement();
  };
  by('tabs').append(b);
}
by('seeTransfer').onclick=()=>showTable(1);
showTable(0);

by('costNote').textContent='The five reruns used saved API responses. New API usage was '+number(s.extra_tokens)+' tokens ('+usd(s.extra_usd,2)+'). The Max runs include critic proposals. The combined total adds the 60 matched Medium and High conversions.';
by('costMetrics').innerHTML=[
  metric(usd(s.usd/s.n),'Mean per Max conversion'),
  metric(usd(s.usd),s.n+' Max clips · '+number(s.tokens)+' tokens'),
  metric(usd(s.total_usd),'Combined · '+number(s.total_tokens)+' tokens'),
  metric(number(s.total_metered)+' <small>/ '+number(s.total_attempts)+'</small>','Calls with reported usage')
].join('');
const wall=experiments.map((entry,i)=>[entry[0],Number(s['t'+(i+1)])]);
const longest=Math.max(...wall.map(x=>x[1]));
by('times').innerHTML=wall.map(([name,seconds],i)=>'<div><span>'+pad(i+1)+' &nbsp; '+name+
  '</span><i><b style="width:'+100*seconds/longest+'%"></b></i><output>'+decimal(seconds,1)+' s</output></div>').join('')+
  '<p class="foot">Stage wall times sum to '+number(Math.round(s.stage_sum_s))+' seconds. Parallel jobs overlap. Elapsed time was '+number(Math.round(s.elapsed_s))+' seconds. '+download('times.csv','Time breakdown')+'</p>';
})();
