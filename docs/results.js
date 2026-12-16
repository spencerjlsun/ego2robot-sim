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
const download=(path,label='CSV')=>!window.DATA_FILES.includes(path)?'':'<a href="data/'+path+'" download>'+label+' '+icon('down')+'</a>';
const figure=i=>'<figure><button class="figure" aria-label="Enlarge '+labels[i-1]+'" data-fig="'+i+'"><img alt="'+
  labels[i-1]+'" src="assets/fig'+i+'.webp" loading="lazy">'+icon('zoom')+'</button><figcaption>Fig. '+figureNumber(i)+' &nbsp; '+labels[i-1]+'</figcaption></figure>';
const table=(name,filename,headers,rows,note='')=>'<div class="tableBlock"><div class="tableHeading"><h3>'+name+'</h3>'+
  download(filename,filename.endsWith('.json')?'JSON':'CSV')+'</div><div class="scroller" tabindex="0" aria-label="'+name+'"><table><thead><tr>'+
  headers.map(h=>'<th scope="col">'+esc(h)+'</th>').join('')+'</tr></thead><tbody>'+
  rows.map(r=>'<tr>'+r.map((text,i)=>i?'<td>'+esc(text)+'</td>':'<th scope="row">'+esc(text)+'</th>').join('')+'</tr>').join('')+
  '</tbody></table></div>'+(note?'<p class="foot">'+note+'</p>':'')+'</div>';
const experiment=(fig,title,content)=>'<div class="experiment"><div class="copy"><h3>'+title+'</h3>'+content+'</div>'+figure(fig)+'</div>';

const native=window.TRANSFERS||[];
if(!native.length){
  by('transfer').hidden=true;
  document.querySelector('a[href="#transfer"]').hidden=true;
}
let target=native[0]?.target_embodiment;
const scene=by('transferScene');
function updateTransfer() {
  const id=scene.value;
  const subset=native.filter(x=>x.episode_id===id);
  const row=subset.find(x=>x.target_embodiment===target)||subset[0];
  if(!row)return;
  target=row.target_embodiment;
  for(const b of all('#targets button'))b.disabled=!subset.some(r=>r.target_embodiment===b.dataset.target);
  by('transferName').textContent=scene.selectedOptions[0].textContent;
  for(const b of all('#targets button')) b.setAttribute('aria-pressed',String(b.dataset.target===target));
  const root='media/transfer/'+id+'__'+target+'__';
  by('targetEgo').src=root+'ego.webp'; by('targetWide').src=root+'wide.webp';
  const why={ik:'inverse kinematics',velocity:'velocity',speed:'speed',workspace:'workspace',joint_limits:'joint limits',geometry:'geometry',limits:'joint limits',penetration:'contact'};
  const status=row.motion_check?'Motion passed':'Failed checks — '+(row.failures||'criteria').split('|').map(f=>why[f]||f.replaceAll('_',' ')).join(', ');
  by('transferState').textContent=(row.reference?'Reference':'Transfer')+'  ·  '+status;
  by('transferState').classList.toggle('success',row.motion_check);
  by('transferNumbers').innerHTML=['Frame '+(row.still_index+1)+' / '+row.frames,'IK '+pct(row.ik_rate),
    'Peak error '+decimal(row.ik_error_mm,3)+' mm',decimal(row.max_linear_m_s,3)+' m/s'].map(s=>'<span>'+s+'</span>').join('');
}
for(const id of unique(native,'episode_id')){
  const c=clips.find(x=>x.id===id);
  scene.add(new Option(c?.title||id,id));
}
for(const id of unique(native,'target_embodiment')){
  const b=document.createElement('button');
  b.innerHTML=esc(robot(id))+' '+icon('next'); b.dataset.target=id;
  b.onclick=()=>{target=id;updateTransfer();};by('targets').append(b);
}
scene.onchange=updateTransfer;
if(native.length){
  const best=unique(native,'episode_id').sort((a,b)=>native.filter(r=>r.episode_id===b&&r.motion_check).length-native.filter(r=>r.episode_id===a&&r.motion_check).length)[0];
  scene.value=best;
}
updateTransfer();

if(!data)return;
const s=data;
if(s.exp2_native&&native.length){
  const t=s.exp2_native.transfers,refs=s.exp2_native.references;
  by('transferStats').innerHTML=refs.passed+' of '+refs.n+' reference trajectories passed. Across '+t.n+' new robot assignments, '+t.perfect_ik+
    ' reached every target pose and '+t.passed+' passed every motion check. <a href="#results" id="seeTransfer">Compare physical outcomes</a>.';
}
for(const el of all('[data-number]'))el.textContent=number(s[el.dataset.number]);
by('motionMetrics').innerHTML=[
  metric(number(s.motion_frames),'Gallery frames at '+clips[0].fps+' Hz'),
  metric(pct(s.motion_ik,s.motion_ik===1?0:2),'Frames with valid IK on all arms'),
  metric(number(s.motion_pass)+' <small>/ '+s.motion_n+'</small>','Clips passing all motion checks'),
  metric(number(s.arm_samples),'Recorded arm poses')
].join('');
by('summary').textContent='Across '+s.n+' clips, strict acceptance went from '+pct(s.strict_pre/s.n)+' to '+pct(s.strict_post/s.n)+'. The physical task succeeded in '+s.physics_post+' clips.';
function conversion(){
  const m=s.native_scale;
  let txt='<p>The physical test scores the final state of the object. Strict acceptance adds inverse kinematics, workspace, contact, image alignment and orientation checks.</p>';
  if(s.photo_percent!==null)txt+='<p>On average, '+decimal(s.photo_percent)+'% of the reconstructed image came from the original camera frames.</p>';
  const pair=(name,pre,post,n)=>[name,pre+' / '+n,post+' / '+n,pct(post/n),(post>=pre?'+':'')+decimal(100*(post-pre)/n)+' pp'];
  let out=experiment(1,'How often does the object reach its goal?',txt)+
    table('Conversion and repair','exp1_full_135.csv',['Criterion','Initial','After repair','Final rate','Change'],
      [pair('Physical task',s.physics_pre,s.physics_post,s.n),pair('Strict acceptance',s.strict_pre,s.strict_post,s.n)],
      'Each rate counts source clips. Changes are in percentage points.')+
    table('All task families','paired.csv',['Task family','Episodes','Physical task','Strict pass','Motion checks','Replay frames'],
      s.family.map(r=>[families[r.family]||r.family,r.n,pct(r.physics_post/r.n),pct(r.strict_post/r.n),pct(r.motion_pass/r.n),number(r.motion_frames)]),
      'Physical and strict outcomes come from the simulator trials after repair. Motion checks evaluate the registered gallery trajectories separately. '+download('validation.csv','Motion data')+' '+download('action_to_test.csv','Video actions and physical tests'));
  if(s.cluster){
    const c=s.cluster;
    const percentRange=xs=>xs.map(v=>decimal(v)+'%').join('–');
    out+=table('Uncertainty across source recordings','cluster.json',['Outcome','Clips','Rate','95% interval'],
      [['Physical task',s.physics_post,c.physical_interval],['Strict acceptance',s.strict_post,c.strict_interval],
       ['Native motion',s.motion_pass,c.motion_interval],['Strict and native motion',c.joint_pass,c.joint_interval]]
       .map(([name,n,interval])=>[name,n+' / '+s.n,pct(n/s.n),percentRange(interval)]),
      'The bootstrap resamples '+number(c.recordings)+' original videos '+number(c.draws)+' times, keeping excerpts of the same recording together.');
  }
  if(s.holdout){
    const h=s.holdout;
    const percent=x=>x===null||x===undefined?'—':decimal(x)+'%';
    const interval=Array.isArray(h.interval_pct)?' The median’s 95% cluster bootstrap interval is '+h.interval_pct.map(percent).join('–')+', grouping frames by original recording.':'';
    out+=experiment(7,'How closely does the object path match the video?',
      '<p>The registered path has a median offset of '+percent(h.median_pct)+' of the image diagonal. Holding the object at its first position gives '+percent(h.baseline_median_pct)+'.</p>'+
      '<p>A separate request reads six additional frames and a reference image. The position estimates from those six frames measure agreement between the two readings.</p>');
    out+=table('Object location on held-out frames','holdout.json',['Statistic','Result'],[
      ['Visible positions',number(h.visible)+' / '+number(h.n)],
      ['Comparable positions',number(h.comparable)+' / '+number(h.n)],
      ['Clips with comparisons',number(h.episodes)+' / '+number(s.n)],
      ['Median offset',percent(h.median_pct)],
      ['90th percentile offset',percent(h.p90_pct)],
      ['Within 5% of the diagonal',percent(h.pck5_pct)],
      ['First-position baseline, median',percent(h.baseline_median_pct)],
      ['First-position baseline, within 5%',percent(h.baseline_pck5_pct)],
      ['Stationary setups, median',percent(h.static_pct)],['Mobile setups, median',percent(h.mobile_pct)]],
      'The same vision model independently located the object in six additional frames per clip without seeing the initial trajectory. Offsets measure agreement with the registered track as a percentage of the image diagonal.'+interval+' '+download('holdout.csv','Frame measurements'));
  }
  if(m)out+=table('Motion on native robot models','native_scale.csv',['Check','Initial','After retiming','Final rate','Change'],
      [pair('Velocity bounds',m.before_speed_ok,m.speed_ok,m.n),pair('All motion checks',m.initial_pass,m.passed,m.n)],
      'A separate pass retimed command tracks on the original robot hands. '+number(m.ik_ok)+' of '+number(m.frames)+' frames met the inverse kinematics tolerances.');
  return out;
}
function transferTable(){
  const rows=s.exp2.map(r=>[r.group,robot(r.target_embodiment),r.n,pct(r.means.compiled_ok),pct(r.means.ik_success_rate),pct(r.means.continuous_contact_rate),pct(r.means.task_success)]);
  let prompt='<p>In '+sum(s.exp2,'n')+' controlled trials, each group shares a set of object interactions across robot models. The simulator scores the final object state for each target.</p>';
  if(native.length)prompt+='<p>The stationary single-arm transfer test holds tool positions and timing fixed to isolate the effect of the robot geometry.</p><a href="#transfer">Inspect the native motions</a>';
  let out=experiment(3,'How much transfers across arms?',prompt)+
    table('Controlled transfer','exp2_cross_embodiment.csv',['Group','Target','Trials','Compiled','IK','Contact','Task success'],rows,
      'Success is the fraction of trials meeting the physical predicate. IK and contact report mean per-trial frame fractions.');
  if(s.exp2_native)out+=table('New robot assignments','exp2_native_transfer.csv',['Target','Trials','Every pose reached','All checks passed','Frame IK'],
      Object.entries(s.exp2_native.targets).map(([name,r])=>[robot(name),r.n,r.perfect_ik,r.passed,pct(r.ik_rate)]),
      'The transfer rows exclude reference runs. '+download('exp2_cap_supplement.csv','Cap supplement'));
  return out;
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
  const audit=window.CONTACTS;
  let geometry='';
  if(audit?.tool&&audit?.tray){
    const t=audit.tool.held.pooled_frames, g=audit.tray;
    geometry=table('Grasp geometry in the gallery','tool_contacts_summary.json',['Check','Clips','Selected frames','Result'],
      [['Four tray pads within 1 mm',g.episodes,number(g.fully_closed_frames),number(g.all_four_within_1mm)+' frames'],
       ['Tool center to grasp point',audit.tool.held.eligible_episodes,number(t.n),'Median '+decimal(t.median,3)+' mm · P95 '+decimal(t.p95,2)+' mm']],
      'The tray check uses frames with both hands commanded at least 99.5% closed. The tool check uses closure above 94% across '+audit.tool.episodes+' single-arm sequences. '+download('tray_contacts_summary.json','Tray geometry'));
  }
  return experiment(4,'Which motions need correction?',prompt)+
    table('Physical outcomes by mechanism','exp3_correction.csv',['Mechanism','Direct','Smoothed','Corrected'],paths,
      'For the cap, the three columns show closed reset, open reset and tripod twist. '+download('exp3_traces.csv','Physical traces'))+geometry;
}
function ablation(){
  const labels=['Medium','High','Max','Medium → Max','High → Max','Max + local repair'];
  const prompt='<p>Each configuration uses the same '+s.exp4[0].episodes+' clips. The adaptive variants run the full Max pipeline after a failed first pass. The full agent starts with Max and applies the same verification rules.</p><p>Costs use recorded conversion tokens for each configuration.</p>';
  const data=s.exp4_paired;
  const pp=x=>(x>0?'+':x<0?'−':'')+decimal(Math.abs(x));
  const agents={medium:'Medium',high:'High',max:'Max',medium_router:'Medium → Max',high_router:'High → Max'};
  const paired=data?table('Paired differences from Max + local repair','exp4_paired.json',
    ['Configuration','Task (pp)','Task p','Strict (pp)','Strict p'],
    data.rows.map(r=>[agents[r.agent],pp(r.task_delta_pp),decimal(r.task_p,4),pp(r.strict_delta_pp),decimal(r.strict_p,4)]),
    'Each difference subtracts the Max + local repair rate from the row rate. Exact two-sided sign-flip tests group clips by the '+data.sources+' original recordings. The p values are unadjusted. '+download('exp4_per_episode.csv','Paired outcomes')):'';
  return experiment(5,'How do model settings affect cost and success?',prompt)+
    table('Matched agent configurations','exp4_agent_ablation.csv',['Configuration','Physical','Strict','Mean error','Tokens / clip','USD / clip'],
      s.exp4.map((r,i)=>[labels[i]||r.variant,pct(r.physics_success_rate),pct(r.strict_pass_rate),decimal(r.mean_reprojection_err_px,1)+' px',number(Math.round(r.mean_total_tokens)),usd(r.mean_usd_per_episode)]),
      'Mean error is the image reprojection error. Configurations reuse conversion calls, so the rows overlap. The matched comparison excludes the independent frame reviews.')+paired;
}
function policy(){
  const policy=s.exp5_policy, stress=s.exp5_robustness, sensitivity=s.native_sensitivity_all||s.native_sensitivity;
  const txt='<p>Behavior cloning uses four training sets for each task. Closed-loop evaluation measures object outcomes on '+number(sum(policy,'rollouts'))+' held-out MuJoCo rollouts.</p><p>A separate test perturbs scene parameters across '+number(sum(stress,'draws'))+' open-loop trials.</p>';
  const regimes=unique(policy,'regime');
  const tasks=unique(policy,'episode_id');
  const names={'hoyer_pick-00156':'Tabletop transfer',v6_open_drawer:'Drawer pull','humyn_terminal-00150':'Insertion','hoyer_reorient-01620':'Reorientation','humyn_36258d50-01260':'Mobile manipulation'};
  const rows=tasks.map(id=>[names[id]||id,...regimes.map(g=>pct(policy.find(r=>r.episode_id===id&&r.regime===g).mean_success_rate))]);
  const contrasts=(s.policy_contrasts||[]).filter(r=>r.outcome==='task');
  const pp=x=>(x>0?'+':x<0?'−':'')+decimal(Math.abs(x));
  const comparisons=['Corrected vs. direct','10 vs. 1 corrected','25 vs. 10 variants'];
  const paired=contrasts.length?table('Paired changes in task success','policy_contrasts.csv',
    ['Training comparison','Pairs','Gained','Lost','Change (pp)','95% interval (pp)'],
    contrasts.map(r=>[comparisons[r.from_regime],r.n,r.gained,r.lost,pp(r.delta_pp),'['+pp(r.lo_pp)+', '+pp(r.hi_pp)+']']),
    'Changes are in percentage points. Intervals use '+number(contrasts[0].resamples)+' bootstrap draws, resampling paired training seeds and test resets within the five fixed tasks. '+download('policy_trials.csv','All rollouts')):'';
  let out=experiment(6,'What do the policies learn?',txt)+
    table('Closed-loop success','exp5_policy.csv',['Task','Direct ×1','Corrected ×1','Variants ×10','Variants ×25'],rows,'Each cell averages three training seeds. The expanded sets use verified scene variants.')+paired+
    table('Open-loop perturbations','exp5_robustness.csv',['Robot','Clips','Trials','Contact','Success'],stress.map(r=>[robot(r.embodiment),r.episodes,r.draws,pct(r.mean_contact_continuity),decimal(r.pass_rate_pct)+'%']));
  if(sensitivity){
    const sets=[sensitivity];
    if(s.native_sensitivity_all&&s.native_sensitivity)sets.push(s.native_sensitivity);
    out+=table('Sensitivity to scene alignment',s.native_sensitivity_all?'native_sensitivity_all.csv':'native_sensitivity.csv',
      ['Method','Clips','Shifts','Passes','Pass rate','Median RMS error'],
      sets.flatMap(r=>[['Fixed joints',r.fixed_q],['Recomputed IK',r.retarget_ik]].map(([label,x])=>[label,r.episodes,x.draws,x.motion_pass,pct(x.motion_pass/x.draws),decimal(x.median_path_rms_mm,3)+' mm'])),
      'Each trial shifts the object and tool paths by up to 10 mm per horizontal axis. A pass requires every frame to meet the motion checks.'+
      (sets.length>1?' The '+sets[1].episodes+'-clip subset uses the same paired shifts as the full study. '+download('native_sensitivity.csv','Subset results'):''));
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
  const {mobile:m,controls:c,transfer:t}=s.legacy;
  const {navigation:n,pickup:p,native:v}=m;
  const input=window.MOBILE_PLOTS;
  const plots='<div class="charts"><figure><figcaption>TurtleBot3 Burger</figcaption>'+
    chart(input.route,'route')+'<p>Wheel integration recovered the '+decimal(n.path_m,2)+' m path at '+number(n.step_hz)+' Hz. <a href="data/legacy_mobile_route.csv" download>Route CSV ↓</a></p></figure>'+
    '<figure><figcaption>Ridgeback + Panda</figcaption>'+chart(input.pickup,'pick',p.placement_frames)+
    '<p>The robot placed '+p.cups+' glasses on the tray and carried them '+decimal(p.loaded_m,3)+' m. Dashed lines mark placements. <a href="data/legacy_mobile_pickup.csv" download>Pickup CSV ↓</a></p></figure></div>';
  const key={packing:'Packing',fruit:'Fruit',erase:'Board marker',close:'Drawer block',insert:'Insertion'};
  return '<div class="protocol"><div class="heading"><h3>Earlier protocol</h3><p>This separate evaluation covers '+m.cases+' cases from '+m.recordings+
    ' recordings. It preserves the original clocks across '+m.tracks+' trajectories and '+m.views+' camera views.</p></div>'+plots+
    table('Camera registration','legacy_mobile_landmarks.csv',['Scene','Role','Points','Initial error','After registration'],
      m.landmarks.map(r=>[key[r.case],r.role,r.n,decimal(r.initial_px)+' px',decimal(r.registered_px)+' px']),
      'The registration audit checked '+number(m.samples)+' primary samples. On the current Panda models, '+number(v.passed)+' of '+number(v.arm_samples)+' arm samples met the position, orientation and arm joint limits.')+
    (c&&t?table('Mechanism and transfer checks','legacy_controls.json',['Experiment','Outcome'],
      [['Cap reset with closed jaws',decimal(c.closed_deg)+'°'],['Open, reset and regrasp',decimal(c.open_deg)+'°'],['Aligned insertion',decimal(c.aligned_mm,3)+' mm'],
       ['Packing under perturbations',c.packing_passed+' / '+c.packing_n+' complete sequences'],['Frozen cap routine',t.passed+' passed · '+t.manual_review+' sent to review']],
      'The motion audit and mobile replays took '+decimal(m.wall_s,1)+' s. Fixture and packing controls took '+decimal(c.wall_s,1)+' s. The frozen routine took '+decimal(t.wall_s,1)+' s.'):'')+
    '<div class="extraLinks">'+download('legacy_mobile.json','Mobile results')+download('legacy_mobile_native.csv','Panda poses')+download('legacy_transfer.csv','Cap transfer')+'</div></div>';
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
if(by('seeTransfer'))by('seeTransfer').onclick=()=>showTable(1);
showTable(0);

const extra=s.total_tokens!==s.tokens;
by('costNote').textContent='API costs use metered conversion requests, including retries. '+
  (extra?'The combined total includes the additional conversions for the matched agent study.':'Usage is calculated from the reported input, cached and generated tokens.');
if(s.review_calls){
  by('costNote').textContent+=' The primary total includes '+number(s.review_calls)+' review requests, which used '+number(s.review_tokens)+' tokens ('+usd(s.review_usd)+').';
}
if(s.stage_costs){
  const labels={registration:'Max · registration',review:'Max · review',medium:'Medium · matched',high:'High · matched'};
  by('costStages').innerHTML=table('Conversion requests by stage','usage_by_stage.csv',
    ['Stage','Attempts','Parsed','Selected','Tokens','USD'],
    Object.entries(s.stage_costs).map(([key,r])=>[labels[key]||key,number(r.attempts),number(r.success),number(r.selected),number(r.tokens),usd(r.usd)]),
    'Parsed counts successful responses. Selected counts the records used in each stage. All metered attempts contribute to cost. '+download('selection.csv','Request selection')+' '+download('lineage.csv','Source and simulation hashes'));
}
by('costMetrics').innerHTML=[
  metric(usd(s.usd/s.n),'Mean per source clip'),
  metric(usd(s.usd),s.n+' primary clips · '+number(s.tokens)+' tokens'),
  extra?metric(usd(s.total_usd),'Combined · '+number(s.total_tokens)+' tokens'):metric(number(s.tokens),'Metered tokens'),
  metric(number(s.total_metered)+' <small>/ '+number(s.total_attempts)+'</small>','Calls with reported usage')
].join('');
const wall=experiments.map((entry,i)=>[entry[0],Number(s['t'+(i+1)])]);
const longest=Math.max(...wall.map(x=>x[1]));
by('times').innerHTML=wall.map(([name,seconds],i)=>'<div><span>'+pad(i+1)+' &nbsp; '+name+
  '</span><i><b style="width:'+100*seconds/longest+'%"></b></i><output>'+decimal(seconds,1)+' s</output></div>').join('')+
  '<p class="foot">Stage wall times sum to '+number(Math.round(s.stage_sum_s))+' seconds. Parallel jobs overlap. Elapsed time was '+number(Math.round(s.elapsed_s))+' seconds. '+download('times.csv','Time breakdown')+'</p>';
})();
