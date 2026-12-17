;(()=>{
 const tracks=window.handTraces, v=[$('dh'),$('dp'),$('dk')], [h,p,k]=v, slider=$('dexseek')
 let key, playing=false, cycle=0, tick=0, pending=false
 function refresh(){
  const a=tracks[key],i=Math.min(a.frames.length-1,Math.floor(p.currentTime*30+.001)),r=a.frames[i]
  if(!r)return
  slider.value=i
  put('dphase',r[0].toUpperCase()+'  /  '+(i+1)+' of '+a.frames.length)
  put('dtime',(i/30).toFixed(2)+' / '+(a.frames.length/30).toFixed(2)+' s')
  for(const [name,j]of [['dpn',1],['dkn',4]])put(name,r.slice(j,j+3).map(n=>n.toFixed(2)).join('  ·  ')+' N')
 }
 function sync(){
  if(!playing)return
  if(v.some(t=>t.readyState<3&&!t.ended)){
   v.forEach(t=>t.pause());pending=true
  }else if(pending){
   pending=false
   for(const t of v){if(Math.abs(t.currentTime-p.currentTime)>.04)t.currentTime=p.currentTime;t.play().catch(()=>{})}
  }else for(const t of [h,k]){
   const d=p.currentTime-t.currentTime
   if(Math.abs(d)>.07&&!t.seeking)t.currentTime=p.currentTime
   t.playbackRate=1+Math.max(-.06,Math.min(.06,1.4*d))
  }
  refresh()
  tick=requestAnimationFrame(sync)
 }
 function stop(){playing=false;pending=false;cancelAnimationFrame(tick);v.forEach(t=>t.pause());put('dexplay','▶ Play')}
 function seek(i){for(const t of v)t.currentTime=+i/30+.001;refresh()}
 function start(){
  pause();if(playing)return
  if(p.ended||p.duration-p.currentTime<.04)seek(0)
  playing=true;put('dexplay','Ⅱ Pause')
  for(const t of v)t.play().catch(()=>{})
  sync()
 }
 function load(id,autoplay){
  stop();const n=++cycle;key=id
  const a=tracks[key];slider.max=a.frames.length-1
  for(const b of $('dexoptions').children)b.setAttribute('aria-pressed',String(b.dataset.key===id))
  const src=['media/'+key+'/human.mp4','hand/panda_'+key+'.mp4','hand/iiwa_'+key+'.mp4']
  v.forEach((t,i)=>{t.onloadedmetadata=()=>{if(cycle===n&&!playing)t.currentTime=(autoplay?0:a.preview)/30+.001}
   t.src=src[i];t.load()})
  if(autoplay)start()
 }
 for(const id of Object.keys(tracks)){
  const b=document.createElement('button');b.dataset.key=id;b.textContent=tracks[id].name;b.onclick=()=>load(id,true);$('dexoptions').append(b)
 }
 for(const t of v)t.onclick=()=>playing?stop():start()
 vid.addEventListener('play',stop);$('film').addEventListener('play',stop)
 $('dexplay').onclick=p.onclick;p.onended=stop;p.onseeked=refresh
 $('dexlift').onclick=()=>{stop();seek(tracks[key].frames.findIndex(r=>r[0]==='lift'))}
 slider.oninput=()=>{stop();seek(slider.value)}
 load('dice-15494',false)
})()
