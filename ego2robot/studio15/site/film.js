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
