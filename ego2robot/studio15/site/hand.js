;(() => {
  const tracks = window.handTraces
  const main = [$('dh'), $('dp'), $('dk')], [, panda] = main
  const slider = $('dexseek'), deck = $('dexviews'), inset = $('dexinset')
  const zoom = document.createElement('video')
  zoom.muted = true
  zoom.playsInline = true
  zoom.preload = 'auto'
  zoom.id = 'dexzoom'
  zoom.setAttribute('aria-hidden', 'true')
  zoom.disablePictureInPicture = true
  const suffix = {ego:'_ego', wide:'_wide', close:''}
  const params = new URL(location.href).searchParams
  const valid = (items, key) => Object.prototype.hasOwnProperty.call(items, key)
  const requested = params.get('hand')
  let camera = valid(suffix, params.get('view')) ? params.get('view') : 'ego'
  let key = valid(tracks, requested) ? requested : 'block-27082'
  let streams = main
  let frame = tracks[key].preview, time = frame / 30 + .001
  let running = false, pending = false, failed = false, allowInset = true
  let generation = 0, callback = 0, since = 0
  const forces = ['dpn','dkn'].map(id => ['Thumb','Index','Middle'].map(name => {
    const label = document.createElement('span'), value = document.createElement('b')
    label.textContent = name
    label.append(value)
    $(id).append(label)
    return value
  }))
  const indexAt = t => Math.min(tracks[key].frames.length - 1, Math.max(0, Math.floor(t * 30 + .001)))
  const speed = () => Number($('dexrate').value)
  const paint = i => {
    frame = i
    const data = tracks[key].frames, row = data[i]
    slider.value = String(i)
    slider.setAttribute('aria-valuetext', row[0] + ', frame ' + (i + 1) + ' of ' + data.length)
    const count = document.createElement('span')
    count.textContent = (i + 1) + ' of ' + data.length
    $('dphase').replaceChildren(row[0].toUpperCase()+' ', count)
    put('dtime', (i / 30).toFixed(2) + ' / ' + (data.length / 30).toFixed(2) + ' s')
    for (const [robot, group] of forces.entries()) {
      group.forEach((el,j) => {
        const reading = row[1 + robot * 3 + j]
        el.textContent = reading.toFixed(2)
        el.parentElement.style.setProperty('--force', Math.min(100, reading * 40) + '%')
      })
    }
  }
  function status(message = '', retry = false) {
    put('dexstatus', message)
    $('dexretry').hidden = !retry
    $('dexfeedback').hidden = !message
  }
  function setPlaying(on) {
    running = on
    put('dexplay', on ? 'Ⅱ Pause' : '▶ Play')
    if (on) {
      pause()
      document.querySelectorAll('#archive video').forEach(v => v.pause())
    }
  }
  function freeze() {
    if (!pending && !failed) time = panda.currentTime || 0
    for (const v of streams) v.pause()
    cancelAnimationFrame(callback)
    generation++
  }
  function stop() {
    if (running) {
      setPlaying(false)
      if (!pending) {
        freeze()
        cue(time)
      }
    }
  }
  function showTime(t) {
    const i = indexAt(t)
    if (i !== frame) paint(i)
  }
  function advance() {
    if (!running || pending || failed) return
    const at = panda.currentTime
    time = at
    showTime(at)
    if (streams.some(v => v.ended)) {
      setPlaying(false)
      cue((tracks[key].frames.length - 1) / 30 + .001)
      return
    }
    // Stall as a group so that a slow connection never leaves one arm running alone.
    if (streams.some(v => v.readyState < 3 || v.seeking || Math.abs(v.currentTime - at) > .055)) {
      cue(at)
      return
    }
    for (const v of streams) {
      const correction = Math.max(-.06, Math.min(.06, 1.4 * (at - v.currentTime)))
      const rate = speed() * (1 + correction)
      if (Math.abs(v.playbackRate - rate) > .004) v.playbackRate = rate
    }
    callback = requestAnimationFrame(advance)
  }
  function resume() {
    const token = generation
    const calls = streams.map(v => {
      v.playbackRate = speed()
      return v.play()
    })
    Promise.all(calls).then(() => {
      if (generation === token && running) advance()
    }).catch(() => {
      if (generation !== token) return
      freeze()
      setPlaying(false)
      status('Press Play to resume the comparison.')
    })
  }
  function fail() {
    freeze()
    pending = false
    failed = true
    put('dexplay', '↻ Retry')
    status('A view could not load. Retry or choose another camera.', true)
  }
  function snapshot() {
    for (const v of main) {
      const still = v.nextElementSibling
      if (v.readyState < 2 || !v.videoWidth || v.seeking) continue
      still.width = v.videoWidth
      still.height = v.videoHeight
      still.getContext('2d').drawImage(v, 0, 0)
      still.hidden = false
    }
  }
  function cue(t, changeSources = false, force = false) {
    freeze()
    time = t
    pending = true
    failed = false
    since = performance.now()
    status()
    paint(indexAt(t))
    put('dexplay', running ? 'Ⅱ Pause' : '▶ Play')
    if (changeSources) {
      const enabled = camera === 'ego' && ['dice-15494', 'stapler-8135'].includes(key)
      inset.hidden = !enabled
      inset.setAttribute('aria-pressed', String(enabled && allowInset))
      inset.setAttribute('aria-label', allowInset ? 'Hide contact close-up' : 'Show contact close-up')
      streams = main
      if (enabled && allowInset) {
        streams = [...main, zoom]
        inset.append(zoom)
      } else if (zoom.isConnected) {
        zoom.remove()
        zoom.removeAttribute('src')
        zoom.load()
      }
      const src = [
        'media/' + key + '/human.mp4',
        'hand/panda_' + key + suffix[camera] + '.mp4',
        'hand/iiwa_' + key + suffix[camera] + '.mp4',
        'hand/iiwa_' + key + '.mp4'
      ]
      deck.setAttribute('aria-busy', 'true')
      streams.forEach((v,i) => {
        const url = src[i] + '?v=15'
        if (force || v.getAttribute('src') !== url || v.error) {
          v.src = url
          v.load()
        }
      })
    }
    const token = generation
    const sought = new Set()
    function wait() {
      if (generation !== token) return
      let ready = true
      for (const v of streams) {
        if (v.error) {
          if (v === zoom) {
            allowInset = false
            cue(t, true)
          } else fail()
          return
        }
        if (v.readyState === 0) { ready = false; continue }
        if (!sought.has(v)) {
          sought.add(v)
          if (Math.abs(v.currentTime - time) > .0005) v.currentTime = time
        }
        if (v.seeking || v.readyState < (running ? 3 : 2)) ready = false
      }
      if (ready) {
        pending = false
        deck.setAttribute('aria-busy', 'false')
        for (const v of main) v.nextElementSibling.hidden = true
        status()
        if (running) resume()
        return
      }
      const elapsed = performance.now() - since
      if (elapsed > 8000 && $('dexretry').hidden) status('Still waiting for all views to buffer.', true)
      else if (elapsed > 450 && $('dexfeedback').hidden) status('Synchronizing the camera views…')
      callback = requestAnimationFrame(wait)
    }
    wait()
  }
  function share() {
    const u = new URL(location.href)
    u.searchParams.delete('chapter')
    u.searchParams.set('hand', key)
    u.searchParams.set('view', camera)
    u.hash = 'dexterity'
    history.replaceState(null, '', u)
  }
  function selectView() {
    for (const b of $('dexcamera').children) b.setAttribute('aria-pressed', String(b.dataset.view === camera))
  }
  function load(id, autoplay) {
    key = id
    const track = tracks[key]
    for (const v of main) v.nextElementSibling.hidden = true
    slider.max = track.frames.length - 1
    for (const b of $('dexoptions').children) b.setAttribute('aria-pressed', String(b.dataset.key === key))
    const diagnostic = ['dice-15494', 'stapler-8135'].includes(key)
    $('dexdiagnostic').hidden = !diagnostic
    if (diagnostic) $('dexalt').href = 'hand/diagnostic/iiwa_' + key + '_ego.mp4?v=15'
    else $('dexalt').removeAttribute('href')
    put('dexgoal', track.goal)
    put('dexfilm', 'Film · ' + clock(track.chapter).padStart(5, '0') + ' ↗')
    setPlaying(autoplay)
    selectView()
    cue((autoplay ? 0 : track.preview) / 30 + .001, true)
  }
  function toggle() {
    if (failed) { cue(time, true, true); return }
    if (running) { stop(); return }
    setPlaying(true)
    if (pending) return
    if (frame === tracks[key].frames.length - 1 || streams.some(v => v.readyState < 3)) {
      cue(frame === tracks[key].frames.length - 1 ? .001 : time)
    } else {
      status()
      resume()
    }
  }
  function jump(i) {
    if (i < 0) return
    setPlaying(false)
    cue(i / 30 + .001)
  }
  for (const id of Object.keys(tracks)) {
    const b = document.createElement('button')
    b.dataset.key = id
    b.textContent = tracks[id].name
    b.onclick = () => { load(id, true); share() }
    $('dexoptions').append(b)
  }
  for (const b of $('dexcamera').children) {
    b.onclick = () => {
      if (camera === b.dataset.view && !failed) return
      camera = b.dataset.view
      if (!pending) snapshot()
      selectView()
      cue(pending || failed ? time : panda.currentTime, true)
      share()
    }
  }
  inset.onclick = () => {
    allowInset = !allowInset
    cue(pending || failed ? time : panda.currentTime, true)
  }
  $('dexalt').onclick = stop
  $('dexretry').onclick = () => cue(time, true, true)
  $('dexfilm').onclick = () => { stop(); showFilm(tracks[key].chapter) }
  for (const v of main) v.onclick = toggle
  vid.addEventListener('play', stop)
  $('film').addEventListener('play', stop)
  $('archive').addEventListener('play', stop, true)
  $('dexplay').onclick = toggle
  $('dexlift').onclick = () => jump(tracks[key].frames.findIndex(row => row[0] === 'lift'))
  $('dexrelease').onclick = () => jump(tracks[key].frames.findIndex(row => row[0] === 'release'))
  $('dexrate').onchange = () => { for (const v of streams) v.playbackRate = speed() }
  slider.oninput = () => jump(+slider.value)
  load(key, false)
  if (location.hash === '#dexterity') {
    requestAnimationFrame(() => $('dexterity').scrollIntoView({block:'start'}))
  }
})()
