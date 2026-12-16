// Run with NODE_PATH set to the parent folder of playwright-core. Defaults to local Chrome.
const {chromium}=require('playwright-core'), assert=require('node:assert/strict'), path=require('node:path'), {pathToFileURL}=require('node:url');
const base=process.argv[2]||'../release/docs/index.html', url=/^https?:/.test(base)?base:pathToFileURL(path.resolve(base)).href;
const quick=process.argv.includes('--preview');
(async()=>{
  const browser=await chromium.launch({executablePath:process.env.CHROME_BIN||'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',headless:true});
  const errors=[], failures=[],loaded=new Set();
  try{
    const page=await browser.newPage({viewport:{width:1440,height:970}});
    page.setDefaultTimeout(13000);
    page.on('request',r=>{if(r.url().endsWith('.mp4'))loaded.add(r.url());});
    page.on('pageerror',err=>errors.push(err.message));
    page.on('requestfailed',r=>{if(!r.failure().errorText.includes('ABORT'))failures.push(r.url());});
    page.on('response',r=>{if(r.status()>=400)failures.push(r.url())});
    await page.goto(url,{waitUntil:'domcontentloaded'});
    await page.waitForFunction(()=>document.querySelector('#human').currentTime>.33);
    await page.click('#toggle');
    const episodes=await page.locator('#pick option').evaluateAll(os=>os.map(o=>o.value));
    const clips=await page.evaluate(()=>window.EPISODES.map(c=>({id:c.id,external:c.external,fps:c.fps})));
    const firstLocal=clips.find(c=>!c.external).id;
    assert.equal(episodes.length,clips.length);
    if(!quick)assert.equal(clips.length,await page.evaluate(()=>window.STUDY.n));
    assert(loaded.size<=2,'Startup should load only the two visible videos');
    await page.click('.browse');
    assert.equal(await page.locator('#libGrid button').count(),clips.length);
    await page.fill('#keyword',firstLocal);
    assert.equal(await page.locator('#libGrid button').count(),1);
    await page.click('#clearFilters');
    await page.selectOption('#taskFilter',{index:1});
    assert((await page.locator('#libGrid button').count())>0);
    await page.click('#clearFilters');
    if(!quick) {
      const counts=await page.evaluate(()=>({
        motion:window.STUDY.motion_pass,strict:window.STUDY.strict_post,physics:window.STUDY.physics_post,
        review:window.STUDY.motion_n-window.STUDY.motion_pass
      }));
      for(const [filter,expected]of Object.entries(counts)){
        await page.selectOption('#qualityFilter',filter);
        assert.equal(await page.locator('#libGrid button').count(),expected);
      }
      await page.click('#clearFilters');
    }
    await page.click('#libGrid button[data-id="'+firstLocal+'"]');
    await page.click('#recordButton');
    assert((await page.locator('#episodeInfo').innerText()).includes(firstLocal));
    await page.click('#recordButton');
    console.log('Startup media, episode details, search and filters passed');
    
    let maxDrift=0;
    const subset=process.argv.includes('--sample')?clips.filter((c,i)=>i<6||c.external):clips;
    for(const {id,external,fps} of subset){
      await page.selectOption('#pick',id);
      await page.waitForFunction(()=>document.querySelector('#pose').textContent.includes('mm'));
      if(external){
        assert.equal(await page.locator('#human').getAttribute('src'),null);
        assert.equal(await page.locator('#external a').count(),1);
      }
      for(const v of ['ego','wide']){
        await page.click('[data-view="'+v+'"]');
        await page.waitForFunction(()=>Array.from(document.querySelectorAll('.panel video:not([hidden])')).every(v=>v.readyState>=2&&!v.error));
        await page.evaluate(()=>{
          const el=document.querySelector('#seek');
          el.value=String(Math.round(el.max*.54));el.dispatchEvent(new Event('input'));
        });
        await page.waitForFunction(()=>Array.from(document.querySelectorAll('.panel video:not([hidden])')).every(v=>v.readyState>=2&&!v.seeking));
        const state=await page.evaluate(()=>({
          times:Array.from(document.querySelectorAll('.panel video:not([hidden])'),v=>v.currentTime),
          frame:Number(document.querySelector('#seek').value),json:document.querySelector('#json').href,csv:document.querySelector('#csv').href
        }));
        assert.equal(state.times.length,external?1:2);
        assert(state.json.endsWith(id+'.json')&&state.csv.endsWith(id+'.csv'));
        for(const t of state.times)maxDrift=Math.max(maxDrift,Math.abs(state.frame/fps-t));
        await page.click('#forward');assert.equal(Number(await page.inputValue('#seek')),state.frame+1);
        await page.click('#backward');assert.equal(Number(await page.inputValue('#seek')),state.frame);
      }
    }
    assert(maxDrift<.005);
    console.log('Gallery:',subset.length,'clips, both views, peak seek offset',maxDrift,'seconds');
    const groups=await page.locator('#family option').evaluateAll(opts=>opts.map(o=>o.value));
    for(const g of groups)await page.selectOption('#family',g);
    await page.selectOption('#family','all');await page.selectOption('#pick',firstLocal);
    await page.click('#prevCase');await page.click('#nextCase');
    await page.click('[data-view="ego"]');
    await page.click('#toggle');await page.waitForFunction(()=>document.querySelector('#ego').currentTime>.4);
    const at=await page.evaluate(()=>document.querySelector('#ego').currentTime);
    await page.click('[data-view="wide"]');await page.waitForFunction(()=>document.querySelector('#wide').readyState>=2);
    const moved=await page.evaluate(()=>document.querySelector('#wide').currentTime);
    assert(Math.abs(moved-at)<.75,'camera switch lost frame time');
    await page.click('#toggle');
    if(await page.locator('#transfer').isVisible()){
    await page.locator('#transfer').scrollIntoViewIfNeeded();
    const ids=await page.locator('#transferScene option').evaluateAll(opts=>opts.map(o=>o.value));
    const robots=await page.locator('[data-target]').evaluateAll(opts=>opts.map(o=>o.dataset.target));
    for(const id of ids){
      await page.selectOption('#transferScene',id);
      for(const robot of robots){
        if(await page.locator('[data-target="'+robot+'"]').isDisabled())continue;
        await page.click('[data-target="'+robot+'"]');
        await page.waitForFunction(key=>Array.from(document.querySelectorAll('.transferViews img')).every(el=>el.currentSrc.includes(key)&&el.complete&&el.naturalWidth>0),id+'__'+robot+'__');
      }
    }
    console.log('Transfer:',ids.length,'scenes across',robots.length,'robots');
    }
    if(!quick){
      const stageCounts=await page.evaluate(()=>window.STUDY.stage_costs?Object.values(window.STUDY.stage_costs).map(v=>[v.attempts,v.success,v.selected]):[]);
      if(stageCounts.length){
        const shown=await page.locator('#costStages tbody tr').evaluateAll(rows=>rows.map(row=>Array.from(row.querySelectorAll('td')).slice(0,3).map(td=>Number(td.innerText))));
        assert.deepEqual(shown,stageCounts);
      }
      assert(!/(NaN|undefined|\[object Object\]|null)/.test(await page.locator('#costs').innerText()));
      for(const btn of await page.locator('#tabs button').all()){
        await btn.click(); const displayed=await page.locator('#resultsDetail').innerText();
        assert(!/(NaN|undefined|\[object Object\]|null)/i.test(displayed));
        assert((await page.locator('#resultsDetail table tbody tr').count())>0);
        if(await btn.getAttribute('data-supplement')!==null) {assert.equal(await page.locator('.charts svg').count(),2);continue;}
        for (const figure of await page.locator('#resultsDetail [data-fig]').all()){
          await figure.click();
          await page.waitForFunction(()=>document.querySelector('#modalBody img').naturalWidth>0);
          await page.keyboard.press('Escape');
        }
      }
      await page.click('[data-film]');
      await page.waitForFunction(()=>document.querySelector('#modalBody video').currentTime>.15);
      await page.keyboard.press('Escape');
      await page.locator('#modalBody video').waitFor({state:'detached'});
      console.log('Experiments, figure zoom, film and gallery controls passed');
    }
    for(const width of [1440,1200,1024,861,768,640,600,480,390,375,320]){
      await page.setViewportSize({width,height:900});await page.waitForTimeout(120);
      const dims=await page.evaluate(()=>[document.body.scrollWidth,innerWidth]);
      assert(dims[0]<=dims[1],JSON.stringify(dims));
    }
    await page.click('.browse');
    assert((await page.locator('#libGrid button').count())===clips.length);
    assert(await page.evaluate(()=>by('library').scrollWidth<=by('library').clientWidth));
    await page.keyboard.press('Escape');
    await page.goto(url+'?case='+firstLocal+'&view=wide#gallery');
    await page.waitForFunction(()=>document.querySelector('#wide').currentTime>.2);
    assert.equal(await page.inputValue('#pick'),firstLocal);
    console.log('Responsive widths and deep links passed');
    assert.deepEqual(errors,[]);
    assert.deepEqual([...new Set(failures)].filter(u=>!quick||!u.endsWith('assets/fig2.webp')),[]);
  }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
