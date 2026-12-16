// Run with NODE_PATH set to the parent folder of playwright-core. Defaults to local Chrome.
const {chromium}=require('playwright-core'), assert=require('node:assert/strict'), fs=require('node:fs'), path=require('node:path'), {pathToFileURL}=require('node:url');
const base=process.argv[2]||'../release/docs/index.html', url=/^https?:/.test(base)?base:pathToFileURL(path.resolve(base)).href;
const quick=process.argv.includes('--preview');
(async()=>{
  const browser=await chromium.launch({executablePath:process.env.CHROME_BIN||'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',headless:true});
  const errors=[], failures=[];
  try{
    const page=await browser.newPage({viewport:{width:1440,height:970}});
    page.setDefaultTimeout(8500);
    page.on('pageerror',err=>errors.push(err.message));
    page.on('requestfailed',r=>{if(!r.failure().errorText.includes('ABORT'))failures.push(r.url());});
    page.on('response',r=>{if(r.status()>=400)failures.push(r.url())});
    await page.goto(url,{waitUntil:'domcontentloaded'});
    await page.waitForFunction(()=>document.querySelector('#human').currentTime>.33);
    await page.click('#toggle');
    const episodes=await page.locator('#pick option').evaluateAll(os=>os.map(o=>o.value));
    assert.equal(episodes.length,32);
    let maxDrift=0;
    for(const id of episodes){
      await page.selectOption('#pick',id);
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
        assert.equal(state.times.length,id==='v6_whisk_batter'?1:2);
        assert(state.json.endsWith(id+'.json')&&state.csv.endsWith(id+'.csv'));
        for(const t of state.times)maxDrift=Math.max(maxDrift,Math.abs(state.frame/20-t));
        await page.click('#forward');assert.equal(Number(await page.inputValue('#seek')),state.frame+1);
        await page.click('#backward');assert.equal(Number(await page.inputValue('#seek')),state.frame);
      }
    }
    assert(maxDrift<.005);
    console.log('Gallery:',episodes.length,'clips, both views, peak seek offset',maxDrift,'seconds');
    assert.equal(await page.locator('#human').getAttribute('src'),null);
    assert.equal(await page.locator('#external a').count(),1);
    const groups=await page.locator('#family option').evaluateAll(opts=>opts.map(o=>o.value));
    for(const g of groups)await page.selectOption('#family',g);
    await page.selectOption('#family','all');
    await page.click('#prevCase');await page.click('#nextCase');
    await page.click('[data-view="ego"]');
    await page.click('#toggle');await page.waitForFunction(()=>document.querySelector('#ego').currentTime>.4);
    const at=await page.evaluate(()=>document.querySelector('#ego').currentTime);
    await page.click('[data-view="wide"]');await page.waitForFunction(()=>document.querySelector('#wide').readyState>=2);
    const moved=await page.evaluate(()=>document.querySelector('#wide').currentTime);
    assert(Math.abs(moved-at)<.75,'camera switch lost frame time');
    await page.click('#toggle');
    await page.locator('#transfer').scrollIntoViewIfNeeded();
    const ids=await page.locator('#transferScene option').evaluateAll(opts=>opts.map(o=>o.value));
    const robots=await page.locator('[data-target]').evaluateAll(opts=>opts.map(o=>o.dataset.target));
    for(const id of ids){
      await page.selectOption('#transferScene',id);
      for(const robot of robots){
        await page.click('[data-target="'+robot+'"]');
        await page.waitForFunction(key=>Array.from(document.querySelectorAll('.transferViews img')).every(el=>el.currentSrc.includes(key)&&el.complete&&el.naturalWidth>0),id+'__'+robot+'__');
      }
    }
    console.log('Transfer:',ids.length,'scenes across',robots.length,'robots');
    if(!quick){
      for(const btn of await page.locator('#tabs button').all()){
        await btn.click(); const displayed=await page.locator('#resultsDetail').innerText();
        assert(!/(NaN|undefined|\[object Object\]|null)/i.test(displayed));
        assert((await page.locator('#resultsDetail table tbody tr').count())>0);
        if(await btn.getAttribute('data-supplement')!==null) {assert.equal(await page.locator('.charts svg').count(),2);continue;}
        await page.click('#resultsDetail [data-fig]');
        await page.waitForFunction(()=>document.querySelector('#modalBody img').naturalWidth>0);
        await page.keyboard.press('Escape');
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
    await page.goto(url+'?case=v6_open_drawer&view=wide#gallery');
    await page.waitForFunction(()=>document.querySelector('#wide').currentTime>.2);
    assert.equal(await page.inputValue('#pick'),'v6_open_drawer');
    console.log('Responsive widths and deep links passed');
    assert.deepEqual(errors,[]);
    assert.deepEqual([...new Set(failures)].filter(u=>!quick||!u.endsWith('assets/fig2.webp')),[]);
  }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
