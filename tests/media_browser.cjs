'use strict';
// Run against an existing Studio server with a local Playwright install:
// node tests/media_browser.cjs PORT
// TEST_STUDIO_WIFI=1 tests this Mac's own Wi-Fi listener on the selected port.
// Uses a fresh Chromium context, one known image, tracing and static preview only.
const {chromium} = require('playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');

const root = path.resolve(__dirname, '..');
const port = Number(process.argv[2]);
assert(Number.isInteger(port) && port>0 && port<=65535, 'Provide the Studio port.');
const wifi = process.env.TEST_STUDIO_WIFI==='1';
const {execFileSync} = require('node:child_process');
const host = wifi ? execFileSync(path.join(root,'.deps/media-env/bin/python'),
  ['-B','-c','import qwen_api; print(qwen_api.wifi_interface().ip)'],
  {cwd:path.join(root,'tools'), encoding:'utf8'}).trim() : '127.0.0.1';
const origin = 'http://'+host+':'+port;
const httpCredentials = wifi ? {origin, username:'studio',
  password:execFileSync(path.join(root,'run.sh'),['key'],{encoding:'utf8'}).trim()} : undefined;
const out = path.join(root,'output/playwright','media-'+Date.now());
const input = path.join(root,'results/media/sun-qwen-quiet/art.png');
const evidence = {wifi, viewportChecks:[], jobs:[], blocked:[], errors:[], downloads:[]};

async function layout(page, name) {
  const metrics = await page.evaluate(() => {
    const rect = selector => document.querySelector(selector).getBoundingClientRect();
    const top = rect('nav'), left = rect('h1'), right = rect('.utilities');
    const controls = [...document.querySelectorAll('button,select,input,textarea,a')];
    return {
      width: innerWidth, height: innerHeight, scrollWidth:document.documentElement.scrollWidth,
      headerFits: top.top>=Math.max(left.bottom,right.bottom) ||
        (top.left>=left.right && top.right<=right.left),
      outside: controls.filter(el => {
        const r = el.getBoundingClientRect();
        return r.width>0 && (r.x < -1 || r.right>innerWidth+1);
      }).map(el=>el.id||el.textContent)
    };
  });
  evidence.viewportChecks.push({name,...metrics});
  await page.screenshot({path:path.join(out,name+'.png'),fullPage:true,animations:'disabled'});
  assert(metrics.headerFits, 'Overlapping header at '+name);
  assert(metrics.scrollWidth<=metrics.width+1, 'Horizontal overflow at '+name);
  assert.deepEqual(metrics.outside, [], 'Controls outside viewport at '+name);
}

async function submit(page, button, route) {
  const [response] = await Promise.all([
    page.waitForResponse(r => r.request().method()==='POST' && r.url()===origin+route),
    page.locator(button).click()
  ]);
  const job = await response.json();
  assert(response.ok(), job.error?.message || String(job.error));
  await page.waitForFunction(()=> document.querySelector('#progressArea').hidden);
  assert(await page.locator('#error').isHidden(), await page.locator('#error').innerText());
  const link = await page.locator('#downloadSvg').getAttribute('href');
  assert(link && new URL(link).pathname.startsWith('/v1/jobs/'+job.id+'/'), 'Wrong job result');
  await page.waitForFunction(()=>document.querySelector('#art').naturalWidth>0);
  evidence.jobs.push({id:job.id, route});
}

async function download(page, kind) {
  const [file] = await Promise.all([
    page.waitForEvent('download'), page.locator('#download'+kind).click()
  ]);
  assert.equal(await file.failure(), null);
  const chunks = [];
  for await (const chunk of await file.createReadStream()) chunks.push(chunk);
  const bytes=Buffer.concat(chunks);
  if (kind==='Svg') {
    assert.match(bytes.toString(), /<path\b/);
    assert.doesNotMatch(bytes.toString(), /<(image|script|foreignObject)\b|base64,/i);
    assert.match(bytes.toString(), /#a82664/i);
  } else {
    assert.equal(bytes.subarray(0,8).toString('hex'),'89504e470d0a1a0a');
    assert.equal(bytes.readUInt32BE(16),512);
    assert.equal(bytes.readUInt32BE(20),512);
  }
  evidence.downloads.push({kind, bytes:bytes.length});
}

async function check(browser, mobile) {
  const name = mobile ? 'mobile' : 'desktop';
  const viewport = mobile ? {width:390,height:844} : {width:1440,height:900};
  const context = await browser.newContext({viewport, isMobile:mobile, hasTouch:mobile,httpCredentials,
    acceptDownloads:true,serviceWorkers:'block',reducedMotion:'reduce'});
  const page = await context.newPage();
  page.setDefaultTimeout(30000);
  page.on('pageerror',error=>evidence.errors.push(error.message));
  page.on('console',msg=>{if(msg.type()==='error') evidence.errors.push(msg.text());});
  await context.route('**/*',route=>{
    const request = route.request();
    const url = new URL(request.url());
    if (url.protocol==='blob:' || url.protocol==='data:') return route.continue();
    if (url.origin===origin) {
      if (request.method()==='GET' && (
          ['/','/style.css','/app.js','/favicon.ico','/v1/models'].includes(url.pathname) ||
          url.pathname.startsWith('/v1/jobs/'))) return route.continue();
      if (request.method()==='POST' && ['/v1/svg/preview','/v1/svg/vectorize'].includes(url.pathname)) {
        const data = request.postDataJSON();
        if (!data.prompt && (data.model==='vtracer' || data.model==='auto')) return route.continue();
      }
    }
    evidence.blocked.push([request.method(),url.pathname]);
    return route.abort();
  });
  try {
    await page.goto(origin);
    await page.locator('#serverState.online').waitFor();
    await page.waitForFunction(()=>document.querySelector('#art').naturalWidth>0);
    await layout(page,name+'-home');
    await page.getByRole('button',{name:'Text to video'}).click();
    for (const [key, value] of Object.entries({width:320,height:192,frames:9,steps:12,fps:8,sampleShift:5}))
      assert.equal(await page.locator('#'+key).inputValue(),String(value));
    assert(await page.locator('#projections').isChecked());
    await page.locator('#advanced summary').click();
    await page.locator('#profile').selectOption('low');
    const profile = await page.locator('#profile').inputValue();
    await page.locator('#sampleShift').fill('0');
    assert(!(await page.locator('#sampleShift').evaluate(el=>el.validity.valid)));
    await page.locator('#sampleShift').fill('8.5');
    assert(await page.locator('#sampleShift').evaluate(el=>el.validity.valid));
    await page.getByRole('button', {name:'Load sailboat preset'}).click();
    const preset = await page.evaluate(()=>params('video'));
    assert.match(preset.prompt, /sailboat/);
    assert.deepEqual({...preset, prompt:''}, {
      profile, model:'auto', prompt:'', width:512, height:320, negative_prompt:'',
      frames:33, steps:20, fps:16, seed:42, guidance:5, sample_shift:5,
      stream_projections:true, vae_tile:true, export_frames:true
    });
    await layout(page,name+'-motion');
    await page.locator('#sampleShift').fill('8.5');
    assert.equal(await page.evaluate(()=>params('video').sample_shift),8.5);
    await page.locator('#reset').click();
    assert.equal(await page.locator('#sampleShift').inputValue(),'5');
    assert.equal(await page.locator('#width').inputValue(),'320');
    assert(!(await page.locator('#tile').isChecked()));
    await page.getByRole('button',{name:'Image to SVG'}).click();
    assert.equal(await page.locator('#model').inputValue(),'auto');
    if (process.env.TEST_ANIONEX==='1') {
      await page.locator('#model').selectOption('anionex-q8-ssd');
      assert(await page.locator('#anionexInfo').isVisible());
      assert(await page.locator('#prompt').isHidden());
      assert(await page.locator('#traceOptions').isHidden());
      assert.deepEqual(await page.evaluate(()=>params('trace')),{
        profile:await page.locator('#profile').inputValue(),model:'anionex-q8-ssd'});
      await page.locator('#model').selectOption('auto');
      assert(await page.locator('#prompt').isVisible());
      assert(await page.locator('#traceOptions').isVisible());
    } else if (process.env.TEST_ANIONEX==='0') {
      assert.equal(await page.locator('#model option[value="anionex-q8-ssd"]').count(),0);
    }
    if (mobile) await page.locator('#file').setInputFiles(input);
    else {
      const transfer = await page.evaluateHandle(payload=>{
        const files = new DataTransfer();
        files.items.add(new File([Uint8Array.from(payload)],'art.png',{type:'image/png'}));
        return files;
      },[...await fs.readFile(input)]);
      await page.locator('#dropzone').dispatchEvent('drop',{dataTransfer:transfer});
      await transfer.dispose();
    }
    await page.waitForFunction(()=>document.querySelector('#original').naturalWidth===512);
    await page.selectOption('#model','vtracer');
    await page.selectOption('#profile','low');
    await submit(page,'#generate','/v1/svg/vectorize');
    assert(await page.locator('#reference').isVisible());
    await layout(page,name+'-compare');
    await page.locator('#compare').click();
    assert(await page.locator('#reference').isHidden());
    await page.locator('#viewCode').click();
    const source = page.locator('#source');
    const svg = await source.inputValue();
    const recolored = svg.replace(/#[a-f\d]{6}/i,'#a82664');
    assert.notEqual(svg,recolored,'No editable color');
    await source.fill(recolored);
    await submit(page,'#validate','/v1/svg/preview');
    await download(page,'Svg');
    await download(page,'Png');
    await page.locator('#inspect').click();
    assert(await page.locator('#jobs pre').isVisible());
    await page.locator('#closeJobs').click();
    await page.reload();
    await page.locator('#downloadSvg').waitFor();
    assert.match(await source.inputValue(),/#a82664/i);
    await page.setViewportSize(mobile ? {width:320,height:680} : {width:960,height:720});
    await layout(page,name+'-compact');
  } catch (error) {
    await page.screenshot({path:path.join(out,name+'-failure.png'),fullPage:true}).catch(()=>{});
    throw error;
  } finally {
    await context.close();
  }
}

(async()=>{
  await fs.access(input);
  await fs.mkdir(out,{recursive:true});
  console.log(out);
  const browser = await chromium.launch({headless:true,args:['--disable-background-networking','--disable-sync']});
  try {
    evidence.browser=browser.version();
    await check(browser,false);
    await check(browser,true);
    assert.deepEqual(evidence.errors,[]);
    assert.deepEqual(evidence.blocked,[]);
    evidence.passed=true;
  } catch (error) {
    evidence.passed=false;
    evidence.failure=String(error);
    throw error;
  } finally {
    await browser.close();
    await fs.writeFile(path.join(out,'report.json'), JSON.stringify(evidence,null,2)+'\n');
  }
  console.log('Passed local tracing, edited SVG validation, both downloads and reload on desktop and mobile.');
})().catch(error=>{console.error(error); process.exitCode=1;});
