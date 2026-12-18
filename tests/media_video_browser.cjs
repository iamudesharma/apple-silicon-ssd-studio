'use strict';
// Explicit hardware integration test. Uses the model on an existing loopback Studio.
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const path=require('node:path');
const port=Number(process.argv[2]);
assert(Number.isInteger(port)&&port>0&&port<=65535);
const host='http://127.0.0.1:'+port;
const out=path.join(__dirname,'../output/playwright','wan-'+Date.now());
const evidence={errors:[],external:[]};
async function run(){
  await fs.mkdir(out,{recursive:true});
  console.log(out);
  const browser=await chromium.launch({headless:true,channel:'chrome',
    args:['--disable-background-networking','--disable-sync']});
  try{
    const page=await browser.newPage({acceptDownloads:true,viewport:{width:1320,height:860},serviceWorkers:'block'});
    page.on('pageerror',err=>evidence.errors.push(err.message));
    await page.route('**/*',route=>{
      const url=new URL(route.request().url());
      if(url.origin===host||url.protocol==='blob:'||url.protocol==='data:')return route.continue();
      evidence.external.push(url.origin);
      return route.abort();
    });
    await page.goto(host);
    await page.locator('#serverState.online').waitFor();
    await page.locator('[data-tab="video"]').click();
    await page.fill('#prompt','A little sailboat on a blue lake, bright sunshine and gentle ripples, fixed camera.');
    for(const [key,value] of Object.entries({width:256,height:160,frames:5,steps:3,fps:8})){
      await page.fill('#'+key,String(value));
    }
    await page.locator('#advanced summary').click();
    // This playback smoke test uses a single positive pass. Guided output is
    // exercised by the longer CLI benchmarks.
    await page.fill('#guidance','1');
    await page.getByText('Save individual frames').click();
    if(!await page.locator('#projections').isChecked())await page.getByText('Stream text projections').click();
    const [response]=await Promise.all([page.waitForResponse(r=>r.url()===host+'/v1/videos/generations'),page.click('#generate')]);
    const job=await response.json();
    assert(response.ok(),JSON.stringify(job));
    await page.waitForFunction(()=>document.querySelector('#progressArea').hidden,null,{timeout:600000});
    evidence.job=await (await page.request.get(host+'/v1/jobs/'+job.id)).json();
    assert.equal(evidence.job.status,'completed',evidence.job.error);
    await page.waitForFunction(()=>document.querySelector('#movie').readyState>=1);
    evidence.player=await page.locator('#movie').evaluate(async video=>{
      video.muted=true;
      await video.play();
      await new Promise(resolve=>video.requestVideoFrameCallback(resolve));
      video.pause();
      return [video.videoWidth,video.videoHeight,video.duration];
    });
    assert.deepEqual(evidence.player,[256,160,5/8]);
    await page.screenshot({path:path.join(out,'video.png')});
    for (const [id,name] of [['Video','video.mp4'],['Frames','frames.zip']]){
      const [file]=await Promise.all([page.waitForEvent('download'),page.click('#download'+id)]);
      assert.equal(await file.failure(),null);
      await file.saveAs(path.join(out,name));
      assert((await fs.stat(path.join(out,name))).size>128);
    }
    assert.deepEqual(evidence.external,[]);
    assert.deepEqual(evidence.errors,[]);
    evidence.passed=true;
  }finally{
    await browser.close();
    await fs.writeFile(path.join(out,'report.json'),JSON.stringify(evidence,null,2));
  }
}
run().catch(e=>{console.error(e);process.exitCode=1;});
