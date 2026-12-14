const {chromium}=require('playwright');
const {pathToFileURL}=require('node:url');
const {resolve}=require('node:path');
const assert=require('node:assert/strict');

(async()=>{
 const browser=await chromium.launch({executablePath:process.env.CHROMIUM_PATH || undefined});
 try{
  for(const [name,width,height,reducedMotion] of [['desktop',1440,900,'no-preference'],['mobile',390,844,'no-preference'],['tablet',820,1000,'no-preference'],['reduced',1200,780,'reduce']]){
   const page=await browser.newPage({viewport:{width,height},reducedMotion});
   const errors=[];
   page.on('pageerror',e=>errors.push(e.message));
   page.on('request',r=>{if(/^https?:/.test(r.url()))errors.push(r.url())});
   await page.goto(pathToFileURL(resolve(process.argv[2],'index.html')).href);
   const report=await page.evaluate(async()=>{
    const ids=[...document.querySelectorAll('[id]')].map(el=>el.id);
    const broken=[...document.querySelectorAll('a[href^="#"]')].filter(el=>!ids.includes(el.hash.slice(1)));
    await Promise.all([...document.images].map(im=>im.decode()));
    const csv=[...document.querySelectorAll('a[download$=".csv"]')];
    return [broken.length,new Set(ids).size===ids.length,document.documentElement.scrollWidth<=innerWidth,
        document.querySelectorAll('main section.chapter').length,csv.length,csv.every(a=>atob(a.href.split(',')[1]).includes('\n'))];
   });
   const count=require('node:fs').readFileSync(resolve(process.argv[2],'summary.json'),'utf8');
   assert.deepEqual(report,[0,true,true,8,JSON.parse(count).chapters.length,true]);
   assert.equal(await page.locator('#local aside').isVisible(),name==='desktop');
   await page.locator('#menu summary').click();
   await page.locator('nav a[href="#local"]').click();
   await page.locator('#grid').evaluate(el=>el.scrollIntoView({block:'center'}));await page.waitForTimeout(150);
   if(name==='desktop'){
    assert.equal(await page.locator('#local aside').getAttribute('data-key'),'grid');
    await page.locator('#mode').click();
    assert.equal(await page.locator('#local aside').isVisible(),false);
   }
   await page.locator('#grid summary').click();
   assert.ok(await page.locator('#grid table').isVisible());
   await page.locator('#appendix > details').filter({has:page.locator('#stopping')}).locator(':scope > summary').click();
   assert.ok(await page.locator('#stopping figure').isVisible());
   const dl=page.waitForEvent('download');await page.locator('#grid a[download]').click();
   assert.equal((await dl).suggestedFilename(),'grid.csv');
   if(process.argv[3])await page.screenshot({path:resolve(process.argv[3],name+'.png')});
   assert.deepEqual(errors,[]);
   console.log(name,'PASS · 8 sections, all figures, working links, CSV download, appendix and viewport');
   await page.close();
  }
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
