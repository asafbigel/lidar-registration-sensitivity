const {chromium}=require('playwright'),path=require('path'),{pathToFileURL}=require('url'),assert=require('node:assert');
const summary=JSON.parse(require('node:fs').readFileSync(path.join(process.argv[2],'summary.json'),'utf8'));
if(summary.layout==='course'){require('./course_browser.cjs')}else {
(async()=>{const b=await chromium.launch({executablePath:process.env.CHROMIUM_PATH||undefined});
try{for(const [width,height,mode] of [[1440,900,'desktop'],[390,844,'mobile'],[820,1000,'tablet'],[1200,780,'reduced']]){
 const page=await b.newPage({viewport:{width,height},reducedMotion:mode==='reduced'?'reduce':'no-preference'});
 const errors=[];page.on('pageerror',x=>errors.push(x.message));page.on('request',r=>{if(/^https?:/.test(r.url()))errors.push(r.url())});
 await page.goto(pathToFileURL(path.resolve(process.argv[2],'index.html')).href);
 await page.screenshot({path:'qa/'+mode+'.png'});
 assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
 assert.equal(await page.locator('aside').isVisible(),mode==='desktop');
 for(const id of ['distance','grid','decisions','exclusion']){
  await page.locator('#'+id).evaluate(e=>e.scrollIntoView({block:'center'}));await page.waitForTimeout(310);
  const result=await page.evaluate(id=>{const f=document.querySelector((document.querySelector('aside').offsetWidth?'aside':'#'+id)+' figure'),r=f.getBoundingClientRect();return [f.querySelector('img').src===document.querySelector('#'+id+' img').src,r.top,r.bottom]},id);
  assert(result[0],mode+id);if(mode==='desktop')assert(result[1]>=60&&result[2]<=height);
  if(id==='grid')await page.screenshot({path:'qa/'+mode+'-grid.png'});
 }
 if(mode==='desktop'){await page.click('#mode');assert(!(await page.locator('aside').isVisible()));await page.click('#grid summary');assert(await page.locator('#grid table').isVisible())}
 assert.deepEqual(errors,[]);console.log(mode,'PASS');await page.close();
}}finally{await b.close()}})().catch(e=>{console.error(e);process.exitCode=1})

}
