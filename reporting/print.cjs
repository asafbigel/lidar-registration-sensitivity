const {chromium}=require('playwright'),path=require('path'),{pathToFileURL}=require('url');
(async()=>{
 const b=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined});
 try{
 const p=await b.newPage();
 await p.goto(pathToFileURL(path.resolve(process.argv[2],'index.html')).href);
 await p.emulateMedia({media:'print'});
 await p.evaluate(()=>window.dispatchEvent(new Event('beforeprint')));
 await p.evaluate(async()=>{await document.fonts.ready;await Promise.all([...document.images].map(i=>i.decode()))});
 const bad=await p.evaluate(()=>[...document.querySelectorAll('main section')].filter(x=>x.scrollWidth>x.clientWidth+2||x.scrollHeight>x.clientHeight+2).map(x=>x.id));
 if(bad.length)throw Error('Print overflow in '+bad);
 await p.pdf({path:path.join(process.argv[2],'report.pdf'),printBackground:true,preferCSSPageSize:true,tagged:true,outline:true});
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
