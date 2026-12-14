const stories=[...document.querySelectorAll('.story')],mode=document.querySelector('#mode'),menu=document.querySelector('#menu');
let moving=!matchMedia('(prefers-reduced-motion: reduce)').matches,queued=false;
function update(){
  queued=false;
  for(const story of stories){
    const items=[...story.querySelectorAll('.result')];
    const item=items.find(el=>el.getBoundingClientRect().bottom>innerHeight*.5)||items.at(-1);
    const aside=story.querySelector('aside');
    if(aside.dataset.key!==item.id){aside.replaceChildren(item.querySelector('figure').cloneNode(true));aside.dataset.key=item.id;}
  }
}
function schedule(){if(!queued){queued=true;requestAnimationFrame(update)}}
function apply(){document.body.classList.toggle('moving',moving);mode.textContent=moving?'Static view':'Scroll view';schedule()}
mode.hidden=false;mode.onclick=()=>{moving=!moving;apply()};
document.addEventListener('click',e=>{if(!e.target.closest('#menu summary'))menu.open=false});
document.addEventListener('keydown',e=>{if(e.key==='Escape')menu.open=false});
function reveal(){const el=document.getElementById(location.hash.slice(1));if(el){for(let p=el.parentElement;p;p=p.parentElement)if(p.tagName==='DETAILS')p.open=true;}}
let expanded=[];
function printSetup(){for(const el of document.querySelectorAll('#appendix > details:not([open]), #runtime > details:not([open]), #coarse > details:not([open])')){el.open=true;expanded.push(el)}}
addEventListener('beforeprint',printSetup);addEventListener('afterprint',()=>{for(const el of expanded)el.open=false;expanded=[]});
addEventListener('hashchange',reveal);addEventListener('scroll',schedule,{passive:true});addEventListener('resize',schedule);reveal();apply();update();
