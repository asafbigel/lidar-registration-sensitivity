const $=s=>document.querySelector(s),steps=[...document.querySelectorAll('.step')],panel=$('aside'),mode=$('#mode'),menu=$('#menu');
let moving=!matchMedia('(prefers-reduced-motion: reduce)').matches,active=null,queued=false;
function update(){
 queued=false;
 const y=innerHeight*.48;
 let step=steps.find(s=>s.getBoundingClientRect().bottom>y)||steps.at(-1);
 if(step!==active){active=step;panel.replaceChildren(step.querySelector('figure').cloneNode(true));}
 $('#current').textContent=$('#scope').getBoundingClientRect().top<y?'Interpretation':steps[0].getBoundingClientRect().top>y?'Overview':step.querySelector('.eyebrow').textContent.split('·').pop();
 $('#progress').style.transform='scaleX('+Math.min(1,scrollY/Math.max(1,document.documentElement.scrollHeight-innerHeight))+')';
}
function schedule(){if(!queued){queued=true;requestAnimationFrame(update)}}
function setMode(){document.body.classList.toggle('moving',moving);mode.textContent=moving?'Static view':'Scroll view';schedule()}
mode.hidden=false;mode.onclick=()=>{const s=active,top=s.getBoundingClientRect().top;moving=!moving;setMode();scrollBy(0,s.getBoundingClientRect().top-top)};
document.addEventListener('click',e=>{if(!e.target.closest('#menu summary'))menu.open=false});
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&menu.open){menu.open=false;menu.querySelector('summary').focus()}});
addEventListener('scroll',schedule,{passive:true});addEventListener('resize',schedule);setMode();update();
