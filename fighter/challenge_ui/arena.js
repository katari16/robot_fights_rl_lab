import {createEngine} from './engine/mjswan.js';

const $ = id => document.getElementById(id);
const cameras = {
  side:{lookat:[0,0,.68],distance:2.72,azimuth:90,elevation:-13,fovy:42},
  angle:{lookat:[0,0,.68],distance:3.06,azimuth:55,elevation:-23,fovy:42},
  top:{lookat:[0,0,0],distance:5.7,azimuth:90,elevation:-87,fovy:45}
};
let file, info, result, bout, engine, frame=0, playing=false, lastTime=0;
let tab='ranking', version=0, busy=false, fileVersion=0, animation, commands;
const percent = n => (n*100).toLocaleString('en',{maximumFractionDigits:2})+'%';
const record = s => [s.wins,s.draws,s.losses].join(' / ');
const format = s => ({ranked:'Ranked',practice:'Practice',refined:'Refined'})[s.mode];
const skill = s => s.replace('@search',' ✦').replaceAll('_',' ');
const text = (id, value) => {$(id).textContent=value;};
const status = (message,error=false) => {
  text('status',message);
  $('status').classList.toggle('error',error);
};

async function api(url, opts) {
  const response=await fetch(url,opts);
  const data=await response.json();
  if(!response.ok) throw Error(data.error||'Request failed');
  return data;
}
function choose(next){
  file=next;
  text('filename',file?.name||'Choose or drop an ONNX file');
  text('filesize',file?(file.size/1024).toFixed(1)+' KiB · Click to replace':'223 observations · 33 skills · 64 MiB max');
  $('drop').classList.toggle('ready',Boolean(file));
  status('');
}
$('file').onchange=()=>{fileVersion++;choose($('file').files[0]);};
for(const button of document.querySelectorAll('[data-style]')){
  button.onclick=async()=>{
    const key=++fileVersion;
    try{
      const name=button.dataset.style+'.onnx';
      const res=await fetch(name);
      if(!res.ok) throw Error('Starter file unavailable');
      const data=await res.blob();
      if(key!==fileVersion||busy)return;
      $('file').value='';
      choose(new File([data],name));
      if(!$('username').value||['starter.jab','starter.mixed','Revised32'].includes($('username').value))$('username').value=button.dataset.style==='revised32'?'Revised32':'starter.'+button.dataset.style;
    }catch(e){status(e.message,true);}
  };
}
$('mode').onchange=()=>text('hint',$('mode').value==='ranked'?
  'The latest result for each name and checkpoint enters the standings.':
  'Both G1s use experimental punches and a kick, marked ✦. Practice results stay out of the standings.');

function setBusy(value){
  busy=value;
  $('fields').disabled=value;
  $('progress').hidden=!value;
  $('progress').value=0;
  text('submit',value?'Match in progress…':'Run match');
}
async function monitor(id){
  sessionStorage.setItem('g1-pending',id);
  for(;;){
    const job=await api('/api/status/'+id);
    $('progress').value=job.progress;
    if(job.status==='error')throw Error(job.error);
    if(job.status==='done'){
      await refresh();
      await showRun(id);
      status('Match complete. Select a bout to inspect the replay.');
      return;
    }
    status(job.status==='queued'?'In queue…':(job.current||'Starting')+' · '+Math.round(100*job.progress)+'%');
    await new Promise(resolve=>setTimeout(resolve,1200));
  }
}
async function submit(pending){
  if(busy)return;
  setBusy(true);
  try{
    if(!pending){
      if(!file||!file.name.toLowerCase().endsWith('.onnx')||file.size>64*1024**2)throw Error('Choose an ONNX checkpoint up to 64 MiB.');
      status('Validating checkpoint…');
      const headers={'X-RSL-Eval':'1'};
      const user=$('username').value;
      const model=await api('/api/upload',{method:'POST',headers:{...headers,'X-Username':user,'X-Filename':file.name.replace(/[^\x20-\x7e]/g,'_')},body:file});
      const job=await api('/api/run',{method:'POST',headers,body:JSON.stringify({model:model.id,mode:$('mode').value})});
      pending=job.id;
    }
    await monitor(pending);
  }catch(e){status(e.message,true);}
  finally{sessionStorage.removeItem('g1-pending');setBusy(false);}
}
$('form').onsubmit=e=>{e.preventDefault();submit();};

function board(){
  const ranked=tab==='ranking';
  for(const id of ['ranking','history'])$(id).setAttribute('aria-pressed',String(id===tab));
  const rows=ranked?info.standings:info.history;
  $('rows').closest('table').classList.toggle('recent',!ranked);
  text('number',ranked?'Rank':'Submitted');
  text('meta',ranked?'Latest ranked result per checkpoint':'Last 50 completed matches');
  $('rows').replaceChildren();
  $('nobody').hidden=rows.length>0;
  let rank=0;
  rows.forEach((s,i)=>{
    const row=$('rows').insertRow();
    if(!i||s.score!==rows[i-1].score)rank=i+1;
    row.insertCell().textContent=ranked?String(rank):new Date(s.created).toLocaleString();
    const user=row.insertCell();
    user.textContent=s.username;
    user.dataset.meta=ranked?s.sha256.slice(0,8):format(s);
    const model=row.insertCell();
    model.textContent=s.name;
    const digest=document.createElement('small');
    digest.textContent=s.sha256.slice(0,8);
    digest.title=s.sha256;
    model.append(digest);
    for(const value of [format(s),record(s),percent(s.score)])row.insertCell().textContent=value;
    const open=document.createElement('button');
    open.textContent='Replay';
    open.onclick=async()=>{
      try{await showRun(s.id);$('viewport').scrollIntoView({block:'center',behavior:'smooth'});}
      catch(e){status(e.message,true);}
    };
    row.insertCell().append(open);
  });
}
async function refresh(){
  info=await api('/api/info');
  text('service',info.pending?info.pending+' pending':'Simulator online');
  board();
}
for(const id of ['ranking','history'])$(id).onclick=()=>{tab=id;refresh().catch(e=>status(e.message,true));};

function pause(){
  playing=false;
  cancelAnimationFrame(animation);
  text('play','▶');
  $('play').setAttribute('aria-label','Play replay');
}
function play(){
  if(!bout||playing||!engine)return;
  if(frame>=bout.ticks)draw(0);
  playing=true;
  lastTime=performance.now();
  text('play','Ⅱ');
  $('play').setAttribute('aria-label','Pause replay');
  animation=requestAnimationFrame(animate);
}
function animate(now){
  if(!playing)return;
  const delta=Math.max(0,now-lastTime);
  lastTime=now;
  draw(frame+delta*result.hz*Number($('speed').value)/1000);
  if(frame>=bout.ticks)pause();
  else animation=requestAnimationFrame(animate);
}
function draw(next){
  frame=Math.min(next,bout.ticks);
  const t=Math.floor(frame);
  const q=bout.qpos[t];
  text('commands','Last commands · '+skill(result.commands[commands[t][bout.seat]])+' vs '+skill(result.commands[commands[t][1-bout.seat]]));
  if(engine){
    engine.setPose(q);
    const cam=cameras[$('camera').value];
    if($('camera').value!=='top'){
      engine.camera.set({...cam,lookat:[(q[0]+q[36])/2,(q[1]+q[37])/2,.68]});
    }
  }
  for(const i of [0,1]){
    text('score'+i,bout.scores[t][i]);
    const clip=result.clips[bout.clips[t][i]];
    text('clip'+i,clip==='right_side_kick@search'?'Right kick ✦':skill(clip));
  }
  text('clock',((bout.ticks-t)/result.hz).toFixed(2));
  text('time',(t/result.hz).toFixed(2)+' / '+bout.ticks/result.hz+' s');
  $('seek').value=t;
}
function selectBout(index){
  pause();
  bout=result.bouts[index];
  let last=[0,0];
  commands=bout.actions.map(pair=>{last=pair.map((v,i)=>v||last[i]);return last;});
  const s=result.submission;
  history.replaceState(null,'','#'+s.id+(index?'/'+(index+1):''));
  const own=bout.seat, other=1-own;
  text('name'+own,s.username);
  text('name'+other,result.opponent);
  text('badge','Bout '+(index+1)+' / '+result.bouts.length+' · '+format(s));
  text('detail',bout.gap_m.toFixed(2)+' m start · '+(own?'Violet':'Mint')+' seat · '+bout.result+' by '+bout.reason+' · Impulse '+bout.impulse_ns[own].toFixed(1)+' given, '+bout.impulse_ns[other].toFixed(1)+' N·s received');
  const risk=bout.flagged??(Math.max(...bout.limit_rad)>=.02||Math.max(...bout.speed_ratio)>1);
  $('flags').hidden=!risk;
  text('flags','Motion limit flag · Joint excursion '+Math.max(...bout.limit_rad).toFixed(3)+' rad · Peak speed ratio '+Math.max(...bout.speed_ratio).toFixed(2));
  [...$('bouts').children].forEach((el,i)=>el.setAttribute('aria-pressed',String(i===index)));
  $('seek').max=bout.ticks;
  $('play').disabled=!engine;
  $('seek').disabled=false;
  $('markers').replaceChildren();
  bout.scores.forEach((pair,t)=>{
    if(!t)return;
    for(const side of [0,1]){
      if(pair[side]===bout.scores[t-1][side])continue;
      const mark=document.createElement('i');
      if(side)mark.className='other';
      mark.style.left=100*t/bout.ticks+'%';
      $('markers').append(mark);
    }
  });
  draw(0);play();
}
async function showRun(id,number=1){
  if(!/^[a-f0-9]{32}$/.test(id))throw Error('Invalid run link');
  const key=++version;
  const data=await api('/api/result/'+id);
  if(key!==version)return;
  result=data;
  const s=result.submission;
  $('results').hidden=false;
  $('empty').hidden=true;
  text('match',s.username+'  ·  '+percent(s.score)+' score');
  text('run',s.wins+' wins · '+s.draws+' draws · '+s.losses+' losses · '+s.flags+' flagged');
  $('download').href='/api/result/'+id;
  $('download').download='g1-'+id+'.json';
  $('bouts').replaceChildren();
  result.bouts.forEach((b,i)=>{
    const btn=document.createElement('button');
    btn.className=b.result;
    btn.textContent='Bout '+(i+1);
    const points=document.createElement('b');
    points.textContent=b.points[b.seat]+' : '+b.points[1-b.seat];
    btn.append(points);
    btn.title=b.result+' by '+b.reason+' · '+b.gap_m+' m';
    btn.onclick=()=>selectBout(i);
    $('bouts').append(btn);
  });
  selectBout(Number.isInteger(number)&&number>0&&number<=result.bouts.length?number-1:0);
}
$('play').onclick=()=>playing?pause():play();
$('seek').oninput=()=>{pause();draw(Number($('seek').value));};
$('camera').onchange=()=>{engine?.camera.set(cameras[$('camera').value]);if(bout)draw(frame);};
async function init(){
  const res=await fetch('scene.mjz');
  if(!res.ok)throw Error('Arena unavailable');
  const view=await createEngine($('viewport'));
  await view.loadScene({model:await res.arrayBuffer(),viewer:{...cameras.side,originType:'WORLD',enableReflections:false,enableShadows:true}});
  view.pause();view.interaction.setMode('view');engine=view;
  $('loading').hidden=true;
  if(bout){$('play').disabled=false;draw(frame);play();}
}
init().catch(e=>{text('loading','3D preview unavailable. '+e.message);console.error(e);});
window.addEventListener('pagehide',()=>{pause();engine?.dispose();});
try{
  await refresh();
  const [linked,number]=location.hash.slice(1).split('/');
  const id=linked||info.standings[0]?.id||info.history[0]?.id;
  if(id)await showRun(id,Number(number)||1);
  const pending=sessionStorage.getItem('g1-pending');
  if(pending)await submit(pending);
}catch(e){status(e.message,true);}
