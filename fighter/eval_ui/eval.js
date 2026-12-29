import {createEngine} from './engine/mjswan.js';

const $ = id => document.getElementById(id);
const labels = {hold:'Stand',guard:'Guard',left_punch:'Left punch',right_punch:'Right punch',right_kick:'Right kick',suite:'Full suite'};
const cameras = {
  front:{lookat:[0,0,.66],distance:3.3,azimuth:90,elevation:-18,fovy:42},
  angle:{lookat:[0,0,.64],distance:3.65,azimuth:57,elevation:-24,fovy:44},
  top:{lookat:[0,0,0],distance:5.7,azimuth:90,elevation:-86,fovy:45}
};
let file, model, selected='left_punch', busy=false, result, trial, engine, playing=false, frame=0, lastTime=0, historyVersion=0;
const sleep = ms => new Promise(resolve=>setTimeout(resolve,ms));
async function api(url, body, headers={}) {
  const response=await fetch(url,body===undefined?{}:{method:'POST',headers:{'X-RSL-Eval':'1',...headers},body});
  const data=await response.json();
  if(!response.ok) throw Error(data.error||'Server error');
  return data;
}
function message(text,error=false){
  $('message').textContent=text;
  $('message').classList.toggle('error',error);
}
function choose(next){
  file=next; model=null;
  $('username').readOnly=false;
  $('drop').classList.toggle('selected',!!file);
  $('uploadTitle').textContent=file?file.name:'Choose a file or drop it here';
  $('fileInfo').textContent=file?(file.size/1048576).toFixed(2)+' MiB · Ready to validate':'One ONNX file · up to 64 MiB';
  message('');
}
$('file').onchange=e=>choose(e.target.files[0]);
$('drop').ondragover=e=>{e.preventDefault();$('drop').classList.add('drag');};
$('drop').ondragleave=()=>$('drop').classList.remove('drag');
$('drop').ondrop=e=>{
  e.preventDefault();$('drop').classList.remove('drag');
  if(busy)return;
  if(e.dataTransfer.files.length!==1)return message('Drop one ONNX file.',true);
  choose(e.dataTransfer.files[0]);
};
function disableForm(locked){
  busy=locked;
  $('reuse').disabled=locked;
  for(const node of $('form').querySelectorAll('input,button,select')){
    node.disabled=locked||(node.id==='baseline'&&$('modelLink').hidden);
  }
}
async function example(name){
  disableForm(true);
  try{
    message('Preparing sample…');
    const r=await fetch(name+'.onnx');
    if(!r.ok)throw Error('Sample unavailable');
    $('file').value='';
    choose(new File([await r.blob()],name+'.onnx'));
  }catch(e){message(e.message,true);}
  finally{disableForm(false);}
}
$('baseline').onclick=()=>example('gigabrain');
$('student').onclick=()=>example('student');
function chooseSkill(skill){
  selected=skill;
  for(const b of $('skills').children)b.setAttribute('aria-pressed',String(b.dataset.skill===skill));
  $('settings').hidden=skill==='suite';
  $('suite').hidden=skill!=='suite';
  $('run').textContent=skill==='suite'?'Run 10 trials':'Run evaluation';
}
for(const b of $('skills').children)b.onclick=()=>chooseSkill(b.dataset.skill);
chooseSkill(selected);
$('force').oninput=()=>$('forceValue').textContent=$('force').value+' N';
$('username').value=localStorage.getItem('rsl-user')||'';
$('reuse').onclick=()=>{
  if(busy||!trial)return;
  const s=result.submission;
  file=null;
  $('file').value='';
  model={id:s.model,username:s.username,sha256:s.sha256};
  $('username').value=s.username;
  $('username').readOnly=true;
  $('drop').classList.add('selected');
  $('uploadTitle').textContent=s.name;
  $('fileInfo').textContent='Saved · SHA-256 '+s.sha256.slice(0,12);
  chooseSkill(trial.skill);
  $('force').value=trial.force_n;
  $('force').oninput();
  $('direction').value=trial.direction;
  $('phase').value=trial.phase;
  $('repeats').value='1';
  message('Loaded the saved controller and this trial’s settings. Choose a new file to change the username.');
  $('form').scrollIntoView({behavior:'smooth',block:'nearest'});
};
$('form').onsubmit=async e=>{
  e.preventDefault();
  if(busy)return;
  if(!model && (!file || !/\.onnx$/i.test(file.name)||!file.size||file.size>64*1048576))
    return message('Choose a nonempty .onnx file up to 64 MiB.',true);
  const username=$('username').value;
  if(file)localStorage.setItem('rsl-user',username);
  disableForm(true);
  $('progress').hidden=false;
  $('progress').removeAttribute('value');
  try{
    if(!model || model.username!==username){
      message('Uploading and validating the checkpoint…');
      model=await api('/api/upload',file,{'X-Username':username,'X-Filename':file.name.replace(/[^A-Za-z0-9._ -]/g,'_')});
      $('fileInfo').textContent='Validated · SHA-256 '+model.sha256.slice(0,12);
    }
    const job=await api('/api/run',JSON.stringify({model:model.id,skill:selected,force:Number($('force').value),phase:$('phase').value,direction:$('direction').value,repeats:Number($('repeats').value)}),{'Content-Type':'application/json'});
    sessionStorage.setItem('rsl-job',job.id);
    await monitor(job.id);
  }catch(e){message(e.message,true);}
  finally{disableForm(false);$('progress').hidden=true;}
};
async function monitor(id){
  $('progress').hidden=false;
  while(true){
    const job=await api('/api/status/'+id);
    $('progress').value=job.progress;
    if(job.status==='error'||job.status==='done'){
      sessionStorage.removeItem('rsl-job');
      if(job.status==='error') throw Error(job.error);
      await showRun(id,true);
      await historyList();
      message('Completed · '+job.pushed+' of '+job.count+' passed with the push.');
      if(innerWidth<=760)$('viewport').scrollIntoView({behavior:'smooth'});
      return;
    }
    message(job.status==='queued'?'Waiting for the simulator…':'Trial '+(job.index||1)+' of '+job.count+' · '+(labels[job.current]||'Starting')+' · '+Math.floor(job.progress*100)+'%');
    await sleep(350);
  }
}
async function historyList(){
  const info=await api('/api/info');
  $('backend').textContent=info.backend==='mjlab'?'mjlab · GPU':'MuJoCo · CPU';
  $('modelLink').hidden=!info.baseline;
  $('baseline').disabled=busy||!info.baseline;
  $('history').replaceChildren();
  if(!info.history.length)$('history').textContent='Completed runs will appear here.';
  for(const job of info.history){
    const b=document.createElement('button');
    b.dataset.id=job.id;b.classList.toggle('active',job.id===result?.submission.id);
    const title=document.createElement('span'),sub=document.createElement('small'),score=document.createElement('strong');
    title.textContent=job.username+' · '+labels[job.skill];
    sub.textContent=job.name+' · '+job.backend+' · '+new Date(job.created).toLocaleTimeString();
    title.append(sub);
    score.textContent=job.pushed+'/'+job.count;
    score.className=job.pushed===job.count?'pass':'fail';
    b.append(title,score);
    b.title='Trials passed with push';
    b.onclick=()=>showRun(job.id,true).catch(e=>message(e.message,true));
    $('history').append(b);
  }
  return info.history;
}
$('refresh').onclick=()=>historyList().catch(e=>message(e.message,true));
async function showRun(id,autoplay){
  const version=++historyVersion;
  const data=await api('/api/result/'+id);
  if(version!==historyVersion)return;
  result=data;
  const s=result.submission;
  history.replaceState(null,'','#'+id);
  document.body.classList.add('has-result');
  $('empty').hidden=true;$('report').hidden=false;
  $('download').hidden=false;$('download').href='/api/result/'+id;
  $('download').download=s.username+'-'+id.slice(0,8)+'.json';
  $('trial').replaceChildren(...result.trials.map((t,i)=>new Option((i+1)+'. '+labels[t.skill]+' · '+t.direction+' · '+(t.pushed.passed?'Pass':'Fail'),i)));
  $('trial').hidden=result.trials.length===1;
  $('who').textContent=s.username+' / '+s.name+' · '+result.backend+' · '+s.sha256.slice(0,10);
  for(const b of $('history').children)b.classList.toggle('active',b.dataset.id===id);
  selectTrial(0,autoplay);
}
function selectTrial(index,autoplay=true){
  pause();
  trial=result.trials[index];
  const t=trial, summary=result.submission;
  $('details').textContent=labels[t.skill]+' · '+t.force_n+' N '+t.direction+' for 0.20 s at '+(t.start_frame/50).toFixed(2)+' s · '+t.impulse_ns.toFixed(1)+' N·s';
  if(t.pre_push_max_joint_delta_rad>.02)$('details').textContent+=' · Check pre-push drift ('+t.pre_push_max_joint_delta_rad.toFixed(3)+' rad).';
  $('viewTitle').textContent=labels[t.skill]+' · '+t.direction+' · '+t.force_n+' N';
  $('pushCaption').textContent=t.force_n?'Push · '+t.force_n+' N':'No push';
  $('metrics').replaceChildren();
  function row(name,values,states){
    const tr=$('metrics').insertRow();
    tr.insertCell().textContent=name;
    values.forEach((value,i)=>{
      const cell=tr.insertCell();cell.textContent=value;
      if(states)cell.className=states[i]?'pass':'fail';
    });
  }
  const both=[t.clean,t.pushed];
  function reasons(x){
    const failed=[];
    if(x.min_height_m<=.55)failed.push('Height ≤ 0.55 m');
    if(x.peak_tilt_deg>=Math.acos(.7)*180/Math.PI)failed.push('Tilt ≥ 45.57°');
    if(!x.reached)failed.push('Pose missed');
    if(x.final_tilt_deg>=.35*180/Math.PI)failed.push('Final tilt ≥ 20.05°');
    if(x.joint_rmse_rad>=.4)failed.push('RMSE ≥ 0.40 rad');
    if(x.peak_speed_ratio>1)failed.push('Speed limit');
    if(x.effort_saturation>=.05)failed.push('Torque saturation ≥ 5%');
    return failed.join(' · ') || 'None';
  }
  if(summary.count>1)row('Trials passed',[summary.clean,summary.pushed].map(n=>n+' / '+summary.count));
  row('Trial',both.map(x=>x.passed?'Pass':'Fail'),both.map(x=>x.passed));
  if(both.some(x=>!x.passed))row('Failed checks',both.map(reasons));
  row('Within balance limits',both.map(x=>x.upright?'Yes':'Exceeded at '+x.first_balance_loss_s.toFixed(2)+' s'));
  if(t.skill!=='hold')row('Reached pose',both.map(x=>x.reached?'Yes':'No'));
  row('Joint RMSE',both.map(x=>x.joint_rmse_rad.toFixed(3)+' rad'));
  row('Peak pelvis tilt',both.map(x=>x.peak_tilt_deg.toFixed(1)+'°'));
  row('Minimum pelvis height',both.map(x=>x.min_height_m.toFixed(4)+' m'));
  row('First stable 0.5 s after release',both.map(x=>x.settle_s===null?'Unsettled':x.settle_s.toFixed(2)+' s'));
  row('Peak joint speed',both.map(x=>(x.peak_speed_ratio*100).toFixed(0)+'% of limit'));
  row('Near torque limit',both.map(x=>(x.effort_saturation*100).toFixed(2)+'%'));
  drawGraph();
  const frames=t.qpos.length-1;
  $('scrub').max=frames;
  $('range').style.left=100*t.start_frame/frames+'%';
  $('range').style.width=t.force_n?100*(t.end_frame-t.start_frame)/frames+'%':'0';
  $('play').disabled=$('scrub').disabled=false;
  showFrame(autoplay?0:t.start_frame);
  if(autoplay)play();
}
$('trial').onchange=()=>selectTrial(Number($('trial').value));
function drawGraph(){
  const n=trial.qpos.length-1,svg=$('graph');
  const top=Math.max(10,Math.ceil(Math.max(trial.clean.peak_tilt_deg,trial.pushed.peak_tilt_deg)/5)*5);
  $('maxTilt').textContent=top+'°';
  svg.replaceChildren();
  function add(tag,attrs){
    const el=document.createElementNS('http://www.w3.org/2000/svg',tag);
    for(const [k,v] of Object.entries(attrs))el.setAttribute(k,v);
    svg.append(el);
  }
  if(trial.force_n)add('rect',{x:600*trial.start_frame/n,width:600*(trial.end_frame-trial.start_frame)/n,y:0,height:78,fill:'#b592ff33'});
  for(const k of ['clean','pushed']){
    const points=trial[k].tilt_deg.map((y,i)=>600*(i+1)/n+','+(75-y*72/top)).join(' ');
    add('polyline',{points,fill:'none',stroke:k==='clean'?'#57e4c8':'#c1a5ff','stroke-width':1.7,'vector-effect':'non-scaling-stroke'});
  }
  add('line',{id:'cursor',y1:0,y2:78,stroke:'white',opacity:.8});
}
$('graph').onclick=e=>{
  const box=$('graph').getBoundingClientRect();
  pause();showFrame(Math.round((e.clientX-box.left)/box.width*(trial.qpos.length-1)));
};
function showFrame(n){
  frame=n;
  $('scrub').value=frame;
  $('clock').textContent=(n/50).toFixed(2)+' / '+((trial.qpos.length-1)/50).toFixed(2)+' s';
  const x=600*n/(trial.qpos.length-1);
  $('cursor').setAttribute('x1',x);$('cursor').setAttribute('x2',x);
  $('pulse').hidden=!trial.force_n||n<trial.start_frame||n>=trial.end_frame;
  $('pulse').textContent=trial.force_n+' N '+trial.direction;
  engine?.setPose(trial.qpos[n]);
}
function pause(){playing=false;$('play').textContent='Play';}
function play(){
  if(playing)return;
  if(frame>=trial.qpos.length-1)showFrame(0);
  playing=true;$('play').textContent='Pause';
  lastTime=performance.now();
  requestAnimationFrame(advance);
}
function advance(t){
  if(!playing)return;
  const dt=20/Number($('speed').value),inc=Math.floor((t-lastTime)/dt);
  if(inc>0){
    lastTime+=inc*dt;
    showFrame(Math.min(frame+inc,trial.qpos.length-1));
  }
  if(frame===trial.qpos.length-1)pause();
  else requestAnimationFrame(advance);
}
$('scrub').oninput=()=>{pause();showFrame(Number($('scrub').value));};
$('play').onclick=()=>playing?pause():play();
$('camera').onchange=()=>engine?.camera.set(cameras[$('camera').value]);
async function initViewer(){
  const r=await fetch('scene.mjz');
  if(!r.ok)throw Error('Arena unavailable');
  const view=await createEngine($('viewport'));
  await view.loadScene({model:await r.arrayBuffer(),viewer:{...cameras.front,originType:'WORLD',enableReflections:false,enableShadows:true}});
  view.pause();view.interaction.setMode('view');engine=view;
  if(trial)showFrame(frame);
  $('loading').hidden=true;
}
initViewer().catch(e=>{$('loading').textContent='3D preview unavailable. '+e.message;console.error(e);});
window.addEventListener('pagehide',()=>{pause();engine?.dispose();});
try{
  const runs=await historyList();
  const pending=sessionStorage.getItem('rsl-job');
  if(pending){
    disableForm(true);
    try{await monitor(pending);}finally{disableForm(false);$('progress').hidden=true;}
  }else if(location.hash||runs.length){
    await showRun(location.hash.slice(1)||runs[0].id,false);
  }
}catch(e){message(e.message,true);}
