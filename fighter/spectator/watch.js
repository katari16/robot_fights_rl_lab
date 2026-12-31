import {createEngine} from './engine/mjswan.js';

const $ = id => document.getElementById(id);
const cameras = {
  ringside: {lookat:[0,0,.68], distance:2.65, azimuth:100, elevation:-19, fovy:45},
  wide: {lookat:[0,0,.64], distance:4.15, azimuth:105, elevation:-34, fovy:45},
  overhead: {lookat:[0,0,.32], distance:3.85, azimuth:90, elevation:-84, fovy:45}
};
const label = value => value[0].toUpperCase()+value.slice(1).replaceAll('_',' ');
let engine, frames = [], result, stream, clock = 0, last = 0, hz = 50;
let active = true, playing = true, tick = -1, endTimer, match, count = 0;
const params = new URLSearchParams(location.search);
const message = text => {
  $('message').textContent = text;
  $('message').hidden = !text;
};
function play(value) {
  clearTimeout(endTimer);
  playing = value;
  $('play').textContent = value ? 'Pause' : 'Play';
}
function jump(index, autoplay) {
  clock = Math.max(0, Math.min(index, frames.length - 1));
  play(autoplay);
}
function contact(side, frame, skill) {
  const button = document.createElement('button');
  const dot = document.createElement('i');
  const marker = document.createElement('i');
  dot.className = marker.className = side ? 'blue' : 'red';
  marker.style.left = (100 * frame / +$('seek').max) + '%';
  const time = document.createElement('span');
  time.textContent = ((frame+1)/hz).toFixed(2) + ' s';
  button.append(dot, (side ? 'Blue' : 'Red') + ' · ' + label(skill), time);
  button.onclick = () => jump(frame - hz, true);
  $('events').prepend(button);
  $('markers').append(marker);
  $('count').textContent = ++count;
  $('empty').hidden = true;
}
function show(index) {
  const [pose, scores, skills] = frames[index];
  engine.setPose(pose);
  if (index < tick) {
    $('events').replaceChildren();
    $('markers').replaceChildren();
    $('count').textContent = count = 0;
    $('empty').hidden = false;
    tick = -1;
  }
  for (let i=tick+1; i<=index; i++) {
    for (const side of [0,1]) {
      if (frames[i][1][side] > (frames[i-1]?.[1][side] ?? 0)) contact(side, i, frames[i][2][side]);
    }
  }
  tick = index;
  for (const side of [0,1]) {
    $('score'+side).textContent = scores[side];
    $('move'+side).textContent = label(skills[side]);
  }
  $('clock').textContent = Math.max(0, 30-(index+1)/hz).toFixed(1);
  $('seek').value = index;
}
function render(now) {
  if (!active) return;
  const dt = last ? Math.min((now-last)/1000, .35) : 0;
  last = now;
  if (frames.length) {
    if (playing) clock = Math.min(clock + dt * hz * Number($('speed').value), frames.length - 1);
    const index = Math.floor(clock);
    if (index !== tick) show(index);
    if (result && index === frames.length - 1) {
      message(result.outcome > 0 ? 'Red wins' : result.outcome < 0 ? 'Blue wins' : 'Draw');
      if (playing) {
        play(false);
        if ($('auto').checked) endTimer = setTimeout(next, 2600);
      }
    } else {
      message(playing && index === frames.length - 1 ? 'Simulating…' : '');
    }
  }
  requestAnimationFrame(render);
}
async function load(agent, seed) {
  stream?.abort();
  stream = new AbortController();
  const {signal} = stream;
  match = {agent,seed};
  play(true);
  clock = 0;
  last = 0;
  tick = -1;
  frames = [];
  result = null;
  $('seed').value = seed;
  $('play').disabled = $('replay').disabled = $('seek').disabled = true;
  $('events').replaceChildren();
  $('markers').replaceChildren();
  $('empty').hidden = false;
  $('count').textContent = count = 0;
  $('clock').textContent = '30.0';
  $('score0').textContent = $('score1').textContent = '0';
  $('move0').textContent = $('move1').textContent = 'Ready';
  $('source').textContent = 'Simulating start ' + seed;
  $('seek').value = 0;
  $('seek').max = 1499;
  message('Starting bout…');
  const query = new URLSearchParams(match);
  history.replaceState(null, '', '?' + query);
  try {
    const response = await fetch('/match?' + query, {signal});
    if (!response.ok) throw Error('Match unavailable. Try another start.');
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = '';
    for (;;) {
      const {value, done} = await reader.read();
      if (signal.aborted) return;
      if (done) break;
      buffer += value;
      const lines = buffer.split('\n');
      buffer = lines.pop();
      for (const line of lines) {
        const part = JSON.parse(line);
        if (part.error) throw Error(part.error);
        if (part.agent) {
          hz = part.hz;
          $('source').textContent = part.agent + ' · Start ' + seed;
        } else if (part.frames) {
          frames.push(...part.frames);
          $('play').disabled = $('replay').disabled = $('seek').disabled = false;
        } else if (part.result) {
          result = part.result;
          $('seek').max = result.ticks-1;
          $('source').textContent += ' · ' + result.separation.toFixed(2) + ' m';
        }
      }
    }
    if (!result || result.ticks !== frames.length) throw Error('Interrupted bout. Press Load to retry.');
  } catch (error) {
    if (signal.aborted) return;
    play(false);
    frames = [];
    message(error.message);
  }
}
function next() {
  const seed = match.seed >= 2000000000 ? 1 : match.seed+1;
  load(match.agent, seed);
}
function toggle() {
  if (result && tick === frames.length-1) jump(0,true);
  else play(!playing);
}
async function start() {
  const [model, agents] = await Promise.all([fetch('scene.mjz'), fetch('/agents').then(r=>r.json())]);
  if (!model.ok) throw Error('Arena unavailable');
  for (const [id, name] of Object.entries(agents)) $('agent').add(new Option(name,id));
  const asked = params.get('agent') || 'timing-2300';
  if (Object.hasOwn(agents,asked)) $('agent').value = asked;
  const seed = Number(params.get('seed'));
  engine = await createEngine($('viewport'));
  await engine.loadScene({model:await model.arrayBuffer(),viewer:{...cameras.ringside,originType:'WORLD',enableReflections:false,enableShadows:true}});
  engine.pause();
  engine.interaction.setMode('view');
  $('agent').disabled = false;
  $('camera').onchange = () => engine.camera.set(cameras[$('camera').value]);
  $('agent').onchange = () => load($('agent').value,match.seed);
  $('auto').onchange = () => {
    clearTimeout(endTimer);
    if ($('auto').checked && result && tick===frames.length-1) next();
  };
  $('start').onsubmit = event => {
    event.preventDefault();
    load($('agent').value, Number($('seed').value));
  };
  $('next').onclick = next;
  $('play').onclick = toggle;
  $('replay').onclick = () => jump(0,true);
  $('seek').oninput = () => jump(+$('seek').value,false);
  window.addEventListener('keydown', event => {
    if (event.code === 'Space' && !event.repeat && event.target === document.body && frames.length) {
      event.preventDefault();
      toggle();
    }
  });
  requestAnimationFrame(render);
  load($('agent').value, Number.isInteger(seed) && seed>0 && seed<=2000000000 ? seed : 365006);
}
start().catch(e=>{message(e.message);console.error(e);});
window.addEventListener('pagehide',()=>{active=false;stream?.abort();clearTimeout(endTimer);engine?.dispose();});
