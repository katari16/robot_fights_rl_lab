// Browser-side input works through an SSH localhost tunnel; the pad is local
// to the browser, not the GPU machine. No hardware control is exposed.
export function startInput(command, state) {
  const $ = id => document.getElementById(id);
  let previous = [], pad = null, heartbeatBusy = false, starting = false;
  function sample() {
    const pads = Array.from(navigator.getGamepads?.() || []);
    pad = pads.find(p => p && p.mapping === 'standard') || null;
    $('pad-state').textContent = pad ? `Connected: ${pad.id}` : 'No standard gamepad connected.';
    const skills = ['left_punch', 'right_punch', 'right_kick', 'guard', 'step_forward', 'guard_livestream'];
    if (pad) skills.forEach((skill, i) => {
      if (!skill || !state()?.skills?.includes(skill)) return;
      const down = pad.buttons[i]?.pressed;
      if (down && !previous[i] && document.hasFocus() && !document.hidden)
        command({type:'skill', player:0, skill, source:'human_gamepad', input:input()});
    });
    previous = pad ? pad.buttons.map(b => b.pressed) : [];
    requestAnimationFrame(sample);
  }
  function input() {
    return {client_ms:performance.now(), axes:pad ? [...pad.axes] : [],
      buttons:pad ? pad.buttons.map(b => b.value) : [], device:pad?.id || 'keyboard'};
  }
  window.addEventListener('keydown', e => {
    if (e.repeat || ['INPUT','SELECT','TEXTAREA'].includes(e.target.tagName)) return;
    const skill = {a:'left_punch',s:'right_punch',d:'right_kick',g:'guard',h:'guard_livestream',w:'step_forward'}[e.key.toLowerCase()];
    if (skill && state()?.skills?.includes(skill)) {
      e.preventDefault();
      command({type:'skill',player:0,skill,source:'human_keyboard',input:{key:e.key,client_ms:performance.now()}});
    }
  });
  $('record-start').onclick = async () => {
    const source = $('record-source').value;
    if (source === 'human_gamepad' && !pad) {
      $('message').textContent = 'Connect a standard gamepad and press a button first.';
      return;
    }
    starting = true;
    try { await command({type:'record_start',source,separation:Number($('distance').value),seed:0}); }
    finally { setTimeout(() => { starting = false; }, 2500); }
  };
  $('record-stop').onclick = () => command({type:'record_stop'});
  setInterval(async () => {
    if ((!state()?.recording && !starting) || heartbeatBusy) return;
    const connected = !document.hidden && document.hasFocus() &&
      ((state()?.recording_source || $('record-source').value) !== 'human_gamepad' || !!pad);
    heartbeatBusy = true;
    try { await fetch('/command', {method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({type:'heartbeat',connected,input:input()})}); }
    catch { $('message').textContent = 'Connection lost; the server will pause the recording.'; }
    finally { heartbeatBusy = false; }
  }, 200);
  function disconnect() {
    if (state()?.recording) navigator.sendBeacon('/command',
      new Blob([JSON.stringify({type:'heartbeat',connected:false})], {type:'application/json'}));
  }
  window.addEventListener('pagehide', disconnect);
  window.addEventListener('blur', disconnect);
  document.addEventListener('visibilitychange', () => { if (document.hidden) disconnect(); });
  window.addEventListener('gamepaddisconnected', () => {
    if (state()?.recording_source === 'human_gamepad') disconnect();
  });
  sample();
}
