// The small HyperCut window: a low preview that follows the AI's work, where it stands now, and advice.
'use strict';
const $ = id => document.getElementById(id);
const videos = [$('va'), $('vb')];
let shown = 0, file = null, info = null, drag = null, quiet = true;

async function call(path, body) {
  const r = await fetch(path, body ? {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body), credentials: 'same-origin'} : {credentials: 'same-origin'});
  if (r.status === 401) throw new Error('Open HyperCut once in this browser to sign in');
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
  return r.json();
}
function toast(text) { const t = $('toast'); t.textContent = text; t.classList.add('on'); clearTimeout(toast.t); toast.t = setTimeout(() => t.classList.remove('on'), 2200); }
const fmt = s => (s == null ? '' : s.toFixed(2) + 's');
function active() { return videos[shown]; }

function swap(name) {
  // Load the new preview behind the old one and fade over only when it can play: no black gap.
  const next = videos[1 - shown], old = active();
  next.src = '/mini/video/' + encodeURIComponent(name);
  next.muted = quiet;
  next.oncanplay = () => {
    next.oncanplay = null;
    const t = old.currentTime || 0;
    if (next.duration && t < next.duration) next.currentTime = t;
    next.play().catch(() => {});
    next.classList.add('shown'); old.classList.remove('shown');
    setTimeout(() => { old.pause(); old.removeAttribute('src'); old.load(); }, 500);
    shown = 1 - shown;
  };
  $('empty').style.display = 'none';
}

function strip() {
  const s = $('strip'); [...s.querySelectorAll('.shot,.cut,.hint')].forEach(e => e.remove());
  if (!info || !info.length) return;
  const L = info.length, W = s.clientWidth;
  info.cuts.forEach((c, i) => {
    const d = document.createElement('div'); d.className = 'shot';
    d.style.left = (c.at / L * 100) + '%'; d.style.width = Math.max(.3, c.dur / L * 100) + '%';
    d.title = `${c.id}  ${fmt(c.at)}  ${c.into ? '← ' + c.into : 'hard cut'}`; s.appendChild(d);
    if (i === 0) return;
    const k = document.createElement('div'); k.className = 'cut'; k.style.left = (c.at / L * 100) + '%';
    k.title = `Cut at ${fmt(c.at)} (${c.into || 'hard cut'}). Drag to suggest a new place`;
    k.onpointerdown = e => { e.stopPropagation(); drag = {el: k, from: c.at, id: c.id}; k.setPointerCapture(e.pointerId); };
    k.onpointermove = e => { if (!drag || drag.el !== k) return; const r = s.getBoundingClientRect(); const x = Math.min(Math.max(0, e.clientX - r.left), r.width); k.style.left = (x / r.width * 100) + '%'; drag.to = x / r.width * L; k.classList.add('moved'); };
    k.onpointerup = async () => {
      if (!drag || drag.el !== k) return; const d0 = drag; drag = null;
      if (d0.to == null || Math.abs(d0.to - d0.from) < 1 / 30) { k.classList.remove('moved'); strip(); return; }
      await sendNote(`Move the cut into ${d0.id} from ${fmt(d0.from)} to ${fmt(d0.to)}`, d0.to);
    };
    s.appendChild(k);
  });
  (state.notes || []).filter(n => n.at != null && !n.told).forEach(n => { const h = document.createElement('div'); h.className = 'hint'; h.style.left = (n.at / L * 100) + '%'; h.title = n.text; s.appendChild(h); });
}

let state = {};
async function poll() {
  try {
    state = await call('/mini/state');
    const dot = $('dot'), st = $('state');
    dot.className = 'dot ' + (state.busy ? 'busy' : state.behind ? 'behind' : state.preview ? 'ok' : '');
    const d = state.drawing;
    st.textContent = !state.on ? 'Off' : state.busy ? (d && d.total ? `Drawing ${Math.round(d.done / d.total * 100)}%` : 'Drawing…') : state.behind ? 'Newer edit waiting' : state.preview ? `Up to date · ${state.preview.short || state.preview.height}p` : 'Waiting for a step';
    $('power').textContent = state.on ? 'On' : 'Off'; $('power').classList.toggle('off', !state.on);
    if (document.activeElement !== $('height')) $('height').value = String(state.height);
    if (document.activeElement !== $('every')) $('every').value = String(state.every);
    $('step').textContent = state.step || 'waiting';
    $('steps').innerHTML = ''; [...(state.steps || [])].reverse().forEach(s => { const li = document.createElement('li'); li.textContent = s.text; $('steps').appendChild(li); });
    const adv = $('advice'); adv.innerHTML = '';
    (state.advice || []).forEach(a => { const li = document.createElement('li'); li.textContent = (a.at != null ? fmt(a.at) + ' · ' : '') + a.text; if (a.at != null) { li.dataset.at = a.at; li.onclick = () => seek(a.at); } adv.appendChild(li); });
    if (!(state.advice || []).length && state.cuts && state.cuts.length) { const li = document.createElement('li'); li.className = 'good'; li.textContent = 'No problems measured in this version.'; adv.appendChild(li); }
    if (state.preview) {
      const r = state.preview.width / state.preview.height; $('screen').style.aspectRatio = `${state.preview.width}/${state.preview.height}`;
      if (state.preview.file !== file) { file = state.preview.file; swap(file); }
    }
    info = {length: state.length, cuts: state.cuts || []};
    if (!drag) strip();
  } catch (e) { $('state').textContent = e.message; $('dot').className = 'dot'; }
}

function seek(t) { const v = active(); if (v.duration) { v.currentTime = Math.min(t, v.duration - 0.05); v.play().catch(() => {}); } }
function tick() {
  const v = active(); const L = info && info.length;
  if (L && v.duration) $('head').style.left = (v.currentTime / L * 100) + '%';
  requestAnimationFrame(tick);
}
async function sendNote(text, at) {
  try { await call('/mini/note', {text, at}); toast('Sent. The AI reads it at its next step'); poll(); }
  catch (e) { toast(e.message); }
}

$('strip').onclick = e => { if (!info || !info.length) return; const r = $('strip').getBoundingClientRect(); seek((e.clientX - r.left) / r.width * info.length); };
$('noteform').onsubmit = e => { e.preventDefault(); const t = $('note').value.trim(); if (!t) return; const v = active(); sendNote(t, $('attime').checked && v.duration ? v.currentTime : null); $('note').value = ''; };
$('height').onchange = () => call('/mini/settings', {height: Number($('height').value)}).then(() => call('/mini/now', {})).then(poll).catch(e => toast(e.message));
$('every').onchange = () => { const v = $('every').value; call('/mini/settings', {every: v === 'step' ? 'step' : Number(v)}).then(poll).catch(e => toast(e.message)); };
$('power').onclick = () => call('/mini/settings', {on: !state.on}).then(poll).catch(e => toast(e.message));
$('now').onclick = () => call('/mini/now', {}).then(r => { toast(r.started ? 'Drawing a new preview' : 'A preview is being drawn already'); poll(); }).catch(e => toast(e.message));
$('sound').onclick = () => { quiet = !quiet; videos.forEach(v => v.muted = quiet); $('sound').textContent = quiet ? '🔇' : '🔊'; };
window.addEventListener('resize', () => strip());
poll(); setInterval(poll, 2000); requestAnimationFrame(tick);
