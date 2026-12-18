'use strict';

// A bundled, hand-authored starting file. No generation request on first visit.
const SAMPLE = `<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="768" viewBox="0 0 1024 768">
  <defs>
    <linearGradient id="sky" x2="0" y2="1">
      <stop stop-color="#f7d297"/>
      <stop offset="1" stop-color="#fff1cd"/>
    </linearGradient>
    <linearGradient id="sea" x2="0" y2="1">
      <stop stop-color="#50b8ad"/>
      <stop offset="1" stop-color="#0c605f"/>
    </linearGradient>
  </defs>
  <g id="horizon">
    <rect width="1024" height="768" fill="url(#sky)"/>
    <circle cx="293" cy="268" r="134" fill="#ff7337"/>
    <path fill="#fff0cb" d="M0 270v-47q31-27 75-8 18-37 74-13 48-71 111-13 53-7 77 25H185q-19 19-34 19H56Z"/>
    <path fill="#fff0cb" d="M1024 192H864q-21-12-43-12h-81q30-43 79-32 42-55 109-20 36-81 96-62zM276 316h122q46-38 97-11 53-32 129 11h-98l21 10H359z"/>
    <path fill="#e09a63" d="M0 340q58 7 111 47l55 9 43 27 35-5 34 14 56-2 44 18H0z"/>
    <path fill="#205f5f" d="m0 386 32-3 42 16 11 21 77 9 32 20H0z"/>
    <path fill="#144447" d="M0 411l50 11 7 9 38 8 17 10H0z"/>
    <path fill="#19393e" d="M423 143q33-7 48 14 13-28 54-27-39 8-51 42-15-24-51-29zm106 72q22-6 36 7 4-17 32-23-22 12-28 34-19-16-40-18zm-73 43q16-6 28 3 17-18 36-13-27 6-34 22-10-10-30-12z"/>
  </g>
  <g id="water">
    <path fill="url(#sea)" d="M0 445h1024v323H0z"/>
    <path fill="#ffcf87" d="M136 445h343l-108 8 46 7H204l54-9zm110 31 69-6 87 6zm-69 22 90-7h63l34 6zm53 16h65l106 8H280z"/>
    <path fill="#8dd3bc" d="m0 481 200 9-98 3 27 11-129-5zm45 52 103-13 148 13zm267 39 221-27-55 20zM31 615l86-28 141 22-40 12z"/>
    <path fill="#095357" d="M0 527q99 17 180 64L0 561zm0 93 145 30 88 5 172 58-42 55H0zm215-76 79-22 70 4z"/>
    <path fill="none" stroke="#fff1cf" stroke-width="5" stroke-linecap="round" d="M24 463h90m315 8h66M98 483h49m217 16h60M41 570l195 25m20 4 34 5M78 680l78 24m-43-15 44 10"/>
  </g>
  <g id="bluff">
    <path fill="#1a5150" d="M1024 296q-84 14-143 72-108-17-169 30l-123 9-91 65-54 23 191-4 22 15h367z"/>
    <path fill="#ec8a4a" d="M1024 365 904 399l-243-8-41 39-53 9-11 45-40 26-20 47-97 31-60 64 72 44 613-47z"/>
    <path fill="#9e4b39" d="m756 414-51 22-47 101-95 24-46 43-96 11-82 37 104 85 485-167-59-117-70-18-47 70-56 28zM588 479l32-43-23 70-44 36z"/>
    <path fill="#193d41" d="m415 614 108-32 87-17 29-43 29-37 56-31-29 57-8 58 38-20 78-114 221-63v396H362l41-64-94-48z"/>
    <path fill="#fff1cf" d="m264 686 80 22-96-56 37-20 61-38 76-16-56 26 99-12-103 45-21 34 68 39z"/>
    <path fill="#10383a" d="m267 629 71-35 66 9-14 26zm-84 3 31-21 33 4 15 17zm182-76 26-16 49 5 43 13z"/>
  </g>
  <g id="lighthouse">
    <path fill="#15383d" d="M706 128v-35h7v35zm-42 38 45-48 47 48z"/>
    <path fill="#e9562d" d="m675 158 34-40 11 40z"/>
    <path fill="#15383d" d="M671 165h78v52h-78z"/>
    <path fill="#ffca4c" d="M679 171h16v29h-16zm23 0h17v29h-17z"/>
    <path fill="none" stroke="#15383d" stroke-width="5" d="M651 210h119v24H651zm11 0v24m16-24v24m16-24v24m16-24v24m16-24v24m16-24v24m16-24v24"/>
    <path fill="#15383d" d="M645 232h130l-27 25h-76z"/>
    <path fill="#fff2cd" d="M677 253h66l23 155H655z"/>
    <path fill="#e5532c" d="M677 253h66l5 34h-76zm-11 74h88l6 41h-100z"/>
    <path fill="#203e41" opacity=".34" d="M717 253h26l23 155h-54z"/>
    <path fill="#12343c" d="M693 299h10v16h-10zm-3 53h13v17h-13zm-3 57v-21q8-14 16 0v21z"/>
    <path fill="#fff0c6" d="M790 349h126v58H790z"/>
    <path fill="#bc4933" d="m765 356 42-44h88l35 44z"/>
    <path fill="#fff0c6" d="m870 356 25-30 28 30v51h-53z"/>
    <path fill="#ef582a" d="m765 356 42-44h88l-31 44z"/>
    <path fill="#173d42" d="M799 368h18v19h-18zm38 0h16v19h-16zm49-6h14v18h-14z"/>
    <path fill="#104340" d="M579 443q1-58 58-53 33-20 53 13 44-11 81 3 51-50 118-9 39-35 135-57v110l-193 57-23-41-45-42-102-14z"/>
    <path fill="#699344" d="M613 428q40-57 67-24l79 10-64 10zm128-9q57-44 118-17l68-13 97-54-52 72-73 9-48 13z"/>
  </g>
  <g id="foreground">
    <path fill="#1b5f54" d="M1024 478q-133 4-192 79-90-26-136 40-81-4-116 43 66 38 176 24l47 104h221z"/>
    <path fill="#0c3036" d="M1024 435Q709 664 545 616L393 740l-63 28h694z"/>
    <path fill="#569253" d="M896 690q-34-99-7-172 63 66 7 172zm14-38q21-106 82-120-16 70-82 120zm-9 20q51-67 123-65v35q-65 36-123 30zm-37 12q-77-58-72-141 56 33 72 141zm-79 84q-73-100-159-85 53 51 159 85z"/>
    <path fill="#f17034" d="M840 768q-86-85-131-97 29-44 131 97zm16 0q-45-73-22-128 30 49 22 128zm28 0q7-70 89-80-62 31-89 80z"/>
    <path fill="#14393b" d="M0 595q111 21 162 166 38-81 97-88-6 59-47 95H0z"/>
    <path fill="#55915d" d="M0 657q82 30 119 111H90Q50 720 0 710zm158 111q19-104 59-123l-41 123z"/>
  </g>
</svg>`;
const sampleURL = URL.createObjectURL(new Blob([SAMPLE], {type:'image/svg+xml'}));

const $ = id => document.getElementById(id);
const tabs = document.querySelectorAll('[data-tab]');
const actions = {
  svg: ['Create a vector', 'Generate SVG', 'svg/generations', 'qwen4-35b-a3b', 'Qwen4'],
  trace: ['Trace an image', 'Vectorize image', 'svg/vectorize', 'vtracer', 'VTracer'],
  video: ['Create a video', 'Generate video', 'videos/generations', 'wan2.1-1.3b', 'Wan 2.1'],
  edit: ['Edit a vector', 'Edit SVG', 'svg/edits', 'qwen4-35b-a3b', 'Qwen4'],
  preview: ['SVG preview', '', 'svg/preview']
};
const presets = {
  svg: [['4:3',1024,768], ['1:1',512,512], ['3:4',768,1024], ['16:9',1280,720], ['9:16',720,1280]],
  video: [['5:3',320,192], ['16:10',512,320], ['10:16',320,512], ['1:1',384,384], ['16:9',512,288], ['9:16',288,512]]
};
const examples = {
  svg: 'A red and ivory lighthouse on a rocky coast. A round orange sun hangs over teal waves, with gulls in the sky. Use bold, layered shapes like a vintage travel poster.',
  trace: 'Change the darkest shapes to deep teal. Preserve the layout and simplify small details.',
  edit: 'Change the orange details to deep red, keeping the geometry and other colors intact.',
  video: 'Live action sports footage, one continuous shot. A small racing sailboat with a single bright orange triangular sail speeds from left to right across a turquoise alpine lake. Side view from a fixed camera on the shore. The boat starts at the left edge, races past the center of the frame and reaches the right side. Its dark hull bounces over short choppy waves. White spray bursts from the bow and a long foamy wake streams behind it to the left. The taut orange sail flutters in the wind. Pine forests and rugged snowcapped peaks stay fixed in the distance. Warm evening sunlight glitters on moving water. Natural colors, crisp photographic detail.'
};
const palettes = {
  auto: [], coast: ['#10383a','#177271','#71c5ac','#fff0cb','#ffbe54','#e5532c'],
  citrus: ['#1d4c37','#73964b','#c4d763','#fff1cf','#fdb510','#fe720b'],
  bloom: ['#2d2444','#564b83','#b9afe4','#fed2da','#d15e7b','#872648'],
  ink: ['#111111','#404040','#696969','#999999','#cccccc','#ffffff']
};

const sessionKey = 'local-studio-jobs-v1';
const states = {
  svg: {source: SAMPLE, draft: SAMPLE, src: sampleURL},
  trace: {}, video: {}
};
const fields = ['prompt','width','height','style','palette','colors','model','profile'];
const anionex = 'anionex-q8-ssd';
let hasAnionex = false;
function addAnionex() {
  if (hasAnionex && operation()==='trace' && !$('model').querySelector('option[value="'+anionex+'"]'))
    $('model').add(new Option('Anionex Q8 · SSD',anionex));
}
const current = () => states[mode];
const operation = () => editing ? 'edit' : mode;
let mode = 'svg', editing = false, sourceView = false, busy = false;
let submitted = '', uploadVersion = 0, reference = null, scale = 0, jobs = [];
const pressed = (el, active) => el.setAttribute('aria-pressed', String(active));
const show = (id, visible) => { $(id).hidden = !visible; };
const message = text => { $('error').textContent = text || ''; show('error', !!text); };
const seconds = n => n < 60 ? n.toFixed(1)+' s' : Math.floor(n/60)+'m '+Math.floor(n%60)+'s';
const dirty = () => current().draft !== current().source;
const isSmall = () => matchMedia('(max-width: 800px)').matches;
const idOK = id => typeof id === 'string' && /^[A-Za-z0-9_-]+$/.test(id);

function setOnline(ok) {
  $('serverState').textContent = ok ? 'On this Mac' : 'Disconnected';
  $('serverState').className = ok ? 'online' : 'offline';
}

async function api(path, body) {
  const options = {cache:'no-store', redirect:'error'};
  if (body !== undefined) {
    Object.assign(options, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
  }
  let response;
  try {
    response = await fetch('/v1/'+path, options);
    setOnline(true);
  } catch {
    setOnline(false);
    throw new Error('Cannot reach the local API. Check the server terminal and open Jobs to check any submitted request.');
  }
  const data = await response.json().catch(() => null);
  if (!response.ok || !data) {
    throw new Error(data?.error?.message || data?.error || 'The local API returned HTTP '+response.status);
  }
  return data;
}

// Only server-issued artifacts on our own jobs route can become download or preview URLs.
function resultURL(link) {
  const url = new URL(link, location.origin);
  if (url.origin !== location.origin || !url.pathname.startsWith('/v1/jobs/') || url.username || url.password) {
    throw new Error('Invalid local result URL.');
  }
  return url.href;
}

function palette() {
  const selection = $('palette').value;
  const custom = selection === 'custom';
  const hex = custom ? $('colors').value.trim().split(/[\s,]+/).filter(Boolean) : [...palettes[selection]];
  show('colors', custom);
  const valid = hex.every(color => /^#[a-f0-9]{6}$/i.test(color));
  $('colors').setCustomValidity(valid && hex.length ? '' : 'Enter colors in the form #RRGGBB, separated by commas.');
  $('swatches').replaceChildren();
  show('swatches', valid && hex.length);
  if (!valid) return [];
  hex.forEach((color, i) => {
    const picker = document.createElement('input');
    picker.type = 'color';
    picker.title = picker.value = color;
    picker.setAttribute('aria-label', 'Change color '+(i+1));
    picker.addEventListener('input', () => {
      hex[i] = picker.title = picker.value;
      $('palette').value = 'custom';
      $('colors').value = hex.join(', ');
      $('colors').disabled = false;
      $('colors').setCustomValidity('');
      show('colors', true);
    });
    $('swatches').append(picker);
  });
  return hex;
}

function syncVisibility() {
  const op = operation();
  const neural = op==='trace' && $('model').value===anionex;
  show('promptField', !neural);
  show('anionexInfo', neural);
  show('upload', op==='trace');
  show('editing', editing);
  show('dimensions', op==='svg' || op==='video');
  show('styleField', op==='svg');
  show('paletteField', op==='svg' || (op==='trace' && !neural && !$('mono').checked));
  show('clearField', op==='svg');
  show('traceOptions', op==='trace' && !neural);
  show('motion', op==='video');
  // Hidden required fields must never prevent a different mode's submission.
  for (const el of $('inputs').querySelectorAll('input,textarea,select')) el.disabled = !!el.closest('[hidden]');
}

function aspect() {
  const ratio = $('width').valueAsNumber / $('height').valueAsNumber;
  const match = presets[mode]?.find(([_,w,h]) => w/h === ratio);
  $('aspect').value = match?.[0] || 'custom';
}

function dimensions(width, height) {
  const step = mode==='video' ? 16 : 1;
  for (const [id, value] of [['width',width],['height',height]]) {
    $(id).min = step;
    $(id).step = step;
    $(id).value = value;
  }
  aspect();
}

function duration() {
  const frames = $('frames').valueAsNumber;
  const fps = $('fps').valueAsNumber;
  $('fps').setCustomValidity(fps>0 ? '' : 'Use a positive frame rate.');
  $('sampleShift').setCustomValidity($('sampleShift').valueAsNumber>0 ? '' : 'Use a positive sampling shift.');
  const timing = fps>0 && frames>0 ? seconds(frames/fps)+' · ' : '';
  $('duration').textContent = timing+'Use 4n + 1 frames, e.g. 17 or 33.';
}

function configure(reset=false) {
  const op = operation();
  const [title, action, , model, name] = actions[op];
  $('studio').dataset.mode = mode;
  for (const tab of tabs) pressed(tab, tab.dataset.tab === mode);
  $('title').textContent = title;
  $('actionLabel').textContent = action;
  $('model').replaceChildren(new Option('Auto · '+name, 'auto'), new Option(name, model));
  addAnionex();
  if (op==='svg') $('model').add(new Option('Nexora Vector 4-bit (experimental)', 'nexora-vector-4bit'));
  $('promptLabel').textContent = op==='trace' ? 'Edit instructions (optional)' : editing ? 'Edit instructions' : 'Prompt';
  $('example').textContent = op==='video' ? 'Load sailboat preset' : 'Use example';
  $('prompt').required = op!=='trace';
  $('prompt').placeholder = op==='trace' ? 'Describe changes for Qwen4, or leave blank for a direct trace.' : examples[op];
  $('prompt').rows = op==='trace' ? 3 : 5;
  $('prompt').setCustomValidity('');
  $('aspect').replaceChildren(...(presets[mode] || []).map(([s]) => new Option(s,s)), new Option('Custom','custom'));
  $('prompt').value = '';
  $('palette').value = 'auto';
  $('colors').value = '';
  if (mode==='svg') {
    $('style').value = '';
    $('palette').value = 'coast';
    dimensions(1024,768);
    if (reset) $('transparent').checked = false;
  } else if (mode==='video') {
    dimensions(320,192);
    if (reset) {
      for (const id of ['negative','seed','guidance','sampleShift','fps','steps','frames']) $(id).value = $(id).defaultValue;
      $('exportFrames').checked = $('tile').checked = false;
      $('projections').checked = true;
    }
  } else if (reset) {
    $('mono').checked = $('removeBg').checked = $('simplify').checked = false;
    forgetReference();
  }
  if (reset) $('profile').value = 'automatic';
  if (editing) {
    $('prompt').value = current().editPrompt || '';
  } else if (!reset && current().settings) {
    for (const id of fields) $(id).value = current().settings[id];
  }
  palette();
  duration();
  aspect();
  $('model').title = $('model').selectedOptions[0].text;
  syncVisibility();
}

function leaveMode() {
  if (editing) current().editPrompt = $('prompt').value;
  else current().settings = Object.fromEntries(fields.map(id => [id, $(id).value]));
}

function changeMode(next, edit=false) {
  if (busy) return;
  leaveMode();
  mode = next;
  editing = edit;
  sourceView = dirty();
  message('');
  configure();
  display();
  if (editing) $('prompt').focus();
}

function setView(code) {
  sourceView = code;
  const hasVector = !!current().source;
  const movie = mode==='video';
  const changed = dirty();
  show('panes', !code);
  show('codeBox', code);
  show('views', !movie);
  show('viewVideo', movie);
  show('controls', !code && !movie && (hasVector || reference));
  show('compare', !code && mode==='trace' && hasVector && reference);
  show('edit', !editing && !code && hasVector && !changed);
  show('validate', hasVector && (code || changed));
  $('viewCode').disabled = !hasVector;
  pressed($('viewCode'),code);
  pressed($('viewArt'),!code);
  if (hasVector) {
    $('sourceLabel').textContent = changed ? 'Unapplied changes · preview still shows the previous version' : 'SVG source';
  }
  for (const [key,id] of Object.entries({mp4:'downloadVideo', frames:'downloadFrames', svg:'downloadSvg', png:'downloadPng'})) {
    const link = current().files?.[key];
    show(id, !!link && !changed && !code);
    if (link) $(id).href = link;
    else $(id).removeAttribute('href');
  }
}

function zoom(next=0) {
  scale = next;
  $('panes').classList.toggle('scaled', !!scale);
  for (const image of [$('art'), $('original')]) {
    if (scale && image.naturalWidth) image.width = Math.round(image.naturalWidth * scale);
    else image.removeAttribute('width');
  }
  $('zoom').textContent = scale ? Math.round(scale*100)+'%' : 'Fit';
}

function display() {
  const s = current();
  const hasVector = !!s.source, isVideo = !!s.files?.mp4;
  const hasRef = mode==='trace' && !!reference;
  $('movie').pause();
  if (isVideo && $('movie').src !== s.files.mp4) $('movie').src = s.files.mp4;
  show('player', isVideo);
  show('artboard', hasVector);
  show('reference', hasRef);
  pressed($('compare'),hasRef);
  show('empty', !hasVector && !isVideo && !hasRef);
  $('emptyTitle').textContent = mode==='video' ? 'Your clip will appear here' : 'Start with an image';
  $('emptyMessage').textContent = mode==='video' ? 'Describe a scene and choose your clip settings.' : 'Drop a reference onto this workspace or choose a file.';
  if (hasVector) {
    $('art').src = s.src;
    $('source').value = s.draft;
    $('artName').textContent = s.job ? 'SVG · '+s.job.id.slice(0,8) : 'Example · Coastal light';
    $('art').alt = s.job ? 'Validated SVG result' : 'Example of a layered coastal illustration with a lighthouse';
  }
  if (isVideo) $('movieName').textContent = 'MP4 · '+s.job.id.slice(0,8);
  show('inspect', !!s.job);
  $('caption').textContent = s.job ?
    [actions[s.action][0], s.job.status, Number.isFinite(s.job.elapsed_s) ? seconds(s.job.elapsed_s) : ''].filter(Boolean).join(' · ') :
    hasVector ? 'Bundled example · 1024 × 768 px · Apply in Source to export' :
    mode==='trace' ? 'Compare the trace with its source image.' : 'MP4 · Local generation';
  zoom();
  setView(sourceView && hasVector);
}

function forgetReference() {
  ++uploadVersion;
  if (reference) URL.revokeObjectURL(reference.url);
  reference = null;
  $('file').value = '';
  $('original').removeAttribute('src');
  $('filename').textContent = 'Drop an image or browse';
  if (current().job) {
    if (current().src) URL.revokeObjectURL(current().src);
    delete current().job; delete current().src; delete current().files;
    delete current().draft; delete current().source;
  }
}

async function loadReference(file) {
  if (!file || busy || mode!=='trace' || editing) return;
  if (dirty() && !confirm('Discard unapplied source changes and switch reference?')) return;
  const version = ++uploadVersion;
  const header = new Uint8Array(await file.slice(0,12).arrayBuffer());
  const has = (offset, ...bytes) => bytes.every((b,i) => header[offset+i]===b);
  const mime = has(0,137,80,78,71,13,10,26,10) ? 'image/png' :
    has(0,255,216,255) ? 'image/jpeg' :
    has(0,82,73,70,70) && has(8,87,69,66,80) ? 'image/webp' :
    has(0,66,77) ? 'image/bmp' : '';
  if (version !== uploadVersion || busy || mode!=='trace' || editing) return;
  if (!mime) return message('Choose a PNG, JPEG, WebP or BMP file.');
  const blob = file.slice(0,file.size,mime);
  const url = URL.createObjectURL(blob);
  const image = new Image();
  image.src = url;
  try { await image.decode(); } catch {
    URL.revokeObjectURL(url);
    return message('Could not decode the reference image.');
  }
  if (version !== uploadVersion || busy || mode!=='trace' || editing) return URL.revokeObjectURL(url);
  forgetReference();
  reference = {url, blob};
  $('original').src = url;
  $('refName').textContent = 'Reference · '+image.naturalWidth+' × '+image.naturalHeight;
  $('filename').textContent = file.name;
  message('');
  display();
}

function dataURL(blob) {
  return new Promise((resolve,reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(new Error('Could not read the selected file.'));
    reader.readAsDataURL(blob);
  });
}

function params(kind) {
  const value = id => $(id).valueAsNumber;
  const profile = $('profile').value;
  const prompt = $('prompt').value.trim();
  const model = $('model').value;
  const shape = {width:value('width'), height:value('height')};
  if (kind==='preview') return {profile, model:'auto', svg:$('source').value};
  if (kind==='edit') return {profile, model, svg:current().source, prompt};
  if (kind==='video') {
    return {profile, model, prompt, ...shape, negative_prompt:$('negative').value.trim(),
      steps:value('steps'), frames:value('frames'), fps:value('fps'), seed:value('seed'),
      guidance:value('guidance'), sample_shift:value('sampleShift'),
      export_frames:$('exportFrames').checked, vae_tile:$('tile').checked,
      stream_projections:$('projections').checked};
  }
  const colors = $('paletteField').hidden ? [] : palette();
  if (kind==='trace') {
    if (model===anionex) return {profile, model};
    return {profile, model, prompt, palette:colors, remove_background:$('removeBg').checked,
      simplify:$('simplify').checked, monochrome:$('mono').checked};
  }
  return {profile, model, prompt, ...shape, palette:colors,
    transparent:$('transparent').checked, style:$('style').value};
}

function progress(job) {
  const known = Number.isFinite(job.progress);
  const ratio = Math.max(0,Math.min(1,job.progress||0));
  $('stage').textContent = job.message || job.status;
  $('percent').textContent = known ? Math.floor(100*ratio)+'%' : '';
  if (known) $('progress').value = ratio;
  else $('progress').removeAttribute('value');
  const timing = [];
  if (Number.isFinite(job.elapsed_s)) timing.push(seconds(job.elapsed_s)+' elapsed');
  if (Number.isFinite(job.eta_s)) timing.push('~'+seconds(job.eta_s)+' left');
  $('timing').textContent = timing.join(' · ');
}

function pending(on) {
  busy = on;
  for (const button of [...tabs,$('inputs'),$('edit'),$('validate'),$('source')]) button.disabled = on;
  show('progressArea',on);
  show('cancel',on);
  show('generate',!on);
  $('cancel').disabled = true;
  $('cancelLabel').textContent = 'Cancel job';
  if (on) {
    message('');
    progress({status:'Connecting to the local worker…'});
  }
  if ($('jobs').open) renderJobs();
}

function remember(job,kind) {
  const found = jobs.find(entry => entry.id===job.id);
  if (found) found.job=job;
  else jobs.unshift({mode,kind,id:job.id,job});
  try {
    sessionStorage.setItem(sessionKey,JSON.stringify(jobs.map(({mode,kind,id}) => ({mode,kind,id}))));
  } catch { /* Storage may be disabled. Current jobs stay in this tab. */ }
  if ($('jobs').open && (!found || ['completed','failed','cancelled'].includes(job.status))) renderJobs();
}

async function showResult(job,kind) {
  const files = {};
  for (const [key,url] of Object.entries(job.files || {})) {
    if (url && ['svg','mp4','png','frames'].includes(key)) files[key]=resultURL(url);
  }
  const state = current();
  if (kind==='video') {
    if (!files.mp4) throw new Error('The video result is missing.');
  } else {
    if (!files.svg) throw new Error('The validated SVG is missing.');
    const response = await fetch(files.svg,{cache:'no-store',redirect:'error'});
    if (!response.ok || !response.headers.get('content-type')?.startsWith('image/svg+xml')) {
      throw new Error('Unable to retrieve the validated SVG.');
    }
    const source = await response.text();
    // Never put source or model text into the document as HTML.
    if (state.src && state.src!==sampleURL) URL.revokeObjectURL(state.src);
    state.source = state.draft = source;
    state.src = URL.createObjectURL(new Blob([source],{type:'image/svg+xml'}));
  }
  Object.assign(state,{files,job,action:kind});
  sourceView = false;
  if (editing) changeAfterEdit();
  display();
  if (isSmall()) $('workspace').scrollIntoView({block:'start'});
}

function changeAfterEdit() {
  editing = false;
  current().editPrompt = '';
  configure();
}

async function follow(job,kind) {
  if (!idOK(job.id)) throw new Error('Invalid job ID.');
  submitted = job.id;
  while (true) {
    if (job.id!==submitted) throw new Error('Job ID changed. Open Jobs to check the result.');
    remember(job,kind);
    progress(job);
    if (job.status==='completed') {
      $('cancel').disabled = true;
      return showResult(job,kind);
    }
    if (job.status==='cancelled') {
      $('caption').textContent='Job cancelled. No new output.';
      return;
    }
    if (job.status==='failed') throw new Error(job.error?.message || job.error || job.message || 'Generation failed.');
    if (!['queued','running'].includes(job.status)) throw new Error('Unknown job state. Check Jobs.');
    $('cancel').disabled = cancelling;
    await new Promise(resolve => setTimeout(resolve, 800));
    job = await api('jobs/'+submitted);
  }
}

let cancelling = false;
async function cancel() {
  if (!submitted || !busy || cancelling) return;
  const id = submitted;
  cancelling = true;
  $('cancel').disabled = true;
  $('cancelLabel').textContent = 'Cancelling…';
  try {
    await api('jobs/'+id+'/cancel',{});
  } catch (e) {
    if (id===submitted) {
      cancelling = false;
      $('cancel').disabled = false;
      $('cancelLabel').textContent = 'Cancel job';
      message(e.message);
    }
  }
}

async function run(kind,existing) {
  if (busy) return;
  if (!existing && kind!=='preview' && dirty() && !confirm('Discard unapplied source changes when the new result arrives?')) return;
  if (!existing && kind==='trace' && !reference) {
    $('file').focus();
    return message('Select an image to trace.');
  }
  if (!existing && kind==='video' && !Number.isSafeInteger($('seed').valueAsNumber)) {
    return message('Enter a seed up to 9,007,199,254,740,991 for exact browser precision. The API also accepts larger 64-bit seeds.');
  }
  pending(true);
  try {
    if (existing) await follow(await api('jobs/'+existing),kind);
    else {
      const body = params(kind);
      if (kind==='trace') body.image = await dataURL(reference.blob);
      await follow(await api(actions[kind][2], body),kind);
    }
  } catch (e) {
    message(e.message);
    if (isSmall()) $('error').scrollIntoView({block:'center'});
  } finally {
    submitted = '';
    cancelling = false;
    pending(false);
    syncVisibility();
    setView(sourceView);
  }
}

function renderJobs(only=null) {
  const list = $('jobList');
  list.replaceChildren();
  $('jobsTitle').textContent = only ? 'Job details' : 'Session jobs';
  if (!jobs.length) list.textContent = 'No jobs yet.';
  for (const {mode:target,kind,id,job} of jobs) {
    if (only && id!==only) continue;
    const item = document.createElement('article');
    const row = document.createElement('div');
    row.className = 'row';
    const label = document.createElement('span');
    label.textContent = actions[kind][0]+' · '+id.slice(0,8)+(job ? ' · '+job.status : '');
    row.append(label);
    if (!busy && (!job || !['failed','cancelled'].includes(job.status))) {
      const open = document.createElement('button');
      open.className='secondary';
      open.textContent = job?.id===current().job?.id ? 'View' : 'Open';
      open.addEventListener('click', () => {
        $('jobs').close();
        if (current().job?.id===id) {
          $('workspace').scrollIntoView({block:'nearest'});
          return;
        }
        if (states[target].draft!==states[target].source && !confirm('Discard unapplied source changes and open this job?')) return;
        changeMode(target);
        if (mode==='trace' && reference) forgetReference();
        display();
        run(kind,id);
      });
      row.append(open);
    }
    item.append(row);
    if (job) {
      const details = document.createElement('details');
      details.open = !!only;
      const summary = document.createElement('summary');
      summary.textContent='Generation details';
      const pre = document.createElement('pre');
      pre.textContent = JSON.stringify({id, status:job.status, elapsed_s:job.elapsed_s,
        message:job.message, error:job.error, metadata:job.metadata},null,2);
      details.append(summary,pre);
      item.append(details);
    }
    list.append(item);
  }
}

for (const tab of tabs) tab.addEventListener('click', () => {
  if (tab.dataset.tab!==mode || editing) changeMode(tab.dataset.tab);
});
$('example').onclick = () => {
  if (mode==='video') {
    // Replay the local M1 Pro motion test without changing the selected memory budget.
    dimensions(512,320);
    const controls = {frames:33, steps:20, fps:16, seed:42, guidance:5, sampleShift:5, negative:''};
    for (const [id,value] of Object.entries(controls)) $(id).value=value;
    $('tile').checked = $('projections').checked = $('exportFrames').checked = true;
    duration();
  }
  $('prompt').value=examples[operation()];
  $('prompt').setCustomValidity('');
  $('prompt').focus();
  if (mode==='video') {
    $('prompt').setSelectionRange(0,0);
    $('prompt').scrollTop=0;
  }
};
$('prompt').oninput = () => $('prompt').setCustomValidity('');
$('reset').onclick = () => {
  if (mode==='trace' && dirty() && !confirm('Discard unapplied changes and reset the reference?')) return;
  if (editing) {
    $('prompt').value = '';
    $('prompt').setCustomValidity('');
    $('profile').value = 'automatic';
    $('model').value = 'auto';
    return;
  }
  configure(true);
  message('');
  display();
};
$('aspect').onchange = () => {
  const choice = presets[mode].find(([label])=>label===$('aspect').value);
  if (choice) dimensions(choice[1],choice[2]);
  else $('width').focus();
};
$('swap').onclick = () => dimensions($('height').value,$('width').value);
$('width').oninput = $('height').oninput = aspect;
$('model').onchange = () => {
  $('model').title = $('model').selectedOptions[0].text;
  syncVisibility();
};
$('frames').oninput = $('fps').oninput = $('sampleShift').oninput = duration;
$('palette').onchange = () => { palette(); syncVisibility(); };
$('colors').oninput = palette;
$('mono').onchange = syncVisibility;
$('file').onchange = () => loadReference($('file').files[0]).catch(e=>message(e.message));
for (const type of ['dragenter','dragover','dragleave','drop']) {
  window.addEventListener(type,event => {
    if (!event.dataTransfer?.types.includes('Files')) return;
    event.preventDefault();
    const accepted = mode==='trace' && !editing && !busy;
    if (type==='dragover' || type==='dragenter') {
      event.dataTransfer.dropEffect = accepted ? 'copy' : 'none';
      $('studio').classList.toggle('drag', accepted);
    } else if (type==='drop' || !event.relatedTarget) {
      $('studio').classList.remove('drag');
      if (type==='drop' && accepted) loadReference(event.dataTransfer.files[0]).catch(e=>message(e.message));
    }
  });
}
$('viewCode').onclick = () => setView(true);
$('viewArt').onclick = () => setView(false);
$('source').oninput = () => { current().draft=$('source').value; setView(true); };
$('edit').onclick = () => changeMode(mode,true);
$('endEdit').onclick = () => changeMode(mode,false);
$('validate').onclick = () => run('preview');
$('request').onsubmit = event => {
  event.preventDefault();
  if (operation()!=='trace' && !$('prompt').value.trim()) {
    $('prompt').setCustomValidity('Describe what you want to create.');
    return $('prompt').reportValidity();
  }
  run(operation());
};
$('request').addEventListener('invalid', e => {
  if (e.target.closest('details')) $('advanced').open = true;
}, true);
$('cancel').onclick = cancel;
$('compare').onclick = () => {
  $('reference').hidden = !$('reference').hidden;
  pressed($('compare'),!$('reference').hidden);
  zoom();
};
$('zoom').onclick = () => zoom();
for (const [id,factor] of [['plus',1.25],['minus',.8]]) $(id).onclick = () => {
  const target = !$('artboard').hidden ? $('art') : $('original');
  if (!target.naturalWidth) return;
  zoom(Math.min(16,Math.max(.01,(scale || target.clientWidth/target.naturalWidth)*factor)));
};
for (const btn of $('backdrops').children) btn.onclick = () => {
  $('panes').dataset.bg = btn.id;
  for (const item of $('backdrops').children) pressed(item, item===btn);
};
$('historyBtn').onclick = () => { renderJobs(); $('jobs').showModal(); };
$('inspect').onclick = () => { renderJobs(current().job.id); $('jobs').showModal(); };
$('closeJobs').onclick = () => $('jobs').close();
document.addEventListener('keydown', event => {
  if (busy || $('jobs').open || !(event.metaKey || event.ctrlKey) || event.key!=='Enter') return;
  event.preventDefault();
  if (sourceView) run('preview');
  else $('request').requestSubmit();
});

try {
  const items=JSON.parse(sessionStorage.getItem(sessionKey) || '[]');
  jobs=items.filter(item=>idOK(item.id) && Object.hasOwn(states,item.mode) && Object.hasOwn(actions,item.kind))
    .map(({id,mode,kind})=>({id,mode,kind}));
} catch { /* Fresh tab or storage unavailable. */ }
configure();
display();
api('models').then(({data})=>{
  hasAnionex = data.some(item=>item.id===anionex && item.capabilities?.includes('vectorize'));
  addAnionex();
}).catch(()=>setOnline(false));
if (jobs.length) {
  mode = jobs[0].mode;
  configure();
  display();
  run(jobs[0].kind, jobs[0].id);
}
