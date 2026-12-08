// The server's admin page: status, viewers, scene loads and shutdown over the server's REST routes; the log and the
// status live over /ws (a backlog on connecting, then every line and the status once a second). No build step.
'use strict';

const $ = id => document.getElementById(id);
const MAX_LOG_LINES = 3000;
const CHART_SECONDS = 600;

let lastSeq = -1;          // the newest log line shown
let hz = 60;
let points = [];           // {t, avg, max} per second for the chart
let socket = null;
let connected = false;
let playerEntries = [];    // the players in the world with an account, for the lift into the air (from the status)

// --- REST ---

async function api(method, path, body) {
  const options = { method, headers: {} };
  if (body !== undefined) {
    options.headers['Content-Type'] = 'application/json';
    options.body = JSON.stringify(body);
  }
  const response = await fetch(path, options);
  const text = await response.text();
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch { data = text; }
  if (!response.ok) throw new Error((data && data.error) || `HTTP ${response.status}`);
  return data;
}

function say(text, ok) {
  const m = $('message');
  m.textContent = text;
  m.className = 'small ' + (ok ? 'ok' : 'bad');
}

async function act(method, path, body, done) {
  try {
    const result = await api(method, path, body);
    if (done) say(done(result), true);
    refreshAudit();
    return result;
  } catch (e) {
    say(e.message, false);
    return null;
  }
}

// --- Status ---

function fixed(v, n) { return v === null || v === undefined ? '-' : Number(v).toFixed(n); }

function duration(seconds) {
  seconds = Math.floor(seconds);
  const d = Math.floor(seconds / 86400), h = Math.floor(seconds / 3600) % 24, m = Math.floor(seconds / 60) % 60, s = seconds % 60;
  return (d ? d + 'd ' : '') + (d || h ? h + 'h ' : '') + (d || h || m ? m + 'm ' : '') + s + 's';
}

function showStatus(s) {
  hz = s.tick.hz;
  $('product').textContent = s.product || 'Freefall server';
  $('build').textContent = (s.buildVersion ? 'build ' + s.buildVersion + ', ' : '') + 'pid ' + s.pid;
  document.title = (s.product || 'Server') + ' Admin';
  $('uptime').textContent = 'up ' + duration(s.uptime);

  const pill = $('pill');
  if (s.shutdown) { pill.textContent = 'Stopping in ' + Math.ceil(s.shutdown.inSeconds) + ' s'; pill.className = 'pill bad'; }
  else if (s.loading) { pill.textContent = 'Loading ' + Math.round(s.loading.progress * 100) + '%'; pill.className = 'pill loading'; }
  else { pill.textContent = connected ? 'Running' : 'Running (no live feed)'; pill.className = 'pill ok'; }

  if (s.loading) {
    $('scene').textContent = s.loading.name;
    $('sceneInfo').textContent = s.loading.step + ': ' + s.loading.activity + ' (' + fixed(s.loading.seconds, 0) + ' s)';
    $('loadBar').classList.remove('hidden');
    $('loadBar').firstElementChild.style.width = Math.round(s.loading.progress * 100) + '%';
  } else {
    $('scene').textContent = s.scene ? s.scene.name : '-';
    $('sceneInfo').textContent = s.lastLoadError ? 'last load failed: ' + s.lastLoadError
      : s.scene && s.scene.loadSeconds != null ? 'loaded in ' + fixed(s.scene.loadSeconds, 1) + ' s, ready at ' + duration(s.scene.readyAt) : '';
    $('loadBar').classList.add('hidden');
  }

  $('rate').textContent = s.tick.rate;
  $('hz').textContent = fixed(s.tick.hz, 0);
  $('avg').textContent = fixed(s.tick.avgMs, 2);
  $('max').textContent = fixed(s.tick.maxMs, 1);
  $('late').textContent = s.tick.late;
  $('avg10').textContent = fixed(s.tick.avgMs10s, 2);
  $('max10').textContent = fixed(s.tick.maxMs10s, 1);

  $('entities').textContent = s.entities.toLocaleString();
  $('viewerCount').textContent = s.engineViewers + (s.engineViewers === 1 ? ' viewer' : ' viewers');
  $('vicinity').textContent = s.vicinity.active + ' of ' + s.vicinity.registered + ' things near them';
  $('ws').textContent = fixed(s.memory.workingSetMB, 0);
  $('private').textContent = fixed(s.memory.privateMB, 0);
  $('heap').textContent = fixed(s.memory.heapMB, 0);
  $('gc').textContent = s.memory.collections.join(' / ');

  $('shutdownInfo').textContent = s.shutdown
    ? 'Shutdown in ' + Math.ceil(s.shutdown.inSeconds) + ' s' + (s.shutdown.reason ? ': ' + s.shutdown.reason : '') : '';

  showClock(s.clock);
  showViewers(s.viewers);
  showPlayers(s.players || [], s.gamePort);
}

// The game time; the button stops a running clock and starts a stopped one
let clockRunning = true;
function showClock(c) {
  if (!c) return;
  clockRunning = c.running;
  $('clockTime').textContent = c.time;
  $('clockDay').textContent = c.day;
  $('clockInfo').textContent = c.running ? 'running at ' + c.rate + ' game s/s' : 'stopped';
  $('runClock').textContent = c.running ? 'Stop clock' : 'Run clock';
}

function bytes(n) {
  if (n < 1024) return n + ' B';
  if (n < 1048576) return (n / 1024).toFixed(1) + ' KiB';
  return (n / 1048576).toFixed(1) + ' MiB';
}

function showPlayers(players, port) {
  const joined = players.filter(p => p.state === 'joined').length;
  $('playersInfo').textContent = (port ? 'UDP ' + port + ', ' : 'not listening, ') + joined + ' joined' +
    (players.length > joined ? ', ' + (players.length - joined) + ' joining' : '');
  const body = $('players');
  body.replaceChildren();
  playerEntries = [];
  for (const p of players) {
    const tr = document.createElement('tr');
    const cells = [p.id, p.name, p.account || '-', p.state, p.endPoint || '-', fixed(p.roundTripMs, 0) + ' ms', fixed(p.lossPercent, 1) + ' %',
      bytes(p.bytesIn), bytes(p.bytesOut), p.joinedUtc ? p.joinedUtc.replace('T', ' ').slice(0, 19) : '-',
      p.seconds != null ? duration(p.seconds) : '-'];
    for (const value of cells) {
      const td = document.createElement('td');
      td.textContent = value;
      tr.appendChild(td);
    }
    if (p.state === 'joined' && p.account) {
      const entry = { name: p.name, key: String(p.account), hint: '#' + p.id + ', account ' + p.account };
      playerEntries.push(entry);
      tr.className = 'can-lift';
      tr.title = 'Click: choose ' + p.name + ' to put into the air';
      // On the press, not the click: the table is drawn anew every second, which can swallow a click
      tr.addEventListener('mousedown', () => pick($('lift').player, entry));
    }
    body.appendChild(tr);
  }
  if (!players.length) {
    const tr = document.createElement('tr');
    const td = document.createElement('td');
    td.colSpan = 11;
    td.className = 'muted';
    td.textContent = 'No players';
    tr.appendChild(td);
    body.appendChild(tr);
  }
}

// The store's accounts: read from world.db on request (not in the status), so after a join or a leave and every 30 s
function utc(text) { return text ? text.replace('T', ' ').slice(0, 19) : '-'; }

async function refreshAccounts() {
  let data;
  try { data = await api('GET', '/api/server/accounts'); } catch (e) { $('accountsInfo').textContent = e.message; return; }
  const body = $('accounts');
  body.replaceChildren();
  if (!data.store) {
    $('accountsInfo').textContent = data.note || 'no store';
  } else {
    const s = data.store;
    $('accountsInfo').textContent = s.file.split(/[\\/]/).pop() + ': ' + data.count + (data.count === 1 ? ' account' : ' accounts') +
      ', ' + data.online + ' on; ' + s.snapshots + ' snapshots, last ' + fixed(s.lastWriteMs, 1) + ' ms' +
      (s.pending ? ', ' + s.pending + ' queued' : '') + (s.failures ? ', ' + s.failures + ' failures' : '');
  }
  accountEntries = data.accounts.map(a => ({ name: a.name || 'account ' + a.id, key: String(a.id), hint: '#' + a.id + (a.online ? ', on' : '') }));
  for (const a of data.accounts) {
    const tr = document.createElement('tr');
    const cells = [a.id, a.name, a.online ? a.online + ' (#' + a.playerId + ')' : '-', a.items, utc(a.created), utc(a.lastSeen), utc(a.savedAt)];
    for (const value of cells) {
      const td = document.createElement('td');
      td.textContent = value;
      tr.appendChild(td);
    }
    if (a.online) tr.className = 'ok';
    tr.title = 'Click: gifts go to this account';
    tr.addEventListener('click', () => {
      pick($('giftAccount'), { name: a.name || 'account ' + a.id, key: String(a.id) });
      $('showCharacter').requestSubmit();
    });
    body.appendChild(tr);
  }
  if (!data.accounts.length) {
    const tr = document.createElement('tr');
    const td = document.createElement('td');
    td.colSpan = 7;
    td.className = 'muted';
    td.textContent = 'No accounts';
    tr.appendChild(td);
    body.appendChild(tr);
  }
}

function showViewers(viewers) {
  const body = $('viewers');
  body.replaceChildren();
  for (const v of viewers) {
    const tr = document.createElement('tr');
    for (const value of [v.id, v.name, fixed(v.x, 1), (v.onGround ? 'ground ' : '') + fixed(v.y, 1), fixed(v.z, 1)]) {
      const td = document.createElement('td');
      td.textContent = value;
      tr.appendChild(td);
    }
    const actions = document.createElement('td');
    const move = document.createElement('button');
    move.textContent = 'Move';
    move.onclick = () => moveViewer(v);
    const remove = document.createElement('button');
    remove.textContent = 'Remove';
    remove.className = 'danger';
    remove.onclick = () => act('POST', `/api/server/viewers/${v.id}/remove`, {}, () => `Viewer ${v.id} removed`).then(refreshStatus);
    actions.append(move, ' ', remove);
    tr.appendChild(actions);
    body.appendChild(tr);
  }
  if (!viewers.length) {
    const tr = document.createElement('tr');
    const td = document.createElement('td');
    td.colSpan = 6;
    td.className = 'muted';
    td.textContent = 'No test viewers';
    tr.appendChild(td);
    body.appendChild(tr);
  }
}

function moveViewer(v) {
  const to = prompt(`Move viewer ${v.id} (${v.name}) to x, z or x, y, z`, `${v.x.toFixed(1)}, ${v.z.toFixed(1)}`);
  if (!to) return;
  const p = to.split(',').map(s => parseFloat(s.trim()));
  if (p.some(isNaN) || (p.length !== 2 && p.length !== 3)) { say('Give x, z or x, y, z', false); return; }
  const body = p.length === 3 ? { x: p[0], y: p[1], z: p[2] } : { x: p[0], z: p[1] };
  act('POST', `/api/server/viewers/${v.id}/move`, body, () => `Viewer ${v.id} moved`).then(refreshStatus);
}

async function refreshStatus() {
  try { showStatus(await api('GET', '/api/server/status')); } catch (e) { /* the feed or the next poll will show it */ }
}

// --- Chart ---

function addPoint(t, avg, max) {
  if (points.length && t <= points[points.length - 1].t) return;
  points.push({ t, avg, max });
  if (points.length > CHART_SECONDS) points.splice(0, points.length - CHART_SECONDS);
  drawChart();
}

function cssVar(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }

function drawChart() {
  const canvas = $('chart');
  const ratio = window.devicePixelRatio || 1;
  const width = canvas.clientWidth, height = 180;
  if (canvas.width !== Math.round(width * ratio)) { canvas.width = Math.round(width * ratio); canvas.height = Math.round(height * ratio); }
  const g = canvas.getContext('2d');
  g.setTransform(ratio, 0, 0, ratio, 0, 0);
  g.clearRect(0, 0, width, height);

  const budget = 1000 / hz;
  // The scale follows the usual ticks, not a load's one-second stall: 95 % of the seconds' longest ticks fit, the rest
  // are cut at the top and their peak is written there
  const maxes = points.map(p => p.max).sort((a, b) => a - b);
  const usual = maxes.length ? maxes[Math.floor((maxes.length - 1) * 0.95)] : 0;
  const peak = maxes.length ? maxes[maxes.length - 1] : 0;
  const top = Math.max(budget * 1.5, usual * 1.1);
  const left = 34, bottom = height - 16, plotW = width - left - 6;
  // the newest second at the right edge, one step per second
  const x = i => left + plotW * (CHART_SECONDS - points.length + i) / (CHART_SECONDS - 1);
  const y = ms => bottom - (Math.min(ms, top) / top) * (bottom - 6);

  // grid and axis labels: four to eight lines at a round step
  g.strokeStyle = cssVar('--line');
  g.fillStyle = cssVar('--muted');
  g.font = '11px system-ui, sans-serif';
  g.lineWidth = 1;
  const steps = [0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000];
  const step = steps.find(s => top / s <= 7) || 10000;
  for (let ms = 0; ms <= top; ms += step) {
    g.beginPath(); g.moveTo(left, y(ms)); g.lineTo(width - 6, y(ms)); g.stroke();
    g.fillText(ms + '', 4, y(ms) + 4);
  }
  g.fillText('-10 min', left, height - 2);
  g.fillText('now', width - 28, height - 2);
  if (peak > top) g.fillText('peaks to ' + Math.round(peak) + ' ms', left + 6, 12);

  // the tick's budget at the target rate
  g.strokeStyle = cssVar('--budget');
  g.setLineDash([4, 4]);
  g.beginPath(); g.moveTo(left, y(budget)); g.lineTo(width - 6, y(budget)); g.stroke();
  g.setLineDash([]);

  const line = (key, color, widthPx) => {
    if (points.length < 2) return;
    g.strokeStyle = color;
    g.lineWidth = widthPx;
    g.lineJoin = 'round';
    g.beginPath();
    points.forEach((p, i) => i ? g.lineTo(x(i), y(p[key])) : g.moveTo(x(i), y(p[key])));
    g.stroke();
  };
  line('max', cssVar('--accent-soft'), 1.5);
  line('avg', cssVar('--accent'), 2);
}

async function loadHistory() {
  try {
    const history = await api('GET', `/api/server/ticks?seconds=${CHART_SECONDS}&ticks=0`);
    hz = history.hz;
    points = history.seconds.map(s => ({ t: s.t, avg: s.avg, max: s.max }));
    drawChart();
  } catch (e) { /* no history yet */ }
}

// --- Log ---

function lineClass(text) {
  if (/^\[Admin\]/.test(text)) return 'admin';
  if (/error|exception|failed/i.test(text)) return 'err';
  if (/warn/i.test(text)) return 'warnline';
  return '';
}

function addLine(line) {
  if (line.seq <= lastSeq) return;   // the backlog and the live lines may overlap
  lastSeq = line.seq;
  const log = $('log');
  const div = document.createElement('div');
  div.textContent = line.text;
  div.className = lineClass(line.text);
  div.dataset.text = line.text.toLowerCase();
  const filter = $('filter').value.trim().toLowerCase();
  if (filter && !div.dataset.text.includes(filter)) div.hidden = true;
  log.appendChild(div);
  while (log.childElementCount > MAX_LOG_LINES) log.firstElementChild.remove();
}

function afterLines() {
  const log = $('log');
  $('logCount').textContent = log.childElementCount + ' lines';
  if ($('follow').checked) log.scrollTop = log.scrollHeight;
}

$('filter').addEventListener('input', () => {
  const filter = $('filter').value.trim().toLowerCase();
  for (const div of $('log').children) div.hidden = !!filter && !div.dataset.text.includes(filter);
});

// --- The live feed ---

let pending = [];          // live lines that came before the backlog
let haveBacklog = false;

function connect() {
  const url = (location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + '/ws';
  socket = new WebSocket(url);
  haveBacklog = false;
  pending = [];
  socket.onopen = () => { connected = true; };
  socket.onmessage = event => {
    const message = JSON.parse(event.data);
    if (message.type === 'backlog') {
      message.lines.forEach(addLine);
      pending.sort((a, b) => a.seq - b.seq).forEach(addLine);
      pending = [];
      haveBacklog = true;
      afterLines();
    } else if (message.type === 'log') {
      if (!haveBacklog) pending.push(message.line);
      else { addLine(message.line); afterLines(); }
    } else if (message.type === 'status') {
      showStatus(message.status);
      addPoint(message.status.uptime, message.status.tick.avgMs, message.status.tick.maxMs);
    } else if (message.type === 'player') {
      // A join or a leave as it happens (the table follows with the next status); the log has the engine's line too
      say(`${message.player.name} (#${message.player.id}) ${message.event}` +
        (message.player.endPoint ? ' from ' + message.player.endPoint : ''), message.event === 'joined');
      refreshStatus();
      refreshAccounts();
    }
  };
  socket.onclose = () => {
    connected = false;
    $('pill').textContent = 'Disconnected';
    $('pill').className = 'pill bad';
    setTimeout(connect, 2000);
  };
}

// --- Actions ---

$('addViewer').addEventListener('submit', e => {
  e.preventDefault();
  const f = e.target;
  const body = { x: parseFloat(f.x.value), z: parseFloat(f.z.value) };
  if (f.y.value.trim()) body.y = parseFloat(f.y.value);
  if (f.name.value.trim()) body.name = f.name.value.trim();
  if (isNaN(body.x) || isNaN(body.z)) { say('Give x and z', false); return; }
  act('POST', '/api/server/viewers', body, r => `Viewer ${r.id} added`).then(refreshStatus);
});

$('loadScene').addEventListener('submit', e => {
  e.preventDefault();
  const scene = $('scenes').value;
  if (!scene || !confirm(`Load ${scene}? The scene now loaded goes.`)) return;
  act('POST', '/api/server/scene/load', { scene }, r => `Loading ${r.scene}`).then(refreshStatus);
});

$('setClock').addEventListener('submit', e => {
  e.preventDefault();
  const f = e.target;
  const body = {};
  if (f.hour.value.trim()) body.hour = f.hour.value.trim();
  if (f.day.value.trim()) body.day = parseInt(f.day.value, 10);
  if (f.rate.value.trim()) body.rate = parseFloat(f.rate.value);
  if (!Object.keys(body).length) { say('Give an hour (21:30 or 21.5), a day or a pace in game seconds per second', false); return; }
  act('POST', '/api/server/clock', body, r => r.said).then(r => { if (r) showClock(r.clock); });
});

$('runClock').addEventListener('click', () =>
  act('POST', '/api/server/clock', { running: !clockRunning }, r => r.said).then(r => { if (r) showClock(r.clock); }));

$('shutdown').addEventListener('submit', e => {
  e.preventDefault();
  const seconds = parseFloat(e.target.seconds.value) || 0;
  const reason = e.target.reason.value.trim() || undefined;
  if (!confirm(`Shut the server down in ${seconds} s?`)) return;
  act('POST', '/api/server/shutdown', { seconds, reason }, () => `Shutting down in ${seconds} s`).then(refreshStatus);
});

$('cancelShutdown').addEventListener('click', () =>
  act('POST', '/api/server/shutdown/cancel', {}, () => 'Shutdown cancelled').then(refreshStatus));

// --- Pickers: a text box that filters a list under it ---
// Typing narrows the list (every word must appear in the name or the folder; names starting with the text first), the
// arrows and Enter or a click choose, Escape closes it. The box shows the name; its key (a GUID, an account's id) is what
// goes to the server. Anything typed without choosing goes as written, so the routes' names and GUIDs still work.

const PICKER_SHOWN = 200;   // entries listed at once; the rest wait for more typing

function pick(input, entry) {
  input.value = entry.name;
  input.dataset.key = entry.key;
}

// What the box names: the key of what was chosen, else of the one entry named exactly as typed, else the text
function pickedKey(input, entries) {
  if (input.dataset.key) return input.dataset.key;
  const text = input.value.trim();
  const same = entries.filter(e => e.name.toLowerCase() === text.toLowerCase());
  return same.length === 1 ? same[0].key : text;
}

// entries() is read whenever the list opens; note() says why it is empty (e.g. the catalog failed); picked(entry) after a choice
function picker(input, entries, note, picked) {
  const wrap = document.createElement('span');
  wrap.className = 'picker';
  input.parentNode.insertBefore(wrap, input);
  wrap.appendChild(input);
  const list = document.createElement('ul');
  list.className = 'picker-list hidden';
  wrap.appendChild(list);
  input.autocomplete = 'off';
  input.spellcheck = false;
  let shown = [], at = -1;

  function mark(i) {
    if (at >= 0 && list.children[at]) list.children[at].classList.remove('at');
    at = i;
    if (at >= 0 && list.children[at]) {
      list.children[at].classList.add('at');
      list.children[at].scrollIntoView({ block: 'nearest' });
    }
  }

  function choose(entry) {
    pick(input, entry);
    close();
    if (picked) picked(entry);
  }

  function open() {
    const text = input.value.trim().toLowerCase();
    const words = text.split(/\s+/).filter(Boolean);
    const all = entries();
    let matches = all.filter(e => {
      const hay = (e.name + ' ' + (e.hint || '')).toLowerCase();
      return words.every(w => hay.includes(w));
    });
    if (text) {
      const rank = e => { const n = e.name.toLowerCase(); return n === text ? 0 : n.startsWith(text) ? 1 : n.includes(text) ? 2 : 3; };
      matches = matches.map((e, i) => [rank(e), i, e]).sort((a, b) => a[0] - b[0] || a[1] - b[1]).map(r => r[2]);
    }
    shown = matches.slice(0, PICKER_SHOWN);
    list.replaceChildren();
    for (const e of shown) {
      const li = document.createElement('li');
      const name = document.createElement('span');
      name.textContent = e.name;
      li.appendChild(name);
      if (e.hint) {
        const hint = document.createElement('span');
        hint.className = 'hint';
        hint.textContent = e.hint;
        li.appendChild(hint);
      }
      li.addEventListener('mousedown', ev => { ev.preventDefault(); choose(e); });
      list.appendChild(li);
    }
    const left = matches.length - shown.length;
    const why = !all.length ? (note && note()) || 'nothing to list' : !matches.length ? 'nothing matches: sent as typed' : left > 0 ? left + ' more: type to narrow' : null;
    if (why) {
      const li = document.createElement('li');
      li.className = 'more';
      li.textContent = why;
      list.appendChild(li);
    }
    at = -1;
    if (text && shown.length) mark(0);
    list.classList.remove('hidden');
  }

  function close() {
    list.classList.add('hidden');
    at = -1;
  }

  const isOpen = () => !list.classList.contains('hidden');

  input.addEventListener('input', () => { delete input.dataset.key; open(); });
  input.addEventListener('focus', open);
  input.addEventListener('click', () => { if (!isOpen()) open(); });
  input.addEventListener('blur', close);
  input.addEventListener('keydown', e => {
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      if (!isOpen()) open(); else if (shown.length) mark(Math.min(at + 1, shown.length - 1));
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      if (isOpen() && at > 0) mark(at - 1);
    } else if (e.key === 'Enter') {
      if (isOpen() && at >= 0) { e.preventDefault(); choose(shown[at]); }
      else close();
    } else if (e.key === 'Escape') {
      if (isOpen()) { e.preventDefault(); close(); }
    }
  });
}

// --- Gifts: the game's own routes (/api/game/*), which its scripts serve on a server that keeps characters ---

let accountEntries = [];   // the store's accounts, from the accounts table
const catalog = { items: [], stats: [], trainings: [], currencies: [] };   // the game's names, GET /api/game/catalog
let catalogNote = 'the game\'s names are loading';

async function loadCatalog() {
  try {
    const data = await api('GET', '/api/game/catalog');
    for (const kind of Object.keys(catalog))
      catalog[kind] = (data[kind] || []).map(e => ({ name: e.name, key: e.guid, hint: e.folder }));
    catalogNote = null;
    const giveForm = $('giveItem'), statForm = $('setStat'), trainForm = $('train');
    giveForm.what.placeholder = 'item: ' + catalog.items.length + ', type to search';
    statForm.stat.placeholder = 'stat: ' + catalog.stats.length + ', type to search';
    trainForm.training.placeholder = 'training: ' + catalog.trainings.length + ', type to search';
  } catch (e) {
    catalogNote = 'no list of names (' + e.message + '): type a name or GUID';
  }
}

picker($('giftAccount'), () => accountEntries, () => 'no accounts yet: type an id or a name', () => $('showCharacter').requestSubmit());
picker($('giveItem').what, () => catalog.items, () => catalogNote);
picker($('giveMoney').currency, () => catalog.currencies, () => catalogNote);
picker($('setStat').stat, () => catalog.stats, () => catalogNote);
picker($('train').training, () => catalog.trainings, () => catalogNote);

function giftSays(text, ok) {
  const m = $('giftMessage');
  m.textContent = text;
  m.className = 'small ' + (ok ? 'ok' : 'bad');
}

function giftAccount() {
  const account = pickedKey($('giftAccount'), accountEntries);
  if (!account) giftSays("Name an account: its id or its player's name", false);
  return account;
}

// A character as the server keeps it: a line of what it is, a row per item
function showCharacter(c) {
  const body = $('character');
  body.replaceChildren();
  if (!c) { $('characterInfo').textContent = ''; return; }
  const money = c.money.map(m => m.amount + ' ' + m.currency).join(', ') || 'no money';
  const gained = c.gained.map(g => g.stat + ' +' + fixed(g.gained, 2) + (g.base === null || g.base === undefined ? '' : ' (' + fixed(g.base, 2) + ')')).join(', ');
  $('characterInfo').textContent = c.name + ' (account ' + c.account + '): ' +
    (c.inWorld ? 'in the world' : c.online ? 'on, its body not in the world yet' : 'away') + '; ' + money + '; ' +
    c.known.length + ' abilities known; gained ' + (gained || 'nothing');
  const rows = [].concat(c.carried.map(i => ['carried', i]), c.worn.map(i => ['worn', i]), c.bank.map(i => ['bank', i]));
  for (const [where, i] of rows) {
    const tr = document.createElement('tr');
    for (const value of [where + ' ' + i.place, i.item, i.count, i.id]) {
      const td = document.createElement('td');
      td.textContent = value;
      tr.appendChild(td);
    }
    body.appendChild(tr);
  }
}

async function gift(path, body) {
  try {
    const r = await api('POST', path, body);
    giftSays(r.said, true);
    showCharacter(r.character);
    refreshAudit();
  } catch (e) {
    giftSays(e.message, false);
  }
}

$('showCharacter').addEventListener('submit', async e => {
  e.preventDefault();
  const account = giftAccount();
  if (!account) return;
  try {
    const r = await api('GET', '/api/game/character?account=' + encodeURIComponent(account));
    giftSays(r.said, true);
    showCharacter(r.character);
  } catch (err) {
    giftSays(err.message, false);
    showCharacter(null);
  }
});

$('giveItem').addEventListener('submit', e => {
  e.preventDefault();
  const account = giftAccount();
  if (!account) return;
  gift('/api/game/give', { account, item: pickedKey(e.target.what, catalog.items), count: parseInt(e.target.count.value, 10) || 1 });
});

$('giveMoney').addEventListener('submit', e => {
  e.preventDefault();
  const account = giftAccount();
  if (!account) return;
  const amount = parseInt(e.target.amount.value, 10);
  if (isNaN(amount) || amount === 0) { giftSays('Give an amount (a negative one takes)', false); return; }
  const body = { account, amount };
  const currency = pickedKey(e.target.currency, catalog.currencies);
  if (currency) body.currency = currency;
  gift('/api/game/money', body);
});

$('setStat').addEventListener('submit', e => {
  e.preventDefault();
  const account = giftAccount();
  if (!account) return;
  const value = parseFloat(e.target.base.value);
  if (isNaN(value)) { giftSays('Give the base as a number', false); return; }
  gift('/api/game/stat', { account, stat: pickedKey(e.target.stat, catalog.stats), value });
});

$('train').addEventListener('submit', e => {
  e.preventDefault();
  const account = giftAccount();
  if (!account) return;
  gift('/api/game/train', { account, training: pickedKey(e.target.training, catalog.trainings), times: parseFloat(e.target.times.value) || 1 });
});

// --- Into the air: the game's teleport route with "up", for one player or everyone in the world, each where it stands ---

picker($('lift').player, () => playerEntries, () => 'no player is in the world');

function liftSays(text, ok) {
  const m = $('liftMessage');
  m.textContent = text;
  m.className = 'small ' + (ok ? 'ok' : 'bad');
}

$('lift').addEventListener('submit', async e => {
  e.preventDefault();
  const up = parseFloat(e.target.up.value);
  if (!(up >= 0 && up <= 20000)) { liftSays('Give the height over the ground in metres, from 0 to 20000', false); return; }
  const named = pickedKey(e.target.player, playerEntries);
  const everyone = !named;
  const accounts = everyone ? playerEntries.map(p => p.key) : [named];
  if (!accounts.length) { liftSays('No player is in the world', false); return; }
  if (everyone && !confirm('Put all ' + accounts.length + ' players ' + up + ' m into the air, each where it stands?')) return;

  // All at once, so players standing together arrive in the sky together
  const results = await Promise.allSettled(accounts.map(account => api('POST', '/api/game/teleport', { account, up })));
  const nameOf = key => (playerEntries.find(p => p.key === key) || { name: key }).name;
  const failed = results.map((r, i) => r.status === 'rejected' ? nameOf(accounts[i]) + ': ' + r.reason.message : null).filter(Boolean);
  const done = results.length - failed.length;
  if (!everyone) liftSays(failed.length ? failed[0] : results[0].value.said, !failed.length);
  else liftSays(done + (done === 1 ? ' player' : ' players') + ' put ' + up + ' m over the ground where each stands' +
                (failed.length ? '; not: ' + failed.join('; ') : ''), !failed.length);
  refreshAudit();
});

async function loadScenes() {
  try {
    const data = await api('GET', '/api/server/scenes');
    const select = $('scenes');
    select.replaceChildren();
    for (const s of data.scenes) {
      const option = document.createElement('option');
      option.value = s.name;
      option.textContent = s.name + (s.name === data.current ? ' (loaded)' : '');
      select.appendChild(option);
    }
  } catch (e) { /* the server may still be starting */ }
}

async function refreshAudit() {
  try {
    const data = await api('GET', '/api/server/audit?count=20');
    const body = $('audit');
    body.replaceChildren();
    for (const entry of data.entries.reverse()) {
      const tr = document.createElement('tr');
      const cells = [
        entry.time.replace('T', ' ').slice(0, 19),
        entry.who + ' ' + entry.via,
        entry.method + ' ' + entry.path,
        entry.args === undefined || entry.args === null ? '' : JSON.stringify(entry.args),
        entry.status,
      ];
      cells.forEach((value, i) => {
        const td = document.createElement('td');
        td.textContent = value;
        if (i === 3) td.className = 'args';
        if (i === 1 && entry.agent) td.title = entry.agent;
        tr.appendChild(td);
      });
      body.appendChild(tr);
    }
  } catch (e) { /* no audit log */ }
}

$('refreshAudit').addEventListener('click', refreshAudit);
$('refreshAccounts').addEventListener('click', refreshAccounts);
window.addEventListener('resize', drawChart);

// While the feed is down, the status still comes by polling
setInterval(() => { if (!connected) refreshStatus(); }, 2000);
setInterval(refreshAccounts, 30000);

refreshStatus();
loadHistory();
loadScenes();
refreshAudit();
refreshAccounts();
loadCatalog();
connect();
