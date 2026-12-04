// ── EsaSim block ──────────────────────────────────────────────────────
// Catalog editor (ws-catalog-editor) · version 1 · view, JavaScript: function render(ctx)
// Edit the event catalog (YAML) and check and save it with the Event catalog block
// Workspace: Gianluca De Novi's workspace · Author: Gianluca De Novi
// Saved: 2026-12-04
//
// Inputs   ctx.input("id") gives { files, stream }; ctx.rows("id"), ctx.json("id"), ctx.text("id")
//   catalog     Files (yaml, json)        Catalog
//   report      Text (md)                 Check report · optional
// Settings ctx.params.key
//   catalog_node text      Catalog node = "catalog"
// EsaSim rewrites these lines from the block's definition each time it is saved: change the definition, not them.
// ── end of EsaSim block header ────────────────────────────────────────

// Catalog editor: the event catalog as text, checked and saved by the Event catalog block.
// "Check and save" starts a run of this flow with the text as the catalog block's Catalog text: the block checks
// it in full; when it is valid its output is kept in the project's assets (catalog/catalog.yaml), else the run stops
// and the problems are listed here.
function render(ctx) {
  var el = ctx.el, p = ctx.params || {};
  var node = String(p.catalog_node || 'catalog');
  ctx.keepAcrossRuns && ctx.keepAcrossRuns();
  var dark = ctx.theme === 'dark';
  el.innerHTML = '';
  var st = document.createElement('style');
  st.textContent = '.ce{display:flex;flex-direction:column;height:100%;font:12px system-ui;gap:6px}' +
    '.ce textarea{flex:1;min-height:320px;font:12px/1.45 ui-monospace,Menlo,Consolas,monospace;white-space:pre;tab-size:2;padding:8px;border-radius:6px;border:1px solid ' + (dark ? '#333' : '#ccc') + ';background:' + (dark ? '#12151b' : '#fbfbfc') + ';color:inherit}' +
    '.ce .bar{display:flex;gap:8px;align-items:center}.ce button{padding:5px 12px;border-radius:6px;border:0;background:#2f6fde;color:#fff;font-weight:600;cursor:pointer}' +
    '.ce button:disabled{opacity:.5}.ce .msg{white-space:pre-wrap;max-height:30%;overflow:auto;padding:6px 8px;border-radius:6px}' +
    '.ce .ok{background:' + (dark ? '#123222' : '#e6f6ec') + '}.ce .bad{background:' + (dark ? '#3a1717' : '#fdecec') + '}.ce .hint{opacity:.6}';
  el.appendChild(st);
  var box = document.createElement('div'); box.className = 'ce'; el.appendChild(box);
  var bar = document.createElement('div'); bar.className = 'bar'; box.appendChild(bar);
  var btn = document.createElement('button'); btn.textContent = 'Check and save'; bar.appendChild(btn);
  var hint = document.createElement('span'); hint.className = 'hint'; bar.appendChild(hint);
  var ta = document.createElement('textarea'); ta.spellcheck = false; box.appendChild(ta);
  var msg = document.createElement('div'); msg.className = 'msg'; box.appendChild(msg);
  var saved = (ctx.loadState && ctx.loadState()) || {};
  function quick(text) {          // a quick look before the full check on the worker
    var probs = [];
    text.split('\n').forEach(function (l, i) {
      if (/\t/.test(l)) probs.push('line ' + (i + 1) + ': a tab; YAML wants spaces');
      if (/^\s*-?\s*on:\s/.test(l)) probs.push('line ' + (i + 1) + ': the key "on" reads as true in YAML; use "part"');
    });
    if (!/^events:/m.test(text)) probs.push('no top-level events:');
    if (!/^environments:/m.test(text)) probs.push('no top-level environments:');
    return probs;
  }
  ta.oninput = function () { var q = quick(ta.value); hint.textContent = q.length ? q.join(' · ') : 'Unsaved changes'; saved.text = ta.value; ctx.saveState && ctx.saveState(saved); };
  function load() {
    var inp = ctx.input('catalog') || {};
    var files = inp.files || [];
    var y = files.filter(function (f) { return /catalog\.ya?ml$/.test(f.name); })[0];
    var rep = (ctx.input('report') || {}).files || [];
    var r = rep.filter(function (f) { return /catalog_check\.md$/.test(f.name); })[0];
    if (saved.text && !saved.sentAt) ta.value = saved.text;
    else if (y) ctx.files.text(y).then(function (t) { if (!saved.text || saved.sentAt) { ta.value = t; } });
    else if (ctx.assets) { var a = ctx.assets.find('catalog/catalog.yaml'); if (a) ctx.assets.text(a).then(function (t) { if (!ta.value) ta.value = t; }); }
    if (r) ctx.files.text(r).then(function (t) {
      msg.className = 'msg ' + (/problem/.test(t) ? 'bad' : 'ok');
      msg.textContent = t.replace(/^# .*\n+/, '');
    });
    if (ctx.run && ctx.run.status) hint.textContent = 'Run ' + ctx.run.status;
  }
  btn.onclick = function () {
    var q = quick(ta.value);
    if (q.length && !confirm('Possible problems: ' + q.join('; ') + '. Check anyway?')) return;
    btn.disabled = true; hint.textContent = 'Checking on the worker…';
    saved.text = ta.value; saved.sentAt = Date.now(); ctx.saveState && ctx.saveState(saved, true);
    var params = {}; params[node] = { catalog_text: ta.value, events: 'all' };
    ctx.run({ params: params }).then(function () { hint.textContent = 'Checking…'; })
      .catch(function (e) { hint.textContent = String(e && e.message || e); btn.disabled = false; });
  };
  ctx.on('update', function () { btn.disabled = false; load(); });
  ctx.on('run', function () { if (ctx.run && ctx.run.status && /fail|error/i.test(ctx.run.status)) { msg.className = 'msg bad'; msg.textContent = 'The catalog was not saved: see the problems in the run log (the Event catalog block).'; } btn.disabled = false; });
  load();
}
