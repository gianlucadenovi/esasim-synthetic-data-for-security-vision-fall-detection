// ── EsaSim block ──────────────────────────────────────────────────────
// Labelled frame gallery (ws-labelled-frame-gallery) · version 1 · view, JavaScript: function render(ctx)
// Frames with their labels drawn, filterable by event, class, source and condition
// Workspace: Gianluca De Novi's workspace · Author: Gianluca De Novi
// Saved: 2026-12-04
//
// Inputs   ctx.input("id") gives { files, stream }; ctx.rows("id"), ctx.json("id"), ctx.text("id")
//   images      Files (jpg, png, webp, jsonl) Previews · several
// Settings ctx.params.key
//   size        select    Tile size = "medium" of small | medium | large
// EsaSim rewrites these lines from the block's definition each time it is saved: change the definition, not them.
// ── end of EsaSim block header ────────────────────────────────────────

// Gallery: frames with their labels drawn, filterable by event, class, source and condition.
// Reads the previews of the Scene simulator, the Auto-labeller and the Real data block, and their index
// (previews/gallery.jsonl: file, event, sample, source, classes, conditions). A click opens a frame large.
function render(ctx) {
  var el = ctx.el;
  el.innerHTML = '';
  var dark = ctx.theme === 'dark';
  var css = document.createElement('style');
  css.textContent = '.g-bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;padding:6px 4px;font:12px system-ui}' +
    '.g-bar select{font:12px system-ui;padding:2px 4px;border-radius:6px;border:1px solid ' + (dark ? '#333' : '#ccc') + ';background:' + (dark ? '#1b1f27' : '#fff') + ';color:inherit}' +
    '.g-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(' + ({ small: 150, medium: 220, large: 320 }[ctx.params.size] || 220) + 'px,1fr));gap:6px;padding:4px}' +
    '.g-it{position:relative;cursor:pointer;border-radius:6px;overflow:hidden;background:#111}' +
    '.g-it img{width:100%;display:block}' +
    '.g-tag{position:absolute;left:4px;bottom:4px;right:4px;font:11px system-ui;color:#fff;background:rgba(0,0,0,.55);padding:2px 5px;border-radius:4px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}' +
    '.g-big{position:fixed;inset:0;background:rgba(0,0,0,.88);display:flex;flex-direction:column;align-items:center;justify-content:center;z-index:9}' +
    '.g-big img{max-width:96%;max-height:84%}.g-big div{color:#eee;font:12px system-ui;margin-top:8px;max-width:90%}' +
    '.g-n{opacity:.65}';
  el.appendChild(css);
  var bar = document.createElement('div'); bar.className = 'g-bar'; el.appendChild(bar);
  var grid = document.createElement('div'); grid.className = 'g-grid'; el.appendChild(grid);
  var inp = ctx.input('images') || {};
  var files = (inp.files || []);
  var imgs = {}; files.forEach(function (f) { if (/\.(jpe?g|png|webp)$/i.test(f.name)) imgs[f.name] = f; });
  var idxFiles = files.filter(function (f) { return /gallery\.jsonl$/.test(f.name); });
  if (!files.length) { grid.innerHTML = '<div class="g-n" style="padding:12px">No frames yet: run the flow.</div>'; return; }
  Promise.all(idxFiles.map(function (f) { return ctx.files.text(f).catch(function () { return ''; }); })).then(function (texts) {
    var items = [];
    texts.join('\n').split('\n').forEach(function (l) { if (l.trim()) { try { var r = JSON.parse(l); if (imgs[r.file]) items.push(r); } catch (e) {} } });
    var known = {}; items.forEach(function (r) { known[r.file] = 1; });
    Object.keys(imgs).forEach(function (n) { if (!known[n] && !/gallery/.test(n)) items.push({ file: n, event: (n.split('__')[0] || ''), source: '', classes: {}, conditions: [] }); });
    var opts = { event: {}, cls: {}, source: {}, condition: {} };
    items.forEach(function (r) {
      opts.event[r.event || '?'] = 1; opts.source[r.source || '?'] = 1;
      Object.keys(r.classes || {}).forEach(function (c) { opts.cls[c] = 1; });
      (r.conditions || []).forEach(function (c) { opts.condition[c] = 1; });
      if (r.sample) opts.condition[r.sample] = 1;
    });
    var state = ctx.loadState ? (ctx.loadState() || {}) : {};
    var sel = {};
    function mk(key, label) {
      var s = document.createElement('select');
      s.innerHTML = '<option value="">' + label + ': all</option>' + Object.keys(opts[key]).sort().map(function (v) { return '<option>' + v + '</option>'; }).join('');
      s.value = state[key] || '';
      s.onchange = function () { state[key] = s.value; if (ctx.saveState) ctx.saveState(state); draw(); };
      sel[key] = s; bar.appendChild(s);
    }
    mk('event', 'Event'); mk('cls', 'Class'); mk('source', 'Source'); mk('condition', 'Condition');
    var count = document.createElement('span'); count.className = 'g-n'; bar.appendChild(count);
    function draw() {
      grid.innerHTML = '';
      var shown = items.filter(function (r) {
        if (sel.event.value && (r.event || '?') !== sel.event.value) return false;
        if (sel.source.value && (r.source || '?') !== sel.source.value) return false;
        if (sel.cls.value && !(r.classes || {})[sel.cls.value]) return false;
        if (sel.condition.value && (r.conditions || []).indexOf(sel.condition.value) < 0 && r.sample !== sel.condition.value) return false;
        return true;
      });
      count.textContent = shown.length + ' of ' + items.length + ' frames';
      shown.slice(0, 400).forEach(function (r) {
        var d = document.createElement('div'); d.className = 'g-it';
        var im = document.createElement('img'); im.loading = 'lazy'; im.src = ctx.files.url(imgs[r.file]); d.appendChild(im);
        var t = document.createElement('div'); t.className = 'g-tag';
        t.textContent = [r.event, r.sample, r.source].filter(Boolean).join(' · ') + (Object.keys(r.classes || {}).length ? ' · ' + Object.keys(r.classes).join(', ') : '');
        d.appendChild(t);
        d.onclick = function () {
          var b = document.createElement('div'); b.className = 'g-big';
          var bi = document.createElement('img'); bi.src = im.src; b.appendChild(bi);
          var info = document.createElement('div');
          info.textContent = r.file + ' — ' + JSON.stringify({ event: r.event, sample: r.sample, source: r.source, classes: r.classes, conditions: r.conditions, labels: r.labels });
          b.appendChild(info); b.onclick = function () { b.remove(); }; document.body.appendChild(b);
        };
        grid.appendChild(d);
      });
    }
    draw();
  });
  ctx.on('update', function () { render(ctx); });
}
