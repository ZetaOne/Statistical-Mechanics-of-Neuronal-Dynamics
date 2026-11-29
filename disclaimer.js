/* disclaimer.js -- "A note before you read", for the books (canonical copy: XPPAUT-development-new/release/).
   <script src="disclaimer.js" data-key="wilson-cowan" data-mode="banner|strip" data-report="https://github.com/.../issues" defer></script>
   banner: a card the first time the page is opened ("Got it" = not again on this page kind).
   strip:  a faded note rising from the bottom ("Got it" = hidden for this visit).
   "Don't show this again" hides both, for this key, in this browser. Nothing is sent anywhere. */
(() => {
  const me = document.currentScript, key = 'nld-note-' + (me.dataset.key || 'books'), mode = me.dataset.mode || 'strip';
  const report = me.dataset.report || '';
  const get = (s, k) => { try { return s.getItem(k) } catch (e) { return null } };
  const set = (s, k, v) => { try { s.setItem(k, v) } catch (e) {} };
  if (get(localStorage, key) === 'never') return;
  if (mode === 'banner' && get(localStorage, key + '-banner') === 'seen') return;
  if (mode === 'strip' && get(sessionStorage, key + '-strip') === 'seen') return;

  const LONG = `<p>I made these notebooks to teach myself topics I found hard. I come from a pure biology background, and
    writing them, working through the papers with Claude (an AI assistant) as my study partner, was how I learned.</p>
    <p>Nothing here has been checked by experts in the field: only by me and Claude. There will be mistakes,
    simplifications and gaps, and I can't take responsibility for them. Please treat these as one learner's notes,
    not as an authority, and go to the original papers for anything that matters.</p>
    <p>If you spot an error, I'd be glad to hear about it${report ? ` (<a href="${report}" target="_blank" rel="noopener">report a problem on GitHub</a>)` : ''}.</p>`;
  const SHORT = `A biologist's learning notes, written with Claude and not checked by experts: there may be mistakes.`;

  const css = `
  .nldn, .nldn * { box-sizing: border-box }
  .nldn { --n-bg: var(--paper, var(--bg, #fbf9f3)); --n-fg: var(--ink, var(--fg, #1d1d1b)); --n-acc: var(--accent, #2f5d8a);
    font: 16px/1.55 Georgia, 'Iowan Old Style', serif; color: var(--n-fg) }
  .nldn a { color: color-mix(in srgb, var(--n-acc) 55%, var(--n-fg)) }
  .nldn-back { position: fixed; inset: 0; z-index: 2147483000; background: rgba(10,10,8,.45); display: grid; place-items: center;
    padding: 16px; animation: nldn-in .35s ease }
  .nldn-card { max-width: 560px; width: 100%; max-height: calc(100vh - 32px); overflow: auto; background: var(--n-bg); color: var(--n-fg);
    border-radius: 12px; padding: 26px 26px 20px; box-shadow: 0 30px 80px rgba(0,0,0,.4); border-top: 4px solid var(--n-acc) }
  .nldn-card h2 { font: 600 12px/1.2 system-ui, sans-serif; letter-spacing: .14em; text-transform: uppercase; margin: 0 0 12px; color: color-mix(in srgb, var(--n-acc) 55%, var(--n-fg)) }
  .nldn-card p { margin: 0 0 .8em }
  .nldn-row { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; margin-top: 14px }
  .nldn label { font: 14px/1.3 system-ui, sans-serif; display: inline-flex; gap: 8px; align-items: center; cursor: pointer }
  .nldn button { font: 600 14px/1 system-ui, sans-serif; padding: 10px 18px; border-radius: 8px; border: 1px solid var(--n-acc);
    background: color-mix(in srgb, var(--n-acc) 24%, var(--n-bg)); color: var(--n-fg); cursor: pointer }
  .nldn button.ghost { background: transparent; color: var(--n-fg); border-color: color-mix(in srgb, var(--n-fg) 30%, transparent) }
  .nldn-strip { position: fixed; left: 50%; bottom: 14px; transform: translateX(-50%); z-index: 2147483000; width: min(760px, calc(100vw - 24px));
    background: color-mix(in srgb, var(--n-bg) 88%, transparent); backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px);
    border: 1px solid color-mix(in srgb, var(--n-fg) 18%, transparent); border-radius: 12px; padding: 12px 14px;
    box-shadow: 0 12px 40px rgba(0,0,0,.22); display: flex; flex-wrap: wrap; gap: 8px 14px; align-items: center;
    font-size: 14.5px; animation: nldn-up .6s cubic-bezier(.2,.7,.2,1) }
  .nldn-strip span { flex: 1 1 280px; opacity: .92 }
  .nldn-strip .acts { display: flex; gap: 8px; align-items: center; flex-wrap: wrap }
  .nldn-strip button { padding: 8px 12px; font-size: 13px }
  @keyframes nldn-in { from { opacity: 0 } }
  @keyframes nldn-up { from { opacity: 0; transform: translate(-50%, 30px) } }
  @media (prefers-reduced-motion: reduce) { .nldn-back, .nldn-strip { animation: none } }
  @media print { .nldn { display: none !important } }`;

  function card(onClose) {
    const back = document.createElement('div');
    back.className = 'nldn nldn-back';
    back.innerHTML = `<div class="nldn-card" role="dialog" aria-modal="true" aria-labelledby="nldn-h">
      <h2 id="nldn-h">A note before you read</h2>${LONG}
      <div class="nldn-row"><label><input type="checkbox" class="nldn-never"> Don't show this again</label>
      <button type="button" class="nldn-ok">Got it</button></div></div>`;
    document.body.append(back);
    const ok = back.querySelector('.nldn-ok'); ok.focus();
    const close = () => { const never = back.querySelector('.nldn-never').checked; back.remove(); onClose(never) };
    ok.addEventListener('click', close);
    back.addEventListener('click', e => { if (e.target === back) close() });
    back.addEventListener('keydown', e => { if (e.key === 'Escape') close() });
  }

  function strip() {
    const s = document.createElement('div');
    s.className = 'nldn nldn-strip'; s.setAttribute('role', 'note');
    s.innerHTML = `<span>${SHORT}</span><span class="acts"><button type="button" class="ghost nldn-more">Read more</button>
      <button type="button" class="ghost nldn-never">Don't show again</button><button type="button" class="nldn-ok">Got it</button></span>`;
    document.body.append(s);
    s.querySelector('.nldn-ok').addEventListener('click', () => { set(sessionStorage, key + '-strip', 'seen'); s.remove() });
    s.querySelector('.nldn-never').addEventListener('click', () => { set(localStorage, key, 'never'); s.remove() });
    s.querySelector('.nldn-more').addEventListener('click', () => {
      s.remove();
      card(never => { if (never) set(localStorage, key, 'never'); else set(sessionStorage, key + '-strip', 'seen') });
    });
  }

  function start() {
    const st = document.createElement('style'); st.textContent = css; document.head.append(st);
    if (mode === 'banner') card(never => { set(localStorage, key + '-banner', 'seen'); if (never) set(localStorage, key, 'never') });
    else setTimeout(strip, 900);
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start); else start();
})();
