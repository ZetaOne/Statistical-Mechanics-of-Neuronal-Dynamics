"""book_theme.py -- a book reader in its cover's colours.

The readers of the books (Wilson-Cowan-Notebook, Isochrons-Notebook, and every new one) use pyauto-xpp's
themes through the Display panel. This redefines the Light and Dark themes (and System, which follows
the device) in the cover's colours: the sidebar in the book's cloth with light text, headings and
numbers in the cloth colour (Light) or the foil colour (Dark), kickers and links in the foil. The other
themes are left alone.

    import book_theme
    css = book_theme.css({"cloth": "#33402a", "ink": "#e2a75f"})   # cloth and foil of the cover

Put the result after the theme CSS and the book's own CSS (it must come last).
The colours are the same as in books.py of the NLD-Computational-Neuroscience site.
"""

COVERS = {   # cloth, foil -- keep in step with NLD-Computational-Neuroscience/books.py
    "wilson-cowan": {"cloth": "#33402a", "ink": "#e2a75f"},
    "isochrons": {"cloth": "#1e2c3e", "ink": "#dcbc6c"},
    "statmech": {"cloth": "#2b2338", "ink": "#e6bd8e"},
}


def css(c):
    cl, fo = c["cloth"], c["ink"]
    light = f"""
    color-scheme: light;
    --bg: color-mix(in srgb, {cl} 5%, #fbf9f3);
    --fg: color-mix(in srgb, {cl} 55%, #0b0c0a);
    --muted: color-mix(in srgb, {cl} 55%, #6a6a62);
    --bar: color-mix(in srgb, {cl} 6%, #ffffff);
    --line: color-mix(in srgb, {cl} 20%, #e9e6dc);
    --panel-bar: color-mix(in srgb, {cl} 10%, #f1efe7);
    --panel-bar-active: color-mix(in srgb, {cl} 22%, #ebe8de);
    --accent: {cl};
    --accent-fg: #ffffff;
    --book-kicker: color-mix(in srgb, {fo} 50%, #000000);
    --book-link: color-mix(in srgb, {cl} 80%, {fo} 20%);
    --book-side: {cl};
    --book-side-fg: color-mix(in srgb, {fo} 18%, #f4efe2);
    --book-side-muted: color-mix(in srgb, {fo} 35%, #c9c4b4);
    --book-side-hi: {fo};"""
    dark = f"""
    color-scheme: dark;
    --bg: color-mix(in srgb, {cl} 38%, #0b0c0a);
    --fg: color-mix(in srgb, {fo} 10%, #ece7da);
    --muted: color-mix(in srgb, {fo} 25%, #bdb8ab);
    --bar: color-mix(in srgb, {cl} 55%, #0b0c0a);
    --line: color-mix(in srgb, {cl} 55%, #4a4a44);
    --panel-bar: color-mix(in srgb, {cl} 60%, #2a2a26);
    --panel-bar-active: color-mix(in srgb, {cl} 50%, #4a4a42);
    --accent: {fo};
    --accent-fg: #15140f;
    --book-kicker: color-mix(in srgb, {fo} 75%, #ffffff);
    --book-link: color-mix(in srgb, {fo} 85%, #ffffff);
    --book-side: color-mix(in srgb, {cl} 78%, #000000);
    --book-side-fg: color-mix(in srgb, {fo} 12%, #ece7da);
    --book-side-muted: color-mix(in srgb, {fo} 30%, #a8a397);
    --book-side-hi: {fo};"""
    return _css(light, dark) + readable() + PULSE + MOBILE


def _css(light, dark):
    return f"""
/* ---- the book in its cover's colours (book_theme.py): Light, Dark and System ---- */
:root[data-theme='light'] {{{light}
}}
:root[data-theme='dark'] {{{dark}
}}
@media (prefers-color-scheme: light) {{ :root:not([data-theme]) {{{light}
}} }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme]) {{{dark}
}} }}
:root[data-theme='light'], :root[data-theme='dark'], :root:not([data-theme]) {{
  --paper: var(--bg); --ink: var(--fg); --rule: var(--line); --link: var(--book-link); --accent2: var(--book-kicker) }}
:root[data-theme='light'] #side, :root[data-theme='dark'] #side, :root:not([data-theme]) #side {{
  background: var(--book-side); color: var(--book-side-fg); border-right-color: transparent;
  --ink: var(--book-side-fg); --muted: var(--book-side-muted); --accent: var(--book-side-hi); --link: var(--book-side-hi) }}
:root[data-theme='light'] #side a:hover, :root[data-theme='dark'] #side a:hover, :root:not([data-theme]) #side a:hover {{ color: var(--book-side-hi) }}
:root[data-theme='light'] .deckicon, :root[data-theme='dark'] .deckicon, :root:not([data-theme]) .deckicon,
:root[data-theme='light'] .decklink a, :root[data-theme='dark'] .decklink a, :root:not([data-theme]) .decklink a {{ color: var(--accent-fg) }}
:root[data-theme='light'] .part, :root[data-theme='dark'] .part, :root:not([data-theme]) .part {{ border-top-color: var(--book-kicker) }}
:root[data-theme='light'] main a:not([class]), :root[data-theme='dark'] main a:not([class]), :root:not([data-theme]) main a:not([class]) {{ color: var(--link) }}
:root[data-theme='light'] .chap-head h1 a.decklink-h, :root[data-theme='dark'] .chap-head h1 a.decklink-h,
:root:not([data-theme]) .chap-head h1 a.decklink-h {{ color: var(--accent) }}
:root[data-theme='light'] .cover-title, :root[data-theme='dark'] .cover-title, :root:not([data-theme]) .cover-title {{ color: var(--accent) }}
"""


_THEMED = (":root[data-theme='light']", ":root[data-theme='dark']", ":root:not([data-theme])")


def _rule(sel, body):
    return ", ".join(f"{t} {x.strip()}" for t in _THEMED for x in sel.split(",")) + " { " + body + " }"


_OTHER = ":root[data-theme]:not([data-theme='light']):not([data-theme='dark'])"


def _rule_all(sel, body):
    return ", ".join(f"{_OTHER} {x.strip()}" for x in sel.split(",")) + " { " + body + " }"


def other_themes():
    """The Display panel's other themes (Sepia, Nord, Solarized...): keep their colours, but make the book's
    secondary text, kickers, chapter numbers and slide buttons reach 4.5:1 on them."""
    return f"""
{_OTHER} {{ --muted: color-mix(in srgb, var(--fg) 92%, var(--bg)); --accent2: color-mix(in srgb, #c0407a 32%, var(--fg));
  --book-strong: color-mix(in srgb, var(--accent) 30%, var(--fg)) }}
{_OTHER} #side .tocnum, {_OTHER} .side-title, {_OTHER} .tocnum, {_OTHER} .secnum, {_OTHER} #side a:hover {{ color: var(--book-strong) }}
{_OTHER} .deckicon, {_OTHER} .decklink a {{ background: color-mix(in srgb, var(--accent) 72%, #000); color: #fff }}
{_OTHER} .animtag {{ color: var(--fg) }}
{_OTHER} .kicker, {_OTHER} .pkick, {_OTHER} main a:not([class]), {_OTHER} main p a:not([class]) {{ color: var(--book-strong) }}
{_OTHER} main p.decklink a:not([class]) {{ color: #fff }}
{_OTHER} .ckick, {_OTHER} a.kt, {_OTHER} a.kopen, {_OTHER} main a:not([class]) code {{ color: var(--book-strong) }}
{_OTHER} span.row a:not([class]) {{ color: var(--cb-headfg) }}
{_OTHER} .box-label {{ opacity: 1 }}
{_OTHER} .btn:not(.ghost) {{ background: color-mix(in srgb, var(--accent) 72%, #000); border-color: color-mix(in srgb, var(--accent) 72%, #000); color: #fff }}
.dpanel .seg button[aria-checked='true'] small, .dpanel .seg small {{ color: inherit; opacity: .85 }}
"""


PULSE = """
/* ---- "Read the book": a gentle pulse that invites the reader in (stops on hover and for reduced motion) ---- */
.read-pulse { position: relative; animation: read-pulse 2.4s ease-out infinite }
.read-pulse:hover, .read-pulse:focus-visible { animation: none }
@keyframes read-pulse {
  0% { box-shadow: 0 0 0 0 color-mix(in srgb, var(--accent) 55%, transparent); transform: scale(1) }
  12% { transform: scale(1.035) }
  24% { transform: scale(1) }
  70% { box-shadow: 0 0 0 14px color-mix(in srgb, var(--accent) 0%, transparent) }
  100% { box-shadow: 0 0 0 0 color-mix(in srgb, var(--accent) 0%, transparent) }
}
@media (prefers-reduced-motion: reduce) { .read-pulse { animation: none } }
"""


MOBILE = """
/* ---- phones and small tablets (book_theme.MOBILE) ---- */
.rtools .rt.toc-btn, .side-back { display: none }
.rtools .rt { white-space: nowrap }
@media (max-width: 1100px) {
  .rtools .rt.toc-btn { display: inline-flex }
  body.side-open #side { display: block; position: fixed; top: 0; left: 0; bottom: 0; width: min(86vw, 330px); z-index: 1001;
    overflow-y: auto; overscroll-behavior: contain; box-shadow: 0 0 40px rgba(0,0,0,.45); padding-bottom: 5rem }
  body.side-open .side-back { display: block; position: fixed; inset: 0; z-index: 1000; background: rgba(0,0,0,.45) }
  body.side-open { overflow: hidden }
}
@media (max-width: 600px) {
  .cover-title { font-size: clamp(1.9rem, 8.5vw, 2.6rem); line-height: 1.08; overflow-wrap: anywhere }
  .chap-head h1 { font-size: 1.65rem }
  h2 { font-size: 1.28rem }
  .rtools { gap: 4px; max-width: calc(100vw - 16px) }
  .rtools .rt { padding: 0 9px; font-size: 13.5px }
  main table { font-size: .9em }
  .box { padding: .65rem .8rem }
}
@media (max-width: 420px) { .toc-btn .t { display: none } .rtools .rt { padding: 0 8px; font-size: 13px } }
@media (max-width: 600px) {
  .rtools { overflow-x: auto; scrollbar-width: none; flex-wrap: nowrap }
  .rtools::-webkit-scrollbar { display: none }
  .bar { flex-wrap: nowrap; gap: 8px }
  .bar .brand { min-width: 0; flex: 1 1 auto; white-space: normal; line-height: 1.15; font-size: 14.5px }
  .bar .brand img { flex: none }
  .bar .right { flex: none }
  main, .wrap, ul.flist li { overflow-wrap: break-word; word-break: break-word }
}
@media (pointer: coarse) { .panel a, .panel button, .menu a { min-height: 42px; display: flex; align-items: center } }
@media (pointer: coarse) {
  a.tag, a.kt, .kopen, .act, .cb-copy, .cb-head a, span.row a, .btn, .rtools .rt { min-height: 42px; display: inline-flex; align-items: center }
  #side .toc a { padding-top: .42rem; padding-bottom: .42rem }
  .toc-part > a { padding: .35rem 0 }
}
"""

MOBILE_JS = """<script>
document.addEventListener('DOMContentLoaded', () => {            // book_theme: the contents drawer on small screens
  const side = document.getElementById('side'), tools = document.querySelector('.rtools');
  if (!side || !tools) return;
  const b = document.createElement('button');
  b.type = 'button'; b.className = 'rt toc-btn'; b.setAttribute('aria-expanded', 'false'); b.setAttribute('aria-label', 'Contents');
  b.innerHTML = '&#9776; <span class="t">Contents</span>';
  tools.prepend(b);
  const back = document.createElement('div'); back.className = 'side-back'; document.body.append(back);
  const set = o => { document.body.classList.toggle('side-open', o); b.setAttribute('aria-expanded', String(o));
    if (o) { const cur = side.querySelector('a.hl-here, a[aria-current]'); (cur || side).scrollIntoView({ block: 'center' }) } };
  b.addEventListener('click', () => set(!document.body.classList.contains('side-open')));
  back.addEventListener('click', () => set(false));
  side.addEventListener('click', e => { if (e.target.closest('a')) set(false) });
  addEventListener('keydown', e => { if (e.key === 'Escape') set(false) });
});
</script>"""


def readable():
    """Elements whose colours the book's own CSS fixes for a white page: make them follow the theme.
    (Checked with a contrast audit of every text element, Light and Dark: WCAG AA, 4.5:1.)"""
    rules = [
        ("main .decklink a, main .deckicon", "color: var(--accent-fg)"),
        ("th", "background: color-mix(in srgb, var(--fg) 7%, var(--bg)); color: var(--fg)"),
        ("code", "background: color-mix(in srgb, var(--fg) 8%, var(--bg)); color: var(--fg)"),
        ("pre", "background: color-mix(in srgb, var(--fg) 5%, var(--bg)); color: var(--fg)"),
        ("main a:not([class]) code", "color: var(--link)"),
        (".box.note", "background: color-mix(in srgb, var(--fg) 6%, var(--bg))"),
        ("blockquote", "background: color-mix(in srgb, var(--book-kicker) 9%, var(--bg)); color: var(--fg)"),
        (".animtag", "background: color-mix(in srgb, var(--accent) 18%, var(--bg)); color: var(--fg)"),
        ("a.code", "background: color-mix(in srgb, var(--fg) 9%, var(--bg)); color: var(--fg)"),
        # code blocks keep their own (light or dark) code theme
        (".cb pre, .cb code", "background: var(--cb-bg); color: var(--cb-fg)"),
        ("span.row a", "color: var(--cb-headfg); text-decoration: underline"),
    ]
    out = [_rule(sel, body) for sel, body in rules]
    out += [_rule_all(sel, body) for sel, body in rules]           # the same in every other theme too
    out += [   # code pages (Prism): line numbers and numbers/booleans were too pale on white
        ":root[data-code='light'] .cb-body pre.ln { color: #6e7781 }",
        ":root[data-code='dark'] .cb-body pre.ln { color: #9198a1 }",
        ":root[data-code='light'] .token.number, :root[data-code='light'] .token.boolean { color: #0a7a52 }",
        ".cb-head a, .cb-head .row a { color: var(--cb-headfg); text-decoration: underline }",
    ]
    return "\n/* ---- readability (book_theme.readable) ---- */\n" + "\n".join(out) + "\n" + other_themes()


if __name__ == "__main__":
    print(css(COVERS["wilson-cowan"]))


def fig_swap(figs_dir):
    """<script> for the reader: figures that have a dark version (figs/dark/<name>) are shown in it under
    dark themes (any theme whose color-scheme is dark, and System on a dark device)."""
    import json
    from pathlib import Path
    d = Path(figs_dir) / "dark"
    names = sorted(p.name for p in d.iterdir()) if d.is_dir() else []
    return """<script>
document.addEventListener('DOMContentLoaded', () => {
  const D = new Set(%s);
  const imgs = [...document.querySelectorAll('img[src^="figs/"]')].filter(i => D.has(i.getAttribute('src').slice(5)));
  imgs.forEach(i => i.dataset.light = i.getAttribute('src'));
  const apply = () => {
    const dark = getComputedStyle(document.documentElement).colorScheme.split(' ')[0] === 'dark';
    for (const i of imgs) {
      const s = dark ? 'figs/dark/' + i.dataset.light.slice(5) : i.dataset.light;
      if (i.getAttribute('src') !== s) i.setAttribute('src', s);
    }
  };
  apply();
  new MutationObserver(apply).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', apply);
});
</script>""" % json.dumps(names) + "\n" + MOBILE_JS
