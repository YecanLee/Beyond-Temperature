# Beyond Temperature: Hyperfitting as a Late-Stage Geometric Expansion — Project Page

Project page for the ICML 2026 paper *"Beyond Temperature: Hyperfitting as a Late-Stage
Geometric Expansion"* (Meimingwei Li, Yuanhao Ding, Esteban Garces Arias, Christian Heumann).

Built on the [Academic Project Page Template](https://github.com/eliahuhorwitz/Academic-project-page-template)
(adopted from [Nerfies](https://nerfies.github.io)). Static HTML/CSS/JS — no build step.

## Structure

```
.
├── index.html                 # the whole page (edit this)
├── .nojekyll                   # tells GitHub Pages to serve files as-is
├── README.md
└── static
    ├── css/                    # bulma + template styles; custom rules at the bottom of index.css
    ├── js/                     # carousel/slider + index.js helpers (copy-bibtex, scroll-to-top)
    ├── images/                 # all paper figures (figure1..6 + per-model appendix figures) + favicon
    └── pdfs/                   # Beyond_Temperature_Hyperfitting_ICML2026.pdf (the camera-ready)
```

## Preview locally

Any static server works. From this folder:

```bash
python3 -m http.server 8000
# then open http://localhost:8000
```

(Opening `index.html` directly with `file://` mostly works too, but a local server avoids
CORS quirks with the carousels.)

## Deploy on GitHub Pages

This page is configured for the repository **`YecanLee/Beyond-Temperature`**, served at
**`https://YecanLee.github.io/Beyond-Temperature/`** (that URL is already hard-coded into the
`og:`/`twitter:`/`citation_pdf_url` meta tags and the JSON-LD).

Pick one of:

1. **Project repo, /docs folder** — copy these files into a `docs/` folder of `Beyond-Temperature`,
   then in *Settings → Pages* set *Source = Deploy from a branch*, *Branch = main*, *Folder = /docs*.
2. **Project repo, root** — push these files to the repo root and set *Folder = / (root)*.
3. **Dedicated `gh-pages` branch** — push these files to a `gh-pages` branch and select it in Pages.

The included `.nojekyll` keeps GitHub Pages from running Jekyll (so `static/` is served verbatim).

> If you deploy to a **different** URL than `https://YecanLee.github.io/Beyond-Temperature/`,
> do a find-and-replace of that string in `index.html` so the social-preview and Google Scholar
> meta tags stay correct.

## Links wired up

- **Paper** button → camera-ready PDF on OpenReview (`https://openreview.net/pdf?id=ttOGqk77go`).
- **OpenReview** button → forum / reviews page (`https://openreview.net/forum?id=ttOGqk77go`).
- **Code** button → `https://github.com/YecanLee/Beyond-Temperature`.
- **BibTeX** button → jumps to the citation block (one-click copy).
- A local copy of the camera-ready lives in `static/pdfs/` and is referenced by the
  `citation_pdf_url` meta tag (same-origin, which Google Scholar indexes most reliably). No visible
  button points to it; it is crawler-facing. Delete it if you prefer to rely solely on OpenReview.

## Optional / remaining tweaks

- **Author links** — only the first author (Meimingwei Li → GitHub) is linked. To add personal
  pages for the others, wrap each name in `<a href="…" target="_blank" rel="noopener">…</a>` in the
  `publication-authors` block.
- **BibTeX page numbers** — `volume = {306}` is set; add `pages = {…}` once PMLR assigns them.
- **Social preview image** — `og:image`/`twitter:image` currently point at `figure1.jpg`. For a
  crisper card, drop a 1200×630 `static/images/social_preview.png` and update those two tags.
- **X/Twitter handle** — the twitter card has no `@handle` (omitted). Add `twitter:site` /
  `twitter:creator` meta tags if you want attribution on shares.

## License

Page source is licensed under
[CC BY-SA 4.0](http://creativecommons.org/licenses/by-sa/4.0/) (inherited from the template).
