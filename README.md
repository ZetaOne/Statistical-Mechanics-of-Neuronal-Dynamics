# Statistical Mechanics of Neuronal Dynamics

**The website: https://zetaone.github.io/Statistical-Mechanics-of-Neuronal-Dynamics/**

*Statistical Mechanics of Neuronal Dynamics*: a book for readers with basic statistical mechanics, starting with a primer, on what
statistical physics says about networks of neurons.

## What is on the site

- **The book**: a primer and 14 chapters in four parts (tools; equilibrium: energy landscapes and memory;
  large networks in time; fluctuations and criticality) and 3 appendices; in the browser or as a PDF.
- **Slide decks**, one per chapter, picture first; each remembers the slide you stopped at.
- **The code** behind every figure, to read or download.
- **A study kit**: XPP `.ode` files and executed notebooks.
- **Your reading**, kept in your own browser only: highlights and notes, where you stopped, your
  progress in each deck. Nothing is sent anywhere.

ODE models and moderate networks are simulated with Bard Ermentrout's
[XPPAUT](https://sites.pitt.edu/~phase/bard/bardware/xpp/xpp.html) through [pyauto-xpp](https://zetaone.github.io/pyauto-xpp/); large
stochastic networks with Numba, and the spiking network of Chapter 10 with brian2. Companion book:
[Wilson-Cowan-Notebook](https://zetaone.github.io/Wilson-Cowan-Notebook/). It is one of the
[Books on NLD-Computational-Neuroscience](https://zetaone.github.io/NLD-Computational-Neuroscience/).

## About this repository

The site files here are generated: they are rebuilt from the book's sources, so changes go into
those, not into these files. GitHub Pages publishes the `main` branch.

The sources are in [`source/statmech-neuro/`](source/statmech-neuro/), copied in on every build:

- `book/`: the chapters (Markdown) and the book builder (`build.mjs`, `build_code.py`)
- `figs/`: one script per chapter's figures; `sm_lib.py`, `figkit.py`: the shared model code and plot style
- `decks/`: one slide-deck script per chapter (ManimGX through `sciviz`, the animation tools of
  this project, which are not included here) and `render_all.sh`
- `study/`: the XPP `.ode` files of the study kit and `make_notebooks.py`, which writes its notebooks
- `site/`: this website's builder (`build.py`) and its page assets

Made by [JKG](https://github.com/ZetaOne) + Claude.
