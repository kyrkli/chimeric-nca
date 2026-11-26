# Chimeric NCA
**Grow, heal and mutate pixel monsters with a Neural Cellular Automaton.**

![An ice imp grows from one cell, its top is mutated into a mushroom cap, its bottom into goblin legs, then its left side heals](docs/figures/demo.png)
*Top: the model. Bottom: the target. Left to right: the grown imp; the top erased and mutated into
a mushroom; the bottom mutated into a goblin; the left side erased and healed.*

A pixel-art creature grows from a single cell. Erase part of it and the erased part either
**heals** or **mutates**: the matching part of another monster grows in its place, so edits
accumulate into chimeras. All of it comes from one small neural network that every cell runs on its
own neighbourhood.

*Research code, work in progress (paper in preparation).*

## How it works

- The canvas is a 32×32 grid of cells. Each cell stores a colour (RGBA) and a few hidden numbers.
- At every step each cell looks only at itself and its 8 neighbours and updates itself with the
  same small neural network. Shapes grow and repair themselves from these local updates alone.
- Each cell also carries a label: which monster it belongs to. Heal keeps the labels. Mutate
  switches them inside the erased area wherever the new monster has pixels, and those cells grow
  the new monster's part.
- All monsters are drawn in the same 32×32 frame, so a part grown in place (a head, legs) fits the
  body around it.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch                  # pick the CUDA / ROCm / CPU build on pytorch.org
pip install -r requirements.txt
```

Tested with Python 3.14 on Linux. Training uses the GPU if PyTorch sees one; the playground runs on
the CPU. `pygame-ce` is a drop-in fork of `pygame` with wheels for Python 3.14.

The sprites are not in the repository: download "64x Tiny Monsters" from pixel-deck.com and unpack
the PNG files into `data/tiny_dungeon_monsters/`.

## Usage

Run the commands from the repository root. Every command lists all its options with `--help`.

**Train** a model on a library of objects:

```bash
python src/main.py train --library data/libraries/v1_three.md
```

Each run gets its own folder `runs/<date>_<library>/` (with `_2`, `_3`, … if it already exists)
containing the checkpoint `nca.pt`; the path is printed at the start. The log goes to the terminal,
keep it with `| tee train.log`.

| Main option | Default | Meaning |
| --- | --- | --- |
| `--library` | required | library file |
| `--steps` | 6000 | training steps |
| `--channels` | 16 | numbers per cell: RGBA + hidden |
| `--hidden` | 128 | width of the update network |
| `--band` | 1 | cells around an edit that may adapt (0 / 1 / 3) |
| `--use-coords` | off | give cells their (y, x) position |
| `--seed` | 0 | random seed |
| `--out` | `runs/` | parent folder for the run |

**Play** with a trained model:

```bash
python src/play.py --ckpt runs/<run>/nca.pt
```

Pick a mode, then drag on the canvas to erase; the mode is applied when you release.

| Input | Action |
| --- | --- |
| left / right drag | erase, then apply the mode / always Heal |
| `H`, `1`…`9` | mode: Heal / Mutate into object k |
| `R` | regrow from a seed |
| `[` `]`, `-` `=` | brush size, speed |
| `Space`, `.` | pause, single step |
| `F` | freeze everything outside the edit (default, as in training) or let the whole canvas update |
| `Z` | show the edit zones (blue: erased, orange: band) |
| `Esc` | quit |

**Demo figure** (growth, two mutations, heal) and **library preview**:

```bash
python src/main.py demo --ckpt runs/<run>/nca.pt --out demo.png
python src/main.py library --library data/libraries/v1_three.md --out library.png
```

## Object libraries

A library is a Markdown file in `data/libraries/`. Each list item `- name` is one object (a sprite
file name without `.png`); the rest of the file is free text. The list order is the object id.

```markdown
- ice-imp
- mushroom-creature
- tiny-goblin
```

A sprite must be 32×32 RGBA, drawn in the shared frame of the pack, with an opaque centre cell
(growth starts there). 60 of the 64 sprites qualify; the four worms do not. A model only knows the
objects it was trained on.

## Project layout

| Path | Content |
| --- | --- |
| `src/main.py` | model, training, edits; `train`, `demo`, `library` commands |
| `src/play.py` | interactive playground |
| `data/libraries/` | object libraries |
| `data/tiny_dungeon_monsters/` | sprite pack (not in git) |
| `runs/` | training runs (not in git) |

## License

Code: MIT (see `LICENSE`). Sprites: "64x Tiny Monsters" by Pixel-Deck.com, used under the pack's own
license and not included in this repository. Figures and trained models depict these sprites.
