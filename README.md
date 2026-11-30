# V12

A Blender add-on that turns a request in plain words into a short plan, shows the plan, and carries it out with Blender's own tools. Everything it makes is ordinary Blender data that can be opened and edited by hand.

**The planner thinks. Jev decides. Blender executes. Nothing is generated that cannot be edited.**

- The **planner** is a language model on the same computer, run by Ollama (`qwen3.8:27b` by default). It splits the request into steps and fills in the numbers.
- **Jev**, TypeSafe's fast classifier, makes every choice that has a fixed set of answers: which tool, which part of a model, which setting. Its confidence decides whether a step may run by itself or waits for approval.
- **Blender** does the work, through 56 tools written for V12, a settings layer that can change any value Blender lists, and Blender's own mesh and UV commands. No model ever writes code that runs.

## In this repository

| Path | What it is |
|---|---|
| `v12_assistant.py` | The add-on: one file, installed in Blender from Edit › Preferences › Add-ons › Install from Disk. Version 0.22.0. |
| `docs/` | A plain-language guide to V12, published with GitHub Pages: how it works, what it can do, real use, every version, testing, setup, limits and a glossary. |
| `tests/` | The rule tests and planning checks, run with Blender as a Python library. See [tests/README.md](tests/README.md). |

The history of `v12_assistant.py` has one commit per kept version, from 0.1.0 to 0.22.0, each titled with its version and what it changed. The guide's "Every version" page explains each one in plain words.

## Requirements

Blender 4.2 or newer (used on 5.3), Ollama with the planner model, and a Jev key from OpenRouter or TypeSafe. The guide's "Install and use" page has the steps.

## Licence

GNU General Public License v3. The guide's typefaces (Archivo, Literata, JetBrains Mono) are under the SIL Open Font License; their licences are in `docs/fonts/`.
