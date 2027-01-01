<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="images/llmlauncher-dark.svg">
    <img alt="llmlauncher" src="images/llmlauncher-light.svg" width="560">
  </picture>
</p>

<h3 align="center">Pick a model, get settings that fit your PC, and start it.</h3>

llmlauncher is a terminal program for running GGUF models on Linux. It finds your models and engines, suggests settings for your hardware, remembers them for each model, and starts the server with **PhorelStrata**, **PolyStrata**, **llama.cpp** or **RustingStrata**. No long commands to remember, and no guessing which options a model supports.

<p align="center"><img src="images/list.png" width="900" alt="The model list, with quant, measured speed, size and features of each model"></p>

## What it does

- **Lists all your models** with their quant, size, measured speed, and whether they have vision or MTP. Sort, filter, mark favorites and add notes.
- **Suggests settings for your PC.** It detects your graphics card, VRAM, RAM and CPU cores, and explains every suggestion before you accept it.
- **Reads the model file** instead of guessing from its name: MoE or dense, number of layers, MTP and vision. Settings that don't apply are hidden.
- **Explains every setting** next to the form, most with a recommendation.
- **Remembers settings per model**, and copies them from one model to another.
- **Measures the speed** of a model with your settings and shows it in the list.
- **Protects your desktop.** A RAM limit stops the model, not the rest of your PC, when memory runs out.
- **Runs a second, smaller model** beside the main one if you want, for example for speech or embeddings.
- **Keeps your coding agents in step.** It updates the local model's name and context size in the configs of pi, opencode and Qwen Code, if you use them.

## Install

You need Linux with systemd, Python 3.10 or newer, [Textual](https://textual.textualize.io), and at least one of the engines. The launcher is part of the PhorelStrata repository:

```bash
git clone -b phorelstrata https://github.com/phorel/phorelstrata.git
cd phorelstrata/launcher
python3 -m venv .venv
.venv/bin/pip install textual==8.2.8
.venv/bin/python llmlauncher
```

This does not build an engine. For PhorelStrata itself, see [how to use it](../README.md#how-to-use-it).

## First start

1. **Setup** opens by itself when no engine or model is found, and later with `F2`. `F3` searches for engines, `F4` detects your hardware and `F5` saves. Fill in your models folder here too.
2. **Pick a model** and press `Enter`. The first time, it offers settings for your PC. `Space` skips a row, `Enter` applies the rest.
3. **Press `F5` to launch.** The server runs in the same terminal, at `http://127.0.0.1:8080/v1` unless you change the port. `Ctrl+C` stops it.

<p align="center"><img src="images/autofill.png" width="760" alt="Autofill: suggested settings with the old value, the new value and the reason"></p>

This example is for a PC with a 12 GB RTX 3060. "measured" means tested on an RTX 2060 SUPER with 32 GB of RAM. Everything else is an estimate, so it's worth trying other values. `Ctrl+B` measures the difference.

## Settings

<p align="center"><img src="images/settings.png" width="760" alt="The settings screen, with an explanation beside the form"></p>

An empty field means the option isn't passed, so the engine uses its own default. Everything is checked before the launch, and a wrong value tells you which field to fix.

## Keys

| Model list | | Settings | |
|---|---|---|---|
| `Enter` | open the settings | `F5` | launch |
| `F2` | setup | `F6` | suggest settings for this PC |
| `/` | filter | `Ctrl+B` | measure the speed |
| `s` | change the sorting | `Ctrl+K` | calibrate, for engines that can |
| `f` | favorite | `F7` | quick tune: try faster settings (PhorelStrata with NemoChonk or Qwen4) |
| | | `Ctrl+R` | back to the defaults |
| `Ctrl+C`, `Ctrl+V` | copy and paste settings | `Left`, `Right` | change a choice |
| `d` | delete the model file, asks first | `Ctrl+Up`, `Ctrl+Down` | scroll the explanation |
| `q` | quit | `Esc` | save and go back |

## Good to know

- **See the command first:** start the launcher with `--dry-run` and it prints the command instead of starting the model.
- **Network access:** by default, only this PC can use the server. To reach it from other devices, set `host` to `0.0.0.0`. There is no password, so only do that on a network you trust.
- **Vision:** put a model and its `mmproj` file together in their own folder, and the launcher finds it.
- **Your files:** settings are in `~/.config/llama-launch`. Delete a model's `.conf` there to start over.
- **Other models folder:** set it in setup, or with `LLAMA_MODEL_DIR=/path/to/models`.

Everything in detail, per setting and per engine: [REFERENCE.md](REFERENCE.md).
