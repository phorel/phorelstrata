# llmlauncher - A convenient model starter that remembers your settings, calculates and prefills optimal settings, and loads the model with PhorelStrata, PolyStrata or LLama.cpp.

Pick a gguf, adjust the tunables, start the inference server. Optionally start a second,
smaller model beside it.

```bash
./llmlauncher              # browse, tune, launch
./llmlauncher --dry-run    # print the command instead of running it
```

One program now owns the whole launch: it reads what the gguf says about
itself, renders and validates the settings, writes the per-model conf, tells pi
what is about to be serving, and builds the llama-server command line. The
shell launcher it grew out of is kept in `deprecated/`, along with the TUI that
used to front it — see [Related](#related).

Built with Textual.

## The screens

**Model list** — every model, grouped, with its name, its note, quant, measured
tok/s (`t/s`, from `Ctrl+B` on the settings screen), size on disk, `MTP` / `vision` / `no table` where they apply, when it was downloaded, and when it was last
launched. `↑↓` to move, `Enter` to configure, `f` to favorite, `s` to sort,
`/` to filter, `Ctrl+C` / `Ctrl+V` to copy one model's settings onto another,
`d` to delete a model, `q` to quit.

**Copy settings** (`Ctrl+C` on a model, then `Ctrl+V` on another) writes every
setting of the first into the second's conf, engine included, except its name,
group and note, its alias, and the files chosen for that one model (projector
and vision switch, DFlash drafter, PolyStrata draft model, n-gram table). It
does not change "last used".

**Delete** (`d`) asks first, listing the files, then deletes the model's
weights, every shard of a split model. The projector, its saved settings,
name, group and note stay, so the same file downloaded again comes back as it
was.

```
   group               name                     note             quant       size   has       last used
   Qwen3.8 Flash-Next  GSQ-RCO-Coder (ISTA)                      IQ1_M       54.4 G           39m
                       Gyro-S                                    TQ1_0       54.5 G           42m
                       Gyro-Coder               QFN fast: 26t/s  TQ2_0       19.9 G no table  42m
 *  MoE ~80B           Qwen3-Coder-Next                          UD-Q2_K_XL  24.9 G           4d
 *  MoE ~35B           Cyber-Tiel-Coder-35B-A3B                  UD-Q4_K_M   20.6 G           1d
 *                     Occult-Nail-1.0-35B-A3B  UD-Q4_K_XL  20.8 G vision    2d   Great banter model for chatbot
    dense, small       unbound-e4b              i1-Q4_K_M    4.9 G           4w
```

Only files you can launch are listed: the second and later shards of a split
model and importance-matrix files are left out, and a split model's size is all
its shards together. "Downloaded" is the file's modification time (the newest
shard's), so a file made here shows when it was made.

**Setup** (`F2` on the model list) says where the engines and the models folder are, and what the PC has. It opens by
itself when no engine or no model is found. `F3` searches the home folder, `/opt` and `PATH` for PhorelStrata, llama.cpp
and RustingStrata; it fills blank rows and lists other copies under them. `F4` reads the graphics card, VRAM, RAM, CPU
cores and the kind of drive the models are on, from `nvidia-smi`, `/proc` and `/sys`. `F5` saves to
`~/.config/llama-launch/setup.json`. Only engines that are there are offered on the settings screen.

**Autofill** (`F6` on the settings screen) suggests the settings that depend on the PC: engine, context, CPU threads,
GPU and CPU layers, memory limits, and for NemoChonk the prompt batch and the RAM held for experts. It is offered once
by itself for a model without saved settings, and can be repeated at any time. It lists each change with the old value
and the reason; `Space` unticks a row, `Enter` applies the rest, `Esc` changes nothing. Values come from the setup
screen, and from detection where a field there is blank. "measured" means tested on an RTX 2060 SUPER with 32 GB of
RAM; everything else is an estimate. Settings it does not list are left as they are.

**File picker** (`Enter` on the projector, draft and n-gram table rows) browses
folders: `Enter` opens a folder or chooses a file, `../` or `Backspace` goes up,
`Esc` cancels. It starts beside the model, or where the chosen file is, and can
leave the models folder. Only files that fit the row are listed, with quant,
architecture, size and download date; the n-gram table row lists every gguf but
projectors, since the table often sits in a later shard.

**Name** is the file name without its folder, quant tags and shard numbers,
and without the `Qwen3.8-Flash-Next` prefix in that group, which the group
already says. The quant tags (`UD-Q4_K_XL`, `i1-Q4_K_M`, `TQ1_0`) get a column
of their own, which is what tells two copies of one model apart. The name the
file gives itself (`general.name`) is not used: in this collection it is as
often the base model's or the quantizer's name, or a training leftover
(`Hf_Raw_Model`, `Src`), as it is the model's. Type a better name into the
`name` field on the settings screen; the help pane beside it shows the file
name, `general.name` and the source repo the file records, when it records one.

**Group** is Qwen3.8 Flash-Next by architecture, and otherwise MoE or dense by
the weight count, which is summed from the tensor shapes in the file's header
(MoE to the nearest 5B; dense under 15B is "small"). Groups with the biggest
models come first; inside a group, favorites, then the most recently launched,
then by name. Type a group into the `group` field to move a model, or a new one
to start a group.

**Sort** (`s`) cycles grouped, recent (the old order: favorites, then last
launched), name, size and downloaded (newest first), and is remembered in `~/.config/llama-launch/view.json`.
**Filter** (`/`) keeps the models matching every word typed, in the name, file
name, quant, group, `general.name` or note; `Enter` opens the highlighted one,
`↓` goes back to the list, `Esc` clears the filter. The cursor follows the
model when the list re-sorts under it, rather than staying on the row number.

**Notes** are free text you write on the settings screen — what a model is
good at, how fast it felt, what it fell over on. The note shows in the list
right after the model's name, so a narrow terminal still has it, collapsed to one line and truncated to 44 characters. It is
saved as you type, not on launch: a note is an annotation, so writing one
should not require starting a server, and `Ctrl+R` does not clear it.

Favorites live in `~/.config/llama-launch/favorites`, one name per line, notes
in `~/.config/llama-launch/notes.json` and typed names and groups in
`~/.config/llama-launch/labels.json` — all outside the per-model conf.
A model can be marked or annotated before it has ever been launched, and prose
never reaches a file that is meant to stay shell-sourceable. The last-used time
needs no storage at all: the conf is written at launch and at no other time, so
its mtime already is the answer.

**Settings** — a form on the left, an explanation of whatever has focus on the
right:

```
 Kwaipilot_KAT-Coder-V2.5-Dev-IQ4_XS.gguf  17.5 G · 40 layers · MoE / 256 · saved settings loaded

 Weights and memory                                    │ server slots   -np
 ──────────────────────────────────────────────────    │
 context           64000                               │ How many requests can be decoded at the
 gpu layers        99                                  │ same time. Your chatbot, productivity app
 cpu MoE layers    34                                  │ and pi each hold a slot while they are
 load mode         ◂ auto ▸                            │ being answered; a request arriving past
 fit to memory     ◂ on ▸                              │ the last free one waits.
 MemoryMax         27G                                 │
 MemoryHigh        26G                                 │ 3 covers those three clients. More slots
                                                       │ buy no speed — they all share one GPU —
 KV cache and throughput                               │ they only avoid queueing…
 ──────────────────────────────────────────────────    │
 K cache type      ◂ q8_0 ▸                            │
 unified KV        ◂ on ▸                              │
 server slots      3                                   │
```

`↑↓` moves between fields, `←→` cycles the enum fields, typing edits a text
field, `Ctrl+↑↓` scrolls the help pane, `F5` launches, `Ctrl+B` measures the speed, `Ctrl+R` resets to
defaults, `Esc` goes back and saves what changed (without counting as a launch
in "last used"; a value that fails its check is not saved, and says so).

**Measure t/s** (`Ctrl+B`) starts the server with the settings on screen
(without the second model), streams one 2600-token coding reply and times it
from token 1500 on, once MTP or the drafter and the caches have warmed up. The
result goes to `~/.config/llama-launch/bench.json` and the list's `t/s` column.
The port has to be free: a server already answering there is not this model.
`Esc` during the measurement stops it and its server.

**Calibrate** (`Ctrl+K`) is in the footer only for an engine that has a
calibration: strata (either build), and PolyStrata for a Flash-Next/Qwen4
(`qwen4exp`) file with a setup config. It runs inside the same RAM cap as a
launch, shows the engine's latest output line, keeps the whole output in
`~/.config/llama-launch/calibrate-<model>.log`, and `Esc` stops it. The GPU has
to be free.

- strata: `rustingstrata calibrate --model M --ctx N --backend B [--kv K] [--vram-margin MB] [--ple TABLE]`
  (`calibrate_argv`; `--ple` with the fork only, upstream's calibrate has none). It searches the prefill chunk, MTP
  drafts per step and the short-prompt threshold for up to 30 minutes and writes
  `~/.cache/rusting_strata/strata-<model>.json` (`strata_calibration`), which both builds read for what the command
  leaves out. So the `prefill chunk` row left blank takes the calibrated chunk. MTP is always passed (`--mtp N`,
  N = `draft tokens` or 1; off is `--mtp 0`), so the calibration's draft count is not used: on Qwen4 IQ4_NL it chose
  0 from 64-token greedy prose, where one draft served code about 12% faster.
- PolyStrata: setup's own `--calibrate` step (`setup.calibrate_config` on the `terminal/strata-*.json` the launcher
  starts from), 15-30 minutes. It measures the PCIe share, spec-min-p, CPU workers and the adaptive expert tier,
  writes them into that config's args, which launches keep unless a row overrides the same flag (`spec min p`), and
  remembers them in PolyStrata's settings file.

The help is a pane rather than a line beside each row because an explanation
worth reading is longer than a terminal row, and only one field is being
changed at a time. Every field ends with a recommendation — a plain one where
there is a right answer, and a per-use-case one where there is not: the
sampling fields give separate numbers for coding, general and creative work,
and note that a model card's own recommendation beats all of them. Below 100 columns it moves to the bottom of the screen
instead of the right-hand side. Headings are ruled off, and a heading whose
rows are all hidden is hidden with them — Vision on a model with no projector,
the second model's settings while it is switched off.

Enum fields are a flat cycler rather than a dropdown on purpose: Textual's
`Select` opens an overlay that swallows `↑↓`, which fights moving between rows.

Everything is validated before launch — an unusable value names the field and
blocks the launch instead of failing later inside llama-server. That includes a
projector file that does not exist while vision is on, which llama-server would
otherwise accept by quietly starting without vision, and a second model sharing
the main model's port.

## Parameters

| Group | Exposed |
|---|---|
| Weights and memory | engine, context, gpu layers, cpu MoE layers, load mode, fit to memory, MemoryMax, MemoryHigh |
| KV cache and throughput | K/V cache type, unified KV (`-kvu`), server slots (`-np`), flash attention, threads (`-t`), batch (`-b`), ubatch (`-ub`), continuous batching, MTP drafting, DFlash drafter, draft tokens (`--spec-draft-n-max`) and min draft (`--spec-draft-n-min`) |
| Prompt cache and long chats | prompt caching, prompt cache RAM (`-cram`), cache reuse, context shift, keep tokens, sleep when idle |
| Sampling | temperature, top-k, top-p, min-p, repeat penalty, seed, n-predict |
| Server | host, port, alias, jinja templates, Qwen4 template (stock / sharp / sharp-noterse: `--chat-template-file`, or for PolyStrata a `tokenizer-<choice>` folder beside the pack's tokenizer; files in `models/templates/qwen4-sharp`), Inkling template (stock / sharp / sharp-terse, the same way; files in `models/templates/inkling-sharp`), NemoChonk template (stock / terse: the model's own with [`templates/nemochonk-terse/terse.jinja`](templates/nemochonk-terse) in front, PolyStrata only; the terse text is by Peculiar Ragdoll, from [Qwen-Sharp-Chat-Templates](https://huggingface.co/peculiar-ragdoll/Qwen-Sharp-Chat-Templates)), keep reasoning, reasoning budget (`--reasoning-budget`), budget message (`--reasoning-budget-message`), reasoning effort (`--reasoning-effort`) |
| Vision | vision on/off, mmproj projector file; with upstream strata: vision on CPU; with polystrata: vision `cpu`/`off` and image tokens (the vision section of PolyStrata's config) |
| Second model | on/off, model, alias, port, context, gpu layers, cpu MoE layers, threads, server slots, sleep when idle, flash attention, jinja, vision + mmproj |

A blank optional field means **the flag is not passed at all** and llama.cpp
keeps its own default, rather than freezing today's default into every launch.

`--mlock` and `--no-mmap` are deprecated in this build — they set the same
thing as `--load-mode`, which is exposed, so the cycler carries all six modes
(`auto`, `none`, `mmap`, `mlock`, `mmap+mlock`, `dio`) instead.

`MTP drafting` sits in the throughput group: multi-token prediction heads that
ship inside the model itself draft the next few tokens, and llama.cpp turns
them on with `--spec-type draft-mtp`. There is no second file to load. Its two
size knobs appear only while it is on: `draft tokens` is how many tokens are
drafted per pass (llama.cpp's default is 3, and it is clamped to the model's
own head count — the help pane says how many this gguf declares), and
`min draft` discards a draft shorter than N rather than paying for a
verification pass over a one-token guess.

`DFlash drafter` (llama.cpp only, empty) is a separate small model that drafts
a block of tokens per pass from the main model's hidden states. Enter browses
for draft files, starting in the model's own folder (architecture `dflash`,
`eagle3` or `gemma4-assistant`, or a file holding only the MTP layers), Delete or Backspace clears it; it becomes `--spec-type draft-dflash -md <file>`. It
must be the drafter trained for that model. `draft tokens` and `min draft`
apply to it too, and the launch is refused if MTP drafting is also on.

`keep reasoning` sits in the Server group because it is a chat-template
setting, not a sampling one: `--reasoning-preserve` keeps the reasoning of
earlier assistant turns in the prompt instead of only the last one. It is
**off by default and off means no flag at all**, which leaves the template's
own default alone — `--no-reasoning-preserve` would be a third thing, forcing
it off. Only some templates honour it, and the header line says which.

## Unified KV and server slots

These two interact, and getting it wrong is silent.

`-np` (server slots) is how many requests can be decoded at once. `-kvu`
(unified KV) decides whether they share one KV buffer or get one each:

| | per-slot context | memory |
|---|---|---|
| unified on | the whole of `-c` | one shared pool; idle slots are parked in the RAM prompt cache to make room |
| unified off | `-c ÷ slots` | one buffer per slot, reserved whether or not it is in use |

Non-unified is a **partition, not an isolation**: it does nothing about
several clients competing for one GPU, and it cuts everybody's window. The
reason to leave unified on is that any one client can then use the whole
window.

The gotcha is in `tools/server/server.cpp`: when `-np` is not given at all,
llama-server takes its auto path, sets 4 slots **and forces `kv_unified = true`
regardless of what you passed**. A `-no-kvu` on its own is therefore silently
ignored. Server slots defaults to 3 here (one per client) and is always sent,
which is what makes the unified switch mean something.

What actually interferes between several clients is compute — they share one
GPU, and `-cb` batches them together — and prompt-cache churn: slot selection
is longest-common-prefix first, then least-recently-used, and a stolen slot
costs a copy to and from the RAM prompt cache rather than a full re-prefill.
That copy is what `-cram` pays for; it defaults to 8192 MiB inside llama.cpp.

## What is read from the model file

Five things are decided from the gguf, never from the file name:

| | key | effect |
|---|---|---|
| MoE | `*.expert_count` | `--n-cpu-moe` is dropped entirely for a dense model — passing it is what made the 9B models fail to launch; so are `--moe-cache-mib` / `--moe-cache-cpu-share` (rows `MoE cache MiB`, `MoE cache CPU share`, llama.cpp only, hidden for a dense model; the share is passed only with a cache set and must be 0 to 1) |
| MTP | `*.nextn_predict_layers` | `--spec-type draft-mtp` defaults to on |
| layers | `*.block_count` | shown beside `-ngl` and `--n-cpu-moe`, which are both counts of it |
| reasoning preserve | `tokenizer.chat_template` | says whether `--reasoning-preserve` would do anything; never turns it on |
| vision | an `*mmproj*.gguf` beside the weights | `--mmproj <file>` when the vision switch is on, else `--no-mmproj` |

For the model list it also reads `general.architecture` (the Flash-Next group),
`split.no` and `general.type` (shards and imatrix files are not listed), the
tensor names and shapes (the weight count, for the group; a drafter architecture or a file holding only the
MTP layers is not listed, only offered by the draft rows), and `general.name` and the
recorded source URL (shown beside the `name` field).

The layer count is the number `-ngl` and `--n-cpu-moe` are measured against,
and it is not guessable from the size or the name: the 35B models here have 40
layers, the 27B models have 65. It appears in the settings header, the model
pickers, and the help pane of both fields that count layers.

Name sniffing would have been useless for MTP: of the five MTP-capable models
in this collection, **none** has "MTP" anywhere in its file name. Unlike the
`--n-cpu-moe` clamp, MTP is only warned about rather than forced off when the
gguf declares no heads — it can only be on because you asked for it.

Preserving reasoning is a property of the jinja chat template, not of the
weights: llama.cpp decides it by rendering the template with
`preserve_thinking` / `clear_thinking` / `truncate_history_thinking` /
`drop_thinking` bound and seeing whether an older turn's reasoning survives
(`common/jinja/caps.cpp`). Rendering jinja here would mean shipping a template
engine, so what is read out of the gguf is whether the template mentions any of
those four names — i.e. whether it has a **switch**, which is the thing the
flag can actually move.

That is a slightly different question from llama.cpp's, and the two answers
were compared over all 20 models here by calling
`common_chat_templates_get_caps` on each template directly: 19 agree, and the
one that does not is instructive. `Unsloth-Ornith-1.5-35B` writes every earlier
turn's `reasoning_content` unconditionally, with no variable guarding it —
llama.cpp reports the capability, and llama-server prints its
`--reasoning-preserve` hint, but the flag has nothing to switch. So a model
with no switch may still preserve reasoning on its own; the header therefore
says "template has a preserve-reasoning switch", not "preserves reasoning".

`--no-mmproj` is passed explicitly when vision is off, because llama.cpp
otherwise loads a projector it finds sitting beside the weights.

**The switch and the file name are separate settings.** `vision` turns it on
and off; `mmproj` remembers which file, and keeps remembering it while the
switch is off — otherwise turning vision off means retyping the name to turn it
back on. Both rows are hidden entirely for a model with no projector beside it.

With polystrata, images go through PolyStrata's own encoder
(`PolyStrata-next/terminal/engine-poly/strata-vision`, built once with its setup and
`--vision cpu`). The `vision` row there is `cpu` or `off`, `cpu` by default for
a model with a projector: the launcher then writes a `vision` section into the
server's config, with the encoder on the CPU so it takes no VRAM from the
experts. `image tokens` caps what one picture becomes (300 by default,
PolyStrata's own CPU default; blank is no cap). Without the encoder or the
projector file the model starts text-only, with a message.

Confs written before the switch existed said "vision off" by emptying the file
name, so an absent `VISION` key is read as on when a name was saved and off
when it was not. Either way the name is restored from the folder, so an old
"off" conf comes back as a switch you can flip.

## The second model

A small model beside the main one — a voice decoder, an embedder, a fast
summariser. Switch it on in the last section, pick the gguf from the same list
(`Enter` on the `model` row), and the rest of the section configures it.

Both run as their own llama-server on their own port, **inside one systemd
scope**:

```
systemd-run --scope --user -p MemoryMax=27G -p MemoryHigh=26G \
  bash -c "trap 'kill 0' INT TERM; llama-server -m main.gguf … --port 8080 & \
                                    llama-server -m tiny.gguf … --port 8081 & wait"
```

One scope, because the interesting resource is the pair: `MemoryMax` has to
cover both or the cap means nothing, and `kill 0` in the trap means Ctrl+C
stops both rather than leaving one holding a port. With the second model off,
the command is a single llama-server with no shell in the middle, exactly as
before.

Two servers rather than llama-server's router mode, which would put both behind
one port and pick by model name. The router refuses any request that does not
name a model (`model name is missing from the request`), where a single-model
server ignores the name and serves what it has — that would have quietly broken
whichever client omits it. Two ports change nothing for the clients already
pointed at 8080.

The second model gets its own everything except load mode and fit, which are
properties of this machine rather than of one model. Its defaults are chosen
for a helper rather than a main model:

| | default | why |
|---|---|---|
| port | 8081 | must differ from the main model's; checked before launch |
| context | 8192 | every token is KV cache RAM taken from the main model |
| threads | 2 | the two servers share the same cores; the big one needs them |
| server slots | 1 | a voice or embedding call is short, and queueing costs less than splitting its context |
| sleep when idle | 600 | frees the weights after ten idle minutes and reloads on the next call |

`--sleep-idle-seconds` is where sleeping earns its keep: a helper that runs for
a few seconds an hour gives its RAM back the rest of the time, and a small
model reloads fast enough that the caller barely notices. The main model is
usually better left resident, so its own sleep field is blank by default.

Its layer count, MoE/dense kind and projector are read from its gguf the same
way as the main model's, so `cpu MoE layers` appears only if it is MoE and the
vision rows only if it has an mmproj — which is also how an audio projector
gets loaded, llama.cpp calling both kinds of sidecar an mmproj.

The choice is saved in the **main** model's conf: "when I run KAT, also run the
voice model" is a property of that pairing, not of the small model.

## Where the models live

`~/AI/models` when that directory exists, otherwise `llama.cpp/models`;
`LLAMA_MODEL_DIR` overrides both. One level of subdirectories is scanned, so a
model may live in a folder of its own:

```
~/AI/models/
  Qwen3.8-27B-UD-IQ4_XS.gguf          flat: fine, but no vision
  gemma-vision/
    gemma-3-12b-Q4_K_M.gguf           picked up as gemma-vision/gemma-3-12b-Q4_K_M.gguf
    mmproj-F16.gguf                   found automatically
```

A folder is only needed when a model has an mmproj, because that is the case
the flat layout cannot express: two models in one directory cannot both claim
"the mmproj file next to me". A projector is therefore **only** looked for in a
directory the model has to itself — never in the shared root.

Models in `llama.cpp/models` are covered by that repo's `.gitignore`, which
means `git clean -xfd` in the source tree deletes them. Moving them out is a
rename on the same filesystem, so it costs nothing:

```bash
mkdir -p ~/AI/models && mv ~/AI/llama.cpp/models/*.gguf ~/AI/models/
```

Saved settings survive the move: a conf is keyed by the model's name, and a
model at the root of the models directory has the same name in either place.

## Where settings come from

Later beats earlier:

1. the field defaults below
2. what the gguf says — the `--n-cpu-moe` clamp, MTP, the projector
3. `~/.config/llama-launch/<model>.conf`, written at each launch
4. whatever you change on the settings screen

| Field | Default |
|---|---|
| context | 55000 |
| gpu layers | 99 |
| cpu MoE layers | 34 on MoE models, dropped entirely on dense ones |
| server slots | 3 |
| unified KV | on |
| temperature | 0.6 |
| port | 8080 |
| alias | empty; filled with the model's file name at launch |
| MemoryMax / MemoryHigh | 27G / 26G |
| n-predict | -1, i.e. generate until the context fills |
| MTP | on when the gguf declares MTP heads, else off |
| keep reasoning | off — the flag is not passed |
| fit to memory | on, which is llama.cpp's own default |
| prompt caching | on |
| context shift | off, which is llama.cpp's own default |
| vision / mmproj | on with the `*mmproj*.gguf` beside the weights, if the model has a folder to itself |

Memory values take a suffix; a bare number is read as gigabytes. `20` becomes
`20G`, never twenty bytes — which systemd would accept and then kill the scope
the moment the model started loading.

The conf is written at launch, not after a clean run — llama-server holds the
foreground until you stop it, so there is no "after". A split that made the
server die is therefore still remembered; delete the file to reset it. The
model list marks which models have saved settings.

Confs carry `CONF_VERSION=2`. A conf without it was written by the old shell
launcher, which always wrote `PARALLEL=` and usually left it empty — empty
there was not a decision, it meant "let llama-server pick", which is exactly
the case that silently forces unified KV on. Those confs take the new default
of 3 instead; everything else in them still loads unchanged.

## Dense vs MoE

`--n-cpu-moe` only means anything for a Mixture-of-Experts model. Passing it to
a dense one — any of the 9B models here — is what made those fail to launch.

The expert count is read straight out of the gguf header rather than guessed
from the filename, the row is not rendered at all for a dense model, and the
clamp runs in the command builder as well, so neither a conf saved from a MoE
model nor an edited conf can reintroduce the flag. `0` is not the same as
absent: the flag is appended only when it applies.

## n-predict is a fallback, not a ceiling

`-n` caps a reply only for clients that do not ask for a limit themselves. From
`tools/server/server-context.cpp`:

```cpp
// the per-request limit takes priority over the global one
slot.n_predict_max = task.params.n_predict != -1 ? task.params.n_predict : params_base.n_predict;
```

pi always sends `max_tokens` — that is the `maxTokens` written into
`models.json` — so `-n` never shortens a pi reply. It only applies to `curl`,
the built-in web UI, and anything else that omits a limit. The default is `-1`
for that reason: a task that needs a very long answer should not be cut off by
a number chosen months ago.

The same is true of temperature and the other sampling fields: they are
defaults for clients that send none.

## Two things it does on purpose

**Launching rewrites pi's model entry** in `~/.pi/agent/models.json`, because
all four of its fields have to agree with the server or pi misbehaves quietly
rather than loudly:

| field | set to | why |
|---|---|---|
| `id` | the alias, or the model's file name if you left it blank | llama.cpp ignores the `model` a client sends and serves whatever it has, so a mismatch breaks nothing — it just lies, which is how the ornith/KAT confusion survived for two weeks |
| `contextWindow` | `-c` | pi packs a request up to this size and llama.cpp silently drops whatever will not fit |
| `maxTokens` | ~90% of `-c`, rounded down to a round number | the reply comes out of the same window, so it cannot be the whole of it |
| `input` | `["text", "image"]` when the launch loads a projector (vision on with an mmproj; on polystrata, vision `cpu` with its encoder built), else `["text"]` | pi drops images it reads (screenshots, renders) unless the model lists `image`, and a server without a projector rejects them |

The write is atomic (temp file, then rename), touches only those four keys,
and does nothing when the values already match. A missing `models.json` is
skipped. It fails the launch rather than warning, because you are still in the
editor and can fix it on the spot. The second model is not written to pi: pi
talks to the main one. `--dry-run` writes nothing.

**Launching also writes opencode's entry** in
`~/.config/opencode/opencode.jsonc`, under `provider.llamacpp.models`, because
opencode lists models from its config rather than asking the server:

```jsonc
"<alias>": {
  // written by llmlauncher, replaced on the next launch
  "name": "<alias>",
  "modalities": { "input": ["text", "image"], "output": ["text"] },   // only when the launch serves images, as for pi
  "limit": { "context": <-c>, "output": <same ~90% as pi's maxTokens> }
}
```

The comment is the ownership mark. Only marked entries are updated or removed:
the one for the launched model is kept and every other marked one is dropped.
A hand-written entry (no mark) is never touched, also when it has the launched
id; then nothing is written for it, so its sampling options stay in force. The
provider's `name` is changed from `llama.cpp` to `local`, only if it still
reads `llama.cpp`. The file is edited as text, so comments, formatting and
everything else in it stay byte for byte. Same rules as pi otherwise: atomic,
no write when nothing changes, skipped when the file or the `llamacpp` provider
is missing, a failure fails the launch, the second model is not written, and
`--dry-run` writes nothing.

The alias field starts **empty** for a model you have not launched before.
Seeding it from pi's current `id` only ever inherited the previous model's
name, which is the failure it was meant to prevent.

**`systemd-run --scope` caps RAM** at `MemoryMax`. A bad `-ngl` / `--n-cpu-moe`
split then evicts the model instead of taking the desktop down with it.

## Engine: strata

`engine` on the settings screen chooses what serves the model. `llama.cpp` is
llama-server and the default. `strata` starts RustingStrata
(`target/release/rustingstrata` in `LLM-TOOLS/rustingstrata-src/repo`, branch `gyro`, a Rust engine
patched for the RTX 2060 SUPER's sm_75) with the same host and port, so pi,
opencode and web chats connect exactly as before. The command is built by
`strata_argv`:

```
rustingstrata serve --model M --gpu --backend cuda|vulkan --ctx N --addr HOST:PORT --temp T [--ple TABLE] [--kv q8] [--mtp [N]] [--ngram [N]] [--lora FILE:SCALE]... [--parallel N] [--ram-margin MB] [--max-ram MB] [--allowed-hosts NAMES] [--preserve-thinking false] [--fixed-experts] [--llama-numerics] [--chunk N] [--vram-margin MB] [--threads] [--seed] [--top-k] [--top-p] [--cache-ram] [--max-tokens N] [--default-think]
```

- `strata build` (`STRATA_BUILD`, fork) picks the binary: `fork` is the one above; `upstream` is upstream main
  (`LLM-TOOLS/rustingstrata-src/upstream`, a worktree of the same clone on local branch `local/effort-default`: origin/main
  82f5c9b, which has Qwen4's own chat template and `reasoning_effort` that the 1.5.0 tag lacks, plus an uncommitted
  `serve --reasoning-effort` default for requests that name none; built with `cargo build --release --locked`). The
  `reasoning effort` row passes it. Upstream runs Turing without the fork's patches, Qwen4 with its MTP head, and
  Flash-Next/Qwen4 with slots. For upstream `strata_argv` passes `--mtp N` always (`--mtp 0` when off, since a blank
  `--mtp` there means its calibrated count), `--think false` when `think by default` is off (upstream thinks by
  default) instead of `--default-think`, never `--ngram`, plus `--alias`. Upstream-only rows: `lookup drafter`
  (`STRATA_SPEC_TYPE`, `--spec-type`), `lookup draft max` (`STRATA_SPEC_NMAX`, `--spec-draft-n-max`), `fast CPU
  experts` (`STRATA_FAST_CPU`, `--fast-cpu`), `thinking budget` (`STRATA_THINK_BUDGET`, `--thinking-budget`),
  `presence penalty` (`STRATA_PRESENCE`); it also takes the llama.cpp rows `min-p`, `repeat penalty` and `sleep when
  idle` (`STRATA_UP_USES`, the last as `--auto-unload`), and `vision` / `mmproj` as `--mmproj FILE`, or
  `--mmproj none` when vision is off (left out, upstream loads any `mmproj*.gguf` beside the weights). `vision on CPU`
  (`STRATA_VISION_CPU`, off; shown with vision on) prefixes `env STRATA_VISION_CPU=1`, which keeps the image encoder
  on the CPU instead of strata's GPU. The fork has no vision. `KV cache type` offers q4 and q2, refused for the fork.
  Measured on Qwen4-35B-A3B IQ4_NL, 96000 context, 6 threads: fork 45 tok/s, upstream `--mtp 1` 49; 12 threads cost
  the fork about 15%. Upstream warns when the model is not calibrated: `rustingstrata calibrate --model FILE` once per
  model tunes chunk, MTP and the short-prompt threshold for runs that leave those blank.
- MoE models only. A dense model must fit in VRAM whole, so the launch is
  refused for one (`collect`).
- The llama-server-only rows are hidden (`STRATA_UNUSED`), not cleared.
- `n-predict` (`NPREDICT`, -1) passes `--max-tokens` when not -1. Unlike llama.cpp's `-n`, strata's option is a ceiling for every request as well as the default. Strata has no reasoning budget message.
- A Qwen3.8-Flash-Next file (`general.architecture` `qwen4exp`, read by `gguf_info`) starts from `FLASH_NEXT`: strata, context 8192, 12 threads, chunk 512, VRAM margin 384, the values measured here. The info pane adds the measurement to those rows (`FLASH_NEXT_NOTES`). A saved conf still wins; ctrl+r resets to these defaults.
- `think by default` (`STRATA_THINK`, off) passes `--default-think`. Strata turns thinking off unless the request sets `enable_thinking`; llama.cpp follows the template. Shown only for strata.
- `KV cache type` (`STRATA_KV`, f16) passes `--kv q8` when set to q8: half the KV cache, so more experts fit in VRAM, for about 6% slower generation at 32k. Strata has one format for K and V; the llama.cpp K/V rows stay hidden. Shown only for strata.
- `n-gram drafting` (`STRATA_NGRAM`, off) passes `--ngram`: when the last 8 tokens occurred earlier in the context, the 3 tokens that followed are drafted and verified in one pass. 50 to 73 tok/s on a file rewrite; costs about 190 MB of VRAM, about 7% on text with no repeats. Output is unchanged. Shown only for strata.
- `prefill chunk` (`STRATA_CHUNK`, empty) passes `--chunk`: prompt tokens per pass. Empty leaves strata's calibrated value, else 4096. Qwen3.8-Flash-Next wants 512: at 4096 its prefill scratch takes 1425 MB of VRAM (412 experts on the GPU), at 512 it takes 265 MB (1115 experts). Shown only for strata.
- `VRAM margin` (`STRATA_VRAM_MARGIN`, empty) passes `--vram-margin`: MB left free after placing experts, 512 when empty. 256 put about 160 more Flash-Next experts on the GPU; the speed difference was inside the noise, and the GSQ-RCO Coder ran out of VRAM at 256 (2.9K-token prompt, 32K context), so Flash-Next defaults to 384. Shown only for strata.
- `n-gram table` (`STRATA_PLE`, empty) passes `--ple` with a file picked from the model list. Shown only for a Qwen3.8-Flash-Next file whose header has no `per_layer_token_embd.weight` (`Model.needs_ple`, the -noPLE Gyro downloads), and the launch is refused until one is chosen. The info pane warns that the answers match the full download only when the table is byte-for-byte the one that download ships: Gyro-S ships its own 4-bit rounding, Gyro-M and Gyro-L the Q8_0 table. Nothing in a table-less file records which, so neither strata nor the launcher can check it.
- More strata rows, each shown only for strata and passing nothing when blank or at strata's default:
  `GPU backend` (`STRATA_BACKEND`, cuda/vulkan), `LoRA adapters` (`STRATA_LORA`, `file:scale` comma separated, a bare
  file name from the models folder; checked before launch), `RAM margin` / `RAM cap` (`STRATA_RAM_MARGIN`,
  `STRATA_MAX_RAM`, MB), `fixed experts` and `llama numerics` (parity runs), `n-gram length` (`STRATA_NGRAM_N`, the
  N of `--ngram N`, shown with n-gram drafting on), `keep thinking` (`STRATA_PRESERVE`, on; off passes
  `--preserve-thinking false`), `allowed hosts` (`STRATA_ALLOWED_HOSTS`, for the chat page under a LAN or Tailscale
  name).
- `server slots` (`STRATA_PARALLEL`, blank = 1) passes `--parallel`. The llama.cpp row stays hidden: its default
  of 3 would give each slot a full-context KV cache (3 slots at 55000 context left 141 MB for experts, 19 tok/s).
  Hidden for Flash-Next on the fork, which refuses to run it with slots (hyper-connections, PLE); shown for upstream.
- The fork samples with temperature, top-k, top-p and seed only; it has no min-p, repeat or presence penalty, so
  those rows stay hidden for it.
- Measured on Nail-Qwen3.6-35B-A3B-MTP-UD-IQ4_XS at 55000 context with MTP:
  39 to 60 tok/s generation, against 32 for llama.cpp with `--n-cpu-moe 32`.
- The model id strata reports is the file name; it ignores the model name a
  client sends, so the alias only matters to pi.
- If it is not built: `cargo build --release --locked` in the repo directory.

## Engine: polystrata

`polystrata` starts PolyStrata's Python server (`PolyStrata-next/terminal/serve/server.py`, a sibling of `llama.cpp` and
`LLM-TOOLS`, with its own `.venv`) in front of `engine-poly/strata-poly`. Install it once with PolyStrata's
`setup.sh` (see its `docs/AI_SETUP.md`); the launcher does the per-model part itself in `poly_argv`:

- It writes `~/.config/llama-launch/polystrata-<file stem>.json`, the config the server reads (exe, args, tokenizer,
  model name, port, host), and starts `server.py --engine strata --config <that> --port N` in the same systemd scope as
  the other engines.
- NemoChonk (`nemochonk`) runs on the fork since the 2026-12-26 merge. `POLY_UP_ARCHS = {"nemochonk"}` sends it back to
  the release in `PolyStrata-upstream/PolyStrata`, which has its own `PolyStrata-data`. RAM for experts locks that much
  of the file in RAM: 17500 with a prompt batch of 4096 measured best on 32 GB.
- It extracts the tokenizer with `tools/strata_tokenizer.py` into `PolyStrata-data/packs/launcher-<stem>` the first
  time. A pack PolyStrata's setup made for the same file (`packs/*-<stem>`) is reused, keeping its learned expert
  profile.
- Refused at launch: a dense model, an architecture outside `POLY_ARCHS` (qwen35moe, gemma4, glm5-next, deepseek4,
  lfm2moe, flint, kolibri1, nemochonk) other than Qwen4, PolyStrata not installed, a q8_0 KV on Gemma 4 or int8 on any other architecture.
- Only `POLY_SHARED` of the shared rows show: engine, context (`--max-context`), host, port, alias, MemoryMax/High
  and the second model. Sampling is the client's, as with the PolyStrata server itself.

`PS_KV` defaults to 8-bit (`Model.defaults`): q8_0, or int8 for qwen4exp and gemma4.

New rows, all prefixed `PS_`, all passed only when set unless noted: CPU threads, KV cache type
(`--kv fp16|q8_0|int8|int8k`), KV whole, VRAM reserve, VRAM pool, prompt batch (Flint starts at 2048, what
PolyStrata's setup chose on this card), draft block (off passes `--no-draft`), draft model (hidden, and not sent, for a file with its own MTP layer, except Qwen4 on strata-poly, where a standalone `mtp-*.gguf` replaces the file's own MTP layer and the picker lists only MTP files; for Inkling 2 the picker lists only DSpark drafters, the ones with a Markov head, and `*DFlash2*.safetensors` files), window (`--window`),
lookup (`--lookup`, n-gram guesses), tail skip (qwen35moe starts at 6, setup's value for Qwen3.6; Inkling 2 at 4),
attn requant and loop bf16 (Inkling 2 only, start at q5_k and on: setup's settings for a card that holds only part
of the experts; `--attn-requant`, `--loop-bf16`), expert swaps,
RAM experts MiB, lock experts, prompt checkpoints, conversation cache, parallel requests (`"parallel"` in the
config), reasoning budget (`reasoning_budget_tokens` in the config, the server's default thinking budget; blank
still caps thinking at about 75% of the request's max_tokens; 0 is no budget, not no thinking), reasoning effort (`reasoning_effort` in the config: none turns thinking off, else minimal (Inkling 2 only), low, 0.5 (Inkling 2 only, written as a number), medium or high; NemoChonk has only low, high and max; default writes nothing), fit max tokens and idle unload seconds (server options in the config). Also written to the config, each left out when unset so the server's default applies: keep thinking (`preserve_thinking`), drop oldest turns (`drop_oldest`), truncate middle (`truncate_middle`), reasoning loop (`reasoning_loop_recovery`: off, stop, recover) and anthropic thinking (`anthropic_thinking`: model, on_request). The info pane has the details.

MTP window (`PS_MTP_WINDOW`, `--mtp-window`, MTP drafting on) and MTP confidence (`PS_MTP_CONF`,
`STRATA_POLY_MTP_CUM_SCALE` in the config's `env`, Qwen4 with an MTP window over 4). A blank MTP window
sends 8 for Qwen4 (upstream's own default is 4 on Turing, slower here), nothing for other models. Rollback rows from dec15: DenseTc scratch kept
(`STRATA_POLY_DENSE_TC_KEEP=0` when off) and deferred GR write (`STRATA_POLY_DEFER_GR=0`), Qwen4 only.

The "PolyStrata tuning" section (strata-poly only, all blank or off by default, which passes no flag): cold expert LUT (`--cold-lut`, or `--cold-q2-lut` for q2), defer rank (`--defer-rank`), layer split, experts on CPU, stage MiB, stage ahead, stage read MiB, stage ring (`--stage-ring 1`), prompt tile WMMA2 (`STRATA_PF_WMMA2=1` in the config's `env`), CPU share, cache bias, skip weight, checkpoint every, parked chats, park from tokens, draft vocab, no CUDA graphs and any NUMA node.

Sampling rows (`PS_TEMP`, top-k, top-p, min-p, repeat penalty, presence penalty, seed) fill the config's `sampling`
block, the default for requests that send no value of their own. The llama.cpp sampling rows are hidden under this
engine. Blank rows are left out: Qwen3.6 and Flash-Next then get PolyStrata's built-in model-card values (picked by
thinking state), other architectures run greedy. Flint therefore starts at 1.0 / 0.95 / 20, its card's values.
Ranges are checked on launch: top-k 1 to 64, top-p above 0 up to 1, min-p 0 to 1.

**Flash-Next (`qwen4exp`, Swift and other fine-tunes)** runs on PolyStrata's other engine, `engine/strata`, from a
pack and a run config (`strata-*.json` in `PolyStrata-next/terminal` whose `--native` is this gguf; setup writes one
with `./setup.sh --custom-gguf <folder> --no-start`, or it is written by hand). The engine is built here for sm_75 and
also reads the Gyro trellis files. The older `PolyStrata` install was retired on 2026-12-02. A Flash-Next file with a
config defaults to the polystrata engine, otherwise to strata. `poly_flash_argv` copies the config, and replaces only the flags a row covers; a blank row keeps setup's value and
`setup` on the on/off rows does the same. The launch is refused with the setup command if no such config exists.
Rows shown for it: context, KV type (fp16, int8, q4_0, k8v4; 8-bit by default), MTP window (`--spec`), MTP min prob (`--spec-min-p`),
MTP 4-bit (`--mtp-q4`), MTP draft vocab (`--mtp-draft-vocab`, a `data/draft_vocab_<name>.bin` of the install), lookup (`--suffix-draft`), prefill chunk, expert cache, expert profile (setup, or learn/use a
`polystrata-<model>-profile.bin` in the config folder via `--expert-profile-save`), EXPDEC kernel (`STRATA_EXPDEC=1` in the config's `env`, which the server hands the engine), KV grow, mmap experts, prompt checkpoints, conversation
cache, parallel requests, reasoning budget, fit max tokens, idle unload.

**Qwen4 (`qwen4exp` whose `general.name` starts with Qwen4, `Model.is_qwen4`)** runs on strata-poly by default
(`Qwen4 engine` row, `PS_Q4_ENGINE`: strata-poly, or native for the Flash-Next path above with setup's pack; `poly_flash`
decides). PolyStrata-next is on branch `local/upstream-qwen4` (origin/main merged 2026-12-06), which has upstream's
Qwen4 support on strata-poly. The config gets `"arch": "qwen4exp"` and `"drafting"` (mtp, dflash2 or off), which the
server uses for its drafter choice and Qwen4's effort words. Rows for it:
- `drafter` (`PS_DRAFTER`, with the draft block on): mtp (the draft model row's `mtp-*.gguf` when set,
  else the file's own MTP layer) or dflash2 (`--draft-model PolyStrata-data/drafters/qwen4-dflash2`, RadixArk's
  drafter, fetched with `hf download RadixArk/Qwen4-35B-A3B-Dflash2 model.safetensors config.json`; refused at launch
  when missing). Window (`--window`) and draft vocab apply to either.
- KV cache type fp16, q8_0 or q4_0 (an int8 saved for the native engine is sent as q8_0).
- `n-gram table` (`STRATA_PLE`), shown for every Qwen4: passed as `--ple-gguf` (upstream strata-poly), read in place
  of a missing last shard (two-shard splits only) or of the file's own table. Required when the last shard is missing; blank otherwise keeps the file's own table. Used to run
  unsloth's BF16 table (`BF16/Qwen4-35B-A3B-BF16-00003-of-00003.gguf`, 41 GB) under any quant; pair it with PLE direct.
- Loop adapter (`--loop-adapter`, path under the models folder or absolute), loop passes, LoopCD hidden (also Inkling 2),
  LoopCD reference.
- PolyStrata tuning rows (upstream 2026-12-06, not measured here): `PLE direct` (`--ple-direct`); with the draft block
  on, `draft head` (`PS_DRAFT_HEAD`: q4 sends `--draft-head-q4`, 2bit puts `STRATA_QWEN4_DRAFT_HEAD2=1` in the config's
  `env`, MTP only) and `draft vocab file` (`--draft-vocab-file`, 106k = `data/draft_vocab.bin`, else
  `data/draft_vocab_<name>.bin`; hidden with the 2bit head, and the `draft vocab` row is hidden and not sent while it is
  set, because the engine refuses those pairs). `--kv nvfp4` is not offered: it needs SM80+.
- Upstream speedups that are default-on since 2026-12-09 (row off writes `=0` into the config's `env`, on writes nothing): fused MoE kernels (`STRATA_POLY_MOE_FUSED`), and for Qwen4 fast GR combine (`STRATA_POLY_GR_FAST`) and expert doorbell (`STRATA_QWEN4_BELL`); with drafting on, multi-row doorbell (`STRATA_POLY_BELL_MULTI`); async expert return (`STRATA_POLY_ASYNC_RETURN`), VRAM reclaim (`STRATA_POLY_TRIM_STACK`); with DFlash2, early commit (`STRATA_POLY_DF2_EARLY_COMMIT`) and, with draft head q4, fused top-K (`STRATA_POLY_DF2_FUSED_TOPK`). Measured: none moves output beyond run-to-run noise. `prompt int8` (`--prompt-int8`, Inkling 2, Gemma 4, Qwen4 on RTX 20) stays off: it does move output.
Rows for every strata-poly model where they apply: BasinKV (`--basinkv`, Qwen4, qwen35moe, clover and Inkling 2; with
hot tokens, cold blocks, index quest/sphere, host format int8/wht_int4, quest alpha, sphere beta; the KV type row is
hidden and not sent while it is on), KV resident cells (`--kv-resident`), stage next layer (`--stage-next 1`, with stage
ring), pin CPU threads (`--pin-workers`).
Rows from upstream 2026-12-10/11 (not measured here; defaults send nothing): BasinKV hot type (`--basinkv-hot-quant
q8_0`, not Inkling 2), conv. disk MiB (`--conversation-cache-dir ~/.config/llama-launch/polystrata-conv/<stem>` and
`--conversation-cache-disk-mib`, with a conversation cache), checkpoint format (`--checkpoint-dtype bf16`), parallel
drafting (`--batch-mtp off|auto|on`, parallel >= 2 with MTP drafting), cache bias rank (`--cache-bias-from-rank`,
Qwen4/qwen35moe with a cache bias), tail renorm (`--tail-renorm`, with tail skip or skip weight), draft snapshots
(`--snap-dtype`, Qwen4 drafting), draft cache boost (`--draft-cache-boost`, MTP drafting). Server rows, also on the
Flash-Next engine: effort position (`effort_position`; default lets the server pick, `end` for qwen4exp) and tag loop
guard (`degenerate_loop_guard: false` when off).

Measured here on Flint-40B-Official-UD-Q4_K_XL with "tell me a story", 300 tokens: 44 tok/s at a context of 110000 and
58-59 tok/s at 32768, so the context takes VRAM that would otherwise hold experts.

## Related

`deprecated/` holds what this replaced:

- `llama-launch.sh` — the original launcher, prompts and all. It still runs
  (`./deprecated/llama-launch.sh -m KAT -y`) and still builds a working
  command, but it knows nothing added since: no second model, no `-np` default,
  none of the prompt-cache or sleep settings, and its `--load-mode` list is the
  short one. Kept because a launcher with no moving parts is worth having if
  the TUI ever breaks.
- `llama-tui.py` — the TUI that used to front it, superseded by
  `llmlauncher`.

Both read the same `~/.config/llama-launch/<model>.conf` files, and confs stay
shell-sourceable for that reason: free text is quoted, and notes live in their
own file rather than in there.
