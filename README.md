<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/phorelstrata-dark.svg">
    <img alt="PhorelStrata" src="docs/images/phorelstrata-light.svg" width="800">
  </picture>
</p>
<br>
<h1 align="center">An inference engine that runs MoE models at high speeds on hardware with limited VRAM and RAM.</h1>

PhorelStrata is made for models that don't fit in your VRAM, or not even in your RAM. Its goal is to run large MoE models at good speeds on humble consumer hardware, and to keep that speed when memory runs low instead of slowing to a crawl. It can run strong models on as little as 8 GB VRAM and 32 GB RAM.

It runs many MoE models, but is especially optimized for these two:

- **Mistral NemoChonk Nano 95B A7B**: 55 t/s with [ISTA's](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) IQ2_S (a 34 GB file) and 49 t/s with IQ3_S (40 GB, their largest), on an RTX 2060 SUPER with 8 GB VRAM and 32 GB DDR4. 
- **Qwen4 35B A3B**: 96 t/s at IQ4_XS on the same PC (or well over 100 t/s when using `--tail-skip`, which may cost some accuracy).

## What makes it different

- **Stays fast when RAM is short.** The experts used most and most recently stay in VRAM and RAM. The ones that are missing are read from the SSD together instead of one by one.
- **Less waiting.** The graphics card, CPU and SSD work at the same time, and moving experts in and out of VRAM doesn't hold up the card's other work.
- **Tuned for RTX 20 cards.** They get their own GPU kernels, and NemoChonk prompts run on the graphics card instead of the CPU.
- **Pictures take less RAM.** NemoChonk's image encoder needs 2 GB of RAM instead of 6.5 GB, with identical output.
- **Comes with a launcher.** [llmlauncher](launcher/README.md) is a terminal program that lets you pick a model, suggests settings for your PC, and lets you adjust them before it starts the model. It remembers your settings, can copy them to other models, and has a built-in speed test.

## Speed

All engines use settings tuned for the same PC.

**Against PolyStrata poly.19**, the newest normal release when we tested:

- **NemoChonk IQ3_S** writes 2x faster, reads a 5K prompt 9x faster and handles a picture 4 to 5x faster.
- **NemoChonk IQ2_S** writes about 1.5x faster, reads a 5K prompt 8.5x faster and handles a picture 3 to 5x faster.
- **Qwen4** writes 1.2x faster. Prompts and pictures are equally fast.

<img width="2800" alt="Speed of PhorelStrata 0.2.2 and PolyStrata poly.19 on NemoChonk IQ3_S and IQ2_S and Qwen4 IQ4_XS, at 128K and 256K context" src="docs/images/speed-poly19.png" />

Reserving a larger context costs almost no speed, but filling it does. With 115K tokens in the context, NemoChonk IQ3_S still writes at 33 t/s, where PolyStrata drops to 3 to 13 t/s. One run per engine, except PhorelStrata's 30K step:

<img width="2800" alt="Writing and reading speed of NemoChonk IQ3_S with up to 115K tokens in the context, on PhorelStrata 0.2.2 and PolyStrata poly.19" src="docs/images/speed-filled-context.png" />

**Earlier tests**, with PhorelStrata 0.2.0 and PolyStrata poly.18, also cover llama.cpp and low RAM:

- **Against llama.cpp**, NemoChonk IQ2_S writes 2.3x faster, reads prompts 1.2x faster and handles a picture 1.3x faster. The other models have not been run on llama.cpp yet.
- **With only 16 GB of RAM available**, NemoChonk IQ2_S writes at 36 t/s, 3.2x faster than PolyStrata.

<img width="2800" alt="Speed of PhorelStrata, PolyStrata poly.18 and llama.cpp with 8 GB VRAM, all tuned" src="docs/images/speed-tuned.png" />

The lead varies with the state of the PC: on different test days, NemoChonk IQ2_S wrote 1.4x to 1.8x faster than poly.19.

Slow runs are included in the averages, and each dot is one run. Qwen4 was tested with `--prompt-int8` on both engines, which reads prompts slightly less exactly. All of this was measured on one PC: RTX 2060 SUPER 8 GB, Ryzen 5 3600, 32 GB of RAM, Linux. Newer cards will probably gain less on prompts, because part of that speedup is specific to RTX 20 cards. Results from other PCs are very welcome.

## Built on PolyStrata

PhorelStrata is a fork of **[PolyStrata](https://github.com/simplexai-labs/PolyStrata)**, which builds on [Strata](https://github.com/Niko1221/Strata) by Niko1221 and uses parts of [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp). Most of the engine is their work, and this project would not exist without it. See the [full credits](docs/HOW_IT_WORKS.md#credits).

Look in PolyStrata's repository for its supported models, its own benchmarks, and support for Windows, Mac, AMD and Intel. That code is in this fork too, but has not been tested here.

## How to use it

You need Linux, an NVIDIA RTX 20 card or newer, and a model as a GGUF file, preferably on an SSD. Setup downloads the engine ready-made (beta, built for RTX 20 to 50 cards, but so far only tested on an RTX 2060 SUPER).

**AMD (experimental):** use the same commands. For the RX 9070 series, setup downloads a ready-made engine since 0.3.0 (1.2 GB, needs Ubuntu 24.04, Fedora 40, Debian 13 or newer). For other Radeon cards it compiles the engine, which takes 10-20 minutes the first time and may download about 10 GB of AMD's tools. We haven't run either on an AMD card yet, so please [tell us how it goes](https://github.com/phorel/phorelstrata/issues). PolyStrata's [AMD page](docs/AMD_HIP.md) lists the supported cards.

**1. Install**

```bash
git clone -b phorelstrata https://github.com/phorel/phorelstrata.git
cd phorelstrata
./setup.sh --custom-gguf /path/to/model.gguf
```

Setup asks a few questions, then starts the model. Next time, `./setup.sh` starts it right away.

To compile the engine yourself, add `--build`. That takes the CUDA 13 toolkit, CMake and a C++20 compiler.

For NemoChonk, setup may warn that you have too little VRAM or RAM. Its estimates are for a larger file (53 GB). The IQ2_S, IQ3_XXS and IQ3_S files run on 8 GB VRAM and 32 GB RAM, so you can continue.

**2. Connect your app**

Add an OpenAI-compatible provider with the address `http://127.0.0.1:8080/v1`. Any API key and model name work. Apps for Anthropic's API use `http://127.0.0.1:8080`.

**3. Watch it work**

Open **http://127.0.0.1:8080** in a browser to see the speed, memory use and recent requests live. It's a monitor, not a chat page: to chat, connect an app as in step 2.

<img width="1280" alt="The monitor page while NemoChonk IQ2_S is writing on an RTX 2060 SUPER" src="docs/images/monitor.png" />

**4. Tune it**

Don't skip this for NemoChonk: on our PC, a fresh install of IQ2_S wrote 22-26 t/s with setup's own settings and 48-52 t/s with the ones below.

The easiest way is the included [launcher](launcher/README.md): the first time you open a model, it suggests settings for your PC.

To set them by hand, add them to `"args"` in `terminal/strata-<model>.json`, each word as its own item, and restart. `--max-context` is already there, so change its value.

```
--max-context 96000 --threads 6 --kv q8_0 --prompt-batch 2048 --ram-experts-mib 17500
```

As written in the file: `"--threads", "6", "--kv", "q8_0"` and so on.

- `--threads`: the number of physical CPU cores.
- `--ram-experts-mib`: how much RAM is locked for experts. 17500 is for 32 GB of RAM; use about 10500 with 16 GB available.
- `--prompt-batch`: how many tokens of a prompt are read at once. We benchmarked with 4096, but that takes more VRAM while reading, so 2048 is the safer choice on 8 GB cards. Before 0.2.3, 4096 could fail with "no VRAM for a prompt's buffers" when other programs used VRAM too.
- `--vram-reserve-mib` (not in the line above): VRAM to keep free for other programs. The engine picks a value itself; raise it if you run out of VRAM.

**Worth trying on PCIe 4.0 or newer:** `STRATA_NEMO_AHEAD` uploads experts for NemoChonk's next layer early. It didn't help on our PCIe 3.0 card, so it's off by default. To try it, add this to `terminal/strata-<model>.json` (or to the `"env"` block if there already is one) and restart. In the launcher it's the `upload ahead` setting.

```json
"env": { "STRATA_NEMO_AHEAD": "2" }
```

Values from 1 to 4 work; start with 1 or 2. If you try it, please share your speed with and without it.

More: [all engine options](docs/ENGINE_OPTIONS.md) · [NemoChonk](docs/NEMOCHONK.md) · [troubleshooting](docs/TROUBLESHOOTING.md). These pages come from PolyStrata.

Problems or results from your PC? Open an [issue](https://github.com/phorel/phorelstrata/issues).

## License

[MIT](LICENSE), the same as PolyStrata. A few parts and every model have [their own licenses](docs/HOW_IT_WORKS.md#license).

Made by [phorel](https://phorel.net).
