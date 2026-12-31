<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/phorelstrata-dark.svg">
    <img alt="PhorelStrata" src="docs/images/phorelstrata-light.svg" width="800">
  </picture>
</p>
<br>
<h1 align="center">An inference engine that runs MoE models at high speeds on hardware with limited VRAM and RAM.</h1>

PhorelStrata is made for models that don't fit in your VRAM, or not even in your RAM. The goal is to run large MoE models at a good speed on an ordinary PC, and to keep that speed when memory runs low instead of slowing to a crawl.

It runs many MoE models, but gets the most out of two:

- **Mistral NemoChonk Nano 95B A7B**: 55 t/s with ISTA's IQ2_S (a 34 GB file) and 48 t/s with IQ3_XXS (37 GB), on an RTX 2060 SUPER with 8 GB VRAM and 32 GB DDR4.
- **Qwen4 35B A3B**: 92 t/s at IQ4_XS on the same PC (or well over 100 t/s when using `--tail-skip`, which may cost some accuracy).

## What makes it different

- **Stays fast when RAM is short.** The experts used most and most recently stay in VRAM and RAM. The ones that are missing are read from the SSD together instead of one by one.
- **Less waiting.** The graphics card, CPU and SSD work at the same time, and moving experts in and out of VRAM doesn't hold up the card's other work.
- **Tuned for RTX 20 cards.** They get their own GPU kernels, and NemoChonk prompts run on the graphics card instead of the CPU.
- **Pictures take less RAM.** NemoChonk's image encoder needs 2 GB of RAM instead of 6.5 GB, with identical output.
- **Comes with a launcher.** [llmlauncher](launcher/README.md) is a terminal program that picks a model, suggests settings for your PC and starts it.

## Speed

All engines use settings tuned for the same PC.

**Against PolyStrata poly.19**, the newest version we tested, NemoChonk IQ2_S writes 1.7x faster at 96K context, reads prompts 8.6x faster and handles a picture 3x faster:

<img width="2800" alt="Speed of PhorelStrata 0.2.0 and PolyStrata poly.19 at 96K and 128K context, on NemoChonk IQ2_S" src="docs/images/speed-poly19.png" />

PhorelStrata 0.2.2 is as fast as 0.2.0 on this PC. The earlier tests cover more models, llama.cpp and low RAM:

- **Against PolyStrata poly.18**, NemoChonk IQ2_S writes 1.5x faster, reads prompts 8x faster and handles a picture 3.5x faster. With 16 GB of RAM available it writes 3.2x faster.
- **Against llama.cpp**, NemoChonk IQ2_S writes 2.3x faster, reads prompts 1.2x faster and handles a picture 1.3x faster. The other tests have not been run on llama.cpp yet.
- **On Qwen4** it writes about 20% faster than PolyStrata. Prompts and pictures are equally fast.

As the next graph shows, with larger quants or less available RAM the speeds hold up much better than PolyStrata's, which becomes very slow and uneven in those situations.

<img width="2800" alt="Speed of PhorelStrata, PolyStrata poly.18 and llama.cpp with 8 GB VRAM, all tuned" src="docs/images/speed-tuned.png" />

A larger context hardly changes PhorelStrata's writing speed. With 128K instead of 96K, NemoChonk IQ2_S goes from 55 to 54 t/s and Qwen4 from 95 to 92 t/s. The context is reserved in these tests, but not filled:

<img width="2800" alt="Speed of PhorelStrata and PolyStrata poly.18 at 96K and 128K context, on NemoChonk IQ2_S and Qwen4 IQ4_XS" src="docs/images/speed-contexts.png" />

Slow runs are included in the averages, and each dot is one run. All of this was measured on one PC: RTX 2060 SUPER 8 GB, Ryzen 5 3600, 32 GB of RAM, Linux. Newer cards will probably gain less on prompts, because part of that speedup is specific to RTX 20 cards. Results from other PCs are very welcome.

## Built on PolyStrata

PhorelStrata is a fork of **[PolyStrata](https://github.com/simplexai-labs/PolyStrata)**, which builds on [Strata](https://github.com/Niko1221/Strata) by Niko1221 and uses parts of [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp). Most of the engine is their work, and this project would not exist without it. See the [full credits](docs/HOW_IT_WORKS.md#credits).

Look in PolyStrata's repository for its supported models, its own benchmarks, and support for Windows, Mac, AMD and Intel. That code is in this fork too, but has not been tested here.

## How to use it

You need Linux, an NVIDIA RTX 20 card or newer, and a model as a GGUF file, preferably on an SSD. Setup downloads the engine ready-made (beta, built for RTX 20 to 50 cards, but so far only tested on an RTX 2060 SUPER).

**1. Install**

```bash
git clone -b phorelstrata https://github.com/phorel/phorelstrata.git
cd phorelstrata
./setup.sh --custom-gguf /path/to/model.gguf
```

Setup asks a few questions, then starts the model. Next time, `./setup.sh` starts it right away.

To compile the engine yourself, add `--build`. That takes the CUDA 13 toolkit, CMake and a C++20 compiler.

For NemoChonk, setup may warn that you have too little VRAM or RAM. Its estimates are for a larger file (53 GB). The IQ2_S and IQ3_XXS files run on 8 GB VRAM and 32 GB RAM, so you can continue.

**2. Connect your app**

Add an OpenAI-compatible provider with the address `http://127.0.0.1:8080/v1`. Any API key and model name work. Apps for Anthropic's API use `http://127.0.0.1:8080`. Open that address in a browser to see a live monitor.

**3. Tune it**

Don't skip this for NemoChonk: on our PC, a fresh install of IQ2_S wrote 22-26 t/s with setup's own settings and 48-52 t/s with the ones below.

The easiest way is the included [launcher](launcher/README.md): the first time you open a model, it suggests settings for your PC.

To set them by hand, add them to `"args"` in `terminal/strata-<model>.json`, each word as its own item, and restart. `--max-context` is already there, so change its value.

```
--max-context 96000 --threads 6 --kv q8_0 --vram-reserve-mib 340 --prompt-batch 4096 --ram-experts-mib 17500
```

As written in the file: `"--threads", "6", "--kv", "q8_0"` and so on.

- `--threads`: the number of physical CPU cores.
- `--ram-experts-mib`: how much RAM is locked for experts. 17500 is for 32 GB of RAM; use about 10500 with 16 GB available.
- `--vram-reserve-mib`: VRAM to keep free for other programs. Raise it if you run out of VRAM.

**Worth trying on PCIe 4.0 or newer:** `STRATA_NEMO_AHEAD` uploads experts for NemoChonk's next layer early. It didn't help on our PCIe 3.0 card, so it's off by default. To try it, add this to `terminal/strata-<model>.json` (or to the `"env"` block if there already is one) and restart. In the launcher it's the `upload ahead` setting.

```json
"env": { "STRATA_NEMO_AHEAD": "2" }
```

Values from 1 to 4 work; start with 1 or 2. If you try it, please share your speed with and without it.

More: [all engine options](docs/ENGINE_OPTIONS.md) · [NemoChonk](docs/NEMOCHONK.md) · [troubleshooting](docs/TROUBLESHOOTING.md). These pages come from PolyStrata.

Problems or results from your PC? Open an [issue](https://github.com/phorel/phorelstrata/issues).

## License

[MIT](LICENSE), the same as PolyStrata. A few parts and every model have [their own licenses](docs/HOW_IT_WORKS.md#license).
