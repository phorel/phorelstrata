# NemoChonk Jack template

`chat_template.jinja` is a complete chat template for NemoChonk, made for coding and agents. It replaces the model's own.

- It tells the model not to write whole files while thinking.
- With tools, it tells the model to edit files directly and to write no text before a tool call.
- It leaves out text that came with earlier tool calls.
- It always asks for `max` thinking. Low and high have no effect.

## Does it think less?

Not always. The author tested the template on its own on an IQ3_XXS file. A long coding task, run twice, took 12% fewer thinking tokens once and 11% more the other time (a third run without the template never finished). A small task took 6% more. An earlier version of the template gave 10% more over 9 runs. It did stop the stray text before tool calls. The large savings on the model page also need the author's changes to the model file. Not measured on PhorelStrata.

## Credit

By **Jonathan Michael Langford** (Jack Kernel), from
[JackAgentLead/NemoChonk-Diet-95B-A7B-K384-GGUF](https://huggingface.co/JackAgentLead/NemoChonk-Diet-95B-A7B-K384-GGUF).
The numbers above are from
[the page of the author's unpruned model](https://huggingface.co/JackAgentLead/Jack-v.3-NemoChonk-95B-A7B-GSQ-IQ3_XXS-GGUF).
It is based on NemoChonk's own template by **Mistral**, as published by
[ISTA-DASLab](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF).

License: Mistral 5 Ecosystem Open-Weight License, a modified MIT license (see `LICENSE.md`). It has extra conditions for
model hosting services and very large companies.

The file is unchanged (SHA-256 starts with `a6569b8e826edb51`).

## Use

In the launcher: Server > NemoChonk template > `jack`. The default, `stock`, leaves the model's template alone. NemoChonk Diet
already has this template inside.

By hand, with PhorelStrata: copy the model's tokenizer folder, replace the copy's `chat_template.jinja` with this one, point
`"tokenizer"` in the server's config at the copy, and restart the server.

**Turning thinking off:** a reasoning effort of `none` or `low` does not work here, and gives `max`. Send
`chat_template_kwargs: {"enable_thinking": false}` instead.
