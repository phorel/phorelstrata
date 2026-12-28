# NemoChonk terse block

`terse.jinja` asks NemoChonk for direct, concise answers. It is not a complete chat template: it goes in front of the
model's own one.

## Credit

The terse text is by **Peculiar Ragdoll**, taken from the Qwen4 Sharp chat template (`qwen4/`, v1.0.0) in
[peculiar-ragdoll/Qwen-Sharp-Chat-Templates](https://huggingface.co/peculiar-ragdoll/Qwen-Sharp-Chat-Templates),
licensed Apache-2.0 (see `LICENSE`).

Changed from the original: only the terse block is used, and the code around it is rewritten to work in front of
NemoChonk's Mistral-style template. The wording is the original's.

## Use

In the launcher: Server > NemoChonk template > `terse`. The default, `stock`, leaves the model's template alone.

By hand, with PolyStrata: copy the model's tokenizer folder, paste `terse.jinja` at the very top of the copy's
`chat_template.jinja`, point `"tokenizer"` in the server's config at the copy, and restart the server.

A request can turn it off with `chat_template_kwargs: {"terse": false}`.
