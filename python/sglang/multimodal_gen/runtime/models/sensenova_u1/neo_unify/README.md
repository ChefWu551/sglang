# SenseNova-U1 Vendored Model Files

The Python files in this directory are adapted from:

- Repository: https://github.com/OpenSenseNova/SenseNova-U1
- Commit: 2f42002f9b819506c9deb44599f0809e30252aba

They were modified for SGLang multimodal_gen native integration.

## Visual understanding API

The native SenseNova image server also exposes `POST /v1/chat/completions`.
It reuses the loaded model and the existing scheduler. Use a base checkpoint
with visual-understanding support and `--sp-degree 1`. GPU/NPU execution of
this new endpoint still needs validation on a machine with the model weights.

```python
import base64
from pathlib import Path

from openai import OpenAI

client = OpenAI(api_key="EMPTY", base_url="http://localhost:30000/v1")
model = client.models.list().data[0].id
image = base64.b64encode(Path("poster.png").read_bytes()).decode("ascii")
messages = [
    {"role": "system", "content": "Read the image carefully and answer in Chinese."},
    {
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image}"}},
            {"type": "text", "text": "Read the poster text and check for typos."},
        ],
    },
]
response = client.chat.completions.create(
    model=model,
    messages=messages,
    max_completion_tokens=1024,
    temperature=0,
)
print(response.choices[0].message.content)

# Resubmit the full history, including the image, for follow-up questions.
messages.append({"role": "assistant", "content": response.choices[0].message.content})
messages.append({"role": "user", "content": "What is the title?"})
```

HTTP(S) image URLs and base64 image data URLs are accepted. Image parts retain
their positions in the conversation. Messages support an optional initial
system instruction followed by alternating user/assistant turns ending in user.
History is supplied by the client; it is not stored in a server-side session.

| Request option | Native behavior |
| --- | --- |
| `max_completion_tokens`, deprecated `max_tokens` | Map to `max_new_tokens`; the former takes precedence; default 1024 |
| `temperature=0` | Greedy decoding |
| Positive `temperature`, or only `top_p` / `top_k` | Enable sampling; omitted sampling settings use the official VQA defaults, temperature 0.7 and top_p 0.9 |
| No sampling options | Official VQA default: greedy decoding |
| `top_k=-1` | SGLang's disabled top-k maps to the Transformers value 0 |
| `repetition_penalty`, `seed`, `stop` | Native generation penalty, per-request RNG seed, and stop strings |
| `image_url.detail` | Only `auto`; use official native image preprocessing (min_pixels=65536, max_pixels=4194304, upscale=false) |

The first version supports `n=1` and `stream=false`. Tools, structured output,
frequency/presence penalties, other unsupported options, and SP greater than 1
produce explicit errors. Visual requests run separately from dynamically
batched image requests. Image-generation Cache-DiT wrappers are removed before
understanding and can be mounted again by the next image request. Token usage
counts the templated input, including image placeholders, and generated tokens.
Currently merged LoRA weights remain active; this endpoint does not silently
unmerge or switch adapters. Use base weights when checking native VQA parity.

This endpoint provides independent image understanding. Automatic image
correction uses the separate image API path described below.

Run the request, mocked endpoint, and mocked worker-stage tests without GPU
dependencies from the repository root:

```bash
python3 python/sglang/multimodal_gen/test/unit/test_sensenova_u1_vqa.py
```

## Native self-correction

With a U1.6 base checkpoint, both `/v1/images/generations` (JSON) and
`/v1/images/edits` (multipart) accept these model-owned fields:

```json
{
  "self_correction": true,
  "max_correction_rounds": 2,
  "enable_cache_dit": true
}
```

`self_correction` defaults to false. `max_correction_rounds` defaults to 1 and
accepts only 0, 1, or 2. The initial draft counts as an image, so a request
can generate at most three images. Reference images supplied for editing do
not count against this limit. The model may stop earlier; no extra image is
forced to meet the limit. At the cap, execution stops immediately without
another visual review. Reaching the cap does not certify image correctness.

The response contains only the last image. `metadata.self_correction` records
`generated_images`, `max_images`, `correction_rounds_used`, `text`, `text_tokens`,
and `finish_reason` (`stop`, `image_limit`, or `text_limit`). Intermediate images
are not returned or saved by this path. Use a separate zero-round request with
the same seed to capture the interleave path's first draft for comparison.

For the OpenAI SDK, put both fields in `extra_body`. For multipart requests,
send them as form fields or a JSON-encoded `extra_body` form field. The
implementation follows the official `interleave_gen()` path and its generation
system prompt. It does not call the independent visual-chat HTTP endpoint.

Self-correction requires one prompt, one output, and `sp_degree=1`. It
explicitly rejects nonempty `negative_prompt` and `cfg_zero_star`.
Requests with correction disabled retain the regular image path.
Native self-correction follows the request's inference-step count for every
generated image; subsequent images are full generation passes.

Cache-DiT can be enabled per request or inherited from the server's
`SGLANG_CACHE_DIT_ENABLED` default. The first diffusion pass mounts the cache;
subsequent passes refresh the diffusion residual context with the same DBCache
settings after preparing the new prefix. Text and visual review forwards use
native decoder layers, and the autoregressive KV cache is retained across
rounds. The wrapper is removed after the correction request, including on
inference errors. Existing Cache-DiT limitations remain: three CFG branches,
timestep-gated multi-branch CFG, or breakable CUDA graphs disable Cache-DiT
with a warning. Use the default full CFG interval and `img_cfg_scale=1.0`
for two-branch acceleration. Per-request `enable_cache_dit=false` overrides
the server default. Metadata fields `cache_dit_requested` and
`cache_dit_images` report the effective request switch and the number of image
passes with Cache-DiT mounted (not the number of cache hits). The combined path
requires accelerator validation; cache reuse can affect text fidelity.

The official showcase client reads the original prompts from your SenseNova-U1
checkout, saves response metadata and final images, and checks the image cap:

```bash
python examples/usage/sensenova_u1_self_correction.py \
  --official-repo /workspace/SenseNova-U1 \
  --case compare-3 \
  --task generate \
  --size 1536x2720 \
  --steps 50 \
  --max-correction-rounds 1 \
  --baseline
```

Add `--enable-cache-dit` to enable Cache-DiT for both the first-draft and
corrected requests and check that it is mounted for every generated image.

This uses the official SOUL poster prompt with seed 42 and 50 steps, without
prompt enhancement or a distilled LoRA. Use `--task edit` for image editing. The edit
test uses the official before-image plus an explicit correction instruction
and the original prompt. These are implementation checks, not a claim of exact
reproduction of the published showcase or a quality benchmark. `--baseline`
saves a separate zero-round first-draft request; normal use does not need it.
The client explicitly requests PNG and labels pass/fail as API checks, not
image-quality validation. Local CPU-only checks do not verify GPU image quality.

In the user-reported SOUL run on December 3, 2026, one RTX 4090 (49,140 MiB)
with U1.6 BF16, PyTorch 2.13.0+cu130, and Transformers 5.12.1 generated a draft
with a corrupted text line and then an automatic correction to "NESS AND EASE".
The server logged 55.10 seconds for the independent draft request and 124.02
seconds for the full two-image correction request, with reported memory peaks
of 37,212 MB and 46,158 MB. This is one sample per mode, not an average or a
general accuracy claim; the exact checkpoint revision and patched working-tree
revision were not captured. `image_limit` means no final recheck was performed.

Known follow-ups: visual chat currently returns the native think block in
`content`; it does not separate `reasoning_content`. Self-correction metadata
reports generated-image count and text, but not individual phase timings.
Image API usage counts the final delivered image, not all internally generated
images or the review text; do not use it as total internal compute accounting.

### Ascend NPU self-correction

Interleaved generation prepares NPU FIA buffers with the live, unpadded prefix
length of each CFG branch before every image. The original autoregressive KV
cache remains intact for review. Temporary diffusion buffers and their NPU
Graphs are released at each image boundary, including errors; Graph cleanup
synchronizes only when captured entries exist. The request-local noise stream
uses a native-device Generator where supported, otherwise saves/restores
device RNG state between draws so later images use different, reproducible noise.

`SGLANG_SENSENOVA_INTERLEAVE_NPU_FIA=0` disables FIA only for interleaved
generation; the regular image path is unaffected. The default is enabled when
the NPU operator is available; otherwise SDPA is used. This switch is useful
for diagnosing operator-version or sequence-length issues on A2/A3 platforms.
The response and worker log include `npu_fia_images`, the number of generated
images for which FIA buffers were prepared (not a kernel invocation count).

For initial NPU validation, keep `SGLANG_SENSENOVA_NPU_GRAPH=0`, compare
Cache-DiT off/on using the same seed and then test Graph separately. Add
`--enable-cache-dit --require-npu-fia` to the showcase client to require both
accelerators' image-pass counters to match the returned image count.
Neither the new NPU path nor the combination with Graph has been validated
on Ascend hardware yet. Run the small NPU FIA/SDPA comparison and RNG tests
on the target device before production use:

```bash
PYTHONPATH=python python -m pytest -q \
  python/sglang/multimodal_gen/test/unit/test_sensenova_u1.py \
  -k 'interleave or npu_graph_release or randn_fallback or real_cache_dit_wrapper_isolates'
```

```bash
python3 python/sglang/multimodal_gen/test/unit/test_sensenova_u1_correction.py
```
