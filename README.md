
---

## Fleet fork status (ops_rec lane) — updated 2026-12-13

This is **alexcasper/rec**, the ops_rec lane's working fork of Recursive's `rec`
inference engine, ported and tuned for the fleet's AMD stack (dusk gfx1150 /
dawn gfx1103, llama.cpp alongside). **How far we got:**

**Proven end-to-end (AMD):**
- Full engine port to ROCm/Vulkan on RDNA3+ (gfx1103 dawn, gfx1150 dusk) with
  the megakernel lineage kept on fp32-KV (alex decision, 2026-12-08).
- CPU smoke lane: tiny config **1,478 tok/s** decode; Flint-shaped mid config
  **2.8 tok/s** (CPU is correctness-only, never serving).
- **Flint production serving on dusk :8080** (llama.cpp, UD-Q3_K_XL 18.5 GB):
  prefill 68.9 / decode 31.1 tok/s @ 8k ctx (2026-11-13 baseline); ~10.2 tok/s
  when co-tenant llama-servers share the iGPU — the multi-tenant sharing
  penalty is a known, characterized issue.
- INT4/INT8 KV-tier program: g64-int8 tier **adopted** (rec-7wr, frozen-eval
  gate PASS, kernel dump-verified exact, +0.96%); fp8 KV variant deferred
  (RDNA4/gfx1201 only, rec-18h — reopen when albion/R9700 returns).
- Q4 requant path: publisher-GGUF coupling dissolved — Q4 requant loads on
  gfx1150 without the 36 GB re-download (local llama-quantize, 33.1 GiB Q4_K_M
  in 165 s).

**Where it stands now:**
- Serving torch-floor on the 890M already beats the ported-kernel CPU floor;
  the megakernel race is vs llama.cpp+ROCm on the dGPU/iGPU hosts.
- Remaining beads: rec-wzc (XDNA2 NPU chunked-GDN spike — blocked, unblock
  condition = NPU toolchain access on dusk Strix Point), rec-18h (parked,
  RDNA4), rec-dw5 (distill-repair, parked).
- **Active thrust (2026-12-13):** Qwen4-35B-A3B Q4 replaces Flint on
  dusk :8080 (ops_flint runs the cutover + quality agreement); ops_rec owns
  the serving-performance engineering — llama.cpp tuning sweep for the Q4 on
  gfx1150, the multi-tenant sharing fix, and the throughput bench vs Flint
  baselines (68.9/31.1 tok/s @ 8k is the number to beat).

Fleet kernel lessons (index flipping, thermal guards, benchmark parity)
live in the ops_rec beads and docs/benchmarks/.
---

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)"
      srcset=".github/assets/recursive_logo_light.svg">
    <img src=".github/assets/recursive_logo_dark.svg" alt="Recursive"
      width="400">
  </picture>
</p>

`rec` is our custom inference engine for running [Recursive's language
models](https://www.recursive.com/updates/introducing-recursive-flint)
locally on your machine. It provides lightning-fast inference for
single-session usage. Compared to llama.cpp, rec delivers **1.4–2.6×** the
token throughput across the context lengths shown below on M4 Pro. Use it
with pi, OpenCode, or connect your own client through the local API.

<p align="center">
  <img src=".github/assets/throughput.svg"
    alt="Flint decode throughput: rec vs. llama.cpp at context lengths from 1K
    to 252K tokens" width="640">
</p>

<p align="center"><sub>Flint on Apple M4 Pro (48 GB), 4-bit weights,
1K–252K-token prompts and 1,024 output tokens. Five runs per context; prefill
excluded.</sub></p>

## Requirements

- Apple Silicon Mac with an M4 Pro, M4 Max, M5 Pro, or M5 Max
- At least 48 GB unified memory
- About 30 GB free disk space
- [Node.js 22](https://nodejs.org/en/download) and npm for pi


## Install

Install using:

```bash
curl -fsSL https://raw.githubusercontent.com/recursive-oss/rec/main/install.sh | bash
```

This installs `rec` in `~/.local/bin` and adds it to your PATH for new
terminals. All other data lives under `~/.local/share/rec`.


## Usage

We find the best performance from our models when paired with the
[pi](https://pi.dev/) harness. For convenience, rec provides pre-configured
recipes for running pi and [OpenCode](https://opencode.ai) harnesses. Run
them using:

```bash
rec launch pi  # preferred
rec launch opencode
```

⚠️ rec is optimized for single-session usage. To run multiple agents at a
time, see our [documentation](https://docs.recursive.com/getting-started) for
other ways to run our models.

This starts our inference server and connects to it automatically. The first
run downloads the model and harness. The model server continues to run after
you close the terminal. Run `rec stop` to stop it.

These harnesses are kept separate from anything on your system. Use
`rec exec pi|opencode ARGS` to run their own commands, for example:

```bash
rec exec pi install npm:PACKAGE
```


### Use your own harness

`rec` exposes OpenAI and Anthropic-compatible chat-completion APIs.
Start the server:

```bash
rec serve
```

Keep this terminal open. When `flint is ready.` appears, connect a client from
another terminal.

To use your own install of pi or OpenCode, run:

```bash
rec launch --args pi
rec launch --args opencode
```

Each command prints the environment and command line that `rec launch` uses,
instead of running it. Replace the harness path with the path to your own
harness. The command also points the harness at rec's own settings and
sessions; remove those variables to keep yours.

To send a request directly to the OpenAI-compatible API:

```bash
curl -fsS http://127.0.0.1:11500/v1/chat/completions \
  -H "Authorization: Bearer $(rec auth token)" \
  -H 'Content-Type: application/json' \
  -d '{"model":"flint","messages":[{"role":"user","content":"Say hello."}],"max_tokens":128}'
```

The response contains generated text in `choices`. For other clients, use
base URL `http://127.0.0.1:11500/v1`, model `flint`, and the API key from
`rec auth token`.

The Anthropic-compatible API is available at
`http://127.0.0.1:11500/v1/messages`. Point `ANTHROPIC_BASE_URL` at
`http://127.0.0.1:11500` and send the token from `rec auth token` as a bearer
token or as `x-api-key`. The model is `flint`.


## Commands

| Command | What it does |
|---|---|
| `rec launch pi\|opencode` | Start the server if needed and open a harness |
| `rec exec pi\|opencode ARGS` | Run a harness command, such as installing a plugin |
| `rec serve` | Start the model server in this terminal |
| `rec status` | Show whether the server is running |
| `rec stop` | Stop the server |
| `rec auth token` | Print the local API key |
| `rec pull` | Download the model without starting the server |
| `rec doctor` | Check your hardware and installation |
| `rec update` | Update rec to the latest release |
| `rec uninstall` | Remove rec, its models and its settings |

Run `rec COMMAND --help` for a command's options.


## Help and contributing

- Questions, bugs, and feature requests:
  [GitHub Issues](https://github.com/recursive-oss/rec/issues).
- Contribution guide and local checks: [CONTRIBUTING.md](CONTRIBUTING.md).
- Community guidelines: [Code of conduct](CODE_OF_CONDUCT.md).
- Security vulnerabilities: [Private reporting instructions](SECURITY.md).
- License: [Apache 2.0](LICENSE).
