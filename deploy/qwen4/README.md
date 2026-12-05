# Qwen4-35B-A3B production service

These files run Qwen4-35B-A3B as the user service `mfg-local-model` on 127.0.0.1:8010. They replace the Qwen3.5-9B service. The engine is the `q4-dev` tree, which is b12977 plus `patches/0007-qwen4-b12977-tahiti-dev.patch`. A frozen copy of `build/q4-dev/bin` sits in `~/.local/opt/llama-qwen4-prod/bin`, so rebuilding the dev tree does not change production.

| File | Install to | Role |
|---|---|---|
| `qwen4-serve` | `~/.local/bin/` | Chooses the expert-bank profile and starts llama-server |
| `qwen4-mode-watch` | `~/.local/bin/` | Restarts the model when LLM mode turns on or off |
| `50-qwen4-35b.conf` | `~/.config/systemd/user/mfg-local-model.service.d/` | Drop-in: environment and `ExecStart` |
| `mfg-local-model-mode-watch.service` | `~/.config/systemd/user/` | Runs the watcher |

## Profiles

`qwen4-serve` reads `llm-mode-console.service`. When LLM mode is on, it uses the **llm** profile; otherwise it uses **desktop**. `QWEN4_PROFILE=llm|desktop` overrides the choice. Layers 0–19 are on Vulkan0 (`0000:02:00.0`), and layers 20–39 are on Vulkan1 (`0000:06:00.0`, which drives the display).

| Profile | GPU expert banks | Banks on the display card | Why |
|---|---|---:|---|
| llm | `2 5 7 10 12 14 16 18 22 24 27 31 34 36` | 6 | Tuned b14 set from the headless study |
| desktop | `2 5 7 10 12 14 16 18 22 27 34` | 3 | Frees 1.27 GiB for Xorg, gnome-shell, VNC and GPU-drawn apps |

With six banks on the display card, about 0.5 GiB stayed free. Mission Center alone moved about 830 MiB of model buffers into GTT. Prefill fell from about 160 to 12.7 tok/s, and decode fell from 13 to 5.9 tok/s. With the desktop profile, 2.4 GiB stays free, and short-prompt speed did not change (163 / 13.2 tok/s).

The watcher acts only while `mfg-local-model` is active and idle (`/slots` shows no request in progress). Benchmark windows that stop the service keep working.

## Context and attention

Both profiles use a 20,480-token context with flash attention on. In the previous setup (16K, FA off), the non-FA KQ buffer grows with the context. A 15.7K-token prompt then moved 1 GiB onto GTT on Vulkan0. See the context test in `benchmarks/RESULTS.md`.

## Install

```sh
install -m 755 deploy/qwen4/qwen4-serve deploy/qwen4/qwen4-mode-watch ~/.local/bin/
install -D -m 644 deploy/qwen4/50-qwen4-35b.conf ~/.config/systemd/user/mfg-local-model.service.d/50-qwen4-35b.conf
install -m 644 deploy/qwen4/mfg-local-model-mode-watch.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user restart mfg-local-model
systemctl --user enable --now mfg-local-model-mode-watch
```

To return to the 9B model, delete the drop-in, run `daemon-reload`, and disable the watcher.

## Client-side requirements

- `oauth2-proxy` in front of the Paul AI web app needs `OAUTH2_PROXY_UPSTREAM_TIMEOUT=600s`. The default of 30 s returned an HTML error page while Qwen4 was still reading a long prompt.
- Clients that send a model name must use the alias `qwen4-35b-a3b-q4k`.
- Send `chat_template_kwargs: {"enable_thinking": false}` to turn thinking off.
