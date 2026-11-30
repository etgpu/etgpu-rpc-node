# etgpu-rpc-node

Lend a GPU machine to one remote [llama.cpp](https://github.com/ggml-org/llama.cpp) client at a time, safely.
Part of the [etGPU](https://etgpu.com) tools.

llama.cpp's `rpc-server` lets a client (for example a Mac running llama.cpp with `--rpc`) put model layers on
another machine's GPU. `rpc-server` has **no authentication**: anyone who can reach its port can read and write
GPU memory and run graphs. Upstream warns never to expose it to an open network. `etgpu-rpc-node` puts it
behind **mutual TLS** and runs it only while a client holds a lease:

- `rpc-server` always listens on `127.0.0.1`. The network sees two ports, both requiring a client certificate
  from your own CA: the control API (HTTPS, Node.js) and, only during a lease, a
  [socat](http://www.dest-unreach.org/socat/) relay (`OPENSSL-LISTEN`, `verify=1`). On the client a second socat
  turns the TLS relay back into a plain `127.0.0.1` port for llama.cpp.
- A lease is one open connection. While it lasts, `rpc-server` runs and services you list (another
  `llama-server`, ComfyUI, …) are stopped; when it ends, `rpc-server` stops and those services start again.
  The release is checked: the node waits for `rpc-server` and the relay to exit (SIGTERM, SIGKILL after 10 s) before it
  starts the services, and the lease's record (`postmortem LEASE`) holds `release`: each exit, whether every service
  started, the GPU's VRAM in use afterwards and `confirmed`. A new lease is refused (`busy`) until then.
- Builds come from upstream release tags, with the sha256 of every binary recorded and checked before each start.
- `rpc-server`'s tensor cache can be listed and verified (files whose content no longer matches their hash are removed),
  kept under a size limit (least recently used first), and deleted per model; each lease records its cache hits and misses.
- `caps` reports each GPU's VRAM, the processes holding it (DRM fdinfo, as LocalAI's `drmfdinfo.go` reads it), whether a
  display is connected to the card, the reserve you keep for others and what is left. A lease that asks for `need_bytes`
  (`/attach?…&need_bytes=N`) is refused with `vram-short` before `rpc-server` starts, and the stopped services restored,
  when the free VRAM minus the reserve is short.

Requirements: Node.js 18 or later and socat on both machines, `openssl` (once, for certificates), and on the GPU
node the usual llama.cpp build tools (`curl`, `tar`, `cmake`, a compiler and your GPU SDK: ROCm, CUDA or Vulkan).
No npm dependencies.

## GPU node

```sh
npm install -g etgpu-rpc-node      # or copy bin/etgpu-rpc-node.js anywhere
etgpu-rpc-node init --name gpu-box.local --ip 192.168.1.20
```

`init` creates a private CA, a server certificate for those names and one client certificate in
`~/.config/etgpu-rpc-node/tls/`. Copy `tls/client-bundle/*` to the client's `~/.config/etgpu-rpc-node/client/`.

Write `~/.config/etgpu-rpc-node/config.json`:

```json
{
  "port": 50443,
  "relay_port": 50444,
  "rpc_port": 50052,
  "device": "ROCm0",
  "amdgpu_targets": "gfx1201",
  "build_jobs": 16,
  "preempt": [
    { "name": "llama-server",
      "active": ["systemctl", "--user", "is-active", "--quiet", "llama-server.service"],
      "stop":   ["systemctl", "--user", "stop", "llama-server.service"],
      "start":  ["systemctl", "--user", "start", "llama-server.service"] }
  ]
}
```

| key | meaning |
|---|---|
| `port` | control API (HTTPS with client certificates) |
| `relay_port` | socat TLS relay to `rpc-server`, open only during a lease |
| `host` | address to listen on (default `0.0.0.0`) |
| `relay` | `"socat"` (default) or `"node"`: the relay in Node.js itself, no socat needed (the default on Windows) |
| `rpc_port` | local port for `rpc-server` (always bound to 127.0.0.1) |
| `device` | `rpc-server -d` value (optional) |
| `amdgpu_targets` | HIP builds only, e.g. `gfx1100;gfx1201` |
| `build_jobs` | parallel jobs for `prepare` (default: half the CPUs) |
| `preempt` | services to stop for a lease and start again after it; each command is an argv array, never a shell string |
| `preempt[].busy` | optional argv that exits 0 while the service is working; the lease is then refused (`service-busy`) and nothing is stopped. ComfyUI: `["python3", "-c", "import json,sys,urllib.request as u; q=json.load(u.urlopen('http://127.0.0.1:8188/queue', timeout=5)); sys.exit(0 if q['queue_running'] or q['queue_pending'] else 1)"]` |
| `llama_cache` | cache root (default `~/.cache/llama.cpp`; tensors go to `rpc/`) |
| `cache_max_bytes` | size limit of the tensor cache (optional); applied when `serve` starts and after each lease, least recently used files first |
| `vram_reserve` | VRAM a GPU keeps for others, e.g. a desktop on that card: `{"default": "auto", "<pci_slot>": "3GiB"}` with bytes, `"NGiB"`, `"NMiB"`, `"N%"` or `"auto"` (2 GiB when a display is connected to the card, else 0) |
| `lease_gpu` | PCI slot of the GPU the rpc-server uses, when the node has more than one (otherwise its only GPU) |
| `server_path`, `server_sha256`, `server_files` | use an existing `rpc-server` binary instead of builds; with `server_sha256` set, every shared library beside it (`.dll`, `.so`, `.dylib`: llama.cpp loads its ggml backends from there) must match `server_files` (`{name: sha256}`), and an unpinned library refuses the lease. `etgpu-rpc-node pin-server PATH` prints all three |
| `toolchains` | named build settings a client can ask for: `{"NAME": {"cmake_args": [...], "env": {...}, "run_env": {...}}}`, e.g. a pinned HIP compiler and its device libraries; `run_env` is set for the server of a build made with it (e.g. `ROCBLAS_TENSILE_LIBPATH` for a static rocBLAS) |

Run the node (for example as a systemd user service):

```sh
etgpu-rpc-node serve
```

```ini
# ~/.config/systemd/user/etgpu-rpc-node.service
[Service]
ExecStart=/usr/bin/env etgpu-rpc-node serve
Restart=on-failure
[Install]
WantedBy=default.target
```

### Mac node (Apple silicon, Metal)

The same node runs on a Mac (Homebrew `node`, `socat`, `cmake` and the Xcode command line tools). Build with the
`metal` backend (`prepare b11577 metal`). `caps` reports the GPU's share of unified memory (`iogpu.wired_limit_mb`, else
about 2/3 of the memory up to 36 GiB and 3/4 above) and the driver's in-use memory; memory other apps hold on the CPU
side is not counted. The reserve's `auto` keeps 2 GiB, since macOS always draws its screen with this GPU.

```sh
etgpu-rpc-node start      # serve as a launchd agent; it does not start again at login
etgpu-rpc-node status     # running (pid N); lease: none | stopped
etgpu-rpc-node stop       # ends a lease the same way as SIGTERM (checked release)
etgpu-rpc-node mac-app    # ~/Applications/etGPU Node.app: a menu bar launcher with the state, Start, Stop and Quit
```

To keep the launcher in the menu bar after login, add `etGPU Node.app` to System Settings > General > Login Items.

### Windows node

The node runs on Windows with Node.js and a prebuilt `rpc-server.exe` (a llama.cpp release with the CUDA or Vulkan
backend) as `server_path`, `server_sha256` and `server_files` (`pin-server PATH` prints them; the backend itself is a DLL
such as `ggml-vulkan.dll`) and `device` (e.g. `Vulkan1`); `prepare` builds are not supported there. The relay is the one in
Node.js (`relay` defaults to `"node"`), so socat is not needed. `init` needs `openssl` (Git for Windows has one), or run
`init` on another machine and copy the node's `tls/` directory. `caps` reports NVIDIA GPUs through `nvidia-smi` and AMD
GPUs (e.g. a Radeon AI PRO R9700) through PowerShell: the present `PCI\VEN_1002` display devices, VRAM total from the display
driver's registry key (`HardwareInformation.qwMemorySize`), VRAM in use from the `GPU Adapter Memory` counter of the
device's adapter LUID. Windows gives no PCI domain (`pci_slot` assumes `0000`) and `display` is not detected (`null`, so
the `auto` reserve is 0; the desktop's VRAM is already in `vram_used`). PowerShell takes a few seconds per `caps`. On a node with
more than one GPU set `lease_gpu`: NVIDIA processes on another GPU (Windows lists the desktop's `dwm.exe` as a compute
app) then do not refuse a lease with `gpu-in-use`.
Preempt commands are argv arrays as elsewhere, e.g. `["sc.exe", "stop", "MyService"]`.

```powershell
etgpu-rpc-node start      # serve as a hidden background process (serve.pid, serve.log in the node's home)
etgpu-rpc-node status
etgpu-rpc-node stop       # asks serve over a named pipe to end its lease (checked release) and exit
```

## Client

```sh
etgpu-rpc-node call gpu-box.local:50443 caps                       # GPUs (with PCI slot), GPU processes, builds, cache, boot_id
etgpu-rpc-node call gpu-box.local:50443 prepare b11577 hip          # build rpc-server from an upstream tag
etgpu-rpc-node connect gpu-box.local:50443 --build b11577-hip       # hold the lease; Ctrl-C ends it
llama-cli -m model.gguf --rpc 127.0.0.1:50052 -ngl 99               # in another terminal
```

`prepare REF BACKEND [--sha256 ARCHIVE_SHA] [--patches FILE...] [--toolchain NAME]`: REF is a release tag or a
40-hex commit; patch files are sent in order, checked against their sha256 on the node and applied with
`patch --fuzz=0 -p1`; NAME selects one of the node's `toolchains`. The build id names all of it
(`<ref>-<backend>[-p<patch sha>][-<toolchain>]`), and every binary's sha256 is checked before each start.

`connect` prints one JSON line per event (`preempted`, `ready`, `local-endpoint`, `server-exited`, `released`,
`connection-lost`) and exits 0 when you end the lease, 1 if `rpc-server` exited or the connection to the node was lost
(its `serve` stopped, or the network dropped), 2 if the lease was refused (`busy`, a missing or
changed build, GPU still in use). The client must use the same llama.cpp version as the build (the RPC protocol
version is checked at connect).

Other verbs: `status`, `builds`, `cache`, `cache-verify` (refused during a lease), `postmortem LEASE`
(how a lease ended: exit code or signal, the last server log lines, which services were restarted, cache hits/misses).

### Tensor cache

ggml-rpc clients send the hash of each tensor over 10 MB first; when `rpc-server -c` has a file of that hash the
tensor itself is not transferred. `connect --model NAME` names the model a lease loads (letters, digits, `.`, `_`,
`:`, `-`); the cache files the lease's server read or wrote are then attributed to NAME. `caps` and `cache` show the
total, the limit and the size per model (a file used by two models counts in both) plus the files no model claims;
`postmortem` and, during a lease, `caps`/`status` show `hits`, `misses` and their bytes.

- `cache-delete NAME` removes the files of one model except those another model also uses (refused during a lease).
- `cache-delete --unattributed` removes the files no model claims (for example, those from before this version).

Misses come from rpc-server's own `saved to` log line. Hits need one more log line in `get_cached_file`, after the
file has been read, which upstream does not have yet: `GGML_LOG_INFO("[%s] loaded from cache '%s'\n", __func__,
cache_file.string().c_str());`. A server without it reports `hits: null` (not counted), never 0.

## Image generation (stable-diffusion.cpp)

The same lease can run [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)'s `sd-server` instead
of `rpc-server`, so a client can generate images on the node's GPU. The node owner lists the image models; a client
only names one and sends a prompt. `sd-server` listens on `127.0.0.1` only and is reached through the control API
(mutual TLS); there is no relay. While the image lease lasts the listed services are stopped, and they start again
after it ends, with the same checked release and `postmortem` record as an rpc lease.

Add to the node's `config.json`:

```json
{
  "image_port": 50055,
  "images": {
    "z-image-turbo-q8": {
      "server_path": "/home/me/sd.cpp/build/bin/sd-server",
      "server_sha256": "<sha256 of sd-server>",
      "args": ["--diffusion-model", "/models/z_image_turbo_q8_0.gguf", "--llm", "/models/qwen_3_4b.safetensors",
               "--vae", "/models/ae.safetensors", "--diffusion-fa"],
      "defaults": { "width": 1024, "height": 1024, "steps": 8, "cfg": 1.0 }
    }
  }
}
```

| key | meaning |
|---|---|
| `image_port` | local port for `sd-server` (always bound to 127.0.0.1) |
| `images.NAME.server_path`, `server_sha256`, `server_files` | the `sd-server` binary and the libraries beside it, checked before each start |
| `images.NAME.args` | `sd-server` arguments for the model files (argv array, written by the node owner only) |
| `images.NAME.defaults` | `width`, `height`, `steps`, `cfg` used when a request leaves them out; also the upper bound of `width`/`height` unless `max_width`/`max_height` are given |
| `images.NAME.load_timeout_s` | how long to wait for the model to load (default 600) |

```sh
etgpu-rpc-node image gpu-box.local:50443 --model z-image-turbo-q8 --prompt-file prompt.txt --out apple.png \
  [--negative-file FILE] [--seed N] [--steps N] [--cfg X] [--width N] [--height N] [--count N]
```

`image` holds an image lease for as long as it runs: it waits for the model to load, generates `--count` images
(default 1; the second and later use seed+1, seed+2, …), writes each PNG (`apple.png`, `apple-1.png`, …), then
releases the lease. It prints one JSON line per event (`preempted`, `ready`, `job`, `progress`, `image`, `released`) and
exits 0 when every image was written, 1 when a job failed or `sd-server` exited, 2 when the lease was refused.

The API behind it, for other clients (all with the client certificate):

| request | does |
|---|---|
| `GET /attach?image=NAME&lease=ID` | the image lease (NDJSON events), held while the request stays open |
| `POST /image/generate?lease=ID` | JSON `{prompt, negative_prompt, seed, steps, cfg, width, height}` (prompt 1..4096 bytes; the rest optional); returns `{job}` |
| `GET /image/job?lease=ID&job=JOB` | `{status, has_image, error}` (`queued`, `generating`, `completed`, `failed`, `cancelled`) |
| `GET /image/png?lease=ID&job=JOB` | the finished PNG (`image/png`) |
| `POST /image/cancel?lease=ID&job=JOB` | asks `sd-server` to cancel the job |

Prompts are not stored by the node: they are only in the requests to `sd-server`, and any server log line that
contains one is replaced by `[prompt]` before the lease's record is written.

## Security notes

- The relay is open only during a lease and accepts any client certificate from your CA (socat `verify=1`);
  issue certificates only to machines you trust. rpc-server serves one client at a time.
- Keep `tls/ca.key` on the node only; anyone with it can issue client certificates. To revoke a client, run
  `init` again (after moving `tls/` away) and hand out the new bundle.
- Processes of other users holding the GPU are not visible without root; `caps` lists what it can see.
- No automatic restart: if `rpc-server` dies, the lease ends and is recorded for `postmortem`.

## Test

```sh
npm test     # end-to-end with a fake rpc-server and a fake sd-server: certificates, leases, relay, images, refusals, restore, cache
```

## License

MIT, Copyright (c) 2026 Kaizu Denki Co., Ltd.
