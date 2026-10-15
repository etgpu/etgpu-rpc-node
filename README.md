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
- Builds come from upstream release tags, with the sha256 of every binary recorded and checked before each start.
- `rpc-server`'s tensor cache can be listed and verified (files whose content no longer matches their hash are removed).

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
| `rpc_port` | local port for `rpc-server` (always bound to 127.0.0.1) |
| `device` | `rpc-server -d` value (optional) |
| `amdgpu_targets` | HIP builds only, e.g. `gfx1100;gfx1201` |
| `build_jobs` | parallel jobs for `prepare` (default: half the CPUs) |
| `preempt` | services to stop for a lease and start again after it; each command is an argv array, never a shell string |
| `llama_cache` | cache root (default `~/.cache/llama.cpp`; tensors go to `rpc/`) |
| `server_path`, `server_sha256` | use an existing `rpc-server` binary instead of builds |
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

`connect` prints one JSON line per event (`preempted`, `ready`, `local-endpoint`, `server-exited`, `released`) and
exits 0 when you end the lease, 1 if `rpc-server` exited, 2 if the lease was refused (`busy`, a missing or
changed build, GPU still in use). The client must use the same llama.cpp version as the build (the RPC protocol
version is checked at connect).

Other verbs: `status`, `builds`, `cache`, `cache-verify` (refused during a lease), `postmortem LEASE`
(how a lease ended: exit code or signal, the last server log lines, which services were restarted).

## Security notes

- The relay is open only during a lease and accepts any client certificate from your CA (socat `verify=1`);
  issue certificates only to machines you trust. rpc-server serves one client at a time.
- Keep `tls/ca.key` on the node only; anyone with it can issue client certificates. To revoke a client, run
  `init` again (after moving `tls/` away) and hand out the new bundle.
- Processes of other users holding the GPU are not visible without root; `caps` lists what it can see.
- No automatic restart: if `rpc-server` dies, the lease ends and is recorded for `postmortem`.

## Test

```sh
npm test     # end-to-end with a fake rpc-server: certificates, lease, relay, refusals, restore, cache verify
```

## License

MIT, Copyright (c) 2026 Kaizu Denki Co., Ltd.
