#!/usr/bin/env node
// etgpu-rpc-node — run llama.cpp's ggml rpc-server on a GPU machine for one remote client at a time,
// behind mutual TLS. Node.js standard library only; openssl is used once, by `init`, to make certificates.
//
// On the GPU node:   etgpu-rpc-node init --name NODE_HOSTNAME [--ip ADDR ...]   then   etgpu-rpc-node serve
// On a Mac node:     etgpu-rpc-node start | stop | status   (a launchd agent)   and   etgpu-rpc-node mac-app [DIR] (Finder app)
// On the client:     etgpu-rpc-node connect HOST:PORT --build ID [--lease ID] [--model NAME] [--local 50052]
//                    etgpu-rpc-node call HOST:PORT caps | status | builds | cache | cache-verify | postmortem LEASE
//                                              | cache-delete MODEL | cache-delete --unattributed
//                                              | prepare REF BACKEND [--sha256 ARCHIVE_SHA] [--patches FILE...] [--toolchain NAME]
//
// The control API is HTTPS with client certificates (Node.js). The data path is socat on both ends:
// during a lease the node runs `socat OPENSSL-LISTEN:relay_port,verify=1 -> TCP:127.0.0.1:rpc_port` and the
// client runs `socat TCP-LISTEN:127.0.0.1:local -> OPENSSL:node:relay_port` with the same CA. Every socket is
// nodelay: ggml-rpc sends replyless commands (set_tensor) followed by small ones, and Nagle with delayed ACKs
// would hold those for tens of milliseconds per token.
// rpc-server itself only ever listens on 127.0.0.1. A lease lasts exactly as long as the client's /attach
// request stays open; closing it stops rpc-server and the relay, and restarts the services it preempted.
'use strict';
const fs = require('fs');
const path = require('path');
const os = require('os');
const net = require('net');
const tls = require('tls');
const http = require('http');
const https = require('https');
const crypto = require('crypto');
const { spawn, spawnSync } = require('child_process');

const HOME = process.env.ETGPU_RPC_NODE_HOME || path.join(os.homedir(), '.config', 'etgpu-rpc-node');
const p = (...a) => path.join(HOME, ...a);
const SCHEMA = 1;

// ------------------------------------------------------------------------------------------------ utilities

const readJson = (f, dflt) => { try { return JSON.parse(fs.readFileSync(f, 'utf8')); } catch { return dflt; } };
const writeJson = (f, v) => { fs.mkdirSync(path.dirname(f), { recursive: true }); fs.writeFileSync(f + '.tmp', JSON.stringify(v, null, 2)); fs.renameSync(f + '.tmp', f); };
const sha256File = (f) => crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex');
const run = (argv, opts = {}) => spawnSync(argv[0], argv.slice(1), { encoding: 'utf8', ...opts });
const die = (msg) => { console.error(`etgpu-rpc-node: ${msg}`); process.exit(2); };
const ID_RE = /^[A-Za-z0-9._-]{1,64}$/;
const MODEL_RE = /^[A-Za-z0-9._:-]{1,128}$/;

function fnv1a(hash, buf) { // FNV-1a 64, as ggml-rpc names its cache files
  for (const b of buf) { hash ^= BigInt(b); hash = (hash * 0x100000001b3n) & 0xffffffffffffffffn; }
  return hash;
}
const FNV_OFFSET = 0xcbf29ce484222325n;

function fileFnv(f) {
  const fd = fs.openSync(f, 'r'); const buf = Buffer.alloc(1 << 20); let h = FNV_OFFSET, n;
  try { while ((n = fs.readSync(fd, buf, 0, buf.length, null)) > 0) h = fnv1a(h, buf.subarray(0, n)); } finally { fs.closeSync(fd); }
  return h.toString(16).padStart(16, '0');
}

/// Start socat with -d -d and resolve once it reports "listening on" (no probe connection is made). `own` gets the
/// child as soon as it is spawned, so a lease that ends while socat starts still waits for its exit.
function startSocat(args, label, own = () => {}) {
  const child = spawn('socat', ['-d', '-d', ...args], { stdio: ['ignore', 'ignore', 'pipe'] });
  child.logText = ''; own(child);
  return new Promise((resolve) => {
    const t = setTimeout(() => resolve({ child, ok: false }), 10000);
    child.stderr.on('data', (d) => { child.logText = (child.logText + d).slice(-20000); if (/listening on/.test(child.logText)) { clearTimeout(t); resolve({ child, ok: true }); } });
    child.on('error', (e) => { clearTimeout(t); child.logText += `${label}: ${e.message}`; resolve({ child, ok: false }); });
    child.on('exit', () => { clearTimeout(t); resolve({ child, ok: false }); });
  });
}
const alive = (c) => c && c.exitCode === null && !c.signalCode;

// ------------------------------------------------------------------------------------------------ certificates

function openssl(args) {
  const r = run(['openssl', ...args]);
  if (r.status !== 0) die(`openssl ${args[0]} failed: ${r.stderr}`);
}

/// A private CA, a server certificate for this node and one client certificate (copied to the client).
function init(argv) {
  const name = opt(argv, '--name') || os.hostname();
  const ips = argv.flatMap((a, i) => (a === '--ip' ? [argv[i + 1]] : []));
  const d = p('tls');
  if (fs.existsSync(path.join(d, 'ca.pem'))) die(`${d} already has a CA; remove it to start over`);
  fs.mkdirSync(d, { recursive: true, mode: 0o700 });
  const f = (n) => path.join(d, n);
  openssl(['req', '-x509', '-newkey', 'ec', '-pkeyopt', 'ec_paramgen_curve:P-256', '-nodes', '-days', '3650',
    '-subj', '/CN=etgpu-rpc-node CA', '-keyout', f('ca.key'), '-out', f('ca.pem')]);
  const san = ['DNS:' + name, 'DNS:localhost', 'IP:127.0.0.1', ...ips.map((ip) => 'IP:' + ip)].join(',');
  for (const [who, cn, ext] of [['server', name, `subjectAltName=${san}\nextendedKeyUsage=serverAuth`],
                                ['client', 'etgpu-rpc-node client', 'extendedKeyUsage=clientAuth']]) {
    fs.writeFileSync(f(`${who}.ext`), ext + '\n');
    openssl(['req', '-newkey', 'ec', '-pkeyopt', 'ec_paramgen_curve:P-256', '-nodes', '-subj', `/CN=${cn}`,
      '-keyout', f(`${who}.key`), '-out', f(`${who}.csr`)]);
    openssl(['x509', '-req', '-in', f(`${who}.csr`), '-CA', f('ca.pem'), '-CAkey', f('ca.key'), '-CAcreateserial',
      '-days', '825', '-extfile', f(`${who}.ext`), '-out', f(`${who}.pem`)]);
  }
  for (const n of fs.readdirSync(d)) fs.chmodSync(f(n), 0o600);
  const bundle = path.join(d, 'client-bundle');
  fs.mkdirSync(bundle, { mode: 0o700 });
  for (const n of ['ca.pem', 'client.pem', 'client.key']) fs.copyFileSync(f(n), path.join(bundle, n));
  console.log(JSON.stringify({ schema: SCHEMA, ok: true, tls: d, client_bundle: bundle, server_names: san,
    next: `copy ${bundle}/* to the client's ${path.join('~', '.config', 'etgpu-rpc-node', 'client')}/` }));
}

// ------------------------------------------------------------------------------------------------ node facts

/// Processes holding /dev/kfd (AMD ROCm compute) on Linux, and NVIDIA compute apps when nvidia-smi exists.
function gpuUsers() {
  const users = [];
  if (process.platform === 'linux') {
    for (const pid of fs.readdirSync('/proc').filter((n) => /^\d+$/.test(n))) {
      if (+pid === process.pid) continue;
      let fds; try { fds = fs.readdirSync(`/proc/${pid}/fd`); } catch { continue; } // other users: not visible
      if (fds.some((fd) => { try { return fs.readlinkSync(`/proc/${pid}/fd/${fd}`) === '/dev/kfd'; } catch { return false; } })) {
        users.push({ pid: +pid, comm: (fs.readFileSync(`/proc/${pid}/comm`, 'utf8') || '').trim(), api: 'rocm' });
      }
    }
  }
  const nv = run(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader']);
  if (nv.status === 0) for (const l of nv.stdout.split('\n').filter(Boolean)) {
    const [pid, name] = l.split(',').map((s) => s.trim()); users.push({ pid: +pid, comm: name, api: 'cuda' });
  }
  return users;
}

/// Changes on every boot of the node (Linux boot_id, macOS kern.bootsessionuuid); null elsewhere.
function bootId() {
  if (process.platform === 'darwin') return run(['sysctl', '-n', 'kern.bootsessionuuid']).stdout?.trim() || null;
  try { return fs.readFileSync('/proc/sys/kernel/random/boot_id', 'utf8').trim(); } catch { return null; }
}

// Tests point these at a fake tree; a node always reads the real /sys and /proc.
const SYS = process.env.ETGPU_RPC_NODE_SYSFS || '';

/// VRAM per process on each PCI device from the DRM fdinfo keys (drm-pdev, drm-memory-vram / drm-total-vram), as
/// LocalAI's xsysinfo/drmfdinfo.go (MIT) reads them: one client counted once, a process we may not read is
/// counted as unreadable (never as 0 bytes).
function vramByProcess() {
  const by = {}; let unreadable = 0;
  let pids = []; try { pids = fs.readdirSync(`${SYS}/proc`).filter((n) => /^\d+$/.test(n)); } catch { return { by, unreadable }; }
  for (const pid of pids) {
    let fds; try { fds = fs.readdirSync(`${SYS}/proc/${pid}/fdinfo`); } catch { unreadable++; continue; }
    const seen = new Set();
    for (const fd of fds) {
      let t; try { t = fs.readFileSync(`${SYS}/proc/${pid}/fdinfo/${fd}`, 'utf8'); } catch { continue; }
      const kv = Object.fromEntries(t.split('\n').filter((l) => l.includes(':')).map((l) => [l.slice(0, l.indexOf(':')), l.slice(l.indexOf(':') + 1).trim()]));
      const vram = kv['drm-memory-vram'] || kv['drm-total-vram'];
      if (!kv['drm-pdev'] || !vram || seen.has(kv['drm-client-id'])) continue;
      seen.add(kv['drm-client-id']);
      const [n, unit] = vram.trim().split(/\s+/); const bytes = +n * ({ KiB: 1024, MiB: 2 ** 20, GiB: 2 ** 30 }[unit] || 1);
      let comm = ''; try { comm = fs.readFileSync(`${SYS}/proc/${pid}/comm`, 'utf8').trim(); } catch {}
      ((by[kv['drm-pdev']] ||= {})[pid] ||= { pid: +pid, comm, bytes: 0 }).bytes += bytes;
    }
  }
  return { by, unreadable };
}

/// Bytes a GPU keeps for others (the node's config `vram_reserve`: {default, <pci_slot>}: bytes, "2GiB", "10%" or
/// "auto" = 2 GiB with a display connected to the card, else 0).
function reserveBytes(cfg, g) {
  const spec = (cfg.vram_reserve || {})[g.pci_slot] ?? (cfg.vram_reserve || {}).default ?? 'auto';
  if (spec === 'auto') return g.display ? 2 * 2 ** 30 : 0;
  if (typeof spec === 'number') return spec;
  const m = /^(\d+(?:\.\d+)?)\s*(%|GiB|MiB)$/.exec(String(spec));
  if (!m) throw new Error(`vram_reserve ${JSON.stringify(spec)}: bytes, "NGiB", "NMiB", "N%" or "auto"`);
  return Math.floor(m[2] === '%' ? (g.vram_total || 0) * m[1] / 100 : m[1] * (m[2] === 'GiB' ? 2 ** 30 : 2 ** 20));
}

function gpus(cfg = {}) {
  const out = [];
  if (process.platform === 'linux' || SYS) {
    const drm = `${SYS}/sys/class/drm`; let cards = []; try { cards = fs.readdirSync(drm); } catch {}
    const procs = vramByProcess();
    for (const c of cards.filter((n) => /^card\d+$/.test(n))) {
      const dev = `${drm}/${c}/device`; const r = (n) => { try { return fs.readFileSync(`${dev}/${n}`, 'utf8').trim(); } catch { return null; } };
      if (r('vendor') !== '0x1002') continue;
      // pci_slot (e.g. 0000:03:00.0) is stable across reboots; the card number is not.
      const slot = (() => { try { return path.basename(fs.realpathSync(dev)); } catch { return null; } })();
      const outputs = cards.filter((n) => n.startsWith(`${c}-`))
        .filter((n) => { try { return fs.readFileSync(`${drm}/${n}/status`, 'utf8').trim() === 'connected'; } catch { return false; } });
      const g = { card: c, vendor: 'amd', pci_device: r('device'), pci_slot: slot, vram_total: +r('mem_info_vram_total') || null,
        vram_used: +r('mem_info_vram_used') || null, display: outputs.length > 0, display_outputs: outputs.map((n) => n.slice(c.length + 1)),
        vram_processes: Object.values(procs.by[slot] || {}), vram_unreadable_processes: procs.unreadable };
      out.push(g);
    }
  }
  if (process.platform === 'darwin' && !SYS) { // Apple silicon: the GPU's share of unified memory, from sysctl and the AGX driver's statistics
    const mem = +run(['sysctl', '-n', 'hw.memsize']).stdout; const wired = +run(['sysctl', '-n', 'iogpu.wired_limit_mb']).stdout * 2 ** 20;
    const io = run(['ioreg', '-r', '-c', 'AGXAccelerator', '-d', '1']).stdout || ''; const used = /"In use system memory"=(\d+)/.exec(io);
    // ponytail: Metal's recommendedMaxWorkingSetSize needs the Metal API; macOS's default GPU limit is about 2/3 of the memory up to
    // 36 GiB and 3/4 above (iogpu.wired_limit_mb overrides it). Memory other apps hold on the CPU side is not counted.
    if (io) out.push({ vendor: 'apple', name: (/"model" = "([^"]+)"/.exec(io) || [])[1] || null, pci_slot: 'apple-gpu', unified_memory: mem,
      vram_total: wired || Math.floor(mem * (mem <= 36 * 2 ** 30 ? 2 / 3 : 3 / 4)), vram_used: used ? +used[1] : null,
      display: true, display_outputs: [], // macOS always runs its window server on this GPU
      product: (/"product-name" = <"([^"]+)">/.exec(run(['ioreg', '-p', 'IODeviceTree', '-r', '-n', 'product', '-d', '1']).stdout || '') || [])[1] || null });
  }
  const nv = run(['nvidia-smi', '--query-gpu=name,memory.total,memory.used,pci.bus_id', '--format=csv,noheader,nounits']);
  if (nv.status === 0) for (const l of nv.stdout.split('\n').filter(Boolean)) {
    const [name, total, used, bus] = l.split(',').map((s) => s.trim());
    out.push({ vendor: 'nvidia', name, pci_slot: (bus || '').toLowerCase().replace(/^0000(?=[0-9a-f]{4}:)/, '') || null, vram_total: total * 2 ** 20, vram_used: used * 2 ** 20 });
  }
  for (const g of out) {
    g.vram_reserve = reserveBytes(cfg, g);
    g.vram_available = g.vram_total == null ? null : Math.max(0, g.vram_total - g.vram_reserve);
  }
  return out;
}

/// The GPU a lease's rpc-server uses: the node's `lease_gpu` (a PCI slot), else the node's only GPU.
function leaseGpu(cfg) {
  const all = gpus(cfg);
  return cfg.lease_gpu ? all.find((g) => g.pci_slot === cfg.lease_gpu) : all.length === 1 ? all[0] : undefined;
}

function cacheDir(cfg) { return path.join(cfg.llama_cache || path.join(os.homedir(), '.cache', 'llama.cpp'), 'rpc'); }

function cacheFiles(dir) {
  let names = []; try { names = fs.readdirSync(dir); } catch { return []; }
  return names.filter((n) => /^[0-9a-f]{16}$/.test(n)).map((n) => { const s = fs.statSync(path.join(dir, n)); return { hash: n, bytes: s.size, mtime: Math.floor(s.mtimeMs / 1000) }; });
}

// Which model (the name a client gives with its lease) read or wrote each cache file: { model: [hash, ...] }.
// A file's mtime is its last use (a cache hit touches it), so the size limit removes the least recently used first.
const cacheIndexFile = () => p('state', 'cache-models.json');
const readCacheIndex = () => readJson(cacheIndexFile(), {});

/// Drop hashes no longer on disk and models left with none, then save.
function saveCacheIndex(idx, files) {
  const present = new Set(files.map((f) => f.hash)); const out = {};
  for (const [m, hs] of Object.entries(idx)) { const keep = [...new Set(hs)].filter((h) => present.has(h)); if (keep.length) out[m] = keep; }
  writeJson(cacheIndexFile(), out); return out;
}

/// Totals, the configured limit and a per-model breakdown (a file shared by models counts in each).
function cacheSummary(cfg) {
  const files = cacheFiles(cacheDir(cfg)); const byHash = new Map(files.map((f) => [f.hash, f])); const idx = readCacheIndex();
  const owned = new Set(); const models = [];
  for (const [model, hs] of Object.entries(idx)) {
    const mine = [...new Set(hs)].map((h) => byHash.get(h)).filter(Boolean); mine.forEach((f) => owned.add(f.hash));
    if (mine.length) models.push({ model, files: mine.length, bytes: mine.reduce((a, f) => a + f.bytes, 0), last_used: Math.max(...mine.map((f) => f.mtime)) });
  }
  const rest = files.filter((f) => !owned.has(f.hash));
  return { dir: cacheDir(cfg), files: files.length, bytes: files.reduce((a, f) => a + f.bytes, 0), limit_bytes: cfg.cache_max_bytes || null,
    models: models.sort((a, b) => b.last_used - a.last_used), unattributed: { files: rest.length, bytes: rest.reduce((a, f) => a + f.bytes, 0) } };
}

/// Remove one model's files (those no other model also uses) or, with model null, the files no model claims.
function cacheDelete(cfg, model) {
  const dir = cacheDir(cfg); const idx = readCacheIndex();
  if (model !== null && !idx[model]) return null;
  const others = new Set(Object.entries(idx).filter(([m]) => m !== model).flatMap(([, hs]) => hs));
  const mine = model === null ? null : new Set(idx[model]);
  const removed = { files: 0, bytes: 0 }; let shared = 0;
  for (const f of cacheFiles(dir)) {
    if (mine ? !mine.has(f.hash) : others.has(f.hash)) continue;
    if (others.has(f.hash)) { shared++; continue; }
    fs.rmSync(path.join(dir, f.hash), { force: true }); removed.files++; removed.bytes += f.bytes;
  }
  if (model !== null) delete idx[model];
  saveCacheIndex(idx, cacheFiles(dir));
  return { model, removed, kept_shared: shared };
}

/// Keep the cache within cfg.cache_max_bytes by removing the least recently used files. Never during a lease.
function cacheTrim(cfg) {
  const dir = cacheDir(cfg); const files = cacheFiles(dir).sort((a, b) => a.mtime - b.mtime);
  let total = files.reduce((a, f) => a + f.bytes, 0); const removed = { files: 0, bytes: 0 };
  if (cfg.cache_max_bytes > 0) for (const f of files) {
    if (total <= cfg.cache_max_bytes) break;
    fs.rmSync(path.join(dir, f.hash), { force: true }); total -= f.bytes; removed.files++; removed.bytes += f.bytes;
  }
  if (removed.files) saveCacheIndex(readCacheIndex(), cacheFiles(dir));
  return removed;
}

// rpc-server -c logs each tensor it saved (a miss: the client sent it) and, with the line HIT_LOG (a small
// ggml-rpc patch, see README), each one it loaded from the cache (a hit: the client sent only its hash).
const HIT_LOG = "] loaded from cache '";
const CACHE_LINE = /\] (saved to|loaded from cache) '([^']*?([0-9a-f]{16}))'/;

/// Whether the server logs cache hits: one of its rpc binaries carries the line. If not, hits are not counted (null).
function logsHits(server) {
  const dir = path.dirname(server); let names = []; try { names = fs.readdirSync(dir); } catch { return false; }
  return names.filter((n) => /rpc/.test(n)).some((n) => { try { const f = path.join(dir, n); return fs.statSync(f).size < 256 << 20 && fs.readFileSync(f).includes(HIT_LOG); } catch { return false; } });
}

/// Count one rpc-server log line into the lease's cache record.
function cacheLine(l, line) {
  const m = CACHE_LINE.exec(line); if (!m) return;
  const f = path.join(cacheDir(l.cfg), m[3]); let bytes = 0; try { bytes = fs.statSync(f).size; } catch {}
  const c = l.cache; c.hashes.add(m[3]);
  if (m[1] === 'saved to') { c.misses++; c.miss_bytes += bytes; return; }
  if (c.hits === null) return;
  c.hits++; c.hit_bytes += bytes;
  try { const now = new Date(); fs.utimesSync(f, now, now); } catch {} // its last use, for the size limit
}
const cacheCounts = (c) => ({ model: c.model, hits: c.hits, hit_bytes: c.hits === null ? null : c.hit_bytes, misses: c.misses, miss_bytes: c.miss_bytes });

// ------------------------------------------------------------------------------------------------ builds

function builds() {
  let names = []; try { names = fs.readdirSync(p('builds')); } catch { return []; }
  return names.map((n) => readJson(p('builds', n, 'identity.json'))).filter(Boolean);
}

/// The build's identity after checking every recorded file's sha256; null if it was never finished or changed.
function verifiedBuild(id) {
  if (!ID_RE.test(id)) return { error: 'bad build id' };
  const dir = p('builds', id); const ident = readJson(path.join(dir, 'identity.json'));
  if (!ident) return { error: 'build not prepared' };
  for (const [rel, want] of Object.entries(ident.binaries)) {
    let got = null; try { got = sha256File(path.join(dir, rel)); } catch {}
    if (got !== want) return { error: 'identity mismatch', file: rel, want, got };
  }
  return { dir, ident };
}

const BACKEND_FLAGS = {
  hip: (cfg) => ['-DGGML_HIP=ON', ...(cfg.amdgpu_targets ? [`-DAMDGPU_TARGETS=${cfg.amdgpu_targets}`] : [])],
  cuda: () => ['-DGGML_CUDA=ON'],
  vulkan: () => ['-DGGML_VULKAN=ON'],
  metal: () => ['-DGGML_METAL=ON'],
  cpu: () => ['-DGGML_METAL=OFF'], // upstream enables Metal by default on macOS
};

/// Build upstream llama.cpp with the RPC server for one backend. REF is a release tag or a 40-hex commit; an
/// optional patch set (checked against its sha256) is applied, and an optional toolchain named in the node's
/// config adds its own cmake arguments and environment (for example a pinned HIP compiler). Streams progress.
async function prepare(cfg, { ref, backend, sha256, patches, patchSha, toolchain }, log) {
  const commit = /^[0-9a-f]{40}$/.test(ref || '');
  if (!commit && !/^[A-Za-z0-9._-]{1,40}$/.test(ref || '')) throw new Error('ref must be a tag or a 40-hex commit');
  if (!BACKEND_FLAGS[backend]) throw new Error(`backend must be one of ${Object.keys(BACKEND_FLAGS).join(', ')}`);
  const tc = toolchain ? (cfg.toolchains || {})[toolchain] : null;
  if (toolchain && (!ID_RE.test(toolchain) || !tc)) throw new Error(`toolchain ${toolchain} is not in the node's config`);
  if (patches) {
    const got = crypto.createHash('sha256').update(patches).digest('hex');
    if (got !== patchSha) throw new Error(`patch set sha256 ${got} != ${patchSha}`);
  }
  const id = [commit ? ref.slice(0, 8) : ref, backend, ...(patches ? [`p${patchSha.slice(0, 12)}`] : []), ...(toolchain ? [toolchain] : [])].join('-');
  const dir = p('builds', id);
  const done = verifiedBuild(id); if (done.ident) return { build: id, identity: done.ident, built: false };
  fs.rmSync(dir, { recursive: true, force: true }); fs.mkdirSync(dir, { recursive: true });
  const step = (argv, opts = {}) => new Promise((resolve, reject) => {
    log({ event: 'step', argv }); const c = spawn(argv[0], argv.slice(1), { cwd: dir, ...opts });
    const out = fs.createWriteStream(path.join(dir, 'build.log'), { flags: 'a' }); c.stdout.pipe(out); c.stderr.pipe(out);
    c.on('error', reject); c.on('close', (code) => (code === 0 ? resolve() : reject(new Error(`${argv[0]} exited ${code} (see ${dir}/build.log)`))));
  });
  await step(['curl', '-sSfL', '-o', 'src.tgz', `https://codeload.github.com/ggml-org/llama.cpp/tar.gz/${commit ? ref : `refs/tags/${ref}`}`]);
  const got = sha256File(path.join(dir, 'src.tgz'));
  if (sha256 && got !== sha256) throw new Error(`archive sha256 ${got} != ${sha256}`);
  await step(['tar', 'xzf', 'src.tgz']);
  fs.renameSync(path.join(dir, fs.readdirSync(dir).find((n) => n.startsWith('llama.cpp-'))), path.join(dir, 'src'));
  if (patches) {
    fs.writeFileSync(path.join(dir, 'patchset.patch'), patches);
    await step(['patch', '--fuzz=0', '-p1', '-s', '-d', 'src', '-i', path.join(dir, 'patchset.patch')]);
  }
  const env = { ...process.env };
  if (backend === 'hip' && !tc) { // upstream's documented HIP configure: the ROCm clang and HIP path from hipconfig
    const l = run(['hipconfig', '-l']), r = run(['hipconfig', '-R']);
    if (l.status === 0 && r.status === 0) { env.HIPCXX = `${l.stdout.trim()}/clang`; env.HIP_PATH = r.stdout.trim(); }
  }
  Object.assign(env, tc?.env || {});
  const flags = ['-DGGML_RPC=ON', '-DCMAKE_BUILD_TYPE=Release', '-DLLAMA_CURL=OFF', ...BACKEND_FLAGS[backend](cfg), ...(tc?.cmake_args || [])];
  await step(['cmake', '-S', 'src', '-B', 'build', ...flags], { env });
  const jobs = String(cfg.build_jobs || Math.max(1, Math.floor(os.cpus().length / 2)));
  const target = fs.readFileSync(path.join(dir, 'src/tools/rpc/CMakeLists.txt'), 'utf8').includes('ggml-rpc-server') ? 'ggml-rpc-server' : 'rpc-server';
  // at a lower priority, so services sharing the node keep their CPU
  await step([...(process.platform === 'win32' ? [] : ['nice', '-n', '10']), 'cmake', '--build', 'build', '--target', target, '-j', jobs], { env });
  const bin = fs.readdirSync(path.join(dir, 'build/bin')).filter((n) => n === target || n === target + '.exe' || /\.(so|dylib|dll)(\.|$)/.test(n))
    .filter((n) => fs.lstatSync(path.join(dir, 'build/bin', n)).isFile());
  const ident = { build: id, ref, backend, archive_sha256: got, patch_set_sha256: patches ? patchSha : null, toolchain: toolchain || null,
    build_flags: flags, server: `build/bin/${bin.find((n) => n.startsWith(target))}`, built_at: Math.floor(Date.now() / 1000),
    binaries: Object.fromEntries(bin.map((n) => [`build/bin/${n}`, sha256File(path.join(dir, 'build/bin', n))])) };
  writeJson(path.join(dir, 'identity.json'), ident);
  return { build: id, identity: ident, built: true };
}

// ------------------------------------------------------------------------------------------------ the lease

let lease = null; // { id, build, child, relay, stopped: [preempt], state, started }

function runPreempt(entry, which) { const r = run(entry[which]); return { name: entry.name, [which]: r.status === 0, message: (r.stderr || '').trim() }; }

function restore(l) { return l.stopped.map((e) => runPreempt(e, 'start')); }

/// Wait until rpc-server accepts connections. The probe is a connection it accepts and drops at once;
/// no client is connected yet, so it takes nobody's place.
function waitListening(port, child, ms) {
  return new Promise((resolve) => {
    const t0 = Date.now();
    const tick = () => {
      if (child.exitCode !== null || child.signalCode || Date.now() - t0 > ms) return resolve(false);
      const s = net.connect(port, '127.0.0.1'); s.on('connect', () => { s.destroy(); resolve(true); }); s.on('error', () => setTimeout(tick, 200));
    };
    tick();
  });
}

async function attach(cfg, query, res) {
  const send = (v) => res.write(JSON.stringify({ schema: SCHEMA, ...v }) + '\n');
  if (lease) return refuse(res, 409, 'busy', { lease: lease.id, state: lease.state });
  const id = query.get('lease') || `lease-${Date.now()}`; const build = query.get('build') || ''; const model = query.get('model') || null;
  if (!ID_RE.test(id)) return refuse(res, 400, 'bad-lease-id', {});
  if (model !== null && !MODEL_RE.test(model)) return refuse(res, 400, 'bad-model', {});
  const need = query.get('need_bytes') === null ? null : Number(query.get('need_bytes'));
  if (need !== null && !(Number.isSafeInteger(need) && need > 0)) return refuse(res, 400, 'bad-need-bytes', {});
  let server, cwd, runEnv = {};
  if (cfg.server_path) { server = cfg.server_path; cwd = path.dirname(server);
    if (cfg.server_sha256 && sha256File(server) !== cfg.server_sha256) return refuse(res, 409, 'identity-mismatch', { server });
  } else { const b = verifiedBuild(build); if (!b.ident) return refuse(res, 409, 'build', b); server = path.join(b.dir, b.ident.server); cwd = b.dir;
    runEnv = (cfg.toolchains || {})[b.ident.toolchain]?.run_env || {}; }
  // a preempted service that is working (its `busy` argv exits 0, e.g. ComfyUI with a queued prompt) is not stopped: the lease waits
  // ponytail: a job submitted between this check and the stop below is interrupted by the stop
  const working = (cfg.preempt || []).filter((e) => e.busy && run(e.active).status === 0 && run(e.busy).status === 0).map((e) => e.name);
  if (working.length) return refuse(res, 409, 'service-busy', { services: working });
  const l = lease = { id, build, model, cfg, stopped: [], state: 'starting', started: Date.now(),
    cache: { model, hits: cfg.cache === false || !logsHits(server) ? null : 0, hit_bytes: 0, misses: 0, miss_bytes: 0, hashes: new Set() } };
  res.writeHead(200, { 'content-type': 'application/x-ndjson' });
  res.on('close', () => endLease(l, ['server-exited', 'relay-exited'].includes(l.state) ? l.state : 'client-closed', send, res));
  for (const e of cfg.preempt || []) if (run(e.active).status === 0) {
    const r = runPreempt(e, 'stop'); l.stopped.push(e); send({ event: 'preempted', ...r });
  }
  const busy = gpuUsers(); if (busy.length) return endLease(l, 'gpu-in-use', send, res, { processes: busy });
  if (need !== null) { // the client's model needs this much: refuse before rpc-server, with the services restored
    let g, free = -1; const until = Date.now() + 15000; // a stopped service's VRAM is freed shortly after it exits
    for (;;) {
      g = leaseGpu(cfg); if (!g || g.vram_total == null || g.vram_used == null) break;
      free = g.vram_total - g.vram_used - g.vram_reserve;
      if (free >= need || Date.now() > until || l.state !== 'starting') break;
      await new Promise((r) => setTimeout(r, 500));
    }
    if (l.state !== 'starting') return;
    if (!g || g.vram_total == null || g.vram_used == null) return endLease(l, 'vram-unknown', send, res, { need_bytes: need, lease_gpu: cfg.lease_gpu || null });
    send({ event: 'vram', gpu: g.pci_slot, need_bytes: need, free_bytes: free, reserve_bytes: g.vram_reserve, display: g.display });
    if (free < need) return endLease(l, 'vram-short', send, res, { need_bytes: need, free_bytes: free, reserve_bytes: g.vram_reserve,
      display: g.display, processes: g.vram_processes });
  }
  writeJson(p('state', 'lease.json'), { id, build, model, stopped: l.stopped.map((e) => e.name), started: l.started });
  const args = ['-H', '127.0.0.1', '-p', String(cfg.rpc_port), ...(cfg.device ? ['-d', cfg.device] : []), ...(cfg.cache === false ? [] : ['-c'])];
  const child = l.child = spawn(server, args, { cwd, env: { ...process.env, ...runEnv, LLAMA_CACHE: path.dirname(cacheDir(cfg)) }, stdio: ['ignore', 'pipe', 'pipe'] });
  child.logText = ''; let partial = '';
  // a Mac node does not idle-sleep while it serves a lease; caffeinate ends with rpc-server
  if (process.platform === 'darwin') spawn('caffeinate', ['-i', '-w', String(child.pid)], { stdio: 'ignore' }).on('error', () => {});
  const onData = (d) => { const s = d.toString(); child.logText = (child.logText + s).slice(-20000);
    const ls = (partial + s).split('\n'); partial = ls.pop().slice(-4096); for (const line of ls) cacheLine(l, line); };
  child.stdout.on('data', onData); child.stderr.on('data', onData);
  child.on('exit', (code, signal) => { if (l.state !== 'released') { l.state = 'server-exited'; l.exit = { code, signal }; send({ event: 'server-exited', code, signal }); res.end(); } });
  const up = await waitListening(cfg.rpc_port, child, 60000);
  if (l.state !== 'starting') return; // the client left or the server exited meanwhile
  if (!up) return endLease(l, 'server-did-not-listen', send, res, { log: child.logText.split('\n').slice(-20) });
  const t = (n) => p('tls', n);
  const relay = await startSocat([`OPENSSL-LISTEN:${cfg.relay_port},bind=${cfg.host || '0.0.0.0'},reuseaddr,fork,nodelay,cert=${t('server.pem')},key=${t('server.key')},cafile=${t('ca.pem')},verify=1`,
    `TCP:127.0.0.1:${cfg.rpc_port},nodelay`], 'relay', (c) => { l.relay = c; });
  if (l.state !== 'starting') { if (alive(relay.child)) relay.child.kill('SIGTERM'); return; }
  if (!relay.ok) return endLease(l, 'relay-did-not-listen', send, res, { log: relay.child.logText.split('\n').slice(-20) });
  relay.child.on('exit', () => { if (l.state === 'ready') { l.state = 'relay-exited'; send({ event: 'relay-exited' }); res.end(); } });
  l.state = 'ready'; send({ event: 'ready', lease: id, build, relay_port: cfg.relay_port });
}

/// Stop one child and wait for its exit: SIGTERM, then SIGKILL after `graceMs`. Null when there was none.
function stopChild(child, graceMs = 10000) {
  if (!child) return Promise.resolve(null);
  const done = () => ({ code: child.exitCode, signal: child.signalCode, exited: child.exitCode !== null || child.signalCode !== null });
  if (!alive(child)) return Promise.resolve(done());
  return new Promise((resolve) => {
    let forced = false;
    const t = setTimeout(() => { forced = true; child.kill('SIGKILL'); setTimeout(() => resolve({ ...done(), forced }), 5000); }, graceMs);
    child.once('exit', () => { clearTimeout(t); resolve({ ...done(), forced }); });
    child.kill('SIGTERM');
  });
}

/// End a lease. The release is checked: rpc-server and the relay have exited before the stopped services start
/// again, and the record (`/postmortem`) says so (`release.confirmed`). The slot stays taken until then.
async function endLease(l, reason, send, res, extra = {}) {
  if (l.state === 'released') return; const prior = l.state; l.state = 'released';
  const [relayExit, serverExit] = await Promise.all([stopChild(l.relay), stopChild(l.child)]);
  const restored = restore(l);
  const after = (() => { try { return leaseGpu(l.cfg); } catch { return undefined; } })();
  const release = { server: serverExit, relay: relayExit, restored_ok: restored.every((r) => r.start === true),
    gpu: after?.pci_slot ?? null, vram_used_after: after?.vram_used ?? null,
    confirmed: [serverExit, relayExit].every((e) => e === null || e.exited) && restored.every((r) => r.start === true) };
  // ponytail: the index is written at the lease's end; a crash of serve itself loses that lease's attribution
  if (l.model && l.cache.hashes.size) { const idx = readCacheIndex(); idx[l.model] = [...(idx[l.model] || []), ...l.cache.hashes]; saveCacheIndex(idx, cacheFiles(cacheDir(l.cfg))); }
  const trimmed = cacheTrim(l.cfg); // rpc-server got SIGTERM above; a file it was still writing is not yet under its hash
  const record = { lease: l.id, build: l.build, model: l.model, reason, prior_state: prior, exit: l.exit || null, started: l.started, ended: Date.now(),
    restored, release, cache: { ...cacheCounts(l.cache), trimmed }, server_log: (l.child?.logText || '').split('\n').slice(-50), ...extra };
  writeJson(p('state', 'history', `${l.id}.json`), record); fs.rmSync(p('state', 'lease.json'), { force: true });
  lease = null;
  if (!res.writableEnded) { try { send({ event: 'released', reason, restored, release, ...extra }); res.end(); } catch {} }
}

function refuse(res, code, why, detail) { res.writeHead(code, { 'content-type': 'application/json' }); res.end(JSON.stringify({ schema: SCHEMA, ok: false, refused: why, detail }) + '\n'); }

/// A lease left by a crashed `serve`: its rpc-server child died with it; restart what it had stopped.
function recoverStaleLease(cfg) {
  const stale = readJson(p('state', 'lease.json')); if (!stale) return;
  const entries = (cfg.preempt || []).filter((e) => stale.stopped.includes(e.name));
  const restored = entries.map((e) => runPreempt(e, 'start'));
  writeJson(p('state', 'history', `${stale.id}.json`), { lease: stale.id, reason: 'serve-restarted', restored, started: stale.started, ended: Date.now() });
  fs.rmSync(p('state', 'lease.json'), { force: true });
  console.error(`etgpu-rpc-node: stale lease ${stale.id} closed, restored ${JSON.stringify(restored)}`);
}

// ------------------------------------------------------------------------------------------------ serve

function serve() {
  const cfg = readJson(p('config.json'));
  if (!cfg) die(`no ${p('config.json')} (see README)`);
  if (!cfg.port || !cfg.rpc_port || !cfg.relay_port) die('config needs port, relay_port and rpc_port');
  if (run(['socat', '-V']).status !== 0) die('socat is required');
  for (const spec of Object.values(cfg.vram_reserve || {})) reserveBytes({ vram_reserve: { default: spec } }, { vram_total: 0 }); // a bad reserve fails at start
  recoverStaleLease(cfg);
  cacheTrim(cfg);
  const t = (n) => fs.readFileSync(p('tls', n));
  const api = https.createServer({ key: t('server.key'), cert: t('server.pem'), ca: t('ca.pem'), requestCert: true, rejectUnauthorized: true }, async (req, res) => {
    const url = new URL(req.url, 'https://node'); const q = url.searchParams;
    const ok = (v) => { res.writeHead(200, { 'content-type': 'application/json' }); res.end(JSON.stringify({ schema: SCHEMA, ok: true, ...v }) + '\n'); };
    try {
      if (url.pathname === '/caps') return ok({ node: os.hostname(), platform: process.platform, boot_id: bootId(), gpus: gpus(cfg), gpu_processes: gpuUsers(), builds: builds(),
        lease: lease && { id: lease.id, state: lease.state, model: lease.model, cache: cacheCounts(lease.cache) }, cache: cacheSummary(cfg) });
      if (url.pathname === '/status') return ok({ lease: lease && { id: lease.id, build: lease.build, model: lease.model, state: lease.state, started: lease.started, cache: cacheCounts(lease.cache) } });
      if (url.pathname === '/builds') return ok({ builds: builds() });
      if (url.pathname === '/cache') return ok({ ...cacheSummary(cfg), files: cacheFiles(cacheDir(cfg)) });
      if (url.pathname === '/cache-delete' && req.method === 'POST') {
        if (lease) return refuse(res, 409, 'busy', { lease: lease.id });
        const model = q.get('unattributed') === '1' ? null : q.get('model') || '';
        if (model !== null && !MODEL_RE.test(model)) return refuse(res, 400, 'bad-model', {});
        const r = cacheDelete(cfg, model); return r ? ok(r) : refuse(res, 404, 'no-model', { model });
      }
      if (url.pathname === '/cache-verify' && req.method === 'POST') {
        if (lease) return refuse(res, 409, 'busy', { lease: lease.id });
        const dir = cacheDir(cfg); const removed = []; let verified = 0;
        for (const f of cacheFiles(dir)) { if (fileFnv(path.join(dir, f.hash)) === f.hash) verified++; else { fs.rmSync(path.join(dir, f.hash)); removed.push(f); } }
        saveCacheIndex(readCacheIndex(), cacheFiles(dir));
        return ok({ dir, verified, removed });
      }
      if (url.pathname === '/postmortem') { const r = ID_RE.test(q.get('lease') || '') && readJson(p('state', 'history', `${q.get('lease')}.json`));
        return r ? ok({ record: r }) : refuse(res, 404, 'no-lease', { lease: q.get('lease') }); }
      if (url.pathname === '/prepare' && req.method === 'POST') {
        if (lease) return refuse(res, 409, 'busy', { lease: lease.id });
        res.writeHead(200, { 'content-type': 'application/x-ndjson' });
        const line = (v) => res.write(JSON.stringify({ schema: SCHEMA, ...v }) + '\n');
        const chunks = []; let size = 0;
        for await (const c of req) { size += c.length; if (size > 64 << 20) return line({ event: 'done', ok: false, error: 'patch set too large' }), res.end(); chunks.push(c); }
        const patches = size ? Buffer.concat(chunks) : null;
        try { line({ event: 'done', ok: true, ...(await prepare(cfg, { ref: q.get('ref'), backend: q.get('backend'), sha256: q.get('sha256'),
          patches, patchSha: q.get('patch_sha256'), toolchain: q.get('toolchain') }, line)) }); }
        catch (e) { line({ event: 'done', ok: false, error: e.message }); }
        return res.end();
      }
      if (url.pathname === '/attach') return attach(cfg, q, res);
      return refuse(res, 404, 'unknown', { path: url.pathname });
    } catch (e) { if (!res.headersSent) refuse(res, 500, 'error', { error: e.message }); else res.end(); }
  });
  api.on('tlsClientError', () => {}); // unauthenticated clients are dropped by TLS itself
  api.listen(cfg.port, cfg.host || '0.0.0.0', () => console.error(`etgpu-rpc-node: control on ${cfg.host || '0.0.0.0'}:${cfg.port}, relay on :${cfg.relay_port} during a lease, rpc-server on 127.0.0.1:${cfg.rpc_port}`));
  for (const s of ['SIGINT', 'SIGTERM']) process.on(s, async () => { if (lease) await endLease(lease, 'serve-stopped', () => {}, { writableEnded: true }); process.exit(0); });
}

// ------------------------------------------------------------------------------------------------ client side

function clientTls(hostport) {
  const [host, port] = hostport.split(':'); if (!host || !+port) die('HOST:PORT expected');
  const c = (n) => fs.readFileSync(p('client', n));
  return { host, port: +port, servername: net.isIP(host) ? undefined : host, ca: c('ca.pem'), cert: c('client.pem'), key: c('client.key') };
}

function request(hostport, method, pathq, onLine, body) {
  const o = clientTls(hostport);
  return new Promise((resolve, reject) => {
    const sock = tls.connect(o);
    const req = http.request({ createConnection: () => sock, method, path: pathq, headers: { host: o.host } }, (res) => {
      let buf = ''; res.setEncoding('utf8');
      res.on('data', (d) => { buf += d; let i; while ((i = buf.indexOf('\n')) >= 0) { onLine(buf.slice(0, i)); buf = buf.slice(i + 1); } });
      res.on('end', () => { if (buf) onLine(buf); resolve(res.statusCode); });
    });
    req.on('error', reject); req.end(body);
    if (method === 'GET' && pathq.startsWith('/attach')) for (const s of ['SIGINT', 'SIGTERM']) process.once(s, () => { req.destroy(); resolve(200); });
  });
}

async function call(argv) {
  const [hostport, verb, ...rest] = argv;
  const routes = { caps: ['GET', '/caps'], status: ['GET', '/status'], builds: ['GET', '/builds'], cache: ['GET', '/cache'], 'cache-verify': ['POST', '/cache-verify'],
    prepare: ['POST', ''],
    'cache-delete': ['POST', `/cache-delete?${new URLSearchParams(rest[0] === '--unattributed' ? { unattributed: '1' } : { model: rest[0] || '' })}`],
    postmortem: ['GET', `/postmortem?lease=${encodeURIComponent(rest[0] || '')}`] };
  if (!routes[verb]) die(`unknown verb ${verb}`);
  let body;
  if (verb === 'prepare') { // prepare REF BACKEND [--sha256 X] [--patches FILE...] [--toolchain NAME]
    const files = []; for (let i = 2; i < rest.length; i++) if (rest[i] === '--patches') while (rest[i + 1] && !rest[i + 1].startsWith('--')) files.push(rest[++i]);
    body = files.length ? Buffer.concat(files.map((f) => fs.readFileSync(f))) : undefined;
    routes.prepare[1] = `/prepare?${new URLSearchParams({ ref: rest[0] || '', backend: rest[1] || '',
      ...(opt(rest, '--sha256') ? { sha256: opt(rest, '--sha256') } : {}), ...(opt(rest, '--toolchain') ? { toolchain: opt(rest, '--toolchain') } : {}),
      ...(body ? { patch_sha256: crypto.createHash('sha256').update(body).digest('hex') } : {}) })}`;
  }
  let failed = false;
  const code = await request(hostport, ...routes[verb], (l) => { console.log(l); if (/"event":"done","ok":false/.test(l)) failed = true; }, body);
  process.exit(code !== 200 ? 2 : failed ? 1 : 0);
}

/// Hold a lease and forward 127.0.0.1:LOCAL to the node's rpc-server through socat over mutual TLS, until interrupted.
async function connect(argv) {
  const hostport = argv[0]; const build = opt(argv, '--build') || ''; const local = +(opt(argv, '--local') || 50052);
  const leaseId = opt(argv, '--lease') || `${os.hostname().split('.')[0]}-${Date.now()}`; const model = opt(argv, '--model');
  const o = clientTls(hostport); let relay = null; let exited = false;
  if (run(['socat', '-V']).status !== 0) die('socat is required');
  const c = (n) => p('client', n);
  const code = await request(hostport, 'GET', `/attach?${new URLSearchParams({ lease: leaseId, build, ...(model ? { model } : {}) })}`, async (l) => {
    console.log(l); let v; try { v = JSON.parse(l); } catch { return; }
    if (v.event === 'server-exited' || v.event === 'relay-exited') exited = true;
    if (v.event === 'ready' && !relay) {
      relay = {};
      const r = await startSocat([`TCP-LISTEN:${local},bind=127.0.0.1,reuseaddr,fork,nodelay`,
        `OPENSSL:${o.host}:${v.relay_port},nodelay,cert=${c('client.pem')},key=${c('client.key')},cafile=${c('ca.pem')},verify=1`], 'local');
      relay = r.child;
      console.log(JSON.stringify(r.ok ? { schema: SCHEMA, event: 'local-endpoint', endpoint: `127.0.0.1:${local}` }
        : { schema: SCHEMA, event: 'local-endpoint-failed', log: r.child.logText.split('\n').slice(-5) }));
      if (!r.ok) process.kill(process.pid, 'SIGTERM');
    }
  });
  if (alive(relay)) relay.kill('SIGTERM');
  process.exit(code !== 200 ? 2 : exited ? 1 : 0);
}

// ------------------------------------------------------------------------------------------------ Mac node: launchd agent and Finder app

const LABEL = 'com.etgpu.rpc-node';
const xml = (v) => String(v).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

/// start | stop | status of `serve` as a launchd agent. Its plist lives in the node's home, not in LaunchAgents: it runs
/// only when started and does not come back at login. stop ends a lease the same way as SIGTERM (checked release).
function service(verb) {
  if (process.platform !== 'darwin') die('start/stop/status manage a launchd agent on macOS; on Linux use a systemd user service (README)');
  const domain = `gui/${process.getuid()}`; const plist = p('launchd.plist');
  const state = () => { const r = run(['launchctl', 'print', `${domain}/${LABEL}`]); const pid = /\bpid = (\d+)/.exec(r.stdout || '');
    return { loaded: r.status === 0, pid: pid ? +pid[1] : null, lease: readJson(p('state', 'lease.json'), null) }; };
  let s = state();
  if (verb === 'start' && !s.loaded) {
    if (!readJson(p('config.json'))) die(`no ${p('config.json')} (see README)`);
    const env = { ETGPU_RPC_NODE_HOME: HOME, PATH: [path.dirname(process.execPath), '/opt/homebrew/bin', '/usr/local/bin', '/usr/bin', '/bin', '/usr/sbin', '/sbin'].join(':') };
    fs.writeFileSync(plist, `<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>Label</key><string>${LABEL}</string>
<key>ProgramArguments</key><array>${[process.execPath, __filename, 'serve'].map((a) => `<string>${xml(a)}</string>`).join('')}</array>
<key>EnvironmentVariables</key><dict>${Object.entries(env).map(([k, v]) => `<key>${k}</key><string>${xml(v)}</string>`).join('')}</dict>
<key>RunAtLoad</key><true/>
<key>ExitTimeOut</key><integer>30</integer>
<key>StandardOutPath</key><string>${xml(p('serve.log'))}</string>
<key>StandardErrorPath</key><string>${xml(p('serve.log'))}</string>
</dict></plist>
`);
    const r = run(['launchctl', 'bootstrap', domain, plist]); if (r.status !== 0) die(`launchctl bootstrap: ${r.stderr.trim()}`);
  }
  if (verb === 'stop' && s.loaded) {
    const r = run(['launchctl', 'bootout', `${domain}/${LABEL}`]); if (r.status !== 0) die(`launchctl bootout: ${r.stderr.trim()}`);
    // bootout can return before serve has ended its lease and exited (ExitTimeOut 30 s)
    for (const t0 = Date.now(); state().loaded && Date.now() - t0 < 40000;) run(['sleep', '0.5']);
  }
  const ended = verb === 'stop' && s.lease; s = state();
  if (verb === 'start' && !s.loaded) die(`not running (see ${p('serve.log')})`);
  console.log(s.loaded ? `running${s.pid ? ` (pid ${s.pid})` : ''}; lease: ${s.lease ? s.lease.id : 'none'}`
    : `stopped${ended ? `; ended lease ${ended.id}` : ''}`);
}

/// A menu bar launcher (a stay-open AppleScriptObjC applet made by osacompile, no Dock icon): the node's state,
/// Start, Stop (asks first when a client holds a lease) and Quit. It polls `status` every 10 s.
function macApp(argv) {
  if (process.platform !== 'darwin') die('mac-app is for macOS');
  const app = path.join(path.resolve(argv[0] || path.join(os.homedir(), 'Applications')), 'etGPU Node.app');
  const q = (s) => `"${String(s).replace(/\\/g, '\\\\').replace(/"/g, '\\"')}"`;
  const cmd = `quoted form of ${q(process.execPath)} & " " & quoted form of ${q(__filename)}`;
  const envp = process.env.ETGPU_RPC_NODE_HOME ? `"ETGPU_RPC_NODE_HOME=" & quoted form of ${q(HOME)} & " " & ` : '';
  const script = `use AppleScript version "2.4"
use framework "Foundation"
use framework "AppKit"
use scripting additions
property statusItem : missing value
property stateLine : missing value
property lastState : ""

on cli(v)
  return do shell script ${envp}${cmd} & " " & v & " 2>&1"
end cli

on addItem(m, t, a)
  set i to m's addItemWithTitle:t action:a keyEquivalent:""
  i's setTarget:me
  return i
end addItem

on run
  set statusItem to current application's NSStatusBar's systemStatusBar()'s statusItemWithLength:(current application's NSVariableStatusItemLength)
  set m to current application's NSMenu's alloc()'s init()
  m's setAutoenablesItems:false
  set stateLine to m's addItemWithTitle:"" action:(missing value) keyEquivalent:""
  stateLine's setEnabled:false
  m's addItem:(current application's NSMenuItem's separatorItem())
  my addItem(m, "Start", "startNode:")
  my addItem(m, "Stop", "stopNode:")
  m's addItem:(current application's NSMenuItem's separatorItem())
  my addItem(m, "Quit", "quitLauncher:")
  statusItem's setMenu:m
  my refresh()
end run

on refresh()
  try
    set lastState to cli("status")
  on error e
    set lastState to e
  end try
  stateLine's setTitle:lastState
  if lastState starts with "running" then
    statusItem's button()'s setTitle:"etGPU ●"
  else
    statusItem's button()'s setTitle:"etGPU ○"
  end if
end refresh

on idle
  my refresh()
  return 10
end idle

on run_(v)
  try
    cli(v)
  on error e
    activate
    display alert "etGPU Node" message e
  end try
  my refresh()
end run_

on startNode:sender
  my run_("start")
end startNode:

on stopNode:sender
  my refresh()
  if lastState starts with "running" and lastState does not contain "lease: none" then
    activate
    try
      display dialog "A client is using this Mac's GPU. Stop anyway? Its lease ends." buttons {"Cancel", "Stop"} default button "Cancel" with icon caution
    on error
      return
    end try
  end if
  my run_("stop")
end stopNode:

on quitLauncher:sender
  quit
end quitLauncher:

on quit
  if statusItem is not missing value then current application's NSStatusBar's systemStatusBar()'s removeStatusItem:statusItem
  continue quit
end quit
`;
  fs.mkdirSync(path.dirname(app), { recursive: true }); fs.rmSync(app, { recursive: true, force: true });
  for (const argv of [['osacompile', '-s', '-o', app, '-e', script],
    ['plutil', '-insert', 'LSUIElement', '-bool', 'true', path.join(app, 'Contents', 'Info.plist')], // menu bar only, no Dock icon
    ['codesign', '--force', '--sign', '-', app]]) { // the Info.plist change breaks osacompile's ad-hoc seal
    const r = run(argv); if (r.status !== 0) die(`${argv[0]}: ${r.stderr.trim()}`);
  }
  console.log(app);
}

// ------------------------------------------------------------------------------------------------ main

function opt(argv, name) { const i = argv.indexOf(name); return i >= 0 ? argv[i + 1] : undefined; }

const [cmd, ...argv] = process.argv.slice(2);
const commands = { init: () => init(argv), serve, call: () => call(argv), connect: () => connect(argv),
  start: () => service('start'), stop: () => service('stop'), status: () => service('status'), 'mac-app': () => macApp(argv) };
if (!commands[cmd]) {
  console.error('usage: etgpu-rpc-node init [--name HOST] [--ip ADDR]... | serve | start | stop | status | mac-app [DIR] | call HOST:PORT VERB [ARGS] | connect HOST:PORT --build ID [--lease ID] [--model NAME] [--local PORT]');
  process.exit(2);
}
Promise.resolve(commands[cmd]()).catch((e) => die(e.message));
