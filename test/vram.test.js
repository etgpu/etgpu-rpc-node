// VRAM detection and the lease's need_bytes check against a fake /sys and /proc (ETGPU_RPC_NODE_SYSFS): a display on
// the card, a process's DRM fdinfo, the reserve, and a refusal with the stopped service restored.
'use strict';
const test = require('node:test');
const assert = require('node:assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const https = require('https');
const { spawn, spawnSync } = require('child_process');

const BIN = path.join(__dirname, '..', 'bin', 'etgpu-rpc-node.js');
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'etgpu-rpc-node-vram-'));
const nodeHome = path.join(tmp, 'node'), clientHome = path.join(tmp, 'client'), sys = path.join(tmp, 'sysfs');
const base = 53000 + Math.floor(Math.random() * 1000) * 4;
const [PORT, RPC, RELAY] = [base, base + 1, base + 3];
const flag = path.join(tmp, 'service-running'), busyFlag = path.join(tmp, 'service-busy');
const GiB = 2 ** 30;
const env = { ...process.env, ETGPU_RPC_NODE_HOME: nodeHome, ETGPU_RPC_NODE_SYSFS: sys };
const cli = (home, args) => spawnSync(process.execPath, [BIN, ...args], { env: { ...process.env, ETGPU_RPC_NODE_HOME: home }, encoding: 'utf8' });
const until = async (cond, ms = 15000) => { const t0 = Date.now(); while (!(await cond())) { if (Date.now() - t0 > ms) throw new Error('timeout'); await new Promise((r) => setTimeout(r, 50)); } };
const put = (rel, text) => { const f = path.join(sys, rel); fs.mkdirSync(path.dirname(f), { recursive: true }); fs.writeFileSync(f, text); };

/// One request to the node over mutual TLS: the NDJSON lines (an /attach stream ends when the node ends the lease).
const request = (pathq, onLine = () => {}) => new Promise((resolve, reject) => {
  const c = (n) => fs.readFileSync(path.join(clientHome, 'client', n));
  const req = https.request({ host: '127.0.0.1', port: PORT, path: pathq, ca: c('ca.pem'), cert: c('client.pem'), key: c('client.key'),
    servername: 'localhost' }, (res) => {
    let buf = ''; const out = [];
    res.on('data', (d) => { buf += d; let i; while ((i = buf.indexOf('\n')) >= 0) { const l = JSON.parse(buf.slice(0, i)); out.push(l); onLine(l, req); buf = buf.slice(i + 1); } });
    res.on('close', () => resolve({ status: res.statusCode, lines: out })); // also when the client ends the lease
  });
  req.on('error', reject); req.end();
});

let serve;
test.before(async () => {
  // card1: the R9700 (34 GB, 1 GB used), with DP-1 connected; card1 has a compositor holding 512 MiB in fdinfo.
  fs.mkdirSync(path.join(sys, 'devices/0000:19:00.0'), { recursive: true });
  for (const [n, v] of [['vendor', '0x1002'], ['device', '0x7551'], ['mem_info_vram_total', String(34 * GiB)], ['mem_info_vram_used', String(GiB)]])
    put(`devices/0000:19:00.0/${n}`, v + '\n');
  fs.mkdirSync(path.join(sys, 'sys/class/drm/card1'), { recursive: true });
  fs.symlinkSync(path.join(sys, 'devices/0000:19:00.0'), path.join(sys, 'sys/class/drm/card1/device'));
  put('sys/class/drm/card1-DP-1/status', 'connected\n');
  put('sys/class/drm/card1-DP-2/status', 'disconnected\n');
  put('proc/4242/comm', 'gnome-shell\n');
  put('proc/4242/fdinfo/7', 'drm-driver:\tamdgpu\ndrm-pdev:\t0000:19:00.0\ndrm-client-id:\t12\ndrm-memory-vram:\t524288 KiB\n');
  put('proc/4242/fdinfo/8', 'drm-driver:\tamdgpu\ndrm-pdev:\t0000:19:00.0\ndrm-client-id:\t12\ndrm-memory-vram:\t524288 KiB\n'); // same client
  const fake = path.join(tmp, 'fake-rpc-server.js');
  fs.writeFileSync(fake, `#!${process.execPath}\nrequire('net').createServer(() => {}).listen(+process.argv[process.argv.indexOf('-p') + 1], '127.0.0.1');\n`, { mode: 0o755 });
  assert.strictEqual(cli(nodeHome, ['init', '--name', 'localhost']).status, 0);
  fs.mkdirSync(path.join(clientHome, 'client'), { recursive: true });
  for (const n of ['ca.pem', 'client.pem', 'client.key']) fs.copyFileSync(path.join(nodeHome, 'tls/client-bundle', n), path.join(clientHome, 'client', n));
  fs.writeFileSync(path.join(nodeHome, 'config.json'), JSON.stringify({ host: '127.0.0.1', port: PORT, rpc_port: RPC, relay_port: RELAY, server_path: fake,
    cache: false, preempt: [{ name: 'svc', active: ['test', '-f', flag], busy: ['test', '-f', busyFlag], stop: ['rm', '-f', flag], start: ['touch', flag] }] }));
  fs.writeFileSync(flag, '');
  serve = spawn(process.execPath, [BIN, 'serve'], { env });
  await until(async () => { try { return (await request('/status')).status === 200; } catch { return false; } });
});
test.after(() => { serve.kill('SIGTERM'); fs.rmSync(tmp, { recursive: true, force: true }); });

test('caps: display, per-process VRAM, reserve and what is available', async () => {
  const caps = (await request('/caps')).lines[0];
  const g = caps.gpus.find((x) => x.pci_slot === '0000:19:00.0');
  assert.deepStrictEqual([g.display, g.display_outputs, g.vram_reserve, g.vram_available], [true, ['DP-1'], 2 * GiB, 32 * GiB]);
  assert.deepStrictEqual(g.vram_processes, [{ pid: 4242, comm: 'gnome-shell', bytes: 512 * 2 ** 20 }]); // one client counted once
});

test('lease: refused before rpc-server when the free VRAM minus the reserve is short, service restored', async () => {
  // free = 34 - 1 - 2 (display reserve) = 31 GiB < 32 GiB
  const r = await request(`/attach?lease=v1&need_bytes=${32 * GiB}`);
  const end = r.lines.find((l) => l.event === 'released');
  assert.strictEqual(end.reason, 'vram-short');
  assert.deepStrictEqual([end.need_bytes, end.free_bytes, end.reserve_bytes, end.display], [32 * GiB, 31 * GiB, 2 * GiB, true]);
  assert.ok(fs.existsSync(flag), 'the stopped service is back');
  assert.ok(!r.lines.some((l) => l.event === 'ready'));
  assert.deepStrictEqual([end.release.server, end.release.relay, end.release.restored_ok, end.release.confirmed], [null, null, true, true]);
});

test('lease: ready when it fits; a bad need_bytes is refused', async () => {
  let ready = false;
  await request(`/attach?lease=v2&need_bytes=${30 * GiB}`, (l, req) => { if (l.event === 'ready') { ready = true; req.destroy(); } }).catch(() => {});
  assert.ok(ready);
  await until(async () => (await request('/status')).lines[0].lease === null);
  // checked release: rpc-server exited (SIGTERM) before the service started again, and the record says so
  const rec = (await request('/postmortem?lease=v2')).lines[0].record;
  assert.deepStrictEqual([rec.release.server.exited, rec.release.restored_ok, rec.release.confirmed, fs.existsSync(flag)], [true, true, true, true]);
  assert.strictEqual(rec.release.vram_used_after, 2 ** 30);
  for (const bad of ['0', '-1', '1.5', 'x']) assert.strictEqual((await request(`/attach?lease=v3&need_bytes=${bad}`)).status, 400);
});

test('lease: refused while a preempted service is working, and that service is left running', async () => {
  fs.writeFileSync(busyFlag, '');
  try {
    const r = await request(`/attach?lease=v4&need_bytes=${GiB}`);
    assert.deepStrictEqual([r.status, r.lines[0].refused, r.lines[0].detail.services], [409, 'service-busy', ['svc']]);
    assert.ok(fs.existsSync(flag), 'the service was not stopped');
  } finally { fs.rmSync(busyFlag, { force: true }); }
});

test('a malformed vram_reserve stops serve at start', () => {
  const home = path.join(tmp, 'bad'); fs.mkdirSync(home);
  fs.writeFileSync(path.join(home, 'config.json'), JSON.stringify({ port: 1, rpc_port: 2, relay_port: 3, vram_reserve: { default: '2 GB' } }));
  const r = spawnSync(process.execPath, [BIN, 'serve'], { env: { ...env, ETGPU_RPC_NODE_HOME: home }, encoding: 'utf8', timeout: 10000 });
  assert.notStrictEqual(r.status, 0);
  assert.match(r.stderr + r.stdout, /vram_reserve/);
});
