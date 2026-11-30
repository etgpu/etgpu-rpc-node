// End-to-end check without a GPU: a fake rpc-server (echo, exits on "die") behind a real `serve` and real
// socat relays (ETGPU_TEST_RELAY=node: the node's relay in Node.js, as on Windows), a real `connect`, certificates from `init`, and a preempted "service" that is a flag file.
'use strict';
const test = require('node:test');
const assert = require('node:assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const net = require('net');
const tls = require('tls');
const { spawn, spawnSync } = require('child_process');

const BIN = path.join(__dirname, '..', 'bin', 'etgpu-rpc-node.js');
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'etgpu-rpc-node-'));
const nodeHome = path.join(tmp, 'node'), clientHome = path.join(tmp, 'client');
const base = 51000 + Math.floor(Math.random() * 1000) * 4;
const [PORT, RPC, LOCAL, RELAY] = [base, base + 1, base + 2, base + 3];
const flag = path.join(tmp, 'service-running');
const cache = path.join(tmp, 'llama-cache');

const cli = (home, args) => spawnSync(process.execPath, [BIN, ...args], { env: { ...process.env, ETGPU_RPC_NODE_HOME: home }, encoding: 'utf8' });
const start = (home, args) => spawn(process.execPath, [BIN, ...args], { env: { ...process.env, ETGPU_RPC_NODE_HOME: home } });
const lines = (child) => { const out = []; let buf = ''; child.stdout.on('data', (d) => { buf += d; let i; while ((i = buf.indexOf('\n')) >= 0) { out.push(buf.slice(0, i)); buf = buf.slice(i + 1); } }); return out; };
const until = async (cond, ms = 15000) => { const t0 = Date.now(); while (!cond()) { if (Date.now() - t0 > ms) throw new Error('timeout'); await new Promise((r) => setTimeout(r, 50)); } };
const exited = (child) => new Promise((r) => (child.exitCode !== null ? r(child.exitCode) : child.on('exit', (c) => r(c))));
const fnv = (buf) => { let h = 0xcbf29ce484222325n; for (const b of buf) h = ((h ^ BigInt(b)) * 0x100000001b3n) & 0xffffffffffffffffn; return h.toString(16).padStart(16, '0'); };
const echo = (data) => new Promise((resolve, reject) => {
  const s = net.connect(LOCAL, '127.0.0.1'); let got = ''; s.on('data', (d) => { got += d; if (got.length >= data.length) { s.end(); resolve(got); } });
  s.on('error', reject); s.on('close', () => resolve(got)); s.write(data);
});

let serve;
test.before(() => {
  const fake = path.join(tmp, 'fake-rpc-server.js');
  // "hit:HASH" and "save:BYTES" make it log like rpc-server -c (with the hit-log patch) does.
  fs.writeFileSync(fake, `#!${process.execPath}
const fs = require('fs'); const fnv = ${fnv.toString()}; const dir = require('path').join(process.env.LLAMA_CACHE, 'rpc');
const port = +process.argv[process.argv.indexOf('-p') + 1];
require('net').createServer((s) => s.on('data', (d) => { const t = String(d); let m;
  if (t.includes('die')) process.exit(3);
  if ((m = /^hit:([0-9a-f]{16})$/.exec(t))) console.error("[get_cached_file] loaded from cache '" + dir + '/' + m[1] + "'");
  if ((m = /^save:(.*)$/s.exec(t))) { const h = fnv(Buffer.from(m[1])); fs.writeFileSync(dir + '/' + h, m[1]); console.error("[set_tensor] saved to '" + dir + '/' + h + "'"); }
  s.write(d); })).listen(port, '127.0.0.1');
`, { mode: 0o755 });
  assert.strictEqual(cli(nodeHome, ['init', '--name', 'localhost']).status, 0);
  fs.mkdirSync(path.join(clientHome, 'client'), { recursive: true });
  for (const n of ['ca.pem', 'client.pem', 'client.key']) fs.copyFileSync(path.join(nodeHome, 'tls/client-bundle', n), path.join(clientHome, 'client', n));
  fs.writeFileSync(path.join(nodeHome, 'config.json'), JSON.stringify({ host: '127.0.0.1', port: PORT, rpc_port: RPC, relay_port: RELAY, server_path: fake, llama_cache: cache, cache_max_bytes: 100,
    ...(process.env.ETGPU_TEST_RELAY ? { relay: process.env.ETGPU_TEST_RELAY } : {}),
    preempt: [{ name: 'svc', active: ['test', '-f', flag], stop: ['rm', '-f', flag], start: ['touch', flag] }] }));
  fs.writeFileSync(flag, '');
  fs.mkdirSync(path.join(cache, 'rpc'), { recursive: true });
  const good = Buffer.from('tensor bytes'); fs.writeFileSync(path.join(cache, 'rpc', fnv(good)), good);
  fs.writeFileSync(path.join(cache, 'rpc', '00000000deadbeef'), 'short');
  serve = start(nodeHome, ['serve']);
  return until(() => cli(clientHome, ['call', `localhost:${PORT}`, 'status']).status === 0);
});
test.after(() => { serve.kill('SIGTERM'); fs.rmSync(tmp, { recursive: true, force: true }); });

test('lease: preempt, relay over mutual TLS, busy, restore on close', async () => {
  const c = start(clientHome, ['connect', `localhost:${PORT}`, '--lease', 'l1', '--local', String(LOCAL)]); const out = lines(c);
  await until(() => out.some((l) => l.includes('local-endpoint')));
  assert.ok(!fs.existsSync(flag), 'service stopped during the lease');
  assert.strictEqual(await echo('hello through tls'), 'hello through tls');
  // the relay port demands a client certificate from the same CA
  const noCert = await new Promise((resolve) => {
    const s = tls.connect({ host: '127.0.0.1', port: RELAY, servername: 'localhost', ca: fs.readFileSync(path.join(clientHome, 'client/ca.pem')) });
    s.on('secureConnect', () => s.write('x')); s.on('data', () => resolve('data')); s.on('error', () => resolve('refused')); s.on('close', () => resolve('refused'));
  });
  assert.strictEqual(noCert, 'refused');
  const busy = cli(clientHome, ['connect', `localhost:${PORT}`, '--lease', 'l2', '--local', String(LOCAL + 1)]);
  assert.strictEqual(busy.status, 2); assert.match(busy.stdout, /"refused":"busy"/);
  c.kill('SIGINT'); await exited(c);
  await until(() => fs.existsSync(flag));
  const pm = JSON.parse(cli(clientHome, ['call', `localhost:${PORT}`, 'postmortem', 'l1']).stdout);
  assert.strictEqual(pm.record.reason, 'client-closed'); assert.deepStrictEqual(pm.record.restored.map((r) => r.start), [true]);
});

test('server exit ends the lease with a record and a nonzero connect exit', async () => {
  const c = start(clientHome, ['connect', `localhost:${PORT}`, '--lease', 'l3', '--local', String(LOCAL)]); const out = lines(c);
  await until(() => out.some((l) => l.includes('local-endpoint')));
  await echo('die');
  assert.strictEqual(await exited(c), 1);
  assert.ok(out.some((l) => l.includes('"event":"server-exited"')));
  await until(() => fs.existsSync(flag));
  const pm = JSON.parse(cli(clientHome, ['call', `localhost:${PORT}`, 'postmortem', 'l3']).stdout);
  assert.strictEqual(pm.record.reason, 'server-exited'); assert.strictEqual(pm.record.exit.code, 3);
});

test('no client certificate: refused by TLS', async () => {
  const err = await new Promise((resolve) => {
    const s = tls.connect({ host: '127.0.0.1', port: PORT, ca: fs.readFileSync(path.join(clientHome, 'client/ca.pem')), servername: 'localhost' });
    s.on('secureConnect', () => { s.write('GET /status HTTP/1.1\r\nhost: x\r\n\r\n'); });
    s.on('data', () => resolve(null)); s.on('error', (e) => resolve(e)); s.on('close', () => resolve('closed'));
  });
  assert.ok(err, 'no response without a client certificate');
});

test('relay port is closed without a lease', async () => {
  const r = await new Promise((resolve) => { const s = net.connect(RELAY, '127.0.0.1'); s.on('connect', () => { s.destroy(); resolve('open'); }); s.on('error', () => resolve('closed')); });
  assert.strictEqual(r, 'closed');
});

test('prepare refuses an unknown toolchain before downloading', () => {
  const t1 = cli(clientHome, ['call', `localhost:${PORT}`, 'prepare', 'b1', 'cpu', '--toolchain', 'nope']);
  assert.strictEqual(t1.status, 1); assert.match(t1.stdout, /toolchain nope is not in the node's config/);
});

test('prepare refuses a patch set whose sha256 differs from the one declared', async () => {
  const d = path.join(clientHome, 'client'); const r = (n) => fs.readFileSync(path.join(d, n));
  const out = await new Promise((resolve, reject) => {
    const req = require('https').request({ host: '127.0.0.1', port: PORT, servername: 'localhost', method: 'POST', ca: r('ca.pem'), cert: r('client.pem'), key: r('client.key'),
      path: `/prepare?ref=b1&backend=cpu&patch_sha256=${'0'.repeat(64)}` }, (res) => { let b = ''; res.on('data', (c) => (b += c)); res.on('end', () => resolve(b)); });
    req.on('error', reject); req.end('some patch\n');
  });
  assert.match(out, /"ok":false,"error":"patch set sha256 [0-9a-f]{64} != 0{64}"/);
});

test('cache-verify removes files whose content does not match their name', () => {
  const r = JSON.parse(cli(clientHome, ['call', `localhost:${PORT}`, 'cache-verify']).stdout);
  assert.strictEqual(r.verified, 1); assert.deepStrictEqual(r.removed.map((f) => f.hash), ['00000000deadbeef']);
});

const call = (...a) => cli(clientHome, ['call', `localhost:${PORT}`, ...a]);
const lease = async (id, model, sends) => {
  const c = start(clientHome, ['connect', `localhost:${PORT}`, '--lease', id, '--model', model, '--local', String(LOCAL)]); const out = lines(c);
  await until(() => out.some((l) => l.includes('local-endpoint')));
  for (const d of sends) await echo(d);
  return c;
};
const good = fnv(Buffer.from('tensor bytes')), a40 = fnv(Buffer.from('a'.repeat(40))), b70 = fnv(Buffer.from('b'.repeat(70)));

test('cache: hits and misses per lease, attributed to its model; no delete during a lease', async () => {
  const c = await lease('l4', 'm1', [`hit:${good}`, `save:${'a'.repeat(40)}`]);
  await until(() => JSON.parse(call('caps').stdout).lease.cache.misses === 1);
  assert.deepStrictEqual(JSON.parse(call('caps').stdout).lease.cache, { model: 'm1', hits: 1, hit_bytes: 12, misses: 1, miss_bytes: 40 });
  const busy = call('cache-delete', 'm1'); assert.strictEqual(busy.status, 2); assert.match(busy.stdout, /"refused":"busy"/);
  c.kill('SIGINT'); await exited(c);
  const pm = JSON.parse(call('postmortem', 'l4').stdout).record;
  assert.deepStrictEqual(pm.cache, { model: 'm1', hits: 1, hit_bytes: 12, misses: 1, miss_bytes: 40, trimmed: { files: 0, bytes: 0 } });
  const cache = JSON.parse(call('cache').stdout);
  assert.deepStrictEqual(cache.models.map(({ model, files, bytes }) => ({ model, files, bytes })), [{ model: 'm1', files: 2, bytes: 52 }]);
  assert.deepStrictEqual(cache.unattributed, { files: 0, bytes: 0 }); assert.strictEqual(cache.limit_bytes, 100);
});

test('cache: over the limit, the least recently used files go at the lease end', async () => {
  fs.utimesSync(path.join(cache, 'rpc', a40), 1000, 1000); // m1's own file, unused since
  const c = await lease('l5', 'm2', [`hit:${good}`, `save:${'b'.repeat(70)}`]);
  c.kill('SIGINT'); await exited(c);
  assert.deepStrictEqual(JSON.parse(call('postmortem', 'l5').stdout).record.cache.trimmed, { files: 1, bytes: 40 });
  assert.deepStrictEqual(fs.readdirSync(path.join(cache, 'rpc')).sort(), [good, b70].sort());
  const caps = JSON.parse(call('caps').stdout).cache;
  assert.deepStrictEqual(caps.models.map((m) => [m.model, m.files]).sort(), [['m1', 1], ['m2', 2]]); assert.strictEqual(caps.bytes, 82);
});

test('cache-delete: by model (files another model uses are kept), unknown model, unattributed', () => {
  assert.deepStrictEqual(JSON.parse(call('cache-delete', 'm1').stdout), { schema: 1, ok: true, model: 'm1', removed: { files: 0, bytes: 0 }, kept_shared: 1 });
  const none = call('cache-delete', 'm1'); assert.strictEqual(none.status, 2); assert.match(none.stdout, /"refused":"no-model"/);
  assert.match(call('cache-delete', '../x').stdout, /"refused":"bad-model"/);
  fs.writeFileSync(path.join(cache, 'rpc', '0123456789abcdef'), 'stray');
  assert.deepStrictEqual(JSON.parse(call('cache-delete', '--unattributed').stdout).removed, { files: 1, bytes: 5 });
  assert.deepStrictEqual(JSON.parse(call('cache-delete', 'm2').stdout).removed, { files: 2, bytes: 82 });
  const after = JSON.parse(call('cache').stdout); assert.deepStrictEqual([after.files.length, after.models], [0, []]);
});

// last: it stops the shared serve
test('serve stopped during a lease: connect reports connection-lost and exits 1, the service is restored', async () => {
  const c = start(clientHome, ['connect', `localhost:${PORT}`, '--lease', 'l-stop', '--local', String(LOCAL)]); const out = lines(c);
  await until(() => out.some((l) => l.includes('local-endpoint')));
  assert.ok(!fs.existsSync(flag));
  serve.kill('SIGTERM');
  assert.strictEqual(await exited(c), 1);
  assert.ok(out.some((l) => l.includes('"event":"connection-lost"')));
  assert.ok(fs.existsSync(flag));
});
