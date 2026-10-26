// Image leases without a GPU: a fake sd-server (the sdcpp job API, a PNG after two polls, logs the prompt) behind a
// real `serve`, a real `image` client, certificates from `init`, and a preempted "service" that is a flag file.
'use strict';
const test = require('node:test');
const assert = require('node:assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const https = require('https');
const crypto = require('crypto');
const { spawn, spawnSync } = require('child_process');

const BIN = path.join(__dirname, '..', 'bin', 'etgpu-rpc-node.js');
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'etgpu-rpc-node-img-'));
const nodeHome = path.join(tmp, 'node'), clientHome = path.join(tmp, 'client');
const base = 53000 + Math.floor(Math.random() * 1000) * 4;
const [PORT, RPC, RELAY, IMG] = [base, base + 1, base + 2, base + 3];
const flag = path.join(tmp, 'service-running');
const PNG = Buffer.concat([Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), Buffer.from('fake image body')]);

const cli = (home, args) => spawnSync(process.execPath, [BIN, ...args], { env: { ...process.env, ETGPU_RPC_NODE_HOME: home }, encoding: 'utf8' });
const start = (home, args) => spawn(process.execPath, [BIN, ...args], { env: { ...process.env, ETGPU_RPC_NODE_HOME: home } });
const until = async (cond, ms = 15000) => { const t0 = Date.now(); while (!(await cond())) { if (Date.now() - t0 > ms) throw new Error('timeout'); await new Promise((r) => setTimeout(r, 50)); } };
const client = (n) => fs.readFileSync(path.join(clientHome, 'client', n));
/// One control request with the client certificate: { status, json | body }.
const api = (method, pathq, body) => new Promise((resolve, reject) => {
  const r = https.request({ host: '127.0.0.1', port: PORT, servername: 'localhost', method, path: pathq, ca: client('ca.pem'), cert: client('client.pem'),
    key: client('client.key'), headers: body ? { 'content-type': 'application/json' } : {} }, (res) => {
    const chunks = []; res.on('data', (c) => chunks.push(c));
    res.on('end', () => { const b = Buffer.concat(chunks); let json = null; try { json = JSON.parse(b.toString('utf8')); } catch {} resolve({ status: res.statusCode, json, body: b }); });
  });
  r.on('error', reject); r.end(body);
});
/// Hold an image lease from the test: resolves with the open request once `ready` (or a refusal) arrives.
const holdLease = (image, leaseId) => new Promise((resolve, reject) => {
  const r = https.request({ host: '127.0.0.1', port: PORT, servername: 'localhost', path: `/attach?image=${image}&lease=${leaseId}`, ca: client('ca.pem'),
    cert: client('client.pem'), key: client('client.key') }, (res) => {
    let buf = ''; res.on('data', (d) => { buf += d; if (buf.includes('"event":"ready"')) resolve({ req: r, status: res.statusCode, text: buf }); });
    res.on('end', () => resolve({ req: r, status: res.statusCode, text: buf }));
  });
  r.on('error', reject); r.end();
});

let serve; let fake;
test.before(() => {
  fake = path.join(tmp, 'fake-sd-server.js');
  fs.writeFileSync(fake, `#!${process.execPath}
const http = require('http'); const a = process.argv; const port = +a[a.indexOf('--listen-port') + 1];
if (a[a.indexOf('--listen-ip') + 1] !== '127.0.0.1' || !a.includes('--diffusion-model')) process.exit(4);
const jobs = {}; let n = 0; const png = Buffer.from(${JSON.stringify(PNG.toString('base64'))}, 'base64');
setTimeout(() => http.createServer((req, res) => { let body = ''; req.on('data', (d) => (body += d)); req.on('end', () => {
  const send = (code, v) => { res.writeHead(code, { 'content-type': 'application/json' }); res.end(JSON.stringify(v)); };
  if (req.url === '/sdcpp/v1/img_gen') { const v = JSON.parse(body); console.error('[INFO] generate prompt: ' + v.prompt);
    console.error('received ' + JSON.stringify(v)); if (v.prompt === 'crash') process.exit(5);
    const { prompt, negative_prompt, ...rest } = v; require('fs').writeFileSync(process.env.FAKE_SD_LAST || '/dev/null', JSON.stringify(rest));
    const id = 'job_' + (++n); jobs[id] = { polls: 0, v }; return send(202, { id, kind: 'img_gen', status: 'queued', created: 1 }); }
  const m = /^\\/sdcpp\\/v1\\/jobs\\/([A-Za-z0-9_-]+)(\\/cancel)?$/.exec(req.url); const j = m && jobs[m[1]];
  if (!j) return send(404, { error: 'no job' });
  if (m[2]) { j.cancelled = true; return send(200, { id: m[1], status: 'cancelled' }); }
  const done = ++j.polls >= 2;
  const status = j.cancelled ? 'cancelled' : !done ? 'generating' : j.v.prompt === 'fail' ? 'failed' : 'completed';
  send(200, { id: m[1], status, queue_position: 0, result: status === 'completed' ? { output_format: 'png', images: [{ index: 0, b64_json: png.toString('base64'),
    seen: j.v }] } : null, error: status === 'failed' ? { code: 'generation_failed', message: 'x' } : null });
}); }).listen(port, '127.0.0.1'), 300);
`, { mode: 0o755 });
  assert.strictEqual(cli(nodeHome, ['init', '--name', 'localhost']).status, 0);
  fs.mkdirSync(path.join(clientHome, 'client'), { recursive: true });
  for (const n of ['ca.pem', 'client.pem', 'client.key']) fs.copyFileSync(path.join(nodeHome, 'tls/client-bundle', n), path.join(clientHome, 'client', n));
  const sha = crypto.createHash('sha256').update(fs.readFileSync(fake)).digest('hex');
  const image = { server_path: fake, server_sha256: sha, args: ['--diffusion-model', '/models/x.gguf'], defaults: { width: 1024, height: 1024, steps: 8, cfg: 1.0 } };
  fs.writeFileSync(path.join(nodeHome, 'config.json'), JSON.stringify({ host: '127.0.0.1', port: PORT, rpc_port: RPC, relay_port: RELAY, image_port: IMG,
    images: { zq8: image, badsha: { ...image, server_sha256: '0'.repeat(64) } }, llama_cache: path.join(tmp, 'cache'),
    preempt: [{ name: 'svc', active: ['test', '-f', flag], stop: ['rm', '-f', flag], start: ['touch', flag] }] }));
  fs.writeFileSync(flag, '');
  process.env.FAKE_SD_LAST = path.join(tmp, 'last-body.json'); // inherited by serve, then by the fake sd-server
  serve = start(nodeHome, ['serve']);
  return until(() => cli(clientHome, ['call', `localhost:${PORT}`, 'status']).status === 0);
});
test.after(() => { serve.kill('SIGTERM'); fs.rmSync(tmp, { recursive: true, force: true }); });

test('image: preempt, generate two PNGs, release and restore, no prompt in the record', async () => {
  fs.writeFileSync(path.join(tmp, 'prompt.txt'), 'a secret red apple\n');
  const out = path.join(tmp, 'apple.png');
  const caps = JSON.parse(cli(clientHome, ['call', `localhost:${PORT}`, 'caps']).stdout);
  assert.deepStrictEqual(caps.images, ['zq8', 'badsha']);
  const r = cli(clientHome, ['image', `localhost:${PORT}`, '--model', 'zq8', '--prompt-file', path.join(tmp, 'prompt.txt'), '--out', out, '--seed', '7', '--count', '2']);
  assert.strictEqual(r.status, 0, r.stdout + r.stderr);
  const events = r.stdout.trim().split('\n').map((l) => JSON.parse(l));
  assert.deepStrictEqual(events.filter((e) => e.event === 'job').map((e) => e.seed), [7, 8]);
  assert.ok(events.some((e) => e.event === 'preempted'));
  assert.deepStrictEqual(fs.readFileSync(out), PNG);
  assert.deepStrictEqual(fs.readFileSync(path.join(tmp, 'apple-1.png')), PNG);
  await until(() => fs.existsSync(flag));
  const leaseId = events.find((e) => e.event === 'ready').lease;
  const pm = JSON.parse(cli(clientHome, ['call', `localhost:${PORT}`, 'postmortem', leaseId]).stdout).record;
  assert.strictEqual(pm.reason, 'client-closed'); assert.strictEqual(pm.release.confirmed, true);
  assert.ok(!JSON.stringify(pm).includes('secret red apple'), 'the prompt is not kept in the lease record');
  assert.ok(!r.stdout.includes('secret red apple'));
});

test('image requests are bounded, defaults apply and metadata is off', async () => {
  const held = await holdLease('zq8', 'img-t2'); assert.strictEqual(held.status, 200);
  for (const body of [{}, { prompt: '' }, { prompt: 'x'.repeat(4097) }, { prompt: 'x', steps: 0 }, { prompt: 'x', cfg: 31 }, { prompt: 'x', width: 1000 },
    { prompt: 'x', width: 4096 }, { prompt: 'x', seed: -1 }, { prompt: 'x', out: '/tmp' }, [1]]) {
    const r = await api('POST', '/image/generate?lease=img-t2', JSON.stringify(body));
    assert.strictEqual(r.status, 400, JSON.stringify(body));
  }
  const wrong = await api('POST', '/image/generate?lease=other', JSON.stringify({ prompt: 'x' }));
  assert.strictEqual(wrong.status, 409);
  const g = await api('POST', '/image/generate?lease=img-t2', JSON.stringify({ prompt: 'x', width: 512 }));
  assert.strictEqual(g.status, 200); const job = g.json.job;
  await api('GET', `/image/job?lease=img-t2&job=${job}`);
  const done = await api('GET', `/image/job?lease=img-t2&job=${job}`);
  assert.strictEqual(done.json.status, 'completed'); assert.strictEqual(done.json.has_image, true);
  const png = await api('GET', `/image/png?lease=img-t2&job=${job}`);
  assert.deepStrictEqual(png.body, PNG);
  // what the node sent to sd-server: the image's defaults filled in, the request's width, no image metadata
  assert.deepStrictEqual(JSON.parse(fs.readFileSync(path.join(tmp, 'last-body.json'), 'utf8')), { seed: 42, width: 512, height: 1024, batch_count: 1,
    output_format: 'png', embed_image_metadata: false, sample_params: { sample_steps: 8, guidance: { txt_cfg: 1 } } });
  assert.strictEqual(JSON.parse(fs.readFileSync(path.join(nodeHome, 'state', 'lease.json'), 'utf8')).image, 'zq8');
  const fail = await api('POST', '/image/generate?lease=img-t2', JSON.stringify({ prompt: 'fail' }));
  await api('GET', `/image/job?lease=img-t2&job=${fail.json.job}`);
  assert.strictEqual((await api('GET', `/image/job?lease=img-t2&job=${fail.json.job}`)).json.status, 'failed');
  assert.strictEqual((await api('GET', `/image/png?lease=img-t2&job=${fail.json.job}`)).status, 409);
  const c = await api('POST', '/image/generate?lease=img-t2', JSON.stringify({ prompt: 'y' }));
  assert.strictEqual((await api('POST', `/image/cancel?lease=img-t2&job=${c.json.job}`)).json.status, 'cancelled');
  assert.strictEqual((await api('GET', '/image/job?lease=img-t2&job=..%2Fx')).status, 400);
  held.req.destroy();
  await until(() => fs.existsSync(flag));
  assert.strictEqual((await api('GET', `/image/job?lease=img-t2&job=${job}`)).status, 409); // no image lease any more
});

test('a changed sd-server binary, an unknown model and a crashing server are refused or recorded', async () => {
  const bad = cli(clientHome, ['image', `localhost:${PORT}`, '--model', 'badsha', '--prompt-file', path.join(tmp, 'prompt.txt'), '--out', path.join(tmp, 'b.png')]);
  assert.strictEqual(bad.status, 2); assert.match(bad.stdout, /identity-mismatch/);
  const none = cli(clientHome, ['image', `localhost:${PORT}`, '--model', 'nope', '--prompt-file', path.join(tmp, 'prompt.txt'), '--out', path.join(tmp, 'c.png')]);
  assert.strictEqual(none.status, 2); assert.match(none.stdout, /no-image-model/);
  fs.writeFileSync(path.join(tmp, 'crash.txt'), 'crash');
  const crash = cli(clientHome, ['image', `localhost:${PORT}`, '--model', 'zq8', '--prompt-file', path.join(tmp, 'crash.txt'), '--out', path.join(tmp, 'd.png')]);
  assert.strictEqual(crash.status, 1, crash.stdout);
  await until(() => fs.existsSync(flag));
  const id = crash.stdout.split('\n').filter(Boolean).map((l) => JSON.parse(l)).find((e) => e.event === 'ready').lease;
  const pm = JSON.parse(cli(clientHome, ['call', `localhost:${PORT}`, 'postmortem', id]).stdout).record;
  assert.strictEqual(pm.exit.code, 5);
  assert.ok(!JSON.stringify(pm.server_log).includes('crash"'), 'the prompt is redacted even when the server dies');
});
