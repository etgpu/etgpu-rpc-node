// A client that leaves while the node's relay (socat) is still starting: the lease's release must wait for that
// socat to exit and record it, not finish with relay=null and leave socat running unrecorded.
'use strict';
const test = require('node:test');
const assert = require('node:assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const https = require('https');
const { spawn, spawnSync } = require('child_process');

const BIN = path.join(__dirname, '..', 'bin', 'etgpu-rpc-node.js');
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'etgpu-rpc-node-race-'));
const nodeHome = path.join(tmp, 'node'), clientHome = path.join(tmp, 'client'), fakeBin = path.join(tmp, 'bin');
const base = 57000 + Math.floor(Math.random() * 1000) * 4;
const [PORT, RPC, RELAY] = [base, base + 1, base + 3];
const started = path.join(tmp, 'socat-started');
const until = async (cond, ms = 15000) => { const t0 = Date.now(); while (!(await cond())) { if (Date.now() - t0 > ms) throw new Error('timeout'); await new Promise((r) => setTimeout(r, 50)); } };

const request = (pathq, onReq = () => {}) => new Promise((resolve, reject) => {
  const c = (n) => fs.readFileSync(path.join(clientHome, 'client', n));
  const req = https.request({ host: '127.0.0.1', port: PORT, path: pathq, ca: c('ca.pem'), cert: c('client.pem'), key: c('client.key'),
    servername: 'localhost' }, (res) => {
    let buf = ''; res.on('data', (d) => { buf += d; });
    res.on('close', () => resolve({ status: res.statusCode, lines: buf.split('\n').filter(Boolean).map((l) => JSON.parse(l)) }));
  });
  req.on('error', reject); req.end(); onReq(req); // the node sends /attach's headers with its first event, so act on the request
});

let serve;
test.before(async () => {
  // socat that answers -V but never reports "listening on": the node waits up to 10 s for it
  fs.mkdirSync(fakeBin);
  fs.writeFileSync(path.join(fakeBin, 'socat'), `#!/bin/sh\n[ "$1" = -V ] && exit 0\ntouch '${started}'\nexec sleep 60\n`, { mode: 0o755 });
  const fake = path.join(tmp, 'fake-rpc-server.js');
  fs.writeFileSync(fake, `#!${process.execPath}\nrequire('net').createServer(() => {}).listen(+process.argv[process.argv.indexOf('-p') + 1], '127.0.0.1');\n`, { mode: 0o755 });
  const env = { ...process.env, ETGPU_RPC_NODE_HOME: nodeHome };
  assert.strictEqual(spawnSync(process.execPath, [BIN, 'init', '--name', 'localhost'], { env }).status, 0);
  fs.mkdirSync(path.join(clientHome, 'client'), { recursive: true });
  for (const n of ['ca.pem', 'client.pem', 'client.key']) fs.copyFileSync(path.join(nodeHome, 'tls/client-bundle', n), path.join(clientHome, 'client', n));
  fs.writeFileSync(path.join(nodeHome, 'config.json'), JSON.stringify({ host: '127.0.0.1', port: PORT, rpc_port: RPC, relay_port: RELAY, server_path: fake, cache: false }));
  serve = spawn(process.execPath, [BIN, 'serve'], { env: { ...env, PATH: `${fakeBin}:${process.env.PATH}` } });
  await until(async () => { try { return (await request('/status')).status === 200; } catch { return false; } });
});
test.after(() => { serve.kill('SIGTERM'); fs.rmSync(tmp, { recursive: true, force: true }); });

test('a client leaving while the relay starts: the release waits for that relay and records its exit', async () => {
  await request('/attach?lease=r1', (req) => until(async () => fs.existsSync(started)).then(() => req.destroy())).catch(() => {});
  await until(async () => (await request('/status')).lines[0].lease === null);
  const rec = (await request('/postmortem?lease=r1')).lines[0].record;
  assert.strictEqual(rec.reason, 'client-closed');
  assert.ok(rec.release.relay, 'the relay is in the release');
  assert.deepStrictEqual([rec.release.relay.exited, rec.release.relay.signal, rec.release.confirmed], [true, 'SIGTERM', true]);
});
