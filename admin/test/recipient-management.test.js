import assert from 'node:assert/strict';
import { once } from 'node:events';
import test from 'node:test';
import express from 'express';
import { recipientManagementRouter } from '../recipient-management.js';

test('validates recipient edits and requires admin mutation headers', async (t) => {
 const calls = [];
 const app = express();
 app.use('/api/recipients', recipientManagementRouter({
  list: async () => ({ recipients: [], devices: [] }),
  save: async (...args) => { calls.push(args); },
  saveDeviceRecipients: async (...args) => { calls.push(args); },
  setActive: async (...args) => { calls.push(args); return true; },
 }));
 const server = app.listen(0, '127.0.0.1');
 await once(server, 'listening');
 t.after(() => new Promise((resolve) => server.close(resolve)));
 const url = 'http://127.0.0.1:' + server.address().port + '/api/recipients';
 const headers = { 'Content-Type': 'application/json', 'X-Device-Action': 'manage' };
 const body = JSON.stringify({ phone: '+27 82 000 0000', name: ' Sam ', deviceIds: ['front'] });

 assert.equal((await (await fetch(url)).json()).canWrite, true);
 assert.equal((await fetch(url, { method: 'POST', body })).status, 403);
 assert.equal((await fetch(url, { method: 'POST', body, headers: { ...headers, 'Sec-Fetch-Site': 'cross-site' } })).status, 403);
 assert.equal((await fetch(url, { method: 'POST', body: '{}', headers })).status, 400);
 const creation = await fetch(url, { method: 'POST', body, headers });
 assert.equal(creation.status, 201);
 assert.deepEqual(await creation.json(), { phone: '27820000000' });
 assert.equal((await fetch(url + '/27810000000', { method: 'PUT', body, headers })).status, 200);
 assert.equal((await fetch(url + '/27820000000', { method: 'DELETE', headers })).status, 204);
 assert.equal((await fetch(url + '/27820000000/reactivate', { method: 'POST', headers })).status, 204);
 const details = { phone: '27820000000', name: 'Sam', deviceIds: ['front'] };
 const deviceUrl = url + '/devices/front';
 assert.equal((await fetch(deviceUrl, { method: 'PUT', headers, body: JSON.stringify({ phones: ['bad'] }) })).status, 400);
 for (const phones of [['27820000000', '27820000000'], []]) {
  assert.equal((await fetch(deviceUrl, { method: 'PUT', headers, body: JSON.stringify({ phones }) })).status, 204);
 }
 assert.deepEqual(calls, [[null, details], ['27810000000', details], ['27820000000', false],
  ['27820000000', true], ['front', ['27820000000']], ['front', []]]);
});
