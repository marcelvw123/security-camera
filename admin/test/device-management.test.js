import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import express from 'express';
import { deviceManagementRouter } from '../device-management.js';

test('registers, edits and deactivates devices without exposing stored credentials', async t => {
 const devices = new Map();
 let storedTokenHash;
 const app = express();
 app.use('/api/devices', deviceManagementRouter({
  async list() { return [...devices.values()]; },
  async read(id) { return devices.get(id); },
  async create(id, details, tokenHash) {
   if (devices.has(id)) throw Object.assign(new Error('duplicate'), { number:2627 });
   storedTokenHash = tokenHash;
   devices.set(id, { DeviceId:id, IsActive:true, ...details });
  },
  async update(id, details) {
   if (!devices.has(id)) return false;
   Object.assign(devices.get(id), details);
   return true;
  },
  async setActive(id, active) {
   if (!devices.has(id)) return false;
   devices.get(id).IsActive = active;
   return true;
  },
 }));
 const server = await new Promise(resolve => {
  const listener = app.listen(0, '127.0.0.1', () => resolve(listener));
 });
 t.after(() => new Promise(resolve => server.close(resolve)));
 const root = `http://127.0.0.1:${server.address().port}/api/devices`;
 const send = (path, method, body, extras = {}) => fetch(root + path, {
  method, headers:{ 'X-Device-Action':'manage', 'Content-Type':'application/json', ...extras },
  body:body === undefined ? undefined : JSON.stringify(body),
 });
 const details = { name:'Front', streetName:'Main Street', latitude:-26, longitude:28, deviceId:'camera-1' };
 assert.equal((await send('', 'POST', details, { 'X-Device-Action':'' })).status, 403);
 assert.equal((await send('', 'POST', details, { 'Sec-Fetch-Site':'cross-site' })).status, 403);
 assert.equal((await send('', 'POST', { ...details, longitude:null })).status, 400);
 assert.equal((await send('', 'POST', { ...details, latitude:91 })).status, 400);
 const registered = await send('', 'POST', details);
 assert.equal(registered.status, 201);
 const { token } = await registered.json();
 assert.match(token, /^[A-Za-z0-9_-]{43}$/);
 assert.deepEqual(storedTokenHash, createHash('sha256').update(token).digest());
 assert.equal((await send('', 'POST', details)).status, 409);
 const list = await (await fetch(root)).json();
 assert.equal(list.devices.length, 1);
 assert.ok(!JSON.stringify(list).includes(token));
 assert.equal((await send('/camera-1', 'PUT', { ...details, latitude:null, longitude:null })).status, 204);
 assert.equal((await fetch(root + '/camera-1').then(r => r.json())).device.latitude, null);
 assert.equal((await send('/camera-1', 'DELETE')).status, 204);
 assert.equal((await fetch(root + '/camera-1').then(r => r.json())).device.IsActive, false);
 assert.equal((await send('/missing', 'DELETE')).status, 404);
 assert.equal((await send('/camera-1/reactivate', 'POST')).status, 204);
 assert.equal((await fetch(root + '/camera-1').then(r => r.json())).device.IsActive, true);
});
