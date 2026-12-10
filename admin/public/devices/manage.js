const byId = (id) => document.getElementById(id);
const list = byId('device-list');
const form = byId('device-form');
const status = byId('device-status');
const save = byId('device-save');
const toggle = byId('device-toggle');
const fields = {
 id: byId('device-id'),
 name: byId('device-name'),
 street: byId('device-street'),
 lat: byId('device-lat'),
 lon: byId('device-lon'),
};
const query = new URLSearchParams(location.search);
let current;
let canWrite = false;
let busy = false;

function element(tag, text, className) {
 const node = document.createElement(tag);
 node.textContent = text;
 if (className) node.className = className;
 return node;
}

async function request(path = '', { method = 'GET', body, endpoint = '/api/devices' } = {}) {
 const response = await fetch(endpoint + path, {
  method,
  headers: {
   ...(method !== 'GET' && { 'X-Device-Action': 'manage' }),
   ...(body !== undefined && { 'Content-Type': 'application/json' }),
  },
  body: body === undefined ? undefined : JSON.stringify(body),
 });
 if (response.status === 204) return;
 const data = await response.json().catch(() => null);
 if (!response.ok) throw new Error(data?.error || (response.status === 404 ? 'Device not found.' : 'The request could not be completed.'));
 return data;
}

function renderForm() {
 const creating = query.has('new');
 const editable = canWrite && (creating || current);
 byId('device-heading').textContent = creating ? 'Register device' : (current?.Name || current?.DeviceId || 'Select a device');
 form.hidden = !current && !(creating && canWrite);
 fields.id.value = current?.DeviceId ?? '';
 fields.id.readOnly = !creating;
 fields.name.value = current?.Name ?? '';
 fields.street.value = current?.StreetName ?? '';
 fields.lat.value = current?.Latitude ?? '';
 fields.lon.value = current?.Longitude ?? '';
 for (const field of [fields.name, fields.street, fields.lat, fields.lon]) field.readOnly = !editable;
 save.hidden = !editable;
 save.textContent = creating ? 'Register device' : 'Save changes';
 toggle.hidden = !canWrite || !current;
 toggle.textContent = current?.IsActive ? 'Deactivate device' : 'Reactivate device';
 const seen = current?.LastSeenAt;
 byId('device-seen').textContent = current ? `Last seen ${seen ? new Date(seen).toLocaleString() : 'never'}` : '';
}

async function loadDevices() {
 const data = await request();
 canWrite = data.canWrite;
 byId('device-add').hidden = !canWrite;
 list.replaceChildren();
 for (const device of data.devices) {
  const card = element('a', '', 'item device-item');
  card.href = '?device=' + encodeURIComponent(device.DeviceId);
  const top = element('div', '', 'item-top');
  top.append(element('strong', device.Name || device.DeviceId), element('span',
   device.IsActive ? 'Active' : 'Inactive', device.IsActive ? 'badge' : 'badge device-inactive'));
  card.append(top, element('p', [device.DeviceId, device.StreetName].filter(Boolean).join(' · ')));
  if (device.DeviceId === (query.get('device') || current?.DeviceId)) {
   card.classList.add('selected');
   card.setAttribute('aria-current', 'true');
  }
  list.append(card);
 }
 byId('device-list-status').textContent = data.devices.length ? '' : 'No registered devices.';
}

async function submit(action) {
 if (busy) return;
 busy = true;
 save.disabled = true;
 toggle.disabled = true;
 status.textContent = '';
 try { await action(); } catch (error) { status.textContent = error.message; }
 finally {
  busy = false;
  save.disabled = false;
  toggle.disabled = false;
 }
}

form.addEventListener('submit', (event) => {
 event.preventDefault();
 submit(async () => {
  const toNumber = (field) => field.value === '' ? null : field.valueAsNumber;
  const body = { name: fields.name.value, streetName: fields.street.value,
   latitude: toNumber(fields.lat), longitude: toNumber(fields.lon) };
  if (current) {
   await request('/' + encodeURIComponent(current.DeviceId), { method: 'PUT', body });
   current = (await request('/' + encodeURIComponent(current.DeviceId))).device;
   renderForm();
   await loadDevices();
   status.textContent = 'Changes saved.';
   return;
  }
  const created = await request('', { method: 'POST', body: { ...body, deviceId: fields.id.value.trim() } });
  form.hidden = true;
  byId('device-token').value = created.token;
  byId('device-token-panel').hidden = false;
  byId('device-token').focus();
  byId('device-token').select();
  byId('device-heading').textContent = created.deviceId;
  await loadDevices();
 });
});

toggle.addEventListener('click', () => {
 submit(async () => {
  const deactivating = current.IsActive;
  if (deactivating && !confirm('Deactivate this device? It will lose API access. Its recordings will stay available.')) return;
  const path = '/' + encodeURIComponent(current.DeviceId);
  await request(path + (deactivating ? '' : '/reactivate'), { method: deactivating ? 'DELETE' : 'POST' });
  current = (await request(path)).device;
  renderForm();
  await loadDevices();
  status.textContent = deactivating ? 'Device deactivated.' : 'Device reactivated.';
 });
});

byId('device-copy').addEventListener('click', async () => {
 const token = byId('device-token');
 try {
  await navigator.clipboard.writeText(token.value);
  status.textContent = 'Token copied.';
 } catch {
  token.focus();
  token.select();
  status.textContent = 'Copy the selected token.';
 }
});

async function load() {
 try {
  await loadDevices();
  if (query.has('device')) current = (await request('/' + encodeURIComponent(query.get('device')))).device;
  renderForm();
  if (current) await loadRecipients();
 } catch (error) {
  byId('device-list-status').textContent = '';
  status.textContent = error.message;
 }
}
const recipientForm = byId('device-recipients');
const recipientChoices = byId('device-recipient-choices');
const recipientSave = byId('device-recipient-save');
const recipientStatus = byId('device-recipient-status');
let savingRecipients = false;

async function loadRecipients() {
 recipientForm.hidden = false;
 recipientStatus.textContent = 'Loading recipients…';
 try {
  const { recipients } = await request('', { endpoint: '/api/recipients' });
  recipientChoices.replaceChildren();
  for (const recipient of recipients) {
   const box = document.createElement('input');
   box.type = 'checkbox';
   box.name = 'phones';
   box.value = recipient.PhoneNumber;
   box.checked = recipient.deviceIds.includes(current.DeviceId);
   const number = '+' + recipient.PhoneNumber;
   const name = recipient.DisplayName ? recipient.DisplayName + ' · ' + number : number;
   const label = element('label', '');
   label.append(box, document.createTextNode(name + (recipient.IsActive ? '' : ' (inactive)')));
   recipientChoices.append(label);
  }
  recipientSave.hidden = recipients.length === 0;
  recipientStatus.textContent = recipients.length ? '' : 'Add a recipient to start assigning alerts.';
 } catch (error) {
  recipientStatus.textContent = error.message;
 }
}

recipientForm.addEventListener('submit', async (event) => {
 event.preventDefault();
 if (savingRecipients || recipientSave.hidden) return;
 savingRecipients = true;
 recipientStatus.textContent = 'Saving recipients…';
 try {
  await request('/devices/' + encodeURIComponent(current.DeviceId), {
   endpoint: '/api/recipients', method: 'PUT',
   body: { phones: new FormData(recipientForm).getAll('phones') },
  });
  recipientStatus.textContent = 'Recipients saved.';
 } catch (error) {
  recipientStatus.textContent = error.message;
 } finally {
  savingRecipients = false;
 }
});

load();
