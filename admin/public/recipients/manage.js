const byId = (id) => document.getElementById(id);
const form = byId('recipient-form');
const status = byId('recipient-status');
const toggle = byId('recipient-toggle');
const phone = byId('recipient-phone');
const nameField = byId('recipient-name');
const query = new URLSearchParams(location.search);
let selected = query.get('phone');
let creating = query.has('new');
let current;
let busy = false;

function element(tag, text, className) {
 const node = document.createElement(tag);
 node.textContent = text;
 if (className) node.className = className;
 return node;
}

async function request(path = '', method = 'GET', body) {
 const response = await fetch('/api/recipients' + path, {
  method,
  headers: {
   ...(method !== 'GET' && { 'X-Device-Action': 'manage' }),
   ...(body !== undefined && { 'Content-Type': 'application/json' }),
  },
  body: body === undefined ? undefined : JSON.stringify(body),
 });
 if (response.status === 204) return;
 const data = await response.json().catch(() => null);
 if (!response.ok) throw new Error(data?.error || (response.status === 404 ? 'Recipient not found.' : 'The request could not be completed.'));
 return data;
}

async function load() {
 const { recipients } = await request();
 const list = byId('recipient-list');
 list.replaceChildren();
 current = recipients.find((recipient) => recipient.PhoneNumber === selected);
 for (const recipient of recipients) {
  const number = '+' + recipient.PhoneNumber;
  const card = element('a', '', 'item device-item');
  card.href = '?phone=' + encodeURIComponent(recipient.PhoneNumber);
  if (recipient === current) {
   card.classList.add('selected');
   card.setAttribute('aria-current', 'true');
  }
  const top = element('div', '', 'item-top');
  top.append(element('strong', recipient.DisplayName || number),
   element('span', recipient.IsActive ? 'Active' : 'Inactive', recipient.IsActive ? 'badge' : 'badge device-inactive'));
  const count = recipient.deviceIds.length;
  card.append(top, element('p', [recipient.DisplayName && number, count + (count === 1 ? ' device' : ' devices')].filter(Boolean).join(' · ')));
  list.append(card);
 }
 byId('recipient-list-status').textContent = recipients.length ? '' : 'No notification recipients.';
 form.hidden = !current && !creating;
 byId('recipient-heading').textContent = creating ? 'Add recipient' : (current?.DisplayName || (current ? '+' + current.PhoneNumber : 'Select a recipient'));
 phone.value = current ? '+' + current.PhoneNumber : '';
 nameField.value = current?.DisplayName ?? '';
 toggle.hidden = !current;
 toggle.textContent = current?.IsActive ? 'Deactivate recipient' : 'Reactivate recipient';

}

async function submit(action) {
 if (busy) return;
 busy = true;
 status.textContent = '';
 try { await action(); }
 catch (error) { status.textContent = error.message; }
 finally { busy = false; }
}

form.addEventListener('submit', (event) => {
 event.preventDefault();
 submit(async () => {
  const result = await request(current ? '/' + current.PhoneNumber : '', current ? 'PUT' : 'POST', {
   name: nameField.value,
   phone: phone.value,
  });
  selected = result.phone;
  creating = false;
  history.replaceState(null, '', '?phone=' + encodeURIComponent(selected));
  await load();
  status.textContent = 'Recipient saved.';
 });
});

toggle.addEventListener('click', () => submit(async () => {
 const deactivating = current.IsActive;
 if (deactivating && !confirm('Stop WhatsApp notifications for this recipient?')) return;
 await request('/' + current.PhoneNumber + (deactivating ? '' : '/reactivate'), deactivating ? 'DELETE' : 'POST');
 await load();
 status.textContent = deactivating ? 'Recipient deactivated.' : 'Recipient reactivated.';
}));

load().catch((error) => {
 byId('recipient-list-status').textContent = '';
 status.textContent = error.message;
});
