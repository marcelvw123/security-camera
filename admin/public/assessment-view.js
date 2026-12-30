(() => {
  const list = document.getElementById('assessment-list');
  const status = document.getElementById('assessment-status');
  const more = document.getElementById('assessment-more');
  const refresh = document.getElementById('assessment-refresh');
  let offset = 0;
  let busy = false;

  function element(tag, text) {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function render(item) {
    const entry = element('details');
    entry.className = 'assessment-entry';
    const verdict = item.IsSuspicious ? 'Suspicious' : 'Not suspicious';
    entry.append(element('summary', `${verdict} · ${item.Scenario}`));
    const date = (item.IncidentAt ? 'Incident' : 'Assessed') + ' · ' +
      new Date(item.IncidentAt || item.CreatedAt).toLocaleString('en-GB', {
        dateStyle:'medium', timeStyle:'medium', timeZone:'Africa/Johannesburg'
      }) + ' SAST';
    const source = [item.DeviceName, item.Camera, date].filter(Boolean).join(' · ');
    entry.append(element('p', source), element('p', item.Filename));
    if (item.DeviceId) {
      const clip = element('a', 'View alert clip');
      clip.href = `/api/play/alert/${encodeURIComponent(item.DeviceId)}/${encodeURIComponent(item.ClipId)}`;
      entry.append(clip);
    }
    entry.append(element('p', item.Reasoning), element('p', `Model: ${item.Model}`));
    const prompt = element('details');
    prompt.append(element('summary', 'Prompt sent to the VLM'), element('p', item.Prompt));
    entry.append(prompt);
    if (item.FrameCount === 0) {
      entry.append(element('p', 'Frames were not retained for this assessment.'));
    } else {
      if (item.Prompt?.includes('Read the contact sheets in order')) {
        entry.append(element('p', 'The VLM received these sampled frames grouped into contact sheets.'));
      }
      const detectionOrder = item.DetectionFrameOrder ?? (item.HasDetectionFrame ? 1 : 0);
      const gallery = element('div');
      gallery.className = 'assessment-frames';
      entry.append(gallery);
      entry.addEventListener('toggle', function showFrames() {
        if (!entry.open) return;
        entry.removeEventListener('toggle', showFrames);
        for (let frameOrder = 1; frameOrder <= item.FrameCount; frameOrder += 1) {
          const label = frameOrder === detectionOrder ? 'Detection frame' : `Context frame ${frameOrder - Number(detectionOrder > 0 && frameOrder > detectionOrder)}`;
          const image = element('img');
          image.src = `/api/clip-assessments/${encodeURIComponent(item.ClipId)}/frames/${frameOrder}`;
          image.alt = label;
          image.loading = 'lazy';
          const figure = element('figure');
          image.addEventListener('error', () => image.replaceWith(element('p', 'Frame unavailable.')), { once: true });
          figure.append(image, element('figcaption', label));
          gallery.append(figure);
        }
      });
    }
    return entry;
  }

  async function load(reset = false) {
    if (busy) return;
    busy = true;
    refresh.disabled = true;
    more.disabled = true;
    status.textContent = 'Loading assessments…';
    try {
      const response = await fetch(`/api/clip-assessments?offset=${reset ? 0 : offset}`);
      if (!response.ok) throw new Error('Assessment request failed');
      const data = await response.json();
      if (reset) {
        list.replaceChildren();
        offset = 0;
      }
      list.append(...data.items.map(render));
      offset += data.items.length;
      more.hidden = !data.has_more;
      status.textContent = offset === 0 ? 'No assessments yet.' : '';
    } catch {
      status.textContent = 'Could not load VLM assessments.';
    } finally {
      busy = false;
      refresh.disabled = false;
      more.disabled = false;
    }
  }

  refresh.addEventListener('click', () => load(true));
  more.addEventListener('click', () => load());
  load(true);
})();
