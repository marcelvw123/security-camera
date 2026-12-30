// Pi filenames use the installation's local wall clock. Existing installations
// are in South Africa. Prefer the offset-aware detector event when present.
function recordingTime(filename) {
  const match = /_(20\d\d)(\d\d)(\d\d)_(\d\d)(\d\d)(\d\d)(?:_(\d{6}))?(?=[_.])/.exec(filename);
  if (!match) return null;
  const [,year,month,day,hour,minute,second,micros] = match;
  const wall = year+'-'+month+'-'+day+'T'+hour+':'+minute+':'+second+'.'+(micros || '000').slice(0,3);
  const ms = Date.parse(wall+'Z');
  if (!Number.isFinite(ms) || new Date(ms).toISOString() !== wall+'Z') return null;
  return ms - 2 * 3600000;
}

const clockSkew = 60000;
function stamp(row) {
  const {CapturedAt, LegacyCapture, ...media} = row;
  const latest = +row.CreatedAt + clockSkew;
  const stamp = CapturedAt ?? LegacyCapture;
  const captured = stamp instanceof Date ? +stamp :
    typeof stamp === 'string' && /(?:Z|[+-]\d\d:\d\d)$/i.test(stamp) ? Date.parse(stamp) : NaN;
  if (captured <= latest) return {...media, IncidentAt:new Date(captured), TimeSource:'Incident'};
  const recorded = recordingTime(row.Filename);
  if (recorded != null && recorded <= latest) return {...media, IncidentAt:new Date(recorded), TimeSource:'Recorded'};
  return {...media, IncidentAt:null, TimeSource:'Archived'};
}

const time = row => +(row.IncidentAt ?? row.CreatedAt);

// Read the indexed upload order in batches. Older uploads cannot displace a
// page once even the allowed clock skew puts them before its last entry.
export async function incidentPage(fetchBatch, offset, take) {
  const needed = offset + take;
  const size = Math.max(90, Math.min(needed, 500));
  let best = [];
  for (let skip = 0; ; skip += size) {
    const batch = await fetchBatch(skip, size);
    best = best.concat(batch.map(stamp)).sort((a,b) => time(b)-time(a) ||
      b.CreatedAt-a.CreatedAt || b.Id.localeCompare(a.Id) || b.DeviceId.localeCompare(a.DeviceId)).slice(0,needed);
    if (batch.length < size || (best.length === needed &&
        +batch.at(-1).CreatedAt + clockSkew < time(best.at(-1)))) return best.slice(offset);
  }
}
