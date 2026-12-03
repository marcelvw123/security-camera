import { createHash, randomUUID } from 'node:crypto';
import { readFile, rename, rm, stat, writeFile } from 'node:fs/promises';
import path from 'node:path';

const alerts = new Set(['none', 'one_person_overnight', 'two_or_more_people', 'instant_human']);

export function draftId(source, device, id) {
 return 'admin-' + createHash('sha256').update(JSON.stringify([source, device, id])).digest('hex').slice(0, 24);
}

export function reviewFields(body) {
 if (!body || typeof body !== 'object') return null;
 const {camera, recordedAt, notes, expectedAlert, sensitivity, start, end} = body;
 const validSeconds = value => typeof value === 'number' && Number.isFinite(value) && value >= 0;
 const hasWindow = start != null || end != null;
 const date = typeof recordedAt === 'string' && recordedAt.slice(0,10);
 const calendarDay = new Date(date || NaN);
 if (typeof camera !== 'string' || !camera.trim() || camera.length > 100 ||
     typeof recordedAt !== 'string' || !/^\d{4}-\d\d-\d\dT\d\d:\d\d(?::\d\d(?:\.\d{1,6})?)?(?:Z|[+-]\d\d:\d\d)$/.test(recordedAt) ||
     !Number.isFinite(Date.parse(recordedAt)) || !Number.isFinite(calendarDay.valueOf()) ||
     calendarDay.toISOString().slice(0,10)!==date || recordedAt.startsWith('0000') || recordedAt.slice(11,13)==='24' ||
     !alerts.has(expectedAlert) ||
     typeof notes !== 'string' || notes.length > 2000 ||
     !Number.isInteger(sensitivity) || sensitivity < 1 || sensitivity > 10 ||
     (hasWindow && (expectedAlert === 'none' || !validSeconds(start) || !validSeconds(end) || end <= start))) return null;
 return {
  camera_channel: camera.trim(),
  recorded_at: recordedAt,
  replay_settings: {motion_algorithm:'difference',sensitivity,exclusions:[]},
  review: {
   notes:notes.trim(),
   training_candidate:true,
   ...(hasWindow ? {visible_window_seconds:{start,end}} : {})
  },
  expected_alerts: expectedAlert === 'none' ? [] : [expectedAlert]
 };
}

export async function pinBlob(container, blobName) {
 const blob = container.getBlobClient(blobName);
 const properties = await blob.getProperties();
 const download = await blob.download(0, undefined, {conditions:{ifMatch:properties.etag}});
 const hash = createHash('sha256');
 for await (const chunk of download.readableStreamBody) hash.update(chunk);
 return {blob:blobName,etag:properties.etag,sha256:hash.digest('hex')};
}

export async function saveTrainingClip(archive, training, clip) {
 const properties = await training.getProperties();
 if (properties.blobPublicAccess) throw new Error('Training container must be private');

 const extension = path.extname(clip.blob).toLowerCase();
 const name = `training-clips/${clip.sha256}${extension}`;
 const destination = training.getBlockBlobClient(name);
 if (!await destination.exists()) {
  const source = await archive.getBlobClient(clip.blob).download(0, undefined, {conditions:{ifMatch:clip.etag}});
  try {
   await destination.uploadStream(source.readableStreamBody, 4 * 1024 * 1024, 2, {
    conditions:{ifNoneMatch:'*'},
    blobHTTPHeaders:{blobContentType:source.contentType || 'application/octet-stream'}
   });
  } catch (error) {
   if (error.code!=='BlobAlreadyExists' && error.code!=='ConditionNotMet') throw error;
  } finally {
   source.readableStreamBody.destroy();
  }
 }
 const pinned = await pinBlob(training, name);
 if (pinned.sha256!==clip.sha256) throw new Error('Training copy checksum mismatch');
 return {container:training.containerName,...pinned};
}

export function replayManifestStore(filename) {
 let pendingWrite = Promise.resolve();

 async function readManifest() {
  const manifest=JSON.parse(await readFile(filename,'utf8'));
  if (manifest.schema_version!==1 || !Array.isArray(manifest.cases)) {
   throw new Error('Expected a version 1 replay manifest');
  }
  return manifest;
 }

 return {
  async read(id) {
   const {cases}=await readManifest();
   return cases.find(entry=>entry.id===id) ?? null;
  },
  save(entry) {
   const write=pendingWrite.then(async()=>{
    const manifest=await readManifest();
    const index=manifest.cases.findIndex(item=>item.id===entry.id);
    if (index===-1) manifest.cases.push(entry);
    else manifest.cases[index]=entry;

    const temporary=path.join(path.dirname(filename),'.replay-'+randomUUID()+'.tmp');
    const {mode}=await stat(filename);
    try {
     await writeFile(temporary,JSON.stringify(manifest,null,2)+'\n',{flag:'wx',mode:mode & 0o777});
     await rename(temporary,filename);
    } finally { await rm(temporary,{force:true}); }
   });
   pendingWrite=write.catch(()=>{});
   return write;
  }
 };
}

export function replayScenarioApi(base, token) {
 async function request(id, method, entry) {
  if (!base || !token) throw new Error('Shared replay API configuration is missing');
  const url = new URL(base);
  if (url.protocol !== 'https:' || url.username || url.password || url.search || url.hash) {
   throw new Error('Replay API must use HTTPS');
  }
  const response = await fetch(base.replace(/\/+$/, '') + '/replay/scenarios/' + encodeURIComponent(id), {
   method,
   headers: {Authorization: `Bearer ${token}`, ...(entry ? {'Content-Type': 'application/json'} : {})},
   body: entry ? JSON.stringify(entry) : undefined,
   redirect: 'error',
   signal: AbortSignal.timeout(15000)
  });
  if (!response.ok) throw new Error(`Replay API returned HTTP ${response.status}`);
  return response.status === 204 ? undefined : response.json();
 }
 return {
  async read(id) { return (await request(id, 'GET')).scenario; },
  async save(entry) { await request(entry.id, 'PUT', entry); },
  async remove(id) { await request(id, 'DELETE'); }
 };
}
