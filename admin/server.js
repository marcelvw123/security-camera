import 'dotenv/config';
import dotenv from 'dotenv';
import express from 'express';
import helmet from 'helmet';
import sql from 'mssql';
import { BlobServiceClient } from '@azure/storage-blob';
import { DefaultAzureCredential } from '@azure/identity';
import { pipeline } from 'node:stream/promises';
import { execFile, spawn } from 'node:child_process';
import { promisify } from 'node:util';
import { incidentPage } from './incident-time.js';
import { parseRange } from './range.js';
import { deviceManagementRouter, deviceStore } from './device-management.js';
import { recipientManagementRouter, recipientStore } from './recipient-management.js';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import { existsSync, readFileSync } from 'node:fs';
import { mkdtemp, rm } from 'node:fs/promises';
import { networkInterfaces, tmpdir } from 'node:os';
import { once } from 'node:events';
import { createHash, timingSafeEqual } from 'node:crypto';
import { BlockList } from 'node:net';
import { replayRunner } from './replay-runner.js';
import { draftId, replayScenarioApi, pinBlob, reviewFields, saveTrainingClip } from './replay-drafts.js';

// Reuse the local API's Azure configuration when a separate admin .env is not supplied.
// Existing environment and admin .env values always take precedence.
let apiEnv = {};
try { apiEnv = dotenv.parse(readFileSync(path.join(path.dirname(fileURLToPath(import.meta.url)), '../../securitycamera.api/.env'))); } catch (error) { if (error.code !== 'ENOENT') throw error; }
const sqlConnection = process.env.ADMIN_MSSQL_CONNECTION_STRING || apiEnv.MSSQL_CONNECTION_STRING;
const storageConnection = process.env.ADMIN_AZURE_STORAGE_CONNECTION_STRING || apiEnv.AZURE_STORAGE_CONNECTION_STRING;
const containerName = process.env.AZURE_STORAGE_CONTAINER || apiEnv.AZURE_STORAGE_CONTAINER;
if (!sqlConnection || !containerName || (!storageConnection && !process.env.AZURE_STORAGE_ACCOUNT_URL)) throw new Error('Azure SQL and storage configuration is missing. See README.md.');
const blobs = storageConnection ? BlobServiceClient.fromConnectionString(storageConnection) : new BlobServiceClient(process.env.AZURE_STORAGE_ACCOUNT_URL, new DefaultAzureCredential());
const container = blobs.getContainerClient(containerName);
const training = blobs.getContainerClient('camera-replay-fixtures');
let poolPromise;
sql.on('error', () => console.error('Database connection error'));
function pool() { if (!poolPromise) poolPromise = sql.connect(sqlConnection).catch(e => { poolPromise = undefined; throw e; }); return poolPromise; }
const app = express();
const replayManifest = replayScenarioApi(process.env.REPLAY_SCENARIOS_API_URL,
 process.env.REPLAY_SCENARIOS_TOKEN);
const port = Number(process.env.PORT || 3001);
const lanHost = process.env.ADMIN_LAN_HOST?.trim();
const lanPassword = process.env.ADMIN_LAN_PASSWORD;
const lanSubnet = new BlockList();
const digest = value => createHash('sha256').update(value).digest();
let lanCredentials;
if (lanHost) {
 const address = Object.values(networkInterfaces()).flat().find(entry =>
  entry.family === 'IPv4' && !entry.internal && entry.address === lanHost && entry.cidr);
 if (!address || !/^(10\.|172\.(1[6-9]|2\d|3[01])\.|192\.168\.)/.test(lanHost) || !lanPassword || lanPassword.length < 16) {
  throw new Error('LAN access requires a local private IPv4 address and a password of at least 16 characters.');
 }
 lanSubnet.addSubnet(lanHost, Number(address.cidr.split('/')[1]));
 lanCredentials = digest(Buffer.from(`admin:${lanPassword}`, 'utf8'));
}
app.disable('x-powered-by');
app.use(helmet({contentSecurityPolicy: {directives: {defaultSrc:["'self'"], scriptSrc:["'self'"], styleSrc:["'self'"], imgSrc:["'self'",'data:'], mediaSrc:["'self'"], objectSrc:["'none'"], frameAncestors:["'none'"], upgradeInsecureRequests:null}}}));
app.use((req,res,next) => { res.set('Cache-Control','no-store'); next(); });
// Check the connection and Host separately so a LAN client cannot pose as localhost.
app.use((req,res,next) => {
 const host = (req.headers.host || '').toLowerCase();
 const socket = req.socket;
 if (socket.localAddress === '127.0.0.1') {
  if (socket.remoteAddress !== '127.0.0.1' || !/^(localhost|127\.0\.0\.1)(:\d+)?$/.test(host)) return res.sendStatus(403);
 } else {
  if (!lanCredentials || socket.localAddress !== lanHost || host !== `${lanHost}:${port}` ||
      !socket.remoteAddress || !lanSubnet.check(socket.remoteAddress)) return res.sendStatus(403);
  const token = /^Basic ([A-Za-z0-9+/]+=*)$/i.exec(req.headers.authorization || '')?.[1];
  if (!token || !timingSafeEqual(digest(Buffer.from(token,'base64')), lanCredentials)) {
   return res.set('WWW-Authenticate','Basic realm="Camera Archive", charset="UTF-8"').sendStatus(401);
  }
 }
 const publicAsset = req.method === 'GET' && ['/style.css', '/app.js', '/assessment-view.js'].includes(req.path);
 const navigation = req.method === 'GET' && ['/', '/assessments/'].includes(req.path) && req.headers['sec-fetch-mode'] === 'navigate' && req.headers['sec-fetch-dest'] === 'document';
 if (req.headers['sec-fetch-site'] === 'cross-site' && !publicAsset && !navigation) return res.sendStatus(403);
 next();
});
const replayFixtureTypes = new Map([
 ['.jpg', 'image/jpeg'], ['.jpeg', 'image/jpeg'], ['.png', 'image/png'],
 ['.mp4', 'video/mp4'], ['.m4v', 'video/mp4'], ['.mov', 'video/quicktime'],
 ['.mkv', 'video/x-matroska'], ['.avi', 'video/x-msvideo'],
]);
const trainingClasses = new Set(['person', 'car', 'motorcycle', 'bus', 'truck']);
const ffmpeg = process.env.ADMIN_FFMPEG_PATH?.trim() ||
 ['/opt/homebrew/bin/ffmpeg', '/usr/local/bin/ffmpeg'].find(existsSync) || 'ffmpeg';
const runFfmpeg = promisify(execFile);
function replayOffset(value) {
 return Number.isSafeInteger(value) && value >= 0 && value <= 86400000;
}
app.get('/replay/media/:id/frame', async (req, res, next) => {
 try {
  const {id} = req.params;
  const raw = req.query.offset_ms;
  const offset = Number(raw);
  if (!/^[A-Za-z0-9][A-Za-z0-9_-]{0,99}$/.test(id) ||
      typeof raw !== 'string' || !/^\d+$/.test(raw) || !replayOffset(offset)) return res.sendStatus(400);
  const scenario = await replayManifest.read(id);
  if (!scenario?.clip?.blob) return res.sendStatus(404);
  const {stdout} = await runFfmpeg(ffmpeg, ['-v','error','-ss',(offset / 1000).toFixed(3),'-i',
   `http://127.0.0.1:${port}/replay/media/${encodeURIComponent(id)}`,
   '-map','0:v:0','-frames:v','1','-f','image2pipe','-vcodec','png','pipe:1'],
   {encoding:'buffer',timeout:30000,maxBuffer:25 * 1024 * 1024});
  return stdout.length ? res.type('png').send(stdout) : res.sendStatus(404);
 } catch (error) { next(error); }
});
app.put('/replay/media/:id/labels', express.json({limit:'64kb'}), async (req, res, next) => {
 try {
  if (req.get('X-Replay-Action') !== 'label') return res.sendStatus(403);
  if (!/^[A-Za-z0-9][A-Za-z0-9_-]{0,99}$/.test(req.params.id)) return res.sendStatus(400);
  const {status, width, height, objects, offset_ms: offset} = req.body || {};
  const valid = Number.isInteger(width) && width > 0 && width <= 32768 &&
   Number.isInteger(height) && height > 0 && height <= 32768 &&
   Array.isArray(objects) && objects.length <= 500 &&
   (objects.length ? status === 'reviewed_objects' : status === 'reviewed_empty') &&
   objects.every(item => {
    if (!trainingClasses.has(item?.class) || !Array.isArray(item.box) ||
        item.box.length !== 4 || !item.box.every(Number.isInteger)) return false;
    const [x1,y1,x2,y2] = item.box;
    return x1 >= 0 && y1 >= 0 && x2 <= width && y2 <= height && x2 > x1 && y2 > y1;
   });
  if (!valid) return res.status(400).json({error:'Review the classes and box coordinates.'});
  const scenario = await replayManifest.read(req.params.id);
  const fixture = scenario?.image || scenario?.clip;
  if (!fixture?.sha256) return res.status(404).json({error:'Replay case not found.'});
  if (scenario.image ? offset != null : !replayOffset(offset)) {
   return res.status(400).json({error:'Choose a valid clip frame.'});
  }
  const annotation = {status, width, height, sha256:fixture.sha256, reviewed_at:new Date().toISOString(),
   objects:objects.map(item => ({class:item.class, box:item.box}))};
  if (scenario.image) scenario.training_annotation = annotation;
  else {
   const frames = (scenario.training_frames || []).filter(frame => frame.offset_ms !== offset);
   frames.push({...annotation, offset_ms:offset});
   scenario.training_frames = frames.sort((a,b) => a.offset_ms-b.offset_ms);
  }
  await replayManifest.save(scenario);
  res.json({status:'saved'});
 } catch (error) { next(error); }
});
app.delete('/replay/media/:id/labels/:offset', async (req, res, next) => {
 try {
  if (req.get('X-Replay-Action') !== 'delete-frame') return res.sendStatus(403);
  const {id, offset} = req.params;
  const timestamp = Number(offset);
  if (!/^[A-Za-z0-9][A-Za-z0-9_-]{0,99}$/.test(id) ||
      !/^\d+$/.test(offset) || !replayOffset(timestamp)) return res.sendStatus(400);
  const scenario = await replayManifest.read(id);
  if (!scenario?.clip) return res.sendStatus(404);
  const frames = scenario.training_frames || [];
  const remaining = frames.filter(frame => frame.offset_ms !== timestamp);
  if (remaining.length !== frames.length) {
   scenario.training_frames = remaining;
   await replayManifest.save(scenario);
  }
  return res.sendStatus(204);
 } catch (error) { next(error); }
});
app.delete('/replay/media/:id', async (req, res, next) => {
 try {
  if (req.get('X-Replay-Action') !== 'delete') return res.sendStatus(403);
  if (!/^[A-Za-z0-9][A-Za-z0-9_-]{0,99}$/.test(req.params.id)) return res.sendStatus(400);
  await replayManifest.remove(req.params.id);
  return res.sendStatus(204);
 } catch (error) { next(error); }
});
app.get('/replay/media/:id', async (req, res, next) => {
 try {
  if (!/^[A-Za-z0-9][A-Za-z0-9_-]{0,99}$/.test(req.params.id)) return res.sendStatus(400);
  const scenario = await replayManifest.read(req.params.id);
  const fixture = scenario?.image || scenario?.clip;
  if (typeof fixture?.blob !== 'string') return res.sendStatus(404);
  const type = replayFixtureTypes.get(path.extname(fixture.blob).toLowerCase());
  if (!type) return res.sendStatus(415);
  const blob = training.getBlobClient(fixture.blob);
  const options = fixture.etag ? {conditions:{ifMatch:fixture.etag}} : {};
  const {contentLength: size, etag} = await blob.getProperties(options);
  const range = parseRange(req.get('Range'), size);
  if (range === false) return res.set('Content-Range', `bytes */${size}`).sendStatus(416);
  const start = range?.start ?? 0;
  const end = range?.end ?? size - 1;
  const length = end - start + 1;
  res.status(range ? 206 : 200).set({
   'Content-Type':type, 'Content-Length':String(length), 'Accept-Ranges':'bytes',
   'Content-Disposition':'inline',
  });
  if (range) res.set('Content-Range', `bytes ${start}-${end}/${size}`);
  if (req.method === 'HEAD') return res.end();
  const abort = new AbortController();
  res.on('close', () => { if (!res.writableEnded) abort.abort(); });
  const download = await blob.download(start, length, {conditions:{ifMatch:etag}, abortSignal:abort.signal});
  await pipeline(download.readableStreamBody, res);
 } catch (error) {
  if (res.destroyed) return;
  if (error.statusCode === 404 || error.statusCode === 412) {
   res.removeHeader('Content-Length');
   return res.sendStatus(error.statusCode);
  }
  if (!res.headersSent) res.removeHeader('Content-Length');
  next(error);
 }
});
app.use('/replay', replayRunner({
 root: process.env.ADMIN_REPLAY_ROOT || fileURLToPath(new URL('../', import.meta.url)),
 python: process.env.ADMIN_REPLAY_PYTHON || fileURLToPath(new URL('../.venv/bin/python', import.meta.url)),
}));
// Keep the admin console usable while the two SQL columns are being added.
let captureSchema;
async function captureFields(db) {
 if (!captureSchema || captureSchema.until < Date.now()) {
  const {recordset:[row]} = await db.request().query(`
   SELECT HAS_PERMS_BY_NAME('dbo.WhatsAppMessages','OBJECT','SELECT') &
          HAS_PERMS_BY_NAME('dbo.ClipAssessments','OBJECT','SELECT') AS timing,
          COL_LENGTH('dbo.VideoClips','CapturedAt') AS clips,
          COL_LENGTH('dbo.MediaArchive','CapturedAt') AS archive`);
  captureSchema = {timing:Boolean(row.timing && row.clips),until:Date.now()+30000,
   clip:row.clips ? 'COALESCE(v.CapturedAt,v.SourceCreatedAt)' : 'v.SourceCreatedAt',
   archive:row.archive ? 'm.CapturedAt' : 'CAST(NULL AS datetime2)'};
 }
 return captureSchema;
}
app.get('/api/clip-assessments', async (req, res, next) => {
 try {
  const offset = req.query.offset ?? '0';
  if (typeof offset !== 'string' || !/^\d{1,9}$/.test(offset)) return res.sendStatus(400);
  const db=await pool();
  const {clip}=await captureFields(db);
  const result = await db.request().input('offset', sql.Int, Number(offset)).query(`
    SELECT a.ClipId,a.Model,a.Prompt,a.Scenario,a.IsSuspicious,a.Reasoning,a.CreatedAt,${clip} AS IncidentAt,
           v.DeviceId,v.Camera,v.Filename,d.Name AS DeviceName,
           (SELECT count(*) FROM dbo.ClipAssessmentFrames f WHERE f.ClipId=a.ClipId) AS FrameCount,
           (SELECT min(f.FrameOrder) FROM dbo.ClipAssessmentFrames f
            WHERE f.ClipId=a.ClipId AND f.IsDetectionFrame=1) AS DetectionFrameOrder
    FROM dbo.ClipAssessments a
    JOIN dbo.VideoClips v ON v.ClipId=a.ClipId
    JOIN dbo.Devices d ON d.DeviceId=v.DeviceId
    ORDER BY COALESCE(${clip},v.CreatedAt) DESC,a.ClipId DESC OFFSET @offset ROWS FETCH NEXT 21 ROWS ONLY`);
  const rows = result.recordset;
  res.json({items:rows.slice(0,20),has_more:rows.length>20});
 } catch (error) { next(error); }
});
app.get('/api/clip-assessments/:clipId/frames/:frameOrder', async (req, res, next) => {
 try {
  const {clipId,frameOrder}=req.params;
  if (!/^clip_[0-9a-f-]{36}$/i.test(clipId) || !/^(?:[1-9]|1[0-9]|20)$/.test(frameOrder)) return res.sendStatus(404);
  const result = await (await pool()).request()
    .input('clipId',sql.NVarChar(100),clipId).input('frameOrder',sql.TinyInt,Number(frameOrder))
    .query('SELECT Jpeg FROM dbo.ClipAssessmentFrames WHERE ClipId=@clipId AND FrameOrder=@frameOrder');
  const jpeg = result.recordset[0]?.Jpeg;
  return jpeg ? res.type('jpeg').send(jpeg) : res.sendStatus(404);
 } catch (error) { next(error); }
});
app.use('/api/devices', deviceManagementRouter(deviceStore(sql, pool)));
app.use('/api/recipients', recipientManagementRouter(recipientStore(sql, pool)));
app.get('/api/homes',async(req,res,next)=>{try {
 const result=await (await pool()).request().query(`SELECT DeviceId, Name, IsActive, LastSeenAt FROM dbo.Devices ORDER BY COALESCE(Name,DeviceId),DeviceId`);
 res.json(result.recordset);
} catch(e){next(e);} });
const replayCaseRoute='/api/replay-cases/:source/:device/:id';
function replayIdentity(req,res,next) {
 const {source,device,id}=req.params;
 if (!['archive','alert'].includes(source) || !device || device.length>100 || !id || id.length>100 ||
     (source==='archive'&&!/^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/i.test(id))) return res.sendStatus(400);
 res.locals.draftId=draftId(source,device,id);
 next();
}
app.get(replayCaseRoute,replayIdentity,async(req,res,next)=>{try {
 res.json({draft:await replayManifest.read(res.locals.draftId)});
} catch(error){next(error);} });
app.put(replayCaseRoute,replayIdentity,express.json({limit:'12kb'}),async(req,res,next)=>{try {
 const fields=reviewFields({...req.body, expectedAlert:'none', sensitivity:5, start:null, end:null});
 if (fields) delete fields.expected_alerts;
 if (!fields) return res.status(400).json({error:'Check the camera channel and recording time.'});
 const {source,device,id}=req.params;
 const request=(await pool()).request().input('device',sql.NVarChar(100),device).input('id',sql.NVarChar(100),id);
 const result=await request.query(source==='archive'
  ? `SELECT BlobName,Filename,CreatedAt,MetadataJson,Kind FROM dbo.MediaArchive WHERE DeviceId=@device AND MediaId=TRY_CONVERT(uniqueidentifier,@id) AND Status=N'verified' AND Kind IN (N'motion',N'object',N'image')`
  : `SELECT v.BlobName,v.Filename,v.CreatedAt,matched.MetadataJson,matched.BlobName AS ReplayBlobName
     FROM dbo.VideoClips v OUTER APPLY (
      SELECT TOP 1 m.MetadataJson,m.BlobName FROM dbo.MediaArchive m
      WHERE m.DeviceId=v.DeviceId AND m.Filename=v.Filename AND m.Status=N'verified' AND m.Kind=N'object'
      ORDER BY ABS(DATEDIFF_BIG(second,m.CreatedAt,v.CreatedAt)),m.MediaId
     ) matched
     WHERE v.DeviceId=@device AND v.ClipId=@id AND v.Status=N'uploaded'`);
 const row=result.recordset[0];
 if (!row) return res.status(404).json({error:'The media is no longer available.'});
 if (row.Kind === 'image') {
  const pinned = await pinBlob(container, row.BlobName);
  const image = await saveTrainingClip(container, training, pinned);
  const previous = await replayManifest.read(res.locals.draftId);
  if (previous?.review?.label) fields.review.label = previous.review.label;
  delete fields.replay_settings;
  const draft = {id:res.locals.draftId, ...fields, image,
   ...(previous?.training_annotation?.sha256 === image.sha256
    ? {training_annotation:previous.training_annotation} : {}),
   ...(previous?.replay_excluded_reason ? {replay_excluded_reason:previous.replay_excluded_reason} : {}),
   archive_source:{source,device_id:device,media_id:id,filename:row.Filename}};
  await replayManifest.save(draft);
  return res.json({draft});
 }
 const metadata=JSON.parse(row.MetadataJson || '{}')?.detections;
 const linked=metadata?.evidence;
 const events=Array.isArray(metadata?.alert_events) ? metadata.alert_events : [];
 const event=events.find(item=>Number.isFinite(item?.live_trigger_offset_seconds) && item?.captured_at) || events[0];
 if (event?.scenario==='instant_human') {
  if (Array.isArray(event.instant_human_areas)) fields.replay_settings.instant_human_areas=event.instant_human_areas;
  else if (Array.isArray(event.instant_human_area)) fields.replay_settings.instant_human_areas=[event.instant_human_area];
 }
 async function findImage(filename) {
  if (typeof filename!=='string' || !filename || filename.length>255) return null;
  const matches=await (await pool()).request().input('device',sql.NVarChar(100),device)
   .input('filename',sql.NVarChar(255),filename).input('created',sql.DateTime2,row.CreatedAt)
   .query(`SELECT TOP 1 BlobName FROM dbo.MediaArchive WHERE DeviceId=@device AND Filename=@filename AND Status=N'verified' AND Kind=N'image' ORDER BY ABS(DATEDIFF_BIG(second,CreatedAt,@created)),MediaId`);
  return matches.recordset[0];
 }
 const offset=event?.live_trigger_offset_seconds;
 const evidence=await findImage(Array.isArray(linked) ? linked[0] : null);
 const [clip,evidenceFrame]=await Promise.all([
  pinBlob(container,Number.isFinite(offset) && row.ReplayBlobName ? row.ReplayBlobName : row.BlobName),
  evidence ? pinBlob(container,evidence.BlobName) : null
 ]);
 let trainingClip;
 try { trainingClip=await saveTrainingClip(container,training,clip); }
 catch(error) {
  console.error('Training clip copy failed:',error.code || error.message);
  return res.status(502).json({error:'Could not store the training clip in Azure. The case was not added to the replay manifest. Try again.'});
 }
 const previous=await replayManifest.read(res.locals.draftId);
 if (previous?.review?.label) fields.review.label=previous.review.label;
 const draft={id:res.locals.draftId,...fields,clip:trainingClip,training_clip:trainingClip,evidence_frame:evidenceFrame,
  ...(previous?.clip?.sha256 === trainingClip.sha256 && previous.training_frames ? {training_frames:previous.training_frames} : {}),
  ...(event?.captured_at ? {alert_capture_time:event.captured_at} : {}),
  ...(Number.isFinite(offset) ? {live_trigger_offset_seconds:offset} : {}),
  ...(previous?.replay_excluded_reason ? {replay_excluded_reason:previous.replay_excluded_reason} : {}),
  archive_source:{source,device_id:device,media_id:id,filename:row.Filename}};
 await replayManifest.save(draft);
 res.json({draft});
} catch(error){next(error);} });
const alertTimes = `SELECT v.DeviceId,v.Camera,v.ClipId,w.MessageId,w.Status,v.CapturedAt,w.SentAt AS AcceptedAt,
  receipt.ProviderSentAt AS ProviderSentAt,receipt.DeliveredAt AS DeliveredAt,receipt.FailedAt AS FailedAt,
  DATEDIFF_BIG(ms,v.CapturedAt,times.PiQueuedAt) AS CaptureToQueueMs,
  DATEDIFF_BIG(ms,times.PiQueuedAt,times.PiStartedAt) AS QueueMs,
  DATEDIFF_BIG(ms,times.PiStartedAt,times.PiReadyAt) AS PreparationMs,
  DATEDIFF_BIG(ms,times.PiReadyAt,v.CreatedAt) AS RequestMs,
  DATEDIFF_BIG(ms,v.CapturedAt,v.CreatedAt) AS BeforeUploadMs,
  DATEDIFF_BIG(ms,v.CreatedAt,v.CompletedAt) AS UploadMs,
  DATEDIFF_BIG(ms,v.CompletedAt,a.CreatedAt) AS AssessmentMs,
  DATEDIFF_BIG(ms,v.CompletedAt,w.SendingAt) AS ProcessingMs,
  DATEDIFF_BIG(ms,w.SendingAt,w.SentAt) AS SubmitMs,
  DATEDIFF_BIG(ms,v.CapturedAt,w.SentAt) AS AcceptedMs,
  DATEDIFF_BIG(ms,w.SentAt,receipt.DeliveredAt) AS AfterAcceptanceMs,
  DATEDIFF_BIG(ms,v.CapturedAt,receipt.DeliveredAt) AS DeliveredMs,
  DATEDIFF_BIG(ms,receipt.DeliveredAt,receipt.ReceivedAt) AS CallbackMs
FROM dbo.VideoClips v
JOIN dbo.WhatsAppMessages w ON w.ClipId=v.ClipId
LEFT JOIN dbo.ClipAssessments a ON a.ClipId=v.ClipId
LEFT JOIN dbo.WhatsAppMessages pi ON pi.MessageId=CONCAT(N'timing_',v.ClipId) AND pi.Endpoint=N'whatsapp:clip-timing'
OUTER APPLY OPENJSON(CASE WHEN ISJSON(pi.RequestPayload)=1 THEN pi.RequestPayload END)
 WITH (PiQueuedAt datetime2(3) '$.queued', PiStartedAt datetime2(3) '$.started', PiReadyAt datetime2(3) '$.ready') times
OUTER APPLY (
 SELECT MAX(CASE WHEN r.MessageType='sent' THEN t.ProviderAt END) AS ProviderSentAt,
   MAX(CASE WHEN r.MessageType='delivered' THEN t.ProviderAt END) AS DeliveredAt,
   MAX(CASE WHEN r.MessageType='failed' THEN t.ProviderAt END) AS FailedAt,
   MAX(CASE WHEN r.MessageType='delivered' THEN COALESCE(r.UpdatedAt,r.CreatedAt) END) AS ReceivedAt
 FROM dbo.WhatsAppMessages r
 CROSS APPLY OPENJSON(CASE WHEN ISJSON(r.RequestPayload)=1 THEN r.RequestPayload END)
   WITH (ProviderAt datetime2(3) '$.providerAt') t
 WHERE r.MetaMessageId=w.MetaMessageId AND r.MetaMessageId COLLATE Latin1_General_100_BIN2=w.MetaMessageId
   AND r.Endpoint=N'whatsapp:receipt'
) receipt
WHERE w.Endpoint=N'/clips/:clipId/complete' AND w.MessageType=N'template'`;
const timingSummary = `
 SELECT COUNT(DISTINCT ClipId) AS Incidents,COUNT(*) AS Accepted,COUNT(DeliveredMs) AS Delivered,
   AVG(BeforeUploadMs) AS BeforeUploadMs,AVG(UploadMs) AS UploadMs,
   AVG(ProcessingMs) AS ProcessingMs,AVG(SubmitMs) AS SubmitMs,
   AVG(AcceptedMs) AS AcceptedMs,AVG(DeliveredMs) AS DeliveredMs
 FROM (${alertTimes}) t
 WHERE t.Status=N'sent' AND t.CapturedAt>=DATEADD(day,-7,SYSUTCDATETIME())
   AND (@device=N'' OR t.DeviceId=@device)`;
const kinds=new Set(['all','motion','object','image','alerts']);
app.get('/api/media',async(req,res,next)=>{try {
 const kind=String(req.query.kind || 'all'); const device=String(req.query.device || ''); const page=Number(req.query.page || 1);
 const filename=String(req.query.filename || '').trim();
 if(!kinds.has(kind)||device.length>100||filename.length>255||!Number.isInteger(page)||page<1||page>10000) return res.status(400).json({error:'Invalid filter'});
 const db=await pool(), request=db.request().input('device',sql.NVarChar(100),device).input('offset',sql.Int,(page-1)*30).input('take',sql.Int,31).input('filename',sql.NVarChar(255),filename);
 const {clip,archive,timing}=await captureFields(db);
 let query;
 if(kind==='alerts') query=`
  WITH alert_page AS (
   SELECT v.ClipId,v.DeviceId,v.Filename,v.Camera,v.ContentType,v.CreatedAt,${clip} AS IncidentAt,v.Detected,v.Scenario
   FROM dbo.VideoClips v JOIN dbo.Devices d ON d.DeviceId=v.DeviceId
   WHERE v.Status=N'uploaded' AND (@device=N'' OR v.DeviceId=@device)
    AND (@filename=N'' OR CHARINDEX(@filename,v.Filename)>0)
   ORDER BY COALESCE(${clip},v.CreatedAt) DESC,v.ClipId DESC OFFSET @offset ROWS FETCH NEXT @take ROWS ONLY
  ), ranked_matches AS (
   SELECT v.ClipId,m.DeviceId,m.MediaId,
    ROW_NUMBER() OVER (PARTITION BY v.ClipId ORDER BY ABS(DATEDIFF_BIG(second,v.CreatedAt,m.CreatedAt)),m.MediaId) AS rn
   FROM alert_page v
   JOIN dbo.MediaArchive m ON m.DeviceId=v.DeviceId AND m.Filename=v.Filename
   WHERE m.Kind=N'object' AND m.Status=N'verified'
  )
  SELECT v.ClipId AS Id,v.DeviceId,d.Name AS DeviceName,v.Filename,v.Camera,v.ContentType,v.CreatedAt,
   v.IncidentAt,v.Detected AS Summary,v.Scenario AS Scenario,
   ${timing ? `(SELECT t.Status,t.CaptureToQueueMs,t.QueueMs,t.PreparationMs,t.RequestMs,
     t.BeforeUploadMs,t.UploadMs,t.AssessmentMs,t.ProcessingMs,t.SubmitMs,t.AcceptedMs,
     t.AfterAcceptanceMs,t.DeliveredMs,t.FailedAt
     FROM (${alertTimes}) t WHERE t.ClipId=v.ClipId AND t.DeviceId=v.DeviceId
     ORDER BY t.AcceptedAt,t.MessageId FOR JSON PATH)` : 'NULL'} AS TimingJson,
   JSON_QUERY(CASE WHEN ISJSON(a.MetadataJson)=1 THEN a.MetadataJson END,'$.detections.alert_events') AS AlertEvents,
   CAST(NULL AS nvarchar(20)) AS Review,N'alert' AS Kind
  FROM alert_page v
  JOIN dbo.Devices d ON d.DeviceId=v.DeviceId
  LEFT JOIN ranked_matches matched ON matched.ClipId=v.ClipId AND matched.rn=1
  LEFT JOIN dbo.MediaArchive a ON a.DeviceId=matched.DeviceId AND a.MediaId=matched.MediaId
  ORDER BY COALESCE(v.IncidentAt,v.CreatedAt) DESC,v.ClipId DESC OPTION (RECOMPILE)`;
 else {
  request.input('kind',sql.NVarChar(20),kind);
  query=`
   -- Each device can contribute at most offset + take rows to the global page.
   WITH archive_page AS (
    SELECT d.DeviceId,d.Name AS DeviceName,recent.MediaId,recent.CreatedAt
    FROM dbo.Devices d
    CROSS APPLY (
     SELECT TOP (@offset + @take) a.MediaId,a.CreatedAt
     FROM dbo.MediaArchive a
     WHERE a.DeviceId=d.DeviceId AND a.Status=N'verified'
      AND (@kind=N'all' OR a.Kind=@kind)
      AND (@filename=N'' OR CHARINDEX(@filename,a.Filename)>0)
     ORDER BY a.CreatedAt DESC,a.MediaId DESC
    ) recent
    WHERE @device=N'' OR d.DeviceId=@device
    ORDER BY recent.CreatedAt DESC,recent.MediaId DESC,d.DeviceId DESC OFFSET @offset ROWS FETCH NEXT @take ROWS ONLY
   )
   SELECT CONVERT(nvarchar(36),m.MediaId) AS Id,m.DeviceId,p.DeviceName,m.Filename,m.ContentType,
    ${archive} AS CapturedAt,
    CASE WHEN ${archive} IS NULL AND ISJSON(m.MetadataJson)=1 THEN COALESCE(
      JSON_VALUE(m.MetadataJson,'$.captured_at'),
      JSON_VALUE(m.MetadataJson,'$.detections.alert_events[0].captured_at'),
      JSON_VALUE(m.MetadataJson,'$.detections.captured_at'))
    END AS LegacyCapture,
    m.CreatedAt,m.Review,m.Kind,CAST(NULL AS nvarchar(255)) AS Camera,
    CAST(NULL AS nvarchar(1000)) AS Summary,CASE WHEN m.Kind=N'object' THEN
     JSON_QUERY(CASE WHEN ISJSON(m.MetadataJson)=1 THEN m.MetadataJson END,'$.detections.objects')
    END AS DetectedObjects,
    CAST(CASE WHEN m.Kind IN (N'motion',N'object') AND EXISTS (
     SELECT 1 FROM dbo.VideoClips v
     WHERE v.DeviceId=m.DeviceId AND v.Filename=m.Filename AND v.Status=N'uploaded'
      AND NULLIF(TRIM(v.Scenario),N'') IS NOT NULL AND TRIM(v.Scenario)<>N'no_scenario_detected'
    ) THEN 1 ELSE 0 END AS bit) AS HasAlert
   FROM archive_page p
   JOIN dbo.MediaArchive m ON m.DeviceId=p.DeviceId AND m.MediaId=p.MediaId
   ORDER BY m.CreatedAt DESC,m.MediaId DESC,m.DeviceId DESC OPTION (RECOMPILE)`;
 }
 const alerts=kind==='alerts' ? await request.query(query+(timing ? ';'+timingSummary : '')) : null;
 const rows=alerts ? alerts.recordset :
  await incidentPage(async (skip,size)=>{
   request.replaceInput('offset',sql.Int,skip).replaceInput('take',sql.Int,size);
   return (await request.query(query)).recordset;
  },(page-1)*30,31);
 const items=rows.slice(0,30).map(({AlertEvents,TimingJson,...row})=>{
  if (row.Kind==='object') {
   const objects=JSON.parse(row.DetectedObjects || 'null');
   return {...row,DetectedObjects:Array.isArray(objects) ? objects : null};
  }
  if (row.Kind!=='alert') return row;
  const events=JSON.parse(AlertEvents || 'null');
  const scenarios=Array.isArray(events) ? events.map(event=>event?.scenario).filter(s=>typeof s==='string' && s) : [];
  return {...row,Timings:TimingJson ? JSON.parse(TimingJson) : null,TimeSource:row.IncidentAt?'Incident':'Archived',Scenarios:[...new Set(scenarios.length ? scenarios : [row.Scenario].filter(s=>s && s!=='no_scenario_detected'))]};
 });
 res.json({items,hasMore:rows.length>30,page,timing:alerts?.recordsets[1]?.[0]});
} catch(e){next(e);} });
app.get('/api/content/:source/:device/:id',async(req,res,next)=>{try {
 const {source,device,id}=req.params; if(device.length>100 || id.length>100 || !['archive','alert'].includes(source) || (source==='archive'&&!/^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/i.test(id))) return res.sendStatus(400);
 const request=(await pool()).request().input('device',sql.NVarChar(100),device).input('id',sql.NVarChar(100),id);
 const result=await request.query(source==='archive' ? `SELECT BlobName,ContentType FROM dbo.MediaArchive WHERE DeviceId=@device AND MediaId=TRY_CONVERT(uniqueidentifier,@id) AND Status=N'verified'` : `SELECT BlobName,ContentType FROM dbo.VideoClips WHERE DeviceId=@device AND ClipId=@id AND Status=N'uploaded'`);
 if(!result.recordset.length) return res.sendStatus(404);
 console.info(JSON.stringify({event:'media_access',actor:'local-user',device,source,at:new Date().toISOString()}));
 const row=result.recordset[0], blob=container.getBlobClient(row.BlobName), props=await blob.getProperties(), size=props.contentLength;
 if(!Number.isSafeInteger(size)||size<1) return res.sendStatus(404);
 const range=parseRange(req.headers.range,size); if(range===false) {res.set('Content-Range',`bytes */${size}`);return res.sendStatus(416);}
 const start=range?.start || 0, count=range ? range.end-range.start+1 : size;
 const download=await blob.download(start,count); res.status(range?206:200).set({'Content-Type': /^video\/mp4$/i.test(row.ContentType)?'video/mp4':/^image\/(jpeg|png|webp)$/i.test(row.ContentType)?row.ContentType:'application/octet-stream','Content-Length':String(count),'Accept-Ranges':'bytes','Content-Disposition':'inline','X-Content-Type-Options':'nosniff'});
 if(range) res.set('Content-Range',`bytes ${range.start}-${range.end}/${size}`);
 res.on('close',()=>download.readableStreamBody?.destroy()); await pipeline(download.readableStreamBody,res);
} catch(e) { if(!res.headersSent) next(e); } });
// Complete the MP4 before serving it so browsers can request byte ranges.
let activeConversions = 0;
app.get('/api/play/:source/:device/:id', async (req,res,next) => {
 const {source,device,id}=req.params;
 if (!['archive','alert'].includes(source) || device.length>100 || id.length>100 || !device || !id || (source==='archive'&&!/^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/i.test(id))) return res.sendStatus(400);
 if (activeConversions >= 3) return res.status(503).send('Too many videos are being opened.');
 const url=`http://127.0.0.1:${port}/api/content/${source}/${encodeURIComponent(device)}/${encodeURIComponent(id)}`;
 activeConversions++;
 let directory, output, code;
 const cleanup=async()=>{
  if (directory) await rm(directory,{recursive:true,force:true}).catch(error=>console.error('Playback cleanup failed:',error.code));
 };
 try {
  directory=await mkdtemp(path.join(tmpdir(),'camera-play-'));
  if (res.destroyed) { await cleanup(); return; }
  output=path.join(directory,'clip.mp4');
  const child=spawn(ffmpeg,['-nostdin','-loglevel','error','-rw_timeout','30000000','-i',url,'-map','0:v:0','-map','0:a?','-c:v','libx264','-preset','ultrafast','-pix_fmt','yuv420p','-c:a','aac','-movflags','+faststart',output],{stdio:'ignore'});
  let forceStop;
  const stop=()=>{
   if (!child.kill('SIGTERM')) return;
   forceStop=setTimeout(()=>child.kill('SIGKILL'),2000);
   forceStop.unref();
  };
  res.once('close',stop);
  try { [code]=await once(child,'close'); }
  finally {
   clearTimeout(forceStop);
   res.off('close',stop);
  }
 } catch(error) {
  await cleanup();
  if (!res.destroyed) next(error);
  return;
 } finally {
  activeConversions--;
 }
 if (res.destroyed || code!==0) {
  await cleanup();
  if (!res.destroyed) res.status(502).send('This video could not be opened.');
  return;
 }
 res.sendFile(output,{cacheControl:false},error=>{
  void cleanup();
  if (!error || res.destroyed) return;
  if (error.status===416) return res.set(error.headers).sendStatus(416);
  next(error);
 });
});
app.use(express.static(path.join(path.dirname(fileURLToPath(import.meta.url)),'public'),{index:'index.html'}));
app.use((err,req,res,next)=>{ console.error('Request failed:',err.code || err.name || 'error'); if(!res.headersSent) res.status(500).json({error:'The request could not be completed.'}); });
for (const host of ['127.0.0.1', lanHost].filter(Boolean)) {
 app.listen(port,host,error=>{
  if (error) {
   console.error('Could not open admin listener:',error.code);
   process.exit(1);
  }
  console.log(`Admin application listening at http://${host}:${port}`);
 });
}
