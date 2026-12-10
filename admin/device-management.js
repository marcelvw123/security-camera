import express from 'express';
import { createHash, randomBytes } from 'node:crypto';

const fields = `
 DeviceId, Name, StreetName, IsActive, LastSeenAt, CreatedAt,
 GeoPoint.Lat AS Latitude, GeoPoint.Long AS Longitude`;

function readDetails(body) {
 if (!body || Array.isArray(body)) return null;
 const { name, streetName, latitude, longitude } = body;
 if ((name !== null && (typeof name !== 'string' || name.trim().length > 255)) ||
     (streetName !== null && (typeof streetName !== 'string' || streetName.trim().length > 255))) return null;
 if (!(latitude === null && longitude === null) &&
     (!Number.isFinite(latitude) || Math.abs(latitude) > 90 ||
      !Number.isFinite(longitude) || Math.abs(longitude) > 180)) return null;
 return { name: name?.trim() || null, streetName: streetName?.trim() || null, latitude, longitude };
}

export function deviceStore(sql, pool) {
 async function requestFor(id) {
  return (await pool()).request().input('id', sql.NVarChar(100), id);
 }

 function bindDetails(request, { name, streetName, latitude, longitude }) {
  return request.input('name', sql.NVarChar(255), name).input('streetName', sql.NVarChar(255), streetName)
   .input('latitude', sql.Float, latitude).input('longitude', sql.Float, longitude);
 }

 const point = 'CASE WHEN @latitude IS NULL THEN NULL ELSE geography::Point(@latitude,@longitude,4326) END';
 return {
  async list() {
   return (await (await pool()).request().query(
    `SELECT ${fields} FROM dbo.Devices ORDER BY COALESCE(Name,DeviceId),DeviceId`)).recordset;
  },
  async read(id) {
   return (await (await requestFor(id)).query(`SELECT ${fields} FROM dbo.Devices WHERE DeviceId=@id`)).recordset[0];
  },
  async create(id, details, tokenHash) {
   await bindDetails(await requestFor(id), details).input('tokenHash', sql.VarBinary(32), tokenHash)
    .query(`INSERT INTO dbo.Devices (DeviceId,Name,StreetName,GeoPoint,TokenHash)
            VALUES (@id,@name,@streetName,${point},@tokenHash)`);
  },
  async update(id, details) {
   const result = await bindDetails(await requestFor(id), details).query(`
    UPDATE dbo.Devices
    SET Name=@name,StreetName=@streetName,GeoPoint=${point},UpdatedAt=sysutcdatetime()
    WHERE DeviceId=@id`);
   return result.rowsAffected[0] === 1;
  },
  async setActive(id, active) {
   const result = await (await requestFor(id)).input('active', sql.Bit, active).query(`
    UPDATE dbo.Devices SET IsActive=@active,UpdatedAt=sysutcdatetime() WHERE DeviceId=@id`);
   return result.rowsAffected[0] === 1;
  },
 };
}

export function deviceManagementRouter(store) {
 const router = express.Router();


 router.use((req, res, next) => {
  if (req.method === 'GET' || req.method === 'HEAD') return next();
  if (req.get('X-Device-Action') !== 'manage' || req.get('Sec-Fetch-Site') === 'cross-site') {
   return res.status(403).json({ error: 'Device changes must come from the admin console.' });
  }
  return next();
 });
 router.use(express.json({ limit: '8kb' }));
 router.param('id', (req, res, next, id) => {
  if (id.length > 100 || /[\x00-\x1f\x7f]/.test(id)) return res.sendStatus(400);
  return next();
 });

 router.get('/', async (req, res) => {
  res.json({ devices: await store.list(), canWrite: true });
 });
 router.get('/:id', async (req, res) => {
  const device = await store.read(req.params.id);
  if (!device) return res.sendStatus(404);
  return res.json({ device, canWrite: true });
 });
 router.post('/', async (req, res) => {
  const id = req.body?.deviceId;
  const details = readDetails(req.body);
  if (typeof id !== 'string' || !/^[A-Za-z0-9][A-Za-z0-9_.-]{0,99}$/.test(id) || !details) {
   return res.status(400).json({ error: 'Enter a valid device ID and check the name, street and coordinates.' });
  }
  const token = randomBytes(32).toString('base64url');
  const tokenHash = createHash('sha256').update(token, 'utf8').digest();
  try {
   await store.create(id, details, tokenHash);
  } catch (error) {
   if ([2601, 2627].includes(error.number)) {
    return res.status(409).json({ error: 'That device ID is already registered.' });
   }
   throw error;
  }
  res.status(201).json({ deviceId: id, token });
 });
 router.put('/:id', async (req, res) => {
  const details = readDetails(req.body);
  if (!details) return res.status(400).json({ error: 'Check the name, street and coordinates.' });
  return res.sendStatus(await store.update(req.params.id, details) ? 204 : 404);
 });
 router.delete('/:id', async (req, res) => res.sendStatus(
  await store.setActive(req.params.id, false) ? 204 : 404));
 router.post('/:id/reactivate', async (req, res) => res.sendStatus(
  await store.setActive(req.params.id, true) ? 204 : 404));
 router.use((error, _req, res, next) => {
  if (error.number === 229) {
   return res.status(403).json({ error: 'The admin database account does not have permission for this device operation.' });
  }
  if (error.status === 400 || error.status === 413) {
   return res.status(error.status).json({ error: 'Invalid device request.' });
  }
  return next(error);
 });
 return router;
}
