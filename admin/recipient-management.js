import express from 'express';

const phonePattern = /^[1-9][0-9]{1,14}$/;


export function recipientStore(sql, pool) {
 return {
  async list() {
   const { recordsets } = await (await pool()).request().query(`
    SELECT PhoneNumber, DisplayName, IsActive FROM dbo.Users
    ORDER BY COALESCE(DisplayName, PhoneNumber), PhoneNumber;
    SELECT UserPhoneNumber, DeviceId FROM dbo.DeviceUsers WHERE IsActive=1;
    SELECT DeviceId, Name, IsActive FROM dbo.Devices ORDER BY COALESCE(Name, DeviceId), DeviceId;
   `);
   const [recipients, assignments, devices] = recordsets;
   const deviceIdsByPhone = new Map();
   for (const { UserPhoneNumber, DeviceId } of assignments) {
    if (!deviceIdsByPhone.has(UserPhoneNumber)) deviceIdsByPhone.set(UserPhoneNumber, []);
    deviceIdsByPhone.get(UserPhoneNumber).push(DeviceId);
   }
   return {
    recipients: recipients.map((row) => ({ ...row, deviceIds: deviceIdsByPhone.get(row.PhoneNumber) ?? [] })),
    devices,
   };
  },
  async save(original, { phone, name, deviceIds }) {
   await (await pool()).request()
    .input('original', sql.NVarChar(15), original)
    .input('phone', sql.NVarChar(15), phone)
    .input('name', sql.NVarChar(255), name)
    .input('devices', sql.NVarChar(sql.MAX), deviceIds === undefined ? null : JSON.stringify(deviceIds))
    .query(`
      SET XACT_ABORT ON;
      BEGIN TRANSACTION;
      IF @original IS NOT NULL AND NOT EXISTS (
       SELECT 1 FROM dbo.Users WITH (UPDLOCK, HOLDLOCK) WHERE PhoneNumber=@original
      ) THROW 50001, 'Recipient not found', 1;
      IF EXISTS (
       SELECT 1 FROM OPENJSON(@devices) requested
       WHERE NOT EXISTS (SELECT 1 FROM dbo.Devices WHERE DeviceId=requested.value)
      ) THROW 50002, 'Unknown device', 1;

      IF @original IS NULL
       INSERT INTO dbo.Users (PhoneNumber, DisplayName) VALUES (@phone, @name);
      ELSE IF @original=@phone
       UPDATE dbo.Users SET DisplayName=@name WHERE PhoneNumber=@phone;
      ELSE
      BEGIN
       INSERT INTO dbo.Users (PhoneNumber, DisplayName, LegacyGeoPoint, IsActive, CreatedAt)
       SELECT @phone, @name, LegacyGeoPoint, IsActive, CreatedAt FROM dbo.Users WHERE PhoneNumber=@original;
       UPDATE dbo.DeviceUsers SET UserPhoneNumber=@phone, UpdatedAt=SYSUTCDATETIME()
       WHERE UserPhoneNumber=@original;
       DELETE FROM dbo.Users WHERE PhoneNumber=@original;
      END;

      IF @devices IS NOT NULL
      BEGIN
      UPDATE assignment SET IsActive=desired.IsActive, UpdatedAt=SYSUTCDATETIME()
      FROM dbo.DeviceUsers assignment
      CROSS APPLY (SELECT CONVERT(bit, CASE WHEN EXISTS (
       SELECT 1 FROM OPENJSON(@devices) requested WHERE requested.value=assignment.DeviceId
      ) THEN 1 ELSE 0 END) AS IsActive) desired
      WHERE assignment.UserPhoneNumber=@phone AND assignment.IsActive<>desired.IsActive;

      INSERT INTO dbo.DeviceUsers (RecipientId, DeviceId, UserPhoneNumber)
      SELECT NEWID(), device.DeviceId, @phone FROM dbo.Devices device
      WHERE EXISTS (SELECT 1 FROM OPENJSON(@devices) requested WHERE requested.value=device.DeviceId)
      AND NOT EXISTS (
       SELECT 1 FROM dbo.DeviceUsers existing WHERE existing.DeviceId=device.DeviceId AND existing.UserPhoneNumber=@phone
      );
      END;
      COMMIT TRANSACTION;
    `);
  },
  async saveDeviceRecipients(device, phones) {
   await (await pool()).request()
    .input('device', sql.NVarChar(100), device)
    .input('phones', sql.NVarChar(sql.MAX), JSON.stringify(phones))
    .query(`
     SET XACT_ABORT ON;
     BEGIN TRANSACTION;
     IF NOT EXISTS (SELECT 1 FROM dbo.Devices WITH (UPDLOCK, HOLDLOCK) WHERE DeviceId=@device)
      THROW 50002, 'Unknown device', 1;

     DECLARE @Selected TABLE (PhoneNumber nvarchar(15) PRIMARY KEY);
     INSERT INTO @Selected (PhoneNumber)
     SELECT u.PhoneNumber FROM dbo.Users u WITH (UPDLOCK, HOLDLOCK)
     WHERE EXISTS (SELECT 1 FROM OPENJSON(@phones) requested WHERE requested.value=u.PhoneNumber);
     IF (SELECT COUNT(*) FROM @Selected) <> (SELECT COUNT(*) FROM OPENJSON(@phones))
      THROW 50001, 'Recipient not found', 1;

     UPDATE assignment SET IsActive=desired.IsActive, UpdatedAt=SYSUTCDATETIME()
     FROM dbo.DeviceUsers assignment
     LEFT JOIN @Selected selected ON selected.PhoneNumber=assignment.UserPhoneNumber
     CROSS APPLY (VALUES (CONVERT(bit, CASE WHEN selected.PhoneNumber IS NULL THEN 0 ELSE 1 END))) desired(IsActive)
     WHERE assignment.DeviceId=@device AND assignment.IsActive<>desired.IsActive;

     INSERT INTO dbo.DeviceUsers (RecipientId, DeviceId, UserPhoneNumber)
     SELECT NEWID(), @device, selected.PhoneNumber FROM @Selected selected
     WHERE NOT EXISTS (
      SELECT 1 FROM dbo.DeviceUsers existing
      WHERE existing.DeviceId=@device AND existing.UserPhoneNumber=selected.PhoneNumber
     );
     COMMIT TRANSACTION;
    `);
  },
  async setActive(phone, active) {
   const result = await (await pool()).request().input('phone', sql.NVarChar(15), phone)
    .input('active', sql.Bit, active)
    .query('UPDATE dbo.Users SET IsActive=@active WHERE PhoneNumber=@phone');
   return result.rowsAffected[0] === 1;
  },
 };
}

export function recipientManagementRouter(store) {
 const router = express.Router();
 router.use((req, res, next) => {
  if (['GET', 'HEAD'].includes(req.method)) return next();
  if (req.get('X-Device-Action') !== 'manage' || req.get('Sec-Fetch-Site') === 'cross-site') {
   return res.status(403).json({ error: 'Recipient changes must come from the admin console.' });
  }
  return next();
 });
 router.use(express.json({ limit: '64kb' }));
 router.param('phone', (_req, res, next, phone) => phonePattern.test(phone) ? next() : res.sendStatus(400));
 router.get('/', async (req, res) => res.json({ ...(await store.list()), canWrite: true }));

 async function save(req, res) {
  const { phone, name, deviceIds } = req.body ?? {};
  const digits = typeof phone === 'string' && /^\+?[0-9 ()-]+$/.test(phone.trim())
   ? phone.replace(/\D/g, '') : '';
  if (!phonePattern.test(digits) || typeof name !== 'string' || name.trim().length > 255 ||
      (deviceIds !== undefined && (!Array.isArray(deviceIds) || deviceIds.some((id) =>
        typeof id !== 'string' || !id.length || id.length > 100)))) {
   return res.status(400).json({ error: 'Enter a phone number with its country code and check the recipient details.' });
  }
  await store.save(req.params.phone ?? null, { phone: digits, name: name.trim() || null, deviceIds });
  return res.status(req.method === 'POST' ? 201 : 200).json({ phone: digits });
 }
 router.post('/', save);
 router.put('/devices/:device', async (req, res) => {
  const { device } = req.params;
  const { phones } = req.body ?? {};
  if (device.length > 100 || !Array.isArray(phones) ||
      phones.some((phone) => typeof phone !== 'string' || !phonePattern.test(phone))) {
   return res.status(400).json({ error: 'Check the selected recipients.' });
  }
  await store.saveDeviceRecipients(device, [...new Set(phones)]);
  return res.sendStatus(204);
 });
 router.put('/:phone', save);
 router.delete('/:phone', async (req, res) =>
  res.sendStatus(await store.setActive(req.params.phone, false) ? 204 : 404));
 router.post('/:phone/reactivate', async (req, res) =>
  res.sendStatus(await store.setActive(req.params.phone, true) ? 204 : 404));
 router.use((error, _req, res, next) => {
  if (error.number === 50001) return res.sendStatus(404);
  if (error.number === 50002) return res.status(400).json({ error: 'One of the selected devices no longer exists.' });
  if ([2601, 2627].includes(error.number)) return res.status(409).json({ error: 'That phone number is already registered.' });
  if (error.number === 229) return res.status(403).json({ error: 'The admin database account lacks recipient permissions.' });
  if (error.number === 207) return res.status(503).json({ error: 'Apply the notification recipient names database migration.' });
  if ([400, 413].includes(error.status)) return res.status(error.status).json({ error: 'Invalid recipient request.' });
  return next(error);
 });
 return router;
}
