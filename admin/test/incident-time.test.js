import {test} from 'node:test';
import assert from 'node:assert/strict';
import {incidentPage} from '../incident-time.js';

const row = (Id,Filename,CapturedAt) => ({Id, Filename, CapturedAt, DeviceId:'one', CreatedAt:new Date('2026-12-28T23:46:37Z')});
test('incident beats filename, recording beats archive, dates cross midnight', async () => {
 const filename='object_manual_301_20261229_014609_318867.mp4';
 const items = await incidentPage(async()=>[
   row('a',filename,'2026-12-28T23:46:07.207528+00:00'),
   row('b','detection_manual_301_20261229_014609_318867_aabbccdd.jpg'),
   row('c','motion_cam_20260230_014610_123456.mp4'),
   row('d',filename,'2030-01-01T01:00:00Z')
 ],0,31);
 assert.deepEqual(items.map(x=>x.TimeSource),['Archived','Recorded','Recorded','Incident']);
 assert.equal(items[1].IncidentAt.toISOString(),'2026-12-28T23:46:09.318Z');
 assert.equal(items[3].IncidentAt.toISOString(),'2026-12-28T23:46:07.207Z');
});
test('delayed uploads cannot crowd earlier incidents out of a page',async()=>{
 const rows=Array.from({length:130},(_,i)=>({...row(String(i),'unknown'),
   CreatedAt:new Date(Date.UTC(2026,11,29,10,0,-i)),
   CapturedAt:new Date(Date.UTC(2026,11,29,9,0,i)).toISOString()}));
 const fetchBatch=async (start,count)=>rows.slice(start,start+count);
 const first=await incidentPage(fetchBatch,0,31);
 const second=await incidentPage(fetchBatch,30,31);
 assert.equal(first[0].Id,'129');
 assert.equal(first[30].Id,second[0].Id);
 assert.equal(second[0].Id,'99');
});

test('SQL UTC capture takes precedence and legacy metadata still works during migration',async()=>{
 const a=row('a','frame.jpg',new Date('2026-12-28T23:45:00Z'));
 const b=row('b','frame.jpg',null);
 a.LegacyCapture=b.LegacyCapture='2026-12-29T01:44:00+02:00';
 const results=await incidentPage(async()=>[b,a],0,31);
 assert.deepEqual(results.map(x=>x.IncidentAt.toISOString()),['2026-12-28T23:45:00.000Z','2026-12-28T23:44:00.000Z']);
});
