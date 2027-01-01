'use strict';
const $=id=>document.getElementById(id);
const state={page:1,items:[],selected:null,hasMore:false,request:0};
const text=(tag,value,cls)=>{const node=document.createElement(tag);node.textContent=value;if(cls)node.className=cls;return node;};
async function api(url){const res=await fetch(url,{headers:{Accept:'application/json'}});if(!res.ok)throw new Error('Unable to load data');return res.json();}
const timestamp = new Intl.DateTimeFormat('en-GB',{dateStyle:'medium',timeStyle:'medium',timeZone:'Africa/Johannesburg'});
function date(value){return timestamp.format(new Date(value))+' SAST';}
const scenarioNames = {
 one_person_overnight:'One person overnight',
 instant_human:'Instant human',
 two_or_more_people:'Two or more people',
 object_detected:'Object detected (specific rule unavailable)'
};
function seconds(ms){
 return ms == null ? 'Unknown' : (Number(ms)/1000).toFixed(1)+' s';
}
function showTimingSummary(t){
 const summary=$('timing-summary');
 if(!summary) return;
 summary.replaceChildren();
 summary.hidden=!t;
 if(!t) return;
 summary.append(text('strong','Last 7 days · '+($('device').selectedOptions[0]?.textContent || 'All homes')+' · all filenames'));
 if(!t.Accepted){
  summary.append(text('p','No accepted alerts with a recorded detection time.'));
  return;
 }
 summary.append(text('p',t.Incidents+' incidents · '+t.Accepted+' messages · average to acceptance '+seconds(t.AcceptedMs)+
  ' · '+t.Delivered+' confirmed deliveries'+(t.Delivered?' averaging '+seconds(t.DeliveredMs):'')));
 summary.append(text('span','Before upload '+seconds(t.BeforeUploadMs)+' · upload '+seconds(t.UploadMs)+
  ' · processing '+seconds(t.ProcessingMs)+' · WhatsApp request '+seconds(t.SubmitMs)));
}
function alertBreakdown(rows){
 const section=document.createElement('section');
 section.className='detail timing';
 section.append(text('h3','WhatsApp timing'));
 const first=rows[0];
 const line=(name,ms)=>{
  if(ms==null) return;
  const row=document.createElement('div');
  row.append(text('span',name),text('strong',seconds(ms)));
  section.append(row);
 };
 if(first.CaptureToQueueMs==null) line('Before upload',first.BeforeUploadMs);
 else {
  line('Detection to clip queued',first.CaptureToQueueMs);
  line('Queue wait',first.QueueMs);
  line('Video preparation',first.PreparationMs);
  line('Upload request',first.RequestMs);
 }
 line('Upload and verification',first.UploadMs);
 for(const [i,r] of rows.entries()){
  section.append(text('h4','Message '+(i+1)+' · '+(r.FailedAt?'Delivery failed':r.DeliveredMs!=null?'Delivered':r.Status==='sent'?'Accepted, delivery unconfirmed':r.Status.replaceAll('_',' '))));
  line('Processing before send',r.ProcessingMs);
  line('Of which assessment',r.AssessmentMs);
  line('WhatsApp request',r.SubmitMs);
  line('Detection to acceptance',r.AcceptedMs);
  line('After acceptance',r.AfterAcceptanceMs);
  line('Detection to delivery',r.DeliveredMs);
 }
 section.append(text('p','Times start at the confirmed detection frame. WhatsApp reports delivery to the device. Phone notification times are unavailable.','note'));
 return section;
}
function show(item, row){
 if(state.selected===item) return;
 state.selected=item;
 const previous=$('items').querySelector('.selected');
 if(previous) previous.classList.remove('selected');
 row.classList.add('selected');
 const panel=$('viewer');panel.replaceChildren();const media=document.createElement(item.Kind==='image'?'img':'video');media.className='preview';if(media.tagName==='VIDEO'){media.controls=true;media.playsInline=true;media.preload='metadata';}else media.alt='Detection image';media.src=`/api/${item.Kind==='image'?'content':'play'}/${item.Kind==='alert'?'alert':'archive'}/${encodeURIComponent(item.DeviceId)}/${encodeURIComponent(item.Id)}`;media.addEventListener('error',()=>{if(!panel.querySelector('.media-error'))panel.append(text('p','Unable to play this media. Please try another clip.','media-error'));});panel.append(media,text('h2',item.DeviceName || item.DeviceId,'detail-title'));const info=document.createElement('div');info.className='detail';const fields=[['Type',item.Kind],[item.TimeSource+' time',item.IncidentAt && date(item.IncidentAt)],['Archived',date(item.CreatedAt)],['Device',item.DeviceId],['Camera',item.Camera],['Filename',item.Filename],['Review',item.Review],['Detected objects',Array.isArray(item.DetectedObjects) ? JSON.stringify(item.DetectedObjects) : null],['Detected',item.Summary],['Scenario',item.Kind==='alert' ? (item.Scenarios?.map(name=>Object.hasOwn(scenarioNames,name) ? scenarioNames[name] : name.replaceAll('_',' ')).join(', ') || 'Unavailable') : null]];for(const [label,value] of fields){if(!value)continue;const row=document.createElement('div');row.append(text('strong',`${label}: `),document.createTextNode(value));info.append(row);}panel.append(info);if(item.Timings?.length)panel.append(alertBreakdown(item.Timings));panel.append(replayReview(item));}
function replayReview(item) {
 const still = item.Kind === 'image';
 const source = item.Kind === 'alert' ? 'alert' : 'archive';
 const url = `/api/replay-cases/${source}/${encodeURIComponent(item.DeviceId)}/${encodeURIComponent(item.Id)}`;
 const section = document.createElement('details');
 section.className = 'replay-review';
 section.append(text('summary', 'Add to replay suite'));
 const form = document.createElement('form');
 const field = (label, control) => {
  const row = text('label', label);
  row.append(control);
  form.append(row);
  return control;
 };
 const input = (label, options) => field(label, Object.assign(document.createElement('input'), options));
 const channel = input('Camera channel', {required:true,maxLength:100,
  value:item.Camera?.match(/\((\d+)\)/)?.[1] || item.Filename.match(/(?:manual_channel_|manual_|camera_)(\d+)/i)?.[1] || ''});
 const recorded = input(still ? 'Frame capture date and time' : 'Clip start date and time', {type:'datetime-local',required:true,step:'any'});
 const timezone = document.createElement('select');
 timezone.add(new Option('South Africa (UTC+02:00)', '+02:00'));
 timezone.add(new Option('UTC', '+00:00'));
 for (let minutes=-720; minutes<=840; minutes+=15) {
  if (minutes===0 || minutes===120) continue;
  const absolute=Math.abs(minutes);
  const offset=(minutes<0 ? '-' : '+')+String(Math.floor(absolute/60)).padStart(2,'0')+':'+String(absolute%60).padStart(2,'0');
  timezone.add(new Option('UTC'+offset,offset));
 }
 field('Recording timezone',timezone);
 form.append(text('p', still ? 'Use the capture time shown on the frame.' : 'Use the time at the start of the footage.', 'review-hint'));
 const notes = field('Review notes', Object.assign(document.createElement('textarea'), {rows:3,maxLength:2000}));
 const submit = text('button','Save to replay manifest','button primary');
 submit.disabled=true;
 const status=text('p','','review-hint');
 status.setAttribute('role','status');
 form.append(submit,status);
 section.append(form);
 let loaded=false;
 let savedRecording;
 section.addEventListener('toggle',async()=>{
  if (!section.open || loaded) return;
  status.textContent='Loading replay case…';
  try {
   const {draft}=await api(url);
   if (draft) {
    channel.value=draft.camera_channel;
    const offset=draft.recorded_at.match(/(?:Z|[+-]\d\d:\d\d)$/)?.[0];
    if (offset) {
     recorded.value=draft.recorded_at.slice(0,-offset.length).replace(/(\.\d{3})\d+$/,'$1');
     const selectedOffset=offset==='Z' ? '+00:00' : offset;
     if (!Array.from(timezone.options).some(option=>option.value===selectedOffset)) {
      timezone.add(new Option('UTC'+selectedOffset,selectedOffset));
     }
     timezone.value=selectedOffset;
     savedRecording={original:draft.recorded_at,value:recorded.value,offset:timezone.value};
    }
    notes.value=draft.review?.notes || '';
   }
   status.textContent=draft?.replay_excluded_reason ? 'Excluded from replay: '+draft.replay_excluded_reason : (draft ? 'Saved replay case loaded.' : '');
   loaded=true;
   submit.disabled=false;
  } catch(error) {status.textContent=error.message+' Close and reopen to retry.';}
 });
 form.addEventListener('submit',async event=>{
  event.preventDefault();
  submit.disabled=true;
  status.textContent=still ? 'Copying frame and saving the replay case…' : 'Copying clip and saving the replay case…';
  try {
   const recordedAt=savedRecording?.value===recorded.value && savedRecording.offset===timezone.value
    ? savedRecording.original : recorded.value+timezone.value;
   const response=await fetch(url,{
    method:'PUT',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({camera:channel.value,recordedAt,notes:notes.value})
   });
   const result=await response.json();
   if(!response.ok) throw new Error(result.error || 'Unable to save replay case.');
   status.textContent='Saved to the replay manifest.';
  } catch(error) {status.textContent=error.message;}
  finally {submit.disabled=false;}
 });
 return section;
}
function renderItems(){
 const target=$('items');
 target.replaceChildren();
 if(!state.items.length){
  target.append(text('p','No media found for these filters.','note'));
  return;
 }
 for(const item of state.items){
  const row=document.createElement('div');
  row.className='item';
  row.tabIndex=0;
  row.setAttribute('role','button');
  const top=document.createElement('div');
  top.className='item-top';
  const badges=document.createElement('span');
  badges.className='badges';
  badges.append(text('span',item.Kind,'badge'));
  if(item.HasAlert) badges.append(text('span','Alert','badge badge-alert'));
  top.append(text('strong',item.DeviceName||item.DeviceId),badges);
  row.append(top,text('p',item.TimeSource+' · '+date(item.IncidentAt || item.CreatedAt),'incident-time'),text('p',item.Camera?`${item.Camera} · ${item.Filename}`:item.Filename));
  if(item.Timings?.length){
   const sent=item.Timings.filter(t=>t.Status==='sent');
   const confirmed=sent.filter(t=>t.DeliveredMs!=null);
   if(sent.length) row.append(text('p',confirmed.length
    ? 'Delivered '+confirmed.length+'/'+sent.length+' · slowest '+seconds(Math.max(...confirmed.map(t=>t.DeliveredMs)))
    : 'Accepted in '+seconds(sent[0].AcceptedMs)+' · no confirmed delivery','incident-time'));
  }
  row.addEventListener('click',()=>{
   const selection=window.getSelection();
   if(selection && !selection.isCollapsed && selection.containsNode(row,true)) return;
   show(item,row);
  });
  row.addEventListener('keydown',event=>{
   if(event.key==='Enter'||event.key===' '){
    event.preventDefault();
    show(item,row);
   }
  });
  target.append(row);
 }
}
async function load(){const request=++state.request;$('status').textContent='Loading…';try{const params=new URLSearchParams({device:$('device').value,kind:$('kind').value,page:String(state.page),filename:$('filename').value.trim()});const data=await api('/api/media?'+params);if(request!==state.request)return;showTimingSummary(data.timing);state.items=data.items;state.hasMore=data.hasMore;state.selected=null;$('viewer').replaceChildren();const empty=document.createElement('div');empty.className='empty';empty.append(text('span','▣','empty-icon'),text('h2','Select an item'),text('p','Choose a recording or image to review it here.'));$('viewer').append(empty);renderItems();$('page').textContent=`Page ${state.page}`;$('previous').disabled=state.page===1;$('next').disabled=!state.hasMore;$('status').textContent=`${data.items.length} shown`;}catch(e){if(request===state.request){showTimingSummary(null);$('status').textContent=e.message;}}}
async function init(){try{const homes=await api('/api/homes');for(const home of homes){const option=document.createElement('option');option.value=home.DeviceId;option.textContent=home.Name?`${home.Name} (${home.DeviceId})`:home.DeviceId;$('device').append(option);}await load();}catch(e){if(!$('application').classList.contains('hidden'))$('status').textContent=e.message;}}
let filenameTimer;
$('filename').addEventListener('input',()=>{clearTimeout(filenameTimer);filenameTimer=setTimeout(()=>{state.page=1;load();},250);});
for(const id of ['device','kind'])$(id).addEventListener('change',()=>{state.page=1;load();});$('refresh').addEventListener('click',()=>{clearTimeout(filenameTimer);state.page=1;load();});$('previous').addEventListener('click',()=>{if(state.page>1){state.page--;load();}});$('next').addEventListener('click',()=>{if(state.hasMore){state.page++;load();}});init();
