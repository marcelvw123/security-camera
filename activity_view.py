"""Read-only daily timeline served by the Pi console."""
from datetime import date
import re
from urllib.parse import parse_qs


def timeline_date(query):
    dates = parse_qs(query, keep_blank_values=True).get("date", [])
    if len(dates) != 1 or not re.fullmatch(r"20[0-9]{2}-[0-9]{2}-[0-9]{2}", dates[0]):
        return None
    try:
        return date.fromisoformat(dates[0]).isoformat()
    except ValueError:
        return None


def filter_timeline(result):
    """Prune motion-only recordings from this response, preserving source grouping."""
    activities = []
    removed = 0
    for activity in result["activities"]:
        events = []
        for event in activity["events"]:
            observations = []
            for obs in event["observations"]:
                evidence = obs["evidence"]
                if not obs["labels"]:
                    obs["evidence"] = [item for item in evidence
                                       if item["kind"] != "motion" or item.get("flagged")]
                    removed += len(evidence) - len(obs["evidence"])
                if obs["evidence"]:
                    observations.append(obs)
            if observations:
                event.update(observations=observations, firstObservedAt=observations[0]["at"],
                             lastObservedAt=observations[-1]["at"])
                events.append(event)
        if events:
            activity.update(events=events, firstObservedAt=events[0]["firstObservedAt"],
                            lastObservedAt=events[-1]["lastObservedAt"])
            if activity.get("summary", "").startswith("Recorded signals: "):
                activity["summary"] = "Recorded signals: " + ", ".join(sorted({e["type"] for e in events}))
            activities.append(activity)
    if removed:
        activities.sort(key=lambda a: a["firstObservedAt"])
        result["activities"] = activities
        counts = result["counts"]
        counts["sources"] -= removed
        counts["activities"] = len(activities)
        counts["events"] = sum(len(a["events"]) for a in activities)
        counts["observations"] = sum(len(e["observations"]) for a in activities for e in a["events"])
    return result


ACTIVITY_HTML = r"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Activity timeline · Iris</title>
<style>
*{box-sizing:border-box}
:root{color-scheme:dark;--bg:#09131f;--panel:#101f2e;--line:#263b4d;--muted:#9cb2c7;--mint:#67e5c4;--amber:#ffc777}
body{margin:0;background:var(--bg);color:#ecf4ff;font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;font-variant-numeric:tabular-nums}
main,nav{width:min(1060px,92%);margin:auto}
header{border-bottom:1px solid var(--line)}
nav,.row,.controls,.filters,summary,.event,.badges{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
nav{height:66px;gap:14px}
nav strong{font-size:20px;letter-spacing:3px;margin-right:auto}
a{color:var(--mint);text-underline-offset:4px}
nav a{text-decoration:none;color:#d2dfee}
a:hover{text-decoration:underline}
main{padding:30px 0 60px}
h1,h2,p{margin:0}
h1{font-size:clamp(25px,4vw,36px);letter-spacing:-1.2px;line-height:1.25}
h2{font-size:19px}
small,.sub{color:var(--muted);font-size:13px}
.row{justify-content:space-between}
button,select,input{border:1px solid #354c60;color:inherit;border-radius:9px;font:inherit;padding:8px 12px;background:var(--panel);min-height:42px;cursor:pointer;max-width:100%}
button:hover,select:hover,input:hover{border-color:var(--mint)}
:focus-visible{outline:3px solid var(--mint);outline-offset:3px}
button:disabled{opacity:.45;cursor:default}
.controls{gap:6px}
.controls button{min-width:40px}
#refresh{background:var(--mint);color:#06281f;border-color:transparent;font-weight:650}
#overview{margin:14px 0}
#toggleOverview{background:none;color:var(--mint);padding:0;border:0}
#overviewBody{margin-bottom:18px;background:linear-gradient(110deg,#11273a,#0f1f30);border:1px solid var(--line);border-radius:18px;padding:20px 24px}
#counts{display:flex;flex-wrap:wrap;gap:12px 40px}
#counts strong{font-size:26px;margin-right:8px;vertical-align:middle}
#counts span{color:#b7cadd;font-size:14px}
#counts strong{color:#fff}
#counts .warning strong,.flag{color:var(--amber)}
#bars{display:grid;grid-template-columns:repeat(24,1fr);gap:4px;margin:18px 0 4px;align-items:end}
#bars button{border:0;padding:0;border-radius:5px;position:relative;height:82px;min-width:0;background:#20394c}
#bars button:disabled{opacity:.45}
#bars i{display:block;position:absolute;bottom:0;left:0;right:0;background:var(--mint);border-radius:4px}
#bars button:hover:enabled i,#bars button[aria-pressed=true] i{background:white}
#bars button[aria-pressed=true]{outline:2px solid var(--mint);outline-offset:1px}
#axis{display:grid;grid-template-columns:repeat(8,1fr);color:var(--muted);font-size:12px}
#range{margin-top:13px}
.filters select{max-width:270px}
#status{margin:16px 0;color:var(--muted)}
#feed{position:relative;display:grid;gap:12px}
.entry{display:grid;grid-template-columns:82px 32px minmax(0,1fr);align-items:start}
time{font-weight:600;letter-spacing:.25px}
.entry>time{padding-top:17px}
.track{position:relative;height:100%}
.track:before{content:"";position:absolute;left:7px;top:-12px;bottom:0;width:2px;background:var(--line)}
.entry:first-child .track:before{top:26px}
.entry:last-child .track:before{height:40px;bottom:auto}
.entry:only-child .track:before{display:none}
.track:after{content:"";position:absolute;left:3px;top:22px;width:10px;height:10px;background:var(--mint);box-shadow:0 0 0 5px #173735;border-radius:50%}
.alert .track:after{background:var(--amber);box-shadow:0 0 0 5px #3f3224}
details,.notice{background:var(--panel);border:1px solid var(--line);border-radius:14px;overflow-wrap:anywhere}
summary{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:12px;padding:12px 16px;cursor:pointer;list-style:none}
summary.withFrame{grid-template-columns:clamp(190px,32%,300px) minmax(0,1fr) auto}
.still{width:100%;aspect-ratio:16/9;object-fit:contain;background:#040b12;border-radius:8px;display:block}
.cameraName{font-size:14px;color:var(--muted)}
.detected{display:block;font-size:17px;font-weight:650;line-height:1.35;margin:3px 0}
.block .flag{display:block;font-size:13px}
.detailHead{margin:4px 0 14px}
summary::-webkit-details-marker{display:none}
summary:after{content:"⌄";color:var(--muted);font-size:20px;align-self:center}
details[open]>summary:after{transform:rotate(180deg)}
summary:hover{background:#ffffff05;border-radius:14px}
.title{font-weight:650;font-size:16px}
.block{flex:1;min-width:0}
.badges{margin-top:4px;gap:5px 14px;font-size:13px;color:var(--muted)}
.pill{border-radius:6px;background:#1a3741;color:#92efdf;padding:3px 9px;font-size:12px}
.content{padding:0 18px 12px}
.mediaTools{display:flex;flex-wrap:wrap;align-items:center;gap:8px;padding:0 0 14px}
.mediaTools .jump{color:var(--amber);border-color:#735831}
.mediaTools .expand{color:var(--mint);margin-right:auto}
.media .highlight{outline:2px solid var(--amber);outline-offset:3px;border-radius:8px}
.event{padding:12px 0;border-top:1px solid var(--line);font-size:14px;gap:6px 14px}
.event time{color:var(--mint)}
.evidence{width:100%;display:flex;flex-wrap:wrap;gap:8px 14px;font-size:13px}
.media{width:100%;display:grid;grid-template-columns:repeat(auto-fit,minmax(min(280px,100%),1fr));gap:12px}
.media figure{margin:0;max-width:580px;min-width:0}
.media video,.media img{display:block;width:100%;max-height:345px;object-fit:contain;border-radius:8px;background:#040b12;aspect-ratio:16/9}
.media .play{width:100%;aspect-ratio:16/9;background:#071421;color:var(--mint);font-weight:650}
.media figcaption{font-size:12px;color:var(--muted);margin:5px 0}
.notice{padding:34px;text-align:center;color:#bbcad9}
#more{display:block;margin:20px auto}
[hidden]{display:none!important}
@media(max-width:700px){
main{padding-top:20px}
.controls,.filters{width:100%;margin-top:5px}
.controls{display:grid;grid-template-columns:auto minmax(0,1fr) auto auto}
#refresh{grid-column:1/-1}
.filters select{flex:1;min-width:0;font-size:13px;padding:8px 4px}
#camera{flex-basis:100%;max-width:100%}
#counts{display:grid;grid-template-columns:1fr 1fr;gap:5px}
#counts strong{font-size:21px}
#overviewBody{padding:15px}
#bars{gap:2px}
.entry{grid-template-columns:18px minmax(0,1fr)}
.entry>time{grid-column:2;padding:2px 0 7px;font-size:13px}
.track{grid-column:1;grid-row:1/3}
.track:after{top:7px;left:1px;width:8px;height:8px}
.track:before{left:4px}
.entry:first-child .track:before{top:10px}
summary,.content{padding-left:12px;padding-right:12px}
summary.withFrame{grid-template-columns:minmax(0,1fr) auto;gap:8px}
.still{grid-column:1/-1}
.detected{font-size:16px}
}
</style></head>
<body>
<header><nav>
<svg width="41" height="32" viewBox="0 0 52 36" aria-hidden="true"><path d="M3 18Q26-11 49 18Q26 47 3 18Z" fill="none" stroke="#67e5c4" stroke-width="4"/><circle cx="26" cy="18" r="8" fill="#67e5c4"/><path d="M8 23Q28 0 44 13" fill="none" stroke="#19acac" stroke-width="3"/></svg>
<strong>IRIS</strong><a href="/">← Camera console</a>
</nav></header>
<main>
<div class="row"><div><h1>Activity timeline</h1><p class="sub" id="subtitle">South Africa · SAST</p></div>
<div class="controls">
<button id="prev" aria-label="Previous day">‹</button><input type="date" min="2000-01-01" id="day" aria-label="Activity date">
<button id="next" aria-label="Next day">›</button><button id="today">Today</button>
<button id="refresh">Refresh</button>
</div></div>
<section id="overview" hidden aria-label="Daily overview">
<button id="toggleOverview" aria-expanded="false" aria-controls="overviewBody">Daily overview ▾</button>
<div id="overviewBody" hidden><div id="counts"></div>
<div id="bars" aria-label="Activities by start hour"></div>
<div id="axis"></div><div class="row" id="range"><small>Activity starts by hour · SAST</small><button hidden id="clearHour">Show all hours</button></div>
</div></section>
<div class="row"><h2 id="heading">Activities</h2>
<div class="filters">
<select id="camera" aria-label="Camera"><option value="">All cameras</option></select>
<select id="filter" aria-label="Activity type"><option value="">All activity</option>
<option value="person_detection">People</option><option value="vehicle_detection">Vehicles</option>
<option value="flagged">Flagged clips</option>
<option value="candidate">Diagnostics</option></select>
<select id="order" aria-label="Time order"><option value="new">Newest first</option><option value="old">Oldest first</option></select>
</div></div>
<p id="status" role="status">Loading timeline…</p><noscript>Enable JavaScript to view activities.</noscript>
<div id="feed"></div><button id="more" hidden>Show more</button>
</main>
<script>
'use strict';
const $=id=>document.getElementById(id);
function node(tag,text,cls){
  const el=document.createElement(tag);
  if(text!==undefined)el.textContent=text;
  if(cls)el.className=cls;
  return el;
}
const zone='Africa/Johannesburg';
const clock=new Intl.DateTimeFormat('en-GB',{timeZone:zone,hourCycle:'h23',hour:'2-digit',minute:'2-digit',second:'2-digit'});
const time=value=>clock.format(new Date(value));
const localDay=()=>new Date(Date.now()+7200000).toISOString().slice(0,10);
const names={person_detection:'Person detected',vehicle_detection:'Vehicle detected',
  candidate:'Diagnostic candidate',image:'Detection image',object:'Object recording',
  other_detection:'Object detected',reviewed_false_alarm:'Reviewed false alarm'};
const plural=(n,word)=>n+' '+word+(n===1?'':'s');
const hourOf=a=>Number(time(a.firstObservedAt).slice(0,2));
const eventsOf=a=>a.events.flatMap(e=>e.observations);
function interval(v){
  const start=time(v.firstObservedAt),end=time(v.lastObservedAt);
  return start===end?start:start+' – '+end;
}
function mediaURL(item){
  if(item.source==='archive' && /^[0-9a-f-]{36}$/i.test(item.id))
    return item.kind==='image'?'/archive-media/'+item.id:'/api/activity-video/'+item.id+'.mp4';
  if(item.source==='clip' && /^clip_[0-9a-f-]{36}$/i.test(item.id))
    return '/api/activity-clip/'+item.id;
  return null;
}
let activePlayer;
function stopPlayback(){
  if(!activePlayer)return;
  const {video,slot,button}=activePlayer;
  activePlayer=null;
  video.pause();
  video.removeAttribute('src');
  video.load();
  slot.replaceChildren(button);
}
function recording(url,caption){
  const slot=node('div'),button=node('button','▶ Play recording','play');
  button.setAttribute('aria-label','Play '+caption);
  slot.append(button);
  button.onclick=()=>{
    stopPlayback();
    const video=node('video'),status=node('p','Preparing recording…','sub');
    status.setAttribute('role','status');
    video.controls=true;video.playsInline=true;
    activePlayer={video,slot,button};
    const failed=()=>{
      if(activePlayer?.video!==video)return;
      stopPlayback();
      button.textContent='Retry playback';
      slot.append(node('p','Could not load this recording.','sub'));
    };
    video.onerror=failed;
    video.onplaying=()=>{status.textContent='';};
    video.onwaiting=()=>{status.textContent=video.currentTime?'Buffering…':'Preparing recording…';};
    slot.replaceChildren(video,status);
    video.src=url;
    video.play().catch(error=>{
      if(error.name==='NotAllowedError')status.textContent='Tap the video to play.';
      else if(error.name!=='AbortError')failed();
    });
  };
  return slot;
}
function mediaFigure(url,isVideo,caption){
  const figure=node('figure'),media=isVideo?recording(url,caption):node('img');
  if(!isVideo){
    media.alt=caption;media.loading='lazy';
    media.addEventListener('error',()=>media.replaceWith(node('p','Media unavailable or expired.','sub')),{once:true});
    media.src=url;
  }
  const link=node('a',caption+' ↗');
  link.href=url;link.target='_blank';link.rel='noopener noreferrer';
  const label=node('figcaption');label.append(link);figure.append(media,label);return figure;
}
function addEvents(content,a){
  const tools=node('div',undefined,'mediaTools'),expand=node('button',undefined,'expand');
  const pending=[];
  tools.append(expand);
  content.append(tools);
  for(const e of a.events){
    const row=node('div',undefined,'event');
    row.append(node('time',interval(e)),node('b',names[e.type]||'Observation'),node('small',plural(e.observations.length,'observation')));
    const gallery=node('div',undefined,'media'),items=[];
    for(const o of e.observations)for(const item of o.evidence){
      const url=mediaURL(item);
      if(!url)continue;
      const isVideo=item.kind!=='image';
      const caption=time(o.at)+' · '+(isVideo?'Recording':'Image')+(item.flagged===true?' · Flagged':'');
      items.push({args:[url,isVideo,caption],flagged:item.flagged===true,at:o.at});
      if(item.source==='clip' && item.flagged!==null)
        items.push({args:['/api/clip-assessments/'+item.id+'/frames/1',false,time(o.at)+' · Assessment frame']});
    }
    if(items.length){
      items.forEach(({args,flagged,at},index)=>{
        if(index>=2&&!flagged){
          // Insert at the original position without reloading a playing video.
          const marker=document.createComment('media');
          gallery.append(marker);
          pending.push(()=>marker.replaceWith(mediaFigure(...args)));
          return;
        }
        const figure=mediaFigure(...args);
        gallery.append(figure);
        if(flagged){
          figure.classList.add('highlight');
          const jump=node('button','Flagged · '+time(at),'jump');
          jump.onclick=()=>{
            figure.scrollIntoView({block:'center'});
            figure.querySelector('button,video,a')?.focus({preventScroll:true});
          };
          tools.append(jump);
        }
      });
      row.append(gallery);
    }else row.append(node('small','No media attached'));
    content.append(row);
  }
  tools.hidden=!pending.length&&tools.childElementCount===1;
  expand.hidden=!pending.length;
  expand.textContent='Show all media ('+pending.length+' more)';
  expand.onclick=()=>{
    for(const reveal of pending.splice(0))reveal();
    expand.hidden=true;
    tools.hidden=tools.childElementCount===1;
  };
}
function detectionTitle(activity){
  const labels=new Set();
  for(const event of activity.events){
    if(event.type==='candidate'||event.type==='reviewed_false_alarm')continue;
    for(const observation of event.observations){
      for(const label of observation.labels)labels.add(label);
    }
  }
  if(!labels.size){
    if(activity.events.every(e=>e.type==='candidate'))return 'Unconfirmed detection';
    if(activity.events.every(e=>e.type==='reviewed_false_alarm'))return 'Reviewed false alarm';
    return 'No object label';
  }
  const ordered=[...labels].sort((a,b)=>a==='person'?-1:b==='person'?1:a.localeCompare(b));
  return ordered.map(label=>label[0].toUpperCase()+label.slice(1)).join(' · ');
}
function previewFrame(media){
  // Use only a still belonging to this activity. Never start a video conversion here.
  const flagged=media.find(m=>m.source==='clip'&&m.flagged===true);
  const image=media.find(m=>m.kind==='image'&&m.source==='archive');
  const clip=flagged||media.find(m=>m.source==='clip'&&m.flagged===false);
  if(!flagged&&image)return mediaURL(image);
  return clip?'/api/clip-assessments/'+clip.id+'/frames/1':null;
}
function card(a){
  const wrap=node('article',undefined,'entry'+(a.flaggedClips?' alert':''));
  const details=node('details'),summary=node('summary'),block=node('div',undefined,'block');
  const types=[...new Set(a.events.map(e=>names[e.type]||'Observation'))];
  const title=types.slice(0,2).join(' · ')+(types.length>2?' +'+(types.length-2):'');
  const marks=node('div',undefined,'badges');
  marks.append(node('span',plural(a.events.length,'event')),
    node('span',plural(eventsOf(a).length,'observation')));
  const media=eventsOf(a).flatMap(o=>o.evidence).filter(mediaURL);
  const clips=media.filter(m=>m.kind!=='image').length;
  const images=media.length-clips;
  if(clips)marks.append(node('span',plural(clips,'clip'),'pill'));
  if(images)marks.append(node('span',plural(images,'image'),'pill'));
  if(a.flaggedClips)marks.append(node('span',plural(a.flaggedClips,'flagged clip'),'flag'));
  const url=previewFrame(media);
  if(url){
    const img=node('img',undefined,'still');
    img.alt='Activity frame';img.loading='lazy';img.decoding='async';
    img.onerror=()=>{img.remove();summary.classList.remove('withFrame');};
    summary.classList.add('withFrame');
    summary.append(img);img.src=url;
  }
  const camera=a.camera.replace(/ (?:Main|Sub) Stream \(\d+, [^)]+\)$/i,'');
  block.append(node('span',camera,'cameraName'),node('span',detectionTitle(a),'detected'));
  if(camera!==a.camera)marks.prepend(node('span',a.camera));
  if(a.flaggedClips)block.append(node('span','Flagged','flag'));
  summary.append(block);
  const content=node('div',undefined,'content');
  details.append(summary,content);
  details.addEventListener('toggle',()=>{
    if(details.open&&!content.childElementCount){
      const head=node('div',undefined,'detailHead');
      head.append(node('div',title,'title'),marks);
      if(a.firstObservedAt!==a.lastObservedAt)head.append(node('small',interval(a)));
      content.append(head);
      addEvents(content,a);
    }
    if(!details.open){
      if(activePlayer&&content.contains(activePlayer.slot))stopPlayback();
      content.replaceChildren();
    }
  });
  wrap.append(node('time',time(a.firstObservedAt)),node('div',undefined,'track'),details);
  return wrap;
}
let data=null,hour=null,limit=40,request;
function render(){
  stopPlayback();
  if(!data)return;
  const filter=$('filter').value;
  const list=data.activities.filter(a=>(!$('camera').value||a.camera===$('camera').value)&&
    (!filter||(filter==='flagged'?a.flaggedClips:a.events.some(e=>e.type===filter))));
  const hours=Array(24).fill(0);
  let events=0,observations=0,flags=0;
  for(const a of list){hours[hourOf(a)]++;events+=a.events.length;observations+=eventsOf(a).length;flags+=a.flaggedClips;}
  $('overview').hidden=!data.activities.length;
  $('counts').replaceChildren();
  for(const [amount,label] of [[list.length,'Activities'],[events,'Events'],[observations,'Observations'],[flags,'Flagged clips']]){
    const el=node('span');el.append(node('strong',amount),label);
    if(label==='Flagged clips'&&amount)el.className='warning';
    $('counts').append(el);
  }
  $('bars').replaceChildren();
  hours.forEach((count,i)=>{
    const bar=node('button'), fill=node('i');
    bar.title=String(i).padStart(2,'0')+':00 · '+count+' activities';
    bar.setAttribute('aria-label',bar.title);bar.setAttribute('aria-pressed',String(hour===i));
    bar.disabled=count===0;
    fill.style.height=count?Math.max(7,count/Math.max(...hours)*100)+'%':'0';
    bar.append(fill);bar.onclick=()=>{hour=hour===i?null:i;limit=40;render();};$('bars').append(bar);
  });
  $('clearHour').hidden=hour===null;
  const selected=hour===null?list:list.filter(a=>hourOf(a)===hour);
  if($('order').value==='new')selected.reverse();
  $('heading').textContent=hour===null?'Activities':'Activities · '+String(hour).padStart(2,'0')+':00 – '+String(hour).padStart(2,'0')+':59';
  const skipped=data.counts.skipped;
  $('status').textContent='Showing '+Math.min(limit,selected.length)+' of '+selected.length+
    (skipped?' · '+skipped+' dated records excluded for missing or invalid camera details.':'');
  $('feed').replaceChildren(...selected.slice(0,limit).map(card));
  if(!selected.length)$('feed').append(node('p',data.activities.length?'No matches. Try another camera or activity type.':
    'No eligible activities for this day. Only uploaded records with a capture time and camera are included.','notice'));
  $('more').hidden=selected.length<=limit;
}
async function load(day){
  stopPlayback();
  if(!day||day>localDay()||day<'2000-01-01')day=localDay();
  if(request)request.abort();const controller=request=new AbortController();
  data=null;hour=null;limit=40;
  $('day').max=localDay();$('day').value=day;$('next').disabled=day===localDay();$('prev').disabled=day==='2000-01-01';
  $('subtitle').textContent=new Date(day+'T12:00:00Z').toLocaleDateString('en-ZA',{timeZone:zone,dateStyle:'full'})+' · SAST';
  try{history.replaceState(null,'','?date='+day);}catch{}
  $('overview').hidden=$('more').hidden=true;$('heading').textContent='Activities';
  $('feed').replaceChildren();$('status').textContent='Loading activity…';
  const timeout=setTimeout(()=>controller.abort(),28000);
  try{
    const response=await fetch('/api/activities?date='+day,{signal:controller.signal,cache:'no-store'});
    const result=await response.json();
    if(!response.ok)throw Error(result.error);
    if(controller!==request)return;
    const previous=$('camera').value;
    $('camera').replaceChildren(new Option('All cameras',''));
    for(const camera of [...new Set(result.activities.map(a=>a.camera))].sort())$('camera').add(new Option(camera,camera));
    $('camera').value=previous;
    if($('camera').selectedIndex===-1)$('camera').selectedIndex=0;
    data=result;render();
  }catch(e){
    if(controller!==request)return;
    data=null;$('status').textContent='Unable to load activity.';
    $('feed').replaceChildren(node('p',e.message==='Device not linked'?'This recorder is not linked to Iris. Configure the device ID, API address and token to view activities.':'Check the device connection to Iris and select Refresh to retry.','notice'));
  }finally{clearTimeout(timeout);}
}
for(let i=0;i<24;i+=3)$('axis').append(node('span',String(i).padStart(2,'0')+':00'));
for(const id of ['filter','camera','order'])$(id).onchange=()=>{hour=null;limit=40;render();};
$('toggleOverview').onclick=()=>{
  const body=$('overviewBody'),toggle=$('toggleOverview');
  body.hidden=!body.hidden;
  toggle.setAttribute('aria-expanded',String(!body.hidden));
  toggle.textContent=body.hidden?'Daily overview ▾':'Daily overview ▴';
};
$('clearHour').onclick=()=>{hour=null;render();};
$('more').onclick=()=>{limit+=40;render();};
$('day').onchange=()=>load($('day').value);
$('today').onclick=()=>load(localDay());
$('refresh').onclick=()=>load($('day').value);
for(const [id,delta] of [['next',1],['prev',-1]])$(id).onclick=()=>load(new Date(Date.parse($('day').value)+delta*86400000).toISOString().slice(0,10));
$('day').value=new URLSearchParams(location.search).get('date')||localDay();
load($('day').value);
</script></body></html>"""
