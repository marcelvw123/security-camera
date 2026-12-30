"""Read-only TV display. Reuse preview JPEGs and the detector's last result."""
import time


class TVOverlay:
    def __init__(self):
        self.latest = (0, (), None)
        self.preview_at = None

    def update(self, timestamp, detections, shape):
        last, _, person = self.latest
        if timestamp < last:
            return
        boxes = []
        if shape is not None:
            height, width = shape[:2]
            for label, (left, top, right, bottom), _ in detections:
                if label == "person":
                    person = timestamp
                elif label not in ("car", "bus", "truck", "motorcycle"):
                    continue
                boxes.append((label, float(left / width), float(top / height),
                              float(right / width), float(bottom / height)))
        self.latest = timestamp, boxes, person

    def summary(self, worker):
        now = time.monotonic()
        with worker.condition:
            if not worker.preview_enabled:
                state = "Preview off"
            elif now - worker.last_frame_at > 10:
                state = "Signal lost"
            elif not worker.frame or self.preview_at is None:
                state = "Connecting"
            elif now - self.preview_at > 6:
                state = "Preview stalled"
            else:
                state = ""
            version = worker.frame_version
        timestamp, boxes, person = self.latest
        return dict(id=worker.source_id, label=worker.label, state=state, version=version,
                    boxes=boxes if not state and now - timestamp < 1.6 else [],
                    focus=not state and person is not None and now - person < 8,
                    recording=worker.object_recording or worker.status.startswith("Recording clip:"))


TV_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Camera monitor</title>
<style>
*{box-sizing:border-box}
body{margin:0;height:100vh;overflow:hidden;background:#090d12;color:#f3f6fa;font:500 clamp(15px,1.35vw,34px) system-ui;cursor:none;display:flex;flex-direction:column}
header,.caption{display:flex;align-items:center;gap:.8em}
header{padding:.65em 1.1em}
time{margin-left:auto;font-variant-numeric:tabular-nums}
#status{color:#aebdcc;font-size:.85em}
main{display:grid;flex:1;min-height:0;gap:7px;padding:0 8px 8px}
article{position:relative;min-width:0;min-height:0;overflow:hidden;background:#10161e;border-radius:6px}
canvas{position:absolute;width:100%;height:100%;object-fit:contain;background:#030508}
.caption{position:absolute;inset:auto 0 0;padding:1.6em .85em .65em;background:linear-gradient(transparent,#000d);text-shadow:0 1px 3px #000}
strong{white-space:nowrap;overflow:hidden;text-overflow:ellipsis;font-weight:600}
b{margin-left:auto;color:#5df1c7;font-size:.83em}
i{background:#ff5858;border-radius:50%;width:.6em;height:.6em;flex:none}
.message{position:absolute;inset:0;display:grid;place-items:center;color:#b5c3d0}
.person{box-shadow:inset 0 0 0 3px #5df1c7}
.person canvas{inset:3px;width:calc(100% - 6px);height:calc(100% - 6px)}
#empty{margin:auto;color:#adbdca}
</style></head><body>
<header><strong>Camera monitor</strong><span id="status"></span><time></time></header>
<main></main><div id="empty">Connecting to cameras…</div>
<script>
const grid=document.querySelector('main'), statusText=document.querySelector('#status');
const empty=document.querySelector('#empty'), tiles=new Map();
let focus=null;
function tile(){
  const el=document.createElement('article');
  el.innerHTML='<canvas hidden></canvas><div class="message"></div><div class="caption"><i hidden></i><strong></strong><b></b></div>';
  grid.append(el);
  return {el,canvas:el.querySelector('canvas'),message:el.querySelector('.message')};
}
function paint(t,boxes){
  const c=t.canvas, img=t.image;
  if(c.width!==img.width || c.height!==img.height){c.width=img.width;c.height=img.height}
  const ctx=c.getContext('2d');
  ctx.drawImage(img,0,0);
  ctx.lineWidth=Math.max(2,c.width/320);
  for(const [label,x,y,r,b] of boxes){
    ctx.strokeStyle=label==='person'?'#5df1c7':'#ffbf58';
    ctx.strokeRect(x*c.width,y*c.height,(r-x)*c.width,(b-y)*c.height);
  }
  c.hidden=false;t.message.textContent='';
}
async function refresh(t,s){
  t.el.querySelector('strong').textContent=s.label;
  t.el.querySelector('i').hidden=!s.recording||!!s.state;
  t.el.classList.toggle('person',s.focus);
  t.el.querySelector('b').textContent=s.focus?'Person detected':s.boxes.length?'Vehicle':'';
  if(s.state){t.canvas.hidden=true;t.message.textContent=s.state;t.image?.close();t.image=null;return}
  try{
    if(!t.image||t.version!==s.version){
      const response=await fetch('/tv/frame/'+encodeURIComponent(s.id),{cache:'no-store',signal:AbortSignal.timeout(2000)});
      if(!response.ok)throw Error();
      const image=await createImageBitmap(await response.blob());
      t.image?.close();t.image=image;t.version=s.version;
    }
    paint(t,s.boxes);
  }catch{t.canvas.hidden=true;t.message.textContent='Reconnecting…'}
}
async function render(list){
  const ids=new Set(list.map(s=>s.id));
  for(const [id,t] of tiles)if(!ids.has(id)){t.image?.close();t.el.remove();tiles.delete(id)}
  empty.hidden=!!list.length;grid.style.display=list.length?'grid':'none';
  empty.textContent='Waiting for active cameras';
  const live=list.filter(s=>!s.state).length;
  statusText.textContent=list.length?live+' of '+list.length+' previews available':'';
  const people=list.filter(s=>s.focus);
  focus=people.find(s=>s.id===focus)?.id??people[0]?.id??null;
  const n=list.length, enlarged=focus!==null&&n>1;
  const columns=enlarged?Math.ceil((n-1)/4):Math.ceil(Math.sqrt(n));
  const rows=enlarged?Math.ceil((n-1)/columns):Math.ceil(n/columns);
  grid.style.gridTemplateColumns=(enlarged?'3fr ':'')+'repeat('+columns+',1fr)';
  grid.style.gridTemplateRows='repeat('+rows+',1fr)';
  await Promise.all(list.map(s=>{
    if(!tiles.has(s.id))tiles.set(s.id,tile());
    const t=tiles.get(s.id);
    t.el.style.gridArea=enlarged&&s.id===focus?'1 / 1 / -1 / 2':'auto';
    return refresh(t,s);
  }));
}
async function poll(){
  try{
    const res=await fetch('/api/tv',{cache:'no-store',signal:AbortSignal.timeout(2500)});
    if(!res.ok)throw Error();
    await render(await res.json());
  }catch{
    await render([]);empty.textContent='Reconnecting to camera server…';
  }
  setTimeout(poll,300);
}
function clock(){document.querySelector('time').textContent=new Date().toLocaleTimeString('en-GB')}
async function keepAwake(){
  if(!document.hidden)try{await navigator.wakeLock?.request('screen')}catch{}
}
document.addEventListener('visibilitychange',keepAwake);
keepAwake();clock();setInterval(clock,1000);poll();
</script></body></html>"""
