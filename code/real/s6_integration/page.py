"""The page (:8070): HTML, the HTTP handler and the server entry point. State and control come from conductor.py.

    cd ~/humanoid-hack-tokyo-3-sorting/code/real/s6_integration && bash server.sh restart   (log: logs/g1replay/serve.log)
"""
from conductor import *  # noqa: F401,F403
from scene3d import Scene3D

def pick_chain():
    """The pick chain for the page: from the running plan job, else from the shown attempt folder."""
    names = [n for _, n, _ in STAGES]
    d0 = current()
    live_folder = (JOB.state in ("loading", "planning") and d0 is not None and SEL["name"] is None
                   and time.mktime(time.strptime(d0.name[:15], "%Y%m%d-%H%M%S")) >= JOB.t0 - 1)
    if live_folder:  # ik_pick writes its own stage events : show those
        pass
    elif JOB.t0 == 0 and SEL["name"] is None:  # nothing started from this page yet: idle
        return [{"name": n, "state": "todo", "note": "", "reason": ""} for n in names], ""
    elif JOB.active() or (JOB.state == "failed" and time.time() - JOB.t_state < 60 and JOB.state):
        el = round(time.time() - JOB.t0, 0)
        st = JOB.state
        out = [{"name": "Camera", "state": "now" if st == "frame" else "fail" if st == "failed" and JOB.frame is None else "done",
                "note": "", "reason": JOB.reason if st == "failed" and JOB.frame is None else ""}]
        for n in names[1:5]:
            if st == "loading":
                out.append({"name": n, "state": "now", "note": "", "reason": ""})
            elif st == "planning":
                out.append({"name": n, "state": "now", "note": "", "reason": ""})
            elif st == "failed" and JOB.frame is not None:
                out.append({"name": n, "state": "fail" if n == "SAM3" else "todo", "note": "", "reason": JOB.reason if n == "SAM3" else ""})
            else:
                out.append({"name": n, "state": "todo", "note": "", "reason": ""})
        out += [{"name": n, "state": "todo", "note": "", "reason": ""} for n in names[5:]]
        for x in out:   # --grasps shape: candidates from the mask and points, GraspGenX not run
            if x["name"] == "GraspGenX":
                x["name"] = "Shape"
        return out, f"Planning {ITEM_EN.get(JOB.item, JOB.item)} ({int(el)} s)" if JOB.active() else ""
    d = d0
    if d is None or (SEL["name"] is None and not live_folder and time.mktime(time.strptime(d.name[:15], "%Y%m%d-%H%M%S")) < JOB.t0 - 1):
        return [{"name": n, "state": "todo", "note": "", "reason": ""} for n in names], ""
    m = read_meta(d)
    c = m.get("counts", {})
    notes = {"sam3": f"{c['masks']} masks" if "masks" in c else "",
             "graspgenx": f"{c['grasps_raw']} grasps" if "grasps_raw" in c else "",
             "ik": f"{c['ik_ok']}/{c.get('ik_checked', c.get('grasps_raw', '?'))} ok" if "ik_ok" in c else "",
             "plan": f"#{c['chosen']}" if "chosen" in c else ""}
    out = []
    for s_ in stage_table(m):
        out.append({"name": s_["name"], "state": s_["state"], "note": "" if s_["state"] == "now" else " ".join(x for x in (notes.get(s_["key"], ""), f"{s_['s']} s" if s_["s"] else "") if x),
                    "reason": m.get("reason", "") if s_["state"] == "fail" else ""})
    gev = [e for e in m.get("events", []) if e.get("stage") == "graspgenx"]
    gm = gev[-1].get("mode") if gev else ("direct" if m.get("counts", {}).get("gen_direct") else None)
    if gm in ("direct", "shape"):
        for x in out:   # GraspGenX not run: chips press-in (direct) or --grasps shape (mask + points)
            if x["name"] == "GraspGenX":
                x["name"] = gm.capitalize()
    for x in out:   # the "plan" event only means the path check started
        if x["name"] == "Plan" and x["state"] == "done" and m.get("status") != "ok":
            x["state"] = "fail" if m.get("status") == "fail" else "now"
            x["reason"] = m.get("reason", "") if x["state"] == "fail" else ""
    run = m.get("status") == "running" and time.time() - (d / "meta.json").stat().st_mtime < 120
    if live_folder:
        return out, f"Planning {ITEM_EN.get(JOB.item, JOB.item)}: {m.get('stage', '')} ({int(time.time() - JOB.t0)} s)"
    return out, (f"Pipeline running: {m.get('stage')}" if run else "")


# ---------------------------------------------------------------- page
PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>G1 pick</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#1d1f23;color:#ddd;font:15px -apple-system,Helvetica,sans-serif;height:100vh;display:flex;flex-direction:column}
.bar{display:flex;align-items:center;gap:8px;padding:7px 10px;background:#2a2d33;flex-wrap:wrap}
button,select,input{font-size:15px;padding:6px 11px;border-radius:5px;border:1px solid #555;background:#3a3f48;color:#eee}
button{cursor:pointer}button.go{background:#c55a2a;border-color:#c55a2a;color:#fff;font-weight:600}
button.plan{background:#2a6fc5;border-color:#2a6fc5;color:#fff;font-weight:600}
button:disabled{opacity:.4;cursor:default}
.sep{width:1px;height:28px;background:#555;margin:0 6px}
.chainrow{display:flex;align-items:flex-start;gap:4px;padding:6px 10px;background:#25282d;flex-wrap:wrap}
.chainrow .lab{font-size:15px;color:#aaa;width:90px;padding-top:9px}
.step{display:flex;flex-direction:column;align-items:center;min-width:92px}
.chip{font-size:21px;padding:6px 12px;border-radius:8px;background:#30333a;color:#777;white-space:nowrap}
.chip.done{background:#1f4527;color:#9f9}.chip.now{background:#5a4a12;color:#fe6}.chip.fail{background:#5a1f1f;color:#faa;font-weight:600}
.note{font-size:13px;color:#bbb;margin-top:2px;text-align:center;max-width:230px}
.reason{font-size:13px;color:#f99;margin-top:2px;max-width:340px;text-align:center}
.arrow{font-size:22px;color:#666;padding:7px 2px 0}
.spin{display:inline-block;animation:sp 1s linear infinite}@keyframes sp{to{transform:rotate(360deg)}}
#now{padding:6px 12px;font-size:17px;background:#2a2d33}
#main{flex:1;display:grid;grid-template-columns:1fr 1fr;gap:6px;padding:6px;min-height:0}
#head{width:100%;height:100%;object-fit:contain;background:#000;border-radius:4px}
#v3{width:100%;height:100%;border:0;border-radius:4px;background:#fff}
.ok{color:#7e7}.fail{color:#f77}.nowc{color:#fd5}.dim{color:#999}
#confirm{display:none;background:#5a4a12;padding:6px 10px;border-radius:6px}
details{padding:4px 10px 8px;background:#2a2d33}summary{cursor:pointer;color:#aaa}
table{border-collapse:collapse;width:100%}td{padding:2px 6px;border-bottom:1px solid #333;white-space:nowrap}
#htab tr{cursor:pointer}#htab tr:hover{background:#333}#htab tr.sel{background:#3a4250}a{color:#8cf}
</style></head><body>
<div id="taskbar" style="padding:6px 12px;background:#2a2f38;display:flex;align-items:center;gap:14px;flex-wrap:wrap">
  <span id="simreal" style="display:inline-flex;border:1px solid #888;border-radius:6px;overflow:hidden;font-weight:700">
   <button id="msim" onclick="setmode(1)" style="border:0;border-radius:0">Sim</button><button id="mreal" onclick="setmode(0)" style="border:0;border-radius:0">Real</button></span>
  <span id="task" style="font-size:24px;font-weight:700"></span>
  <span id="simimg">Image <select id="frame" onchange="call('/api/conduct?pick='+encodeURIComponent(this.value))" title="Sim: the recorded head frame the task plans from"></select></span>
  <button class="plan" id="bstart" onclick="start()">Start task</button>
  <label style="cursor:pointer"><input type="checkbox" id="auto" onchange="call('/api/conduct?auto='+(this.checked?1:0))"> auto-start on new task</label>
  <span id="tchain"></span>
  <span id="boxes" style="font-size:13px"></span>
</div>
<div class="bar" id="ctls">
 <span class="ctl">
  <span id="bexec" style="display:none;font-weight:600"></span>
  <span id="bverd" style="display:none"><button onclick="call('/api/exec?do=held')">Held</button> <button onclick="call('/api/exec?do=empty')">Empty</button></span>
  <span id="bcount" class="dim"></span>
  <a id="hcl" href="/hand_check.png" target="_blank" style="display:none"><img id="hc" style="height:90px;vertical-align:middle;border:2px solid #888" title="gripper check (click: full size)"></a></span>
 <span class="sep ctl"></span>
 <span class="ctl"><button class="go" id="binit" onclick="initf('start')">Init pose</button>
  <span id="confirm"><span id="cinfo" class="dim" style="font-size:12px"></span> <button class="go" onclick="if(confirm('Move both arms to the init pose and hold (about 10 s), along the orange line in 3D. OK?'))initf('confirm')">Move</button></span>
  <button id="brel" onclick="initf('release')">Release</button>
  <button id="bgrip" onclick="if(confirm('Check gripper: the left gripper opens, then closes (about 8 s). Keep hands away from the fingers. OK?'))call('/api/exec?do=grip')">Check gripper</button>
  <span id="grip" style="font-size:13px"></span></span>
 <span id="atinit" title="both arms vs init.json (max joint error)"></span>
 <span style="flex:1"></span><span id="msg" class="nowc"></span><span id="low" class="dim"></span>
</div>
<details id="test" style="padding:2px 12px"><summary class="dim">Test (manual plan, no task)</summary>
 <span class="ctl">Item <select id="item"></select>
  Basket <select id="boxmode" onchange="document.getElementById('box').style.display=this.value==='manual'?'':'none'"><option value="auto">from camera (SAM3)</option><option value="manual">manual (cardboard box etc.)</option></select>
  <input id="box" size="24" style="display:none" title="cx,cy,lx,ly,rim,floor (pelvis frame, m)">
  <button class="plan" id="bplan" onclick="plan()">Plan</button>
  <span id="planinfo" class="dim" style="font-size:12px"></span></span>
</details>

<div class="chainrow"><span class="lab"><span id="pname" class="dim"></span></span><div id="pchain" style="display:flex;flex-wrap:wrap;gap:2px"></div></div>
<div id="warn" style="display:none;padding:6px 12px;background:#6a2a10;color:#fc8;font-size:18px;font-weight:600"></div>
<div id="now"></div>
<div id="main"><img id="head" src=""><iframe id="v3"></iframe></div>
<details><summary>History <span id="follow" class="dim"></span> · <a id="v3link" target="_blank">open 3D in a new tab</a></summary><table id="htab"></table></details>
<script>
const V3=location.protocol+'//'+location.hostname+':__V3PORT__/';
document.getElementById('v3').src=V3; document.getElementById('v3link').href=V3;
let ver='', inited=false;
function esc(s){return String(s??'').replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]))}
async function call(u){const r=await (await fetch(u)).json();document.getElementById('msg').textContent=r.result;setTimeout(()=>document.getElementById('msg').textContent='',4000);tick();}
function fr(){return window._sim?document.getElementById('frame').value:'';}
function plan(){const m=document.getElementById('boxmode').value;call('/api/plan?item='+encodeURIComponent(document.getElementById('item').value)+'&box='+encodeURIComponent(m==='auto'?'auto':document.getElementById('box').value)+'&frame='+encodeURIComponent(fr()));}
function start(){
 if(!window._sim && !confirm('Real: Start task moves the robot. The arms go to the init pose, then from a new head frame the waist may turn to reach and the left arm grasps, lifts, checks the gripper, THE WAIST TURNS to the box (up to 45 deg before the grasp to reach), the gripper opens over the box, the waist turns back, and the arm returns to init and holds there. Stand clear of the arms and the waist. OK?')) return;
 call('/api/conduct?do=start&frame='+encodeURIComponent(fr()));}
function initf(a){ if(a==='release' && window._exec && ['path','moving','waiting','holding','releasing','checking','turning','opening','ret_init','ret_path'].includes(window._exec)) return call('/api/exec?do=release'); call('/api/init?do='+a);}
function setmode(sim){call('/api/mode?sim='+sim);}
async function sel(n){await fetch('/api/select?a='+encodeURIComponent(n));tick();}
function chain(id,steps){
 const mk={done:'✅',now:'<span class="spin">⏳</span>',fail:'❌',todo:''};
 document.getElementById(id).innerHTML=steps.map((s,i)=>(i?'<span class="arrow">→</span>':'')+'<div class="step"><span class="chip '+s.state+'">'+(mk[s.state]?mk[s.state]+' ':'')+esc(s.name)+'</span>'+(s.note?'<span class="note">'+esc(s.note)+'</span>':'')+(s.reason?'<span class="reason">'+esc(s.reason)+'</span>':'')+'</div>').join('');
}
async function tick(){
 try{
 const r=await (await fetch('/api/state')).json(); const m=r.meta||{}, C=r.ctl||{};
 {const K=C.task||{}, e=document.getElementById('task'), ST=['init','plan','pick','check','carry','place','return'];
  const col={waiting:'#ccc',running:'#fc6',done:'#4c4',failed:'#f55'}[K.state]||'#ccc';
  if(!K.id){e.innerHTML='<span class="dim" style="font-size:15px;font-weight:400">no task yet (POST /task)</span>';}
  else{e.innerHTML='#'+K.id+' '+esc(K.item)+' → '+(K.box!=null?'box '+esc(K.box):'?')+' <span style="color:'+col+'">'+esc(K.state)+'</span>'+
   ' <span style="font-size:13px;font-weight:400">'+(K.box_xyz?'['+K.box_xyz.map(v=>v.toFixed(2)).join(', ')+'] m':'<span class="fail">no box point</span>')+' · '+esc(K.source||'?')+' · '+Math.round(K.age)+' s ago'+(K.elapsed!=null?' · run '+Math.round(K.elapsed)+' s':'')+(K.error?' · <span class="fail">'+esc(K.error)+'</span>':'')+(K.note?' · '+esc(K.note):'')+'</span>';
   const s=document.getElementById('item'); if(s.options.length && window._taskId!==K.id){window._taskId=K.id; s.value=K.item;}}
  const i=ST.indexOf(K.stage);
  document.getElementById('tchain').innerHTML=K.id?ST.map((n,j)=>{const c=K.state==='done'||(i>j&&K.state!=='waiting')?'✅':(i===j?(K.state==='failed'?'❌':(K.state==='running'?'<span class="spin">⏳</span>':'·')):'·');return '<span style="margin-right:6px;opacity:'+(c==='·'?0.45:1)+'">'+c+' '+n+'</span>';}).join(''):'';
  document.getElementById('bstart').disabled=!K.id||K.state==='running'||K.state==='done';
  const au=document.getElementById('auto'); if(document.activeElement!==au) au.checked=!!C.auto;
  const B=C.boxes||{}; document.getElementById('boxes').innerHTML='boxes: '+(Object.keys(B).length?Object.keys(B).map(k=>'<b>'+k+'</b> ['+B[k].xyz.map(v=>v.toFixed(2)).join(',')+'] '+Math.round(B[k].age)+'s').join(' · '):'<span class="dim">none (POST /boxes)</span>');}
 if(!inited){inited=true;
  document.getElementById('item').innerHTML=C.items.map(x=>'<option value="'+esc(x[0])+'">'+esc(x[1])+'</option>').join('');
  document.getElementById('box').value=C.box_default;
  document.getElementById('frame').innerHTML=(C.frames||[]).map(x=>'<option value="'+esc(x)+'">'+esc(x)+'</option>').join('');
  if(C.frame_pick) document.getElementById('frame').value=C.frame_pick;
}
 {document.getElementById('cinfo').title='';const v=!C.shown?'live':C.head_v;
  if(v!==ver){ver=v;if(v!=='live')document.getElementById('head').src='/head.jpg?v='+encodeURIComponent(v);}
  if(v==='live')document.getElementById('head').src='/live.jpg?'+Date.now();}
 chain('pchain',C.pick_chain||[]);
 {const w=document.getElementById('warn'); w.textContent=C.warn||''; w.style.display=C.warn?'':'none';}
 document.getElementById('pname').textContent=C.shown?(m.target_name||''):'';
 document.getElementById('now').innerHTML=(C.others||[]).map(o=>'<span class="fail">⚠ '+esc(o.split(' ').slice(1).join(' ').slice(0,70))+'</span>').join(' ');
 document.getElementById('now').style.display=(C.others||[]).length?'':'none';
 const busyJob=['frame','loading','planning'].includes(C.job), ist=C.init;
 const exa=['path','moving','holding','releasing','checking','turning','opening','ret_init','ret_path'].includes(C.exec);   // waiting at init: Plan stays on
 document.getElementById('bplan').disabled=busyJob||exa;
 document.getElementById('binit').disabled=['making','confirm','moving','holding','releasing','returning'].includes(ist)||exa||C.exec==='waiting';
 document.getElementById('confirm').style.display=ist==='confirm'?'inline':'none';
 const I=C.init_info||{}; document.getElementById('cinfo').textContent=I.points? I.points+' pts · '+I.max_step_rad+' rad':'';
 window._exec=C.exec; const ex=C.exec;
 window._sim=!!C.sim;
 {const on='background:#4a8af4;color:#fff', off='background:#333;color:#aaa', rl='background:#c55a2a;color:#fff';
  document.getElementById('msim').style.cssText='border:0;border-radius:0;'+(C.sim?on:off);
  document.getElementById('mreal').style.cssText='border:0;border-radius:0;'+(C.sim?off:rl);
  document.getElementById('simimg').style.display=C.sim?'':'none';}
 document.body.style.boxShadow=C.sim?'':'inset 0 0 0 4px #c55a2a';

 {const G=C.grip||{}, g=document.getElementById('grip'); g.innerHTML=G.state==='running'?'<span class="spin">⏳</span> '+esc(G.result):(G.state!=='idle'&&G.age<600)?'<span class="'+(G.state==='ok'?'ok':'fail')+'">'+esc(G.result)+'</span>':'';
  document.getElementById('bgrip').disabled=G.state==='running'||exa||['making','confirm','moving','holding','releasing','returning'].includes(ist)||C.exec==='waiting';}
 document.getElementById('bverd').style.display=ex==='checking'?'':'none';
 {const Y=C.cycle||{}, hv=Y.check_v||0, hc=document.getElementById('hc'); document.getElementById('hcl').style.display=hv?'':'none';
  if(hv && hc.dataset.v!=String(hv)){hc.dataset.v=String(hv); hc.src='/hand_check.png?v='+hv;}
  hc.style.borderColor=/held/.test(Y.verdict||'')?'#2a2':/empty/.test(Y.verdict||'')?'#c33':'#888';}
 {const Y=C.cycle||{}; document.getElementById('bcount').textContent=(Y.placed||Y.empty)?('placed '+Y.placed+' · empty '+Y.empty+(Y.verdict?' · last: '+Y.verdict:'')):'';}
 const be=document.getElementById('bexec'); be.style.display=(ex!=='idle')?'':'none';
 be.innerHTML= ex==='checking'?'<span class="spin">⏳</span> checking grasp': ex==='turning'?'<span class="spin">⏳</span> turning waist': ex==='opening'?'<span class="spin">⏳</span> opening': ex==='ret_init'?'<span class="spin">⏳</span> returning to init': ex==='ret_path'?'<span class="spin">⏳</span> returning': ex==='path'?'<span class="spin">⏳</span> '+esc(C.exec_reason||'making path'):ex==='waiting'?(C.exec_hold?'at init: holding, waiting for the next task'+(C.sim?' (Sim; <b>Release</b> ends the run)':' (<b>Release</b> returns, then weight 0)'):C.job==='frame'||C.job==='loading'||C.job==='planning'?'<span class="spin">⏳</span> at init: planning':'at init: planning again soon (<b>Release</b> to stop)'+(C.exec_reason?' <span class="fail" title="'+esc(C.exec_reason)+'">❌ '+esc(C.exec_reason.slice(0,70))+'</span>':'')): ex==='moving'?'<span class="spin">⏳</span> moving': ex==='holding'?'<span class="ok">holding object</span>': ex==='releasing'?'releasing': ex==='failed'?'<span class="fail" title="'+esc(C.exec_reason)+'">❌ '+esc((C.exec_reason||'').slice(0,60))+'</span>':'';
 document.getElementById('brel').textContent= ist==='confirm'?'Cancel': (ist==='moving'||ist==='returning'||['moving','path','checking','turning','opening','ret_init','ret_path','releasing'].includes(ex))?'Stop':'Release';
 document.getElementById('brel').style.background= (['moving','holding','returning'].includes(ist)||['moving','waiting','holding','checking','turning','opening','ret_init','ret_path','path'].includes(ex))?'#c33':'';
 document.getElementById('binit').innerHTML= ist==='making'?'<span class="spin">⏳</span> Init pose': ist==='moving'?'<span class="spin">⏳</span> Moving': ist==='holding'?'Holding': ist==='returning'?'<span class="spin">⏳</span> Returning':'Init pose';
 document.getElementById('bplan').innerHTML= busyJob?'<span class="spin">⏳</span>':'Plan';
 {const a=C.at_init, e=document.getElementById('atinit');
  e.innerHTML= a==null ? '' : a<=0.05 ? '<span class="ok" style="font-size:18px">✅ at init</span>' : '<span class="dim">not at init ('+a.toFixed(2)+' rad)</span>';}
 const L=r.low||{};
 document.getElementById('low').innerHTML= L.age==null ? ' <span class="fail">no lowstate</span>' : (L.age<2?' robot connected':' <span class="fail">lowstate '+L.age+' s old</span>')+' · left hand '+(L.hand==null?'-':L.hand.toFixed(1)+' rad');
 document.getElementById('follow').textContent= r.follow ? '(latest)' : '(past run)';
 document.getElementById('htab').innerHTML=(r.follow?'':'<tr onclick="sel(\'latest\')"><td colspan=5><a>back to latest</a></td></tr>')+r.list.map(a=>'<tr class="'+(a.name===r.current?'sel':'')+'" onclick="sel(\''+a.name+'\')"><td>'+esc(a.name)+'</td><td>'+esc(a.target)+'</td><td class="'+(a.status==='ok'?'ok':a.status==='fail'?'fail':'nowc')+'">'+esc(a.status)+' '+esc(a.fail_stage||'')+'</td><td>'+esc((a.reason||'').slice(0,80))+'</td><td><a href="/files/'+a.name+'/" onclick="event.stopPropagation()">folder</a>'+(a.video?' <a href="/files/'+a.name+'/attempt.mp4" onclick="event.stopPropagation()">video</a>':'')+(a.sim_video||[]).map(v=>' <a href="/files/'+a.name+'/'+encodeURIComponent(v)+'" target="_blank" onclick="event.stopPropagation()">sim video</a>').join('')+'</td></tr>').join('');
 }catch(e){console.log(e)}
}
setInterval(tick,500);tick();
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _same_origin(self):
        """Control calls must come from a page served here (Origin/Referer host = this server)."""
        host = self.headers.get("Host", "")
        ref = self.headers.get("Origin") or self.headers.get("Referer") or ""
        return urlparse(ref).netloc == host

    def do_POST(self):
        """The conductor's API for teammates (TASK_API.md): POST /task, POST /boxes; POST /api/task = manual / test input."""
        u = urlparse(self.path)
        fn = {"/task": CONDUCT.post_task, "/boxes": post_boxes, "/api/task": set_task}.get(u.path)
        if fn is None:
            return self._send(404, b'{"error": "POST /task or /boxes"}', "application/json")
        try:
            code, out = fn(self.rfile.read(int(self.headers.get("Content-Length", 0) or 0)))
        except Exception as e:
            code, out = 500, {"error": repr(e)[:200]}
        print(time.strftime("%H:%M:%S"), "POST", u.path, code, json.dumps(out, ensure_ascii=False)[:200], "from", self.client_address[0], flush=True)
        return self._send(code, json.dumps(out, ensure_ascii=False).encode(), "application/json")

    def do_GET(self):
        u = urlparse(self.path)
        qs = parse_qs(u.query)
        try:
            if u.path == "/":
                return self._send(200, PAGE.replace("__V3PORT__", str(ARGS.v3_port)).encode(), "text/html; charset=utf-8")
            if u.path == "/api/state":
                return self._send(200, json.dumps(state(), default=str).encode(), "application/json")
            if u.path in ("/api/init", "/api/plan", "/api/exec", "/api/mode", "/api/conduct"):
                if not self._same_origin():  # only from a page served here
                    return self._send(403, json.dumps({"result": "use the page on this server"}).encode(), "application/json")
                if u.path == "/api/mode":   # the Sim | Real switch
                    sim = qs.get("sim", ["1"])[0] != "0"
                    if sim != MODE["sim"] and (EXEC.active() or JOB.active() or CONDUCT.controls()):
                        r = "Refused: a run is up (Release first)"
                    else:
                        MODE["sim"] = sim
                        r = "Mode: " + ("Sim" if sim else "Real (Start task moves the robot)")
                elif u.path == "/api/conduct":   # the page's Start task button and the auto-start setting
                    if "pick" in qs:   # the Image chosen for Sim
                        LAST_FRAME["name"] = Path(qs["pick"][0]).name or None
                        r = "Image: " + str(LAST_FRAME["name"])
                    elif "auto" in qs:
                        AUTO["on"] = qs["auto"][0] == "1"
                        r = "Auto-start on new task: " + ("ON" if AUTO["on"] else "OFF")
                    else:
                        r = CONDUCT.start(frame=qs.get("frame", [""])[0].strip() or None)
                elif u.path == "/api/exec":
                    act = qs.get("do", [""])[0]
                    r = EXEC.release() if act == "release" else EXEC.verdict_override(act) if act in ("held", "empty") else GRIP.start() if act == "grip" else "?"
                elif u.path == "/api/plan":
                    box = qs.get("box", [""])[0].strip()
                    item, box = qs.get("item", [""])[0], (None if box in ("", "auto") else box)
                    fr = qs.get("frame", [""])[0].strip()
                    real = not MODE["sim"] and not fr   # Test > Plan: Real = the robot cycle (plans again by itself), Sim = plan only
                    if real and not EXEC.active():
                        CONDUCT.owns = False   # no task
                    if MODE["sim"] and not fr:
                        r = "Refused: Sim plans from a recorded frame (Image)"
                    else:
                        r = EXEC.plan(item, box) if real else JOB.start(item, box, frame=fr or None)
                else:
                    act = qs.get("do", [""])[0]
                    r = INIT.start() if act == "start" else INIT.confirm() if act == "confirm" else INIT.release() if act == "release" else "?"
                print(time.strftime("%H:%M:%S"), u.path, dict((k, v[0]) for k, v in qs.items() if k != "t"), "->", r, "from", self.client_address[0], flush=True)
                return self._send(200, json.dumps({"result": r}).encode(), "application/json")
            if u.path == "/api/select":
                a = qs.get("a", ["latest"])[0]
                SEL["name"] = None if a == "latest" else Path(a).name
                return self._send(200, b"{}", "application/json")
            if u.path == "/live.jpg":
                LIVECAM["asked"] = time.time()
                for _ in range(20):   # first request after idle: wait for a fresh frame
                    if LIVECAM["jpg"] is not None and time.time() - LIVECAM["t"] < 5:
                        break
                    time.sleep(0.1)
                if LIVECAM["jpg"] is None or time.time() - LIVECAM["t"] > 5:
                    return self._send(503, b"no camera", "text/plain")
                return self._send(200, LIVECAM["jpg"], "image/jpeg")
            if u.path == "/head.jpg":
                return self._send(200, head_jpg(), "image/jpeg")
            if u.path in ("/task", "/api/task"):
                return self._send(200, json.dumps(CONDUCT.view(), ensure_ascii=False).encode(), "application/json")
            if u.path == "/boxes":
                return self._send(200, json.dumps(boxes_view(), ensure_ascii=False).encode(), "application/json")
            if u.path == "/sim_video.mp4":   # the MuJoCo video exec_pick --sim printed at the end
                if not EXEC.video or not Path(EXEC.video).exists():
                    return self._send(404, b"no sim video", "text/plain")
                return self._send(200, Path(EXEC.video).read_bytes(), "video/mp4")
            if u.path == "/hand_check.png":   # exec_pick's gripper check picture of the last sent plan (hand_check.py)
                f = hand_check_file()
                if f is None:
                    return self._send(404, b"no check yet", "text/plain")
                return self._send(200, f.read_bytes(), "image/png")
            if u.path == "/render":
                d = ROOT / Path(qs.get("a", [""])[0]).name
                if d.is_dir():
                    subprocess.Popen([sys.executable, str(Path(__file__).resolve().parent / "render_attempt.py"), str(d)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                     env={**os.environ, "MUJOCO_GL": "egl"})
                return self._send(200, b"{}", "application/json")
            if u.path.startswith("/files/"):
                rel = Path(unquote(u.path[len("/files/"):]))
                p = (ROOT / rel).resolve()
                if ROOT.resolve() not in p.parents and p != ROOT.resolve():
                    return self._send(403, b"no", "text/plain")
                if p.is_dir():
                    items = "".join(f'<li><a href="{f.name}">{f.name}</a> {f.stat().st_size // 1024} kB</li>' for f in sorted(p.iterdir()) if not f.name.startswith("."))
                    return self._send(200, f"<html><body><h3>{rel}</h3><ul>{items}</ul></body></html>".encode(), "text/html; charset=utf-8")
                if p.is_file():
                    ct = {".mp4": "video/mp4", ".png": "image/png", ".gif": "image/gif", ".json": "application/json"}.get(p.suffix, "application/octet-stream")
                    return self._send(200, p.read_bytes(), ct)
            self._send(404, b"not found", "text/plain")
        except BrokenPipeError:
            pass
        except Exception:
            traceback.print_exc()
            self._send(500, traceback.format_exc().encode(), "text/plain")


_HEAD = {"sig": None, "jpg": b""}


def show_result():
    """Head image: the plan's picture while planning / executing and for 60 s after; otherwise the live camera."""
    if SEL["name"] is not None or JOB.active() or EXEC.active():
        return True
    return JOB.state in ("done", "failed") and time.time() - JOB.t_state < 60


def job_folder():
    """The attempt folder of the plan started from this page (ik_pick opens it at the start and fills it stage by stage)."""
    d = current()
    if d is None or SEL["name"] is not None or JOB.t0 == 0:
        return None
    return d if time.mktime(time.strptime(d.name[:15], "%Y%m%d-%H%M%S")) >= JOB.t0 - 1 else None


def hand_check_file():
    d = EXEC.sent_attempt
    f = Path(d) / "hand_check.png" if d else None
    return f if f is not None and f.exists() else None


def head_version():
    jf = job_folder()
    if JOB.active() and (jf is None or not (jf / "obs.npz").exists()):
        return "job" + str(JOB.frame)
    d = current()
    return "" if d is None else d.name + str(signature(d))


def head_jpg():
    jf = job_folder()
    if JOB.active() and JOB.frame is not None and JOB.frame.exists() and (jf is None or not (jf / "obs.npz").exists()):
        key = ("job", str(JOB.frame))
        if _HEAD["sig"] != key:
            img = cv2.cvtColor(np.load(JOB.frame)["rgb"], cv2.COLOR_RGB2BGR)
            cv2.putText(img, "planning...", (10, 30), 0, 0.9, (0, 220, 255), 2)
            _HEAD.update(sig=key, jpg=cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes())
        return _HEAD["jpg"]
    d = current()
    if d is None:
        return cv2.imencode(".jpg", np.zeros((480, 640, 3), np.uint8))[1].tobytes()
    sig = (d.name, signature(d))
    if sig != _HEAD["sig"]:
        dd = safe_load(d)
        if "obs" in dd:
            img = RA.head_panel(dd, RA.classes(dd) if "grasps" in dd else np.zeros(0, object))
        else:
            img = np.zeros((480, 640, 3), np.uint8)
            cv2.putText(img, "waiting for the camera frame", (150, 240), 0, 0.8, (200, 200, 200), 2)
        hhmmss = f"{d.name[9:11]}:{d.name[11:13]}:{d.name[13:15]}"
        cv2.putText(img, "frame " + hhmmss, (img.shape[1] - 200, 28), 0, 0.75, (0, 0, 0), 4)
        cv2.putText(img, "frame " + hhmmss, (img.shape[1] - 200, 28), 0, 0.75, (255, 255, 255), 2)
        _HEAD.update(sig=sig, jpg=cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes())
    return _HEAD["jpg"]


def state():
    d = current()
    lst = []
    for p in reversed(attempts()):
        m = read_meta(p)
        lst.append({"name": p.name, "target": m.get("target_name"), "status": m.get("status"), "stage": m.get("stage"),
                    "fail_stage": m.get("fail_stage"), "reason": m.get("reason"), "video": (p / "attempt.mp4").exists(),
                    "sim_video": [f.name for f in sorted(p.glob("sim_*.mp4"))]})
    low = {"age": None if LOW["q"] is None else round(time.time() - LOW["t"], 1), "hand": LOW["hand"],
           "waist": None if LOW["q"] is None else np.round(LOW["q"][12:15], 3).tolist()}
    others = busy_others(INIT, fresh=False)
    at_init = None
    if LOW["q"] is not None and time.time() - LOW["t"] < 2:
        try:
            qi = np.array(json.loads(INIT_POSE.read_text())["q"])
            at_init = float(np.abs(LOW["q"][15:29] - qi[15:29]).max())  # both arms, rad
        except Exception:
            pass
    pc, pnow = pick_chain()
    now = [x for x in (pnow, ({"making": "Init: making the path", "confirm": "Init: waiting for confirm (orange line in 3D)",
                                "moving": f"Init: moving leg {INIT.progress()}", "holding": "Init: holding (Release to let go)",
                                "releasing": "Releasing", "returning": "Init: returning the same way"}.get(INIT.state, ""))) if x]
    now += ["Other sender: " + o.split(" ", 1)[-1][:70] for o in others]
    ctl = {"init": INIT.state, "init_info": INIT.info, "init_log": INIT.log[-4:], "job": JOB.state, "job_reason": JOB.reason,
           "pick_chain": pc, "init_chain": INIT.chain(), "now": now or ["idle"], "items": [[x, ITEM_EN[x]] for x in ITEMS], "box_default": BOX_DEFAULT,
           "others": others, "at_init": at_init, "sim": MODE["sim"], "exec_hold": CONDUCT.owns and not CONDUCT.controls(), "frame_pick": LAST_FRAME["name"] or newest_frame(),
           "sim_video": (EXEC.video if EXEC.video and Path(EXEC.video).exists() else None), "exec": EXEC.state, "exec_ready": EXEC.ready(),
           "frames": [f.stem for f in sorted((DATA / "frames").glob("*.npz"), key=lambda f: f.stat().st_mtime, reverse=True)[:30]],
           "task": CONDUCT.view(), "boxes": boxes_view()["boxes"], "auto": AUTO["on"],
           "grip": {"state": GRIP.state, "result": GRIP.result, "age": time.time() - GRIP.t},
           "cycle": {"placed": EXEC.placed, "empty": EXEC.empty, "verdict": EXEC.verdict,
                     "check_v": (lambda f: f.stat().st_mtime if f else 0)(hand_check_file())},
           "exec_reason": EXEC.reason, "head_v": head_version(), "shown": show_result(), "warn": "⚠ no basket found: planned without walls (will not move)" if JOB.basket_none and JOB.state == "done" else ""}
    if d is None:
        return {"low": low, "ctl": ctl, "list": lst, "meta": {}, "stages": [], "version": "", "current": None, "follow": SEL["name"] is None}
    m = read_meta(d)
    age = int(time.time() - (d / "meta.json").stat().st_mtime)
    return {"low": low, "ctl": ctl, "list": lst, "meta": m, "stages": stage_table(m), "current": d.name, "follow": SEL["name"] is None,
            "version": d.name + str(signature(d)), "age": age, "stale": m.get("status") == "running" and age > 120}


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8070)
    ap.add_argument("--v3-port", type=int, default=8071)
    ap.add_argument("--iface", default="enP2p1s0")
    ARGS = ap.parse_args()
    start_lowstate(ARGS.iface)
    load_state()
    start_livecam()
    Scene3D(ARGS.v3_port)
    srv = ThreadingHTTPServer(("0.0.0.0", ARGS.port), H)
    print(f"g1replay viewer on :{ARGS.port} (3D on :{ARGS.v3_port}), watching {ROOT}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
