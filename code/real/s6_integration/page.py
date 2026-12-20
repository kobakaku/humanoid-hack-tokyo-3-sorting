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
PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>G1 pick</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f3f4f6;color:#1f2328;font:15px -apple-system,"Helvetica Neue",Helvetica,sans-serif}
body.real{box-shadow:inset 0 0 0 5px #e8710a}
.wrap{display:flex;flex-direction:column;gap:12px;padding:12px 14px;min-height:100vh}
.card{background:#fff;border:1px solid #e1e4e8;border-radius:12px;padding:12px 16px}
button,select{font:inherit;padding:7px 14px;border-radius:8px;border:1px solid #d0d7de;background:#fff;color:#1f2328}
button{cursor:pointer}button:disabled{opacity:.45;cursor:default}
button.primary{background:#2563eb;border-color:#2563eb;color:#fff;font-weight:600}
button.halt{background:#dc2626;border-color:#dc2626;color:#fff;font-weight:700;font-size:18px;padding:10px 26px;margin-left:auto}
button.back{border:1.5px solid #8a919a;color:#57606a;font-weight:600}
.dim{color:#6e7781}.ok{color:#1a7f37}.fail{color:#c62828}
.row{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.seg{display:inline-flex;border:1px solid #d0d7de;border-radius:9px;overflow:hidden}
.seg button{border:0;border-radius:0;padding:7px 16px;font-weight:600;background:#fff;color:#57606a}
.seg button.on{background:#2563eb;color:#fff}.seg button.on.realon{background:#e8710a}
#top .right{margin-left:auto;font-size:13px}
#title{font-size:28px;font-weight:700;letter-spacing:-.01em}
.pill{border-radius:999px;padding:4px 12px;font-weight:600;font-size:14px;background:#eef0f2;color:#57606a}
.pill.running{background:#e0eaff;color:#1d4ed8}.pill.done{background:#e8f6ec;color:#1a7f37}.pill.failed{background:#fdecec;color:#c62828}
.strip{display:grid;grid-template-columns:repeat(7,1fr);gap:8px;margin-top:14px;border-radius:12px}
body.real .strip{background:#fff4e8;padding:8px}
.tile{position:relative;border-radius:10px;padding:10px 4px 9px;text-align:center;background:#f1f3f5;color:#8a919a;border:1px solid #e5e7eb;user-select:none}
.tile .ic{font-size:22px;line-height:26px}.tile .lb{font-size:14px;font-weight:600;margin-top:3px}
.tile .mk{position:absolute;top:4px;right:7px;font-size:13px;font-weight:700}
.tile.done{background:#e8f6ec;color:#1a7f37;border-color:#b7e1c1}
.tile.now{background:#2563eb;color:#fff;border-color:#2563eb}
.tile.fail{background:#fdecec;color:#c62828;border-color:#f3b4b4}
.tile.warn{background:#fff4e0;color:#b45309;border-color:#f5c983}
.tile .sub{font-size:11px;font-weight:600;margin-top:2px}
#gcheck{margin-top:4px;font-size:13px}
.tile.plan{cursor:pointer}.tile.plan .lb:after{content:" ▾";font-size:11px;opacity:.7}
.spin{display:inline-block;animation:sp 1s linear infinite}@keyframes sp{to{transform:rotate(360deg)}}
#detail{margin-top:10px;color:#57606a;font-size:15px;min-height:22px}
#warn{margin-top:8px;color:#b45309;font-weight:600}
#pdet{margin-top:10px;display:none}
.chain{display:flex;flex-wrap:wrap;gap:4px 6px;align-items:flex-start}
.chip{font-size:13px;padding:4px 9px;border-radius:7px;background:#f1f3f5;color:#8a919a;border:1px solid #e5e7eb;white-space:nowrap}
.chip.done{background:#e8f6ec;color:#1a7f37;border-color:#b7e1c1}.chip.now{background:#e0eaff;color:#1d4ed8;border-color:#bcd0fb}.chip.fail{background:#fdecec;color:#c62828;border-color:#f3b4b4}
.step{display:flex;flex-direction:column;align-items:center}
.note{font-size:11px;color:#6e7781;margin-top:2px}.reason{font-size:11px;color:#c62828;max-width:260px;text-align:center}
.views{display:grid;grid-template-columns:1fr 1fr;gap:12px;height:52vh;min-height:320px}
.panel{position:relative;background:#fff;border:1px solid #e1e4e8;border-radius:12px;overflow:hidden}
#head{width:100%;height:100%;object-fit:contain;background:#111;display:block}
#v3{width:100%;height:100%;border:0;display:block}
.over{position:absolute;top:8px;left:8px;background:rgba(255,255,255,.92);border:1px solid #e1e4e8;border-radius:8px;padding:3px 8px;font-size:13px}
.over select{padding:2px 6px;font-size:13px}
#hc{height:64px;vertical-align:middle;border:2px solid #d0d7de;border-radius:6px}
#hist{display:none}
table{border-collapse:collapse;width:100%;font-size:13px}td{padding:4px 6px;border-bottom:1px solid #eef0f2;white-space:nowrap}
#htab tr{cursor:pointer}#htab tr:hover{background:#f6f8fa}#htab tr.sel{background:#e0eaff}a{color:#2563eb}
#msg{font-size:13px;color:#1d4ed8}
@media (max-width:760px){
 .views{grid-template-columns:1fr;height:auto}.panel{height:42vh}
 .strip{grid-template-columns:repeat(4,1fr)}
 #title{font-size:22px}#top .right{margin-left:0;width:100%}
}
</style></head><body>
<div class="wrap">
<div class="card row" id="top">
 <span class="seg"><button id="msim" onclick="setmode(1)">Sim</button><button id="mreal" onclick="setmode(0)">Real</button></span>
 <span class="seg"><button id="mman" onclick="setauto(0)">Manual</button><button id="mauto" onclick="setauto(1)">Auto</button></span>
 <span class="row" id="autobox" style="gap:8px;display:none"><img id="dispimg" style="height:44px;border-radius:6px;border:1px solid #ddd;background:#f3f3f3" alt="">
  <span><span id="dispread" style="font-weight:700"></span><br><span id="autost" class="dim" style="font-size:13px"></span></span></span>
 <span class="row" id="manbox" style="gap:6px" title="sends the task like POST /task: it starts at once">
  <select id="titem"></select> → <select id="tbox"><option value="1">box 1</option><option value="2">box 2</option><option value="3" selected>box 3</option><option value="4">box 4</option><option value="5">box 5</option><option value="6">box 6</option></select>
  <button class="primary" id="bsend" onclick="send()">▶ Send</button>
  <a href="/display.jpg" target="_blank" title="display camera (USB, display_reader): to line the display up" style="display:flex;align-items:center;gap:4px;font-size:12px;color:#666;text-decoration:none">
   <img id="dispcam" style="height:36px;border-radius:5px;border:1px solid #ddd;background:#f3f3f3" alt="">display camera</a></span>
 <span id="msg"></span>
 <span class="right dim"><span id="robot" class="fail"></span> <span id="boxes"></span></span>
</div>

<div class="card" id="prog">
 <div class="row"><span id="title"></span><span id="pill" class="pill"></span><button class="halt" id="bstop" style="display:none" onclick="stopt()" title="stops the robot and the task (no resume); the arm goes back to the init pose and holds">■ Stop</button></div>
 <div class="strip" id="strip"></div>
 <div id="detail"></div><div id="gcheck"></div>
 <div id="verd" style="display:none;margin-top:8px" class="row"><span class="dim">Gripper check:</span><button onclick="call('/api/exec?do=held')">Held</button><button onclick="call('/api/exec?do=empty')">Empty</button></div>
 <div id="warn" style="display:none"></div>
 <div id="pdet"><div class="dim" style="font-size:13px;margin-bottom:4px">Plan details <span id="pname"></span></div><div class="chain" id="pchain"></div></div>
</div>

<div class="views">
 <div class="panel"><img id="head" src=""><span class="over" id="simimg"><span title="Sim test of the place check: the boxes have moved this far (cm) from where the table had them">Box moved <input id="shx" size="3" value="0" style="width:3em;font-size:13px">,<input id="shy" size="3" value="0" style="width:3em;font-size:13px"> cm <button style="padding:1px 6px;font-size:12px" onclick="call('/api/conduct?simshift='+encodeURIComponent($('shx').value+','+$('shy').value))">Set</button></span> · Image <select id="frame" onchange="call('/api/conduct?pick='+encodeURIComponent(this.value))" title="Sim: the recorded head frame the task plans from"></select></span></div>
 <div class="panel"><iframe id="v3"></iframe></div>
</div>
<div class="card" id="mkcard" style="font-size:13px"><div class="dim" id="mkhead">Live markers</div><table id="mktab"></table></div>

<div class="card row" id="bottom">
 <button id="binit" onclick="initf('start')">Init pose</button>
 <span id="confirm" style="display:none" class="row"><span id="cinfo" class="dim" style="font-size:12px"></span><button class="primary" onclick="if(window._sim||confirm('Move both arms to the init pose and hold (about 10 s), along the orange line in 3D. OK?'))initf('confirm')">Move</button></span>
 <button id="brel" class="back" onclick="initf('release')" title="back to the start (arms down), then weight 0">Release</button>
 <button id="bscan" onclick="scanb()" title="turn the waist to look at the box markers, then write the boxes table">Scan boxes</button>
 <span id="scanmsg" style="font-size:13px"></span>
 <button id="bgrip" onclick="if(confirm('Check gripper: the left gripper opens, then closes (about 8 s). Keep hands away from the fingers. OK?'))call('/api/exec?do=grip')">Check gripper</button>
 <span id="grip" style="font-size:13px"></span>
 <span id="atinit" style="font-size:13px"></span>
 <a id="hcl" href="/hand_check.png" target="_blank" style="display:none"><img id="hc" title="gripper check (click: full size)"></a>
 <span id="bcount" class="dim" style="font-size:13px"></span>
 <span style="margin-left:auto"></span>
 <a id="robotrail" title="Run review on Thor" target="_blank" rel="noopener">RoboTrail ↗</a>
 <button id="bhist" onclick="hist()">History ▸</button>
</div>
<div class="card" id="hist"><div class="dim" style="font-size:13px;margin-bottom:6px"><span id="follow"></span> · <a id="v3link" target="_blank">open 3D in a new tab</a></div><div id="scans" style="font-size:13px;margin-bottom:6px"></div><table id="htab"></table></div>
</div>
<script>
document.getElementById('robotrail').href='http://'+location.hostname+':8078/';
const V3=location.protocol+'//'+location.hostname+':__V3PORT__/';
document.getElementById('v3').src=V3; document.getElementById('v3link').href=V3;
let ver='', inited=false;
const $=id=>document.getElementById(id);
function esc(s){return String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
async function call(u){const r=await (await fetch(u)).json();$('msg').textContent=r.result;clearTimeout(window._mt);window._mt=setTimeout(()=>$('msg').textContent='',5000);tick();}
async function stopt(){const r=await (await fetch('/api/stop',{method:'POST'})).json();$('msg').textContent=r.result;clearTimeout(window._mt);window._mt=setTimeout(()=>$('msg').textContent='',5000);tick();}
async function scanb(){
 if(!window._sim && !confirm('Scan boxes (Real): the arms go to the init pose if they are not there, then the waist turns to each scan angle and back to 0. Stand clear of the arms and the waist. OK?')) return;
 const r=await (await fetch('/api/scan_boxes',{method:'POST'})).json();$('msg').textContent=r.result;clearTimeout(window._mt);window._mt=setTimeout(()=>$('msg').textContent='',5000);tick();}
function send(){call('/api/conduct?send=1&item='+encodeURIComponent($('titem').value)+'&box='+$('tbox').value);}
function initf(a){ if(a==='release' && window._exec && ['path','moving','waiting','holding','releasing','checking','turning','opening','ret_init','ret_path'].includes(window._exec)) return call('/api/exec?do=release'); call('/api/init?do='+a);}
function setauto(on){
 if(on && !window._sim && !confirm('Auto (Real): every order read on the display is sent as a task and moves the G1, one after another, until you press Manual or Stop. Stand clear of the arms and the waist. OK?')) return;
 call('/api/auto?on='+on);}
function setmode(sim){
 if(!sim && window._sim && !confirm('Real: from now on, every task that arrives moves the G1 (POST /task or Send). The arms go to the init pose, the waist turns to reach and to the box, the left arm grasps, carries and places, then returns to init and holds. Stand clear of the arms and the waist. OK?')) return;
 call('/api/mode?sim='+sim);}
function hist(){const h=$('hist'), o=h.style.display!=='block'; h.style.display=o?'block':'none'; $('bhist').textContent=o?'History ▾':'History ▸';}
function pdet(){const p=$('pdet'); p.style.display=p.style.display==='block'?'none':'block';}
async function sel(n){await fetch('/api/select?a='+encodeURIComponent(n));tick();}
function chain(id,steps){
 const mk={done:'✓ ',now:'<span class="spin">⏳</span> ',fail:'✕ ',todo:''};
 $(id).innerHTML=steps.map(s=>'<div class="step"><span class="chip '+s.state+'">'+mk[s.state]+esc(s.name)+'</span>'+(s.note?'<span class="note">'+esc(s.note)+'</span>':'')+(s.reason?'<span class="reason">'+esc(s.reason)+'</span>':'')+'</div>').join('');
}
const ST=[['approach','Approach','🚶'],['plan','Plan','🧭'],['init','Init','🏠'],['pick','Pick','✋'],['check','Check','🔍'],['carry','Carry','➡️'],['place','Place','📦'],['return','Return','↩️']];
function detail(C,K){
 const ex=C.exec, ist=C.init, j=C.job;
 if(['frame','loading','planning'].includes(j)) return '<span class="spin">⏳</span> '+esc(C.now_pick||'Planning');
 const t={checking:'Checking the gripper', turning:'Turning the waist', opening:'Opening the gripper over the box', ret_init:'Returning to init', ret_path:'Returning along the init path',
  moving:'Moving', holding:'Item held', releasing:'Releasing', path:(C.exec_reason||'Making the path to init')}[ex];
 if(t) return (ex==='holding'?'':'<span class="spin">⏳</span> ')+esc(t)+(C.last_line?' <span class="dim">· '+esc(C.last_line)+'</span>':'');
 if(ex==='waiting') return C.exec_hold?'At init, holding · waiting for the next task'+(C.sim?' (Release ends the Sim run)':' (Release returns, then weight 0)'):(C.exec_reason?'<span class="fail">'+esc(C.exec_reason)+'</span> · planning again soon':'At init');
 if(ex==='failed') return '<span class="fail">'+esc(C.exec_reason||'stopped')+'</span>';
 const it={making:'Init pose: making the path', confirm:'Init pose: check the orange line in 3D, then Move', moving:'Init pose: moving', holding:'Init pose: holding', returning:'Init pose: returning', releasing:'Init pose: releasing'}[ist];
 if(it) return esc(it)+(C.sim?' (Sim)':'');
 if(K.state==='done') return 'Placed in box '+esc(K.box)+'. Waiting for the next task.';
 if(K.state==='failed') return '<span class="fail">'+esc(K.error||'failed')+'</span>';
 return K.id?'':'Send a task, or POST /task';
}
async function tick(){
 try{
 const r=await (await fetch('/api/state')).json(); const m=r.meta||{}, C=r.ctl||{}, K=C.task||{};
 window._sim=!!C.sim; window._exec=C.exec;
 document.body.classList.toggle('real',!C.sim);
 $('msim').className=C.sim?'on':''; $('mreal').className=C.sim?'':'on realon';
 $('simimg').style.display=C.sim?'':'none';
 {const A=C.auto||{}, O=A.order||{};
  $('mman').className=A.on?'':'on'; $('mauto').className=A.on?'on':'';
  $('manbox').style.display=A.on?'none':''; $('autobox').style.display=A.on?'':'none';
  if(!A.on && (!window._dc || Date.now()-window._dc>2000)){window._dc=Date.now(); $('dispcam').src='/api/display.jpg?'+Date.now();}
  if(A.on){
   const blind=!O.item && !O.error && (O.stable||0)>=3;   // no order read several times in a row: the display is not in view
   const test=O.src && !/^USB camera|^head camera/.test(O.src);   // display_reader reads an image file: never an order
   $('dispread').innerHTML=test?'<span style="color:#c62828;font-weight:800">TEST IMAGE: '+esc(O.src)+' (Auto sends nothing)</span>'
    :blind?'<span style="color:#b45309">⚠ Display not visible (USB camera: '+O.stable+' reads in a row with no order)</span>'
    :esc('Display: '+(O.item?(O.item+' → '+(O.box!=null?O.box+' 番':'?')+' ('+O.stable+' in a row)'):(O.error?'—':(O.text?'“'+O.text+'” (no order)':'nothing read'))));
   const st={'reading':'reading the display','task':'task running','no reader':'display_reader is not answering'}[A.state]||A.state;
   $('autost').textContent=st+(A.msg?' · '+A.msg:'')+(O.error?' · '+O.error:'');
   if(!window._dt || Date.now()-window._dt>1500){window._dt=Date.now(); $('dispimg').src='/api/display.jpg?'+Date.now();}
  }}
 if(!inited){inited=true;
  $('titem').innerHTML=C.items.map(x=>'<option value="'+esc(x[0])+'">'+esc(x[1])+'</option>').join('');
  $('frame').innerHTML=(C.frames||[]).map(x=>'<option value="'+esc(x)+'">'+esc(x)+'</option>').join('');
  if(C.frame_pick) $('frame').value=C.frame_pick;}
 if(K.id && window._taskId!==K.id){window._taskId=K.id; if(document.activeElement!==$('titem')) $('titem').value=K.item; if(K.box!=null && document.activeElement!==$('tbox')) $('tbox').value=String(K.box);}
 // top bar: boxes and robot
 {const B=C.boxes||{}, ks=Object.keys(B);
  const sc=ks.filter(k=>B[k].source==='scan').map(k=>B[k].age), sa=sc.length?Math.min(...sc):null;
  $('boxes').textContent=ks.length?'Boxes: '+ks.join(' · ')+(sa!=null?' (scan '+(sa<120?Math.round(sa)+' s':Math.round(sa/60)+' min')+' ago)':''):'No box positions yet';
  $('boxes').title=ks.map(k=>'box '+k+': ['+B[k].xyz.map(v=>v.toFixed(2)).join(', ')+'] m (pelvis) · '+Math.round(B[k].age)+' s ago'+(B[k].source?' · '+B[k].source:'')).join('\n');
  if(document.activeElement!==$('tbox')) [...$('tbox').options].forEach(o=>{const t='box '+o.value+(B[o.value]?'':' (no position)'); if(o.textContent!==t) o.textContent=t;});   // only on change, never while open: a changed option closes the popup
  const L=r.low||{}; $('robot').textContent=(!C.sim && (L.age==null||L.age>2))?'Robot not connected ·':'';}
 // progress card
 {const p=$('pill'); $('title').textContent=K.id?((['done','failed'].includes(K.state)?'Last task #'+K.id+': ':'')+(K.item_en||K.item)+' → box '+(K.box??'?')):'No task yet';
  const el=K.elapsed!=null?Math.round(K.elapsed)+' s':'';
  p.className='pill '+(K.state||''); p.style.display=K.id?'':'none';
  const rt=(K.empties||K.retrying)?' · retry '+((K.empties||0)+(K.retrying?1:0))+'/'+(K.max_empty||3):'';
  p.textContent=K.state==='running'?'running'+(el?' · '+el:'')+rt:K.state==='done'?'done'+(el?' · '+el:''):K.state==='failed'?'failed'+(K.error?' · '+K.error.slice(0,80):''):(K.state||'');
  p.title=K.error||'';
  const i=ST.findIndex(s=>s[0]===K.stage);
  $('strip').innerHTML=ST.map(([k,n,ic],j)=>{
   let c='', mk='';
   if(K.state==='done'){c='done';mk='✓';}
   else if(K.id && K.state!=='waiting'){ if(j<i){c='done';mk='✓';} else if(j===i){ if(K.state==='failed'){c='fail';mk='✕';} else {c='now';} } }
   let sub='';
   const G=K.check;
   if(k==='approach' && K.approach_warn && K.id && c==='done'){c='warn'; mk='!'; sub=esc(K.approach_warn)+' → continuing to plan';}   // Approach failed: planned from where it stood
   if(k==='check' && G && K.id){   // the grasp check's verdict: green only for held
    const v=G.verdict||'?', vc=v==='held'?'done':v.startsWith('unknown')?'warn':'fail';
    const nr=(K.empties||0)+(K.retrying?1:0), M=K.max_empty||3;
    if(K.retrying || (K.state==='failed' && /not held/.test(K.error||''))){c=vc; mk=vc==='done'?'✓':vc==='warn'?'?':'✕'; sub=esc(v)+(K.state==='failed'?' → failed':' → retry '+nr+'/'+M);}
    else if(c==='done' || (c==='now' && v!=='held')){ if(vc!=='done'){c=vc; mk=vc==='warn'?'?':'✕';} sub=esc(G.where+': '+v); }
   }
   const icon=c==='now'?'<span class="spin">⏳</span>':ic;
   return '<div class="tile '+c+(k==='plan'?' plan':'')+'"'+(k==='plan'?' onclick="pdet()" title="plan details"':'')+'><span class="mk">'+mk+'</span><div class="ic">'+icon+'</div><div class="lb">'+n+'</div>'+(sub?'<div class="sub">'+sub+'</div>':'')+'</div>';}).join('');
  {const G=K.check, g=$('gcheck'); if(G && K.id){const v=G.verdict||'', col=v==='held'?'ok':v.startsWith('unknown')?'':'fail';
    g.innerHTML='<span class="'+col+'" style="'+(col===''?'color:#b45309':'')+'">'+esc(G.line)+'</span>';} else g.innerHTML='';}
  $('detail').innerHTML=detail(C,K)+((C.place_check&&C.place_check.age<300&&K.id)?'<div class="dim" style="font-size:13px;margin-top:3px">Place check: '+esc(C.place_check.reply)+' · '+esc(C.place_check.info)+(C.place_check.exec?' → mover: '+esc(C.place_check.exec):'')+'</div>':'')+(K.note?'<div class="dim" style="font-size:13px">'+esc(K.note)+'</div>':'')+((K.approach&&K.approach.length&&K.id)?'<div class="dim" style="font-size:12px;margin-top:3px;white-space:pre-wrap">Approach: '+esc(K.approach.slice(-3).join('\n'))+'</div>':'')+(K.side_step?'<div style="font-size:13px;margin-top:3px"><b>Side step: '+esc(K.side_step.action)+' '+(K.side_step.dy>=0?'+':'')+K.side_step.dy.toFixed(2)+' m'+(K.side_step.dy_total!=null&&Math.abs(K.side_step.dy_total-K.side_step.dy)>0.005?' (of '+K.side_step.dy_total.toFixed(2)+' m in all)':'')+'</b> · '+esc(K.side_step.reason)+' · seen '+esc(JSON.stringify(K.side_step.seen))+' in '+K.side_step.frames+' frames'+(K.side_step.image?' · <a target="_blank" href="/files/'+encodeURIComponent(K.side_step.image.split("/").slice(-2).join("/"))+'">picture</a>':'')+'</div>':'');
  $('bsend').disabled=K.state==='running';
  $('bstop').style.display=(K.state==='running'||K.state==='waiting')?'':'none';
  $('verd').style.display=C.exec==='checking'?'':'none';
  const w=[C.warn||'', ...(C.others||[]).map(o=>'⚠ another sender: '+o.split(' ').slice(1).join(' ').slice(0,70))].filter(x=>x);
  $('warn').innerHTML=w.map(esc).join('<br>'); $('warn').style.display=w.length?'':'none';
  chain('pchain',C.pick_chain||[]); $('pname').textContent=C.shown?(m.target_name||''):'';}
 // camera
 if(C.scan_img){ if(ver!==C.scan_img){ver=C.scan_img; $('head').src=C.scan_img;} } else
 {const v=!C.shown?'live':C.head_v;
  if(v!==ver){ver=v;if(v!=='live')$('head').src='/head.jpg?v='+encodeURIComponent(v);}
  if(v==='live')$('head').src='/live.jpg?'+Date.now();}
 // bottom row
 {const ist=C.init, ex=C.exec;
  const exa=['path','moving','holding','releasing','checking','turning','opening','ret_init','ret_path'].includes(ex);
  $('binit').disabled=['making','confirm','moving','holding','releasing','returning'].includes(ist)||exa||ex==='waiting';
  $('binit').innerHTML= ist==='making'?'<span class="spin">⏳</span> Init pose': ist==='moving'?'<span class="spin">⏳</span> Moving': ist==='holding'?'Holding': ist==='returning'?'<span class="spin">⏳</span> Returning':'Init pose';
  $('confirm').style.display=ist==='confirm'?'':'none';
  const I=C.init_info||{}; $('cinfo').textContent=I.points? I.points+' pts · '+I.max_step_rad+' rad':'';
  $('brel').textContent= ist==='confirm'?'Cancel':'Release';
  const G=C.grip||{}; $('grip').innerHTML=G.state==='running'?'<span class="spin">⏳</span> '+esc(G.result):(G.state!=='idle'&&G.age<600)?'<span class="'+(G.state==='ok'?'ok':'fail')+'">'+esc(G.result)+'</span>':'';
  {const S=C.scan||{}; $('bscan').disabled=S.state==='running'||K.state==='running'||K.state==='waiting'||exa||['making','confirm','moving','holding','releasing','returning'].includes(ist);
   $('bscan').innerHTML=S.state==='running'?'<span class="spin">⏳</span> Scanning':'Scan boxes';
   $('scanmsg').innerHTML=S.state==='running'?esc(S.msg):(S.state!=='idle'&&S.age<120)?'<span class="'+(S.state==='done'?'ok':'fail')+'">'+esc(S.msg)+'</span>':'';}
  $('bgrip').disabled=G.state==='running'||exa||['making','confirm','moving','holding','releasing','returning'].includes(ist)||ex==='waiting';
  const a=C.at_init; $('atinit').innerHTML= a==null ? '' : a<=0.05 ? '<span class="ok">✓ at init</span>' : '<span class="dim">not at init ('+a.toFixed(2)+' rad)</span>';
  const Y=C.cycle||{}, hv=Y.check_v||0, hc=$('hc'); $('hcl').style.display=hv?'':'none';
  if(hv && hc.dataset.v!=String(hv)){hc.dataset.v=String(hv); hc.src='/hand_check.png?v='+hv;}
  hc.style.borderColor=/held/.test(Y.verdict||'')?'#1a7f37':/empty/.test(Y.verdict||'')?'#c62828':'#d0d7de';
  $('bcount').textContent=(Y.placed||Y.empty)?('placed '+Y.placed+' · empty '+Y.empty):'';}
 // history
 {const H=(C.scan||{}).history||[]; $('scans').innerHTML=H.length?'Box scans: '+H.map(h=>esc(h.name)+' '+h.images.map(i=>'<a target="_blank" href="/scans/'+encodeURIComponent(h.name)+'/'+encodeURIComponent(i)+'">'+esc(i.replace('scan_','').replace('.jpg','°'))+'</a>').join(' ')).join(' · '):'';}
 $('follow').textContent= r.follow ? 'History (latest)' : 'History (past run)';
 $('htab').innerHTML=(r.follow?'':'<tr onclick="sel(\'latest\')"><td colspan=5><a>back to latest</a></td></tr>')+r.list.map(a=>'<tr class="'+(a.name===r.current?'sel':'')+'" onclick="sel(\''+a.name+'\')"><td>'+esc(a.name)+'</td><td>'+esc(a.target)+'</td><td class="'+(a.status==='ok'?'ok':a.status==='fail'?'fail':'')+'">'+esc(a.status)+' '+esc(a.fail_stage||'')+'</td><td>'+esc((a.reason||'').slice(0,80))+'</td><td><a href="/files/'+a.name+'/" onclick="event.stopPropagation()">folder</a>'+(a.video?' <a href="/files/'+a.name+'/attempt.mp4" onclick="event.stopPropagation()">video</a>':'')+(a.task_video||[]).map(v=>' <a href="/files/'+a.name+'/'+encodeURIComponent(v)+'" target="_blank" onclick="event.stopPropagation()"><b>task video</b></a>').join('')+(a.sim_video||[]).map(v=>' <a href="/files/'+a.name+'/'+encodeURIComponent(v)+'" target="_blank" onclick="event.stopPropagation()">sim video</a>').join('')+'</td></tr>').join('');
 }catch(e){console.log(e)}
}
setInterval(tick,500);tick();
async function mk(){ try{
 const r=await (await fetch('/api/markers')).json(), M=r.markers||[], f=v=>v?v.map(x=>x.toFixed(3)).join(' '):'-';
 $('mkhead').textContent='Live markers (head camera, pelvis frame, m)'+(r.age==null?': none yet':' · '+r.age+' s ago'+(r.age>3?' (live image not shown, or camera stalled)':''));
 $('mktab').innerHTML=M.length?'<tr><th>ID</th><th>Box</th><th>Marker x y z</th><th>Opening x y z</th><th>Err px</th><th>Ambiguity</th><th>Trusted</th></tr>'+
  M.map(m=>'<tr><td>'+m.id+'</td><td>'+(m.box??(m.kind==='basket'?'basket':'-'))+'</td><td>'+f(m.marker)+'</td><td>'+f(m.opening)+'</td><td>'+m.err+'</td><td>'+m.ambiguity+'</td><td>'+(m.trusted?'yes':'<b>no</b>')+'</td></tr>').join(''):'<tr><td class="dim">no marker in the newest frame</td></tr>';
 }catch(e){} }
setInterval(mk,1000);mk();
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
        stop = lambda _body: (200, {"result": CONDUCT.stop(), "task": CONDUCT.view()})   # the red Stop: no resume, the arm back to init
        fn = {"/task": CONDUCT.post_task, "/boxes": post_boxes, "/api/task": set_task, "/stop": stop, "/api/stop": stop,
              "/api/scan_boxes": lambda _body: (200, {"result": SCAN.start(), "scan": SCAN.view()})}.get(u.path)
        if fn is None:
            return self._send(404, b'{"error": "POST /task, /boxes or /stop"}', "application/json")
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
            if u.path == "/api/markers":   # the live camera's newest marker detection, for the page's table
                body = {"age": round(time.time() - LIVE_MARKERS["t"], 1) if LIVE_MARKERS["t"] else None,
                        "markers": LIVE_MARKERS.get("markers", [])}
                return self._send(200, json.dumps(body, default=str).encode(), "application/json")
            if u.path in ("/api/display.jpg", "/display.jpg"):   # display_reader's picture (it listens on 127.0.0.1 only)
                try:
                    with urllib.request.urlopen(DISPLAY_READER + "/display.jpg", timeout=2) as r:
                        return self._send(200, r.read(), "image/jpeg")
                except Exception:
                    return self._send(503, b"no display picture", "text/plain")
            if u.path in ("/api/init", "/api/exec", "/api/mode", "/api/conduct", "/api/auto"):
                if not self._same_origin():  # only from a page served here
                    return self._send(403, json.dumps({"result": "use the page on this server"}).encode(), "application/json")
                if u.path == "/api/mode":   # the Sim | Real switch
                    sim = qs.get("sim", ["1"])[0] != "0"
                    if sim != MODE["sim"] and (EXEC.active() or JOB.active() or CONDUCT.controls()):
                        r = "Refused: a run is up (Release first)"
                    else:
                        if sim != MODE["sim"] and AUTO.on:
                            AUTO.set(False, "the mode changed")
                        MODE["sim"] = sim
                        r = "Mode: " + ("Sim" if sim else "Real (every task that arrives moves the G1)")
                elif u.path == "/api/auto":   # the Manual | Auto switch (off at start; Real only from here)
                    r = AUTO.set(qs.get("on", ["0"])[0] == "1")
                elif u.path == "/api/conduct":   # the page's Send (a task, as POST /task) and the Sim Image
                    if "send" in qs:   # Send: the same as POST /task (starts at once)
                        code, out = CONDUCT.post_task({"item": qs.get("item", [""])[0], "box": qs.get("box", [""])[0] or None, "source": "page"}, place=False)
                        r = (f"Task #{out['id']}: {out['state']}" + (f" ({out['error']})" if out.get("error") else "")) if code == 200 else "Refused: " + str(out.get("error"))
                    elif "simshift" in qs:   # Sim test of the place check: the boxes have moved by dx, dy (cm)
                        if not MODE["sim"]:
                            r = "Refused: Sim only"
                        else:
                            dx, dy = (float(v) / 100 for v in (qs["simshift"][0].split(",") + ["0"])[:2])
                            r = set_sim_shift(dx, dy)
                    elif "pick" in qs:   # the Image chosen for Sim
                        LAST_FRAME["name"] = Path(qs["pick"][0]).name or None
                        r = "Image: " + str(LAST_FRAME["name"])
                    else:
                        r = "?"
                elif u.path == "/api/exec":
                    act = qs.get("do", [""])[0]
                    r = EXEC.release() if act == "release" else EXEC.verdict_override(act) if act in ("held", "empty") else GRIP.start() if act == "grip" else "?"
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
            if u.path.startswith("/scans/"):   # the box scan's drawn marker pictures
                f = (SCANS / unquote(u.path[len("/scans/"):])).resolve()
                if SCANS.resolve() in f.parents and f.suffix == ".jpg" and f.exists():
                    return self._send(200, f.read_bytes(), "image/jpeg")
                return self._send(404, b"not found", "text/plain")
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
    if SCAN.state == "running" and not EXEC.sim:   # a Real box scan: the live camera, with its markers drawn
        return False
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
            tg = dd["meta"].get("target")
            if "masks" in dd and tg is not None and 0 <= tg < len(dd["masks"]["masks"]):   # the target item outlined (page accent blue)
                cnt, _ = cv2.findContours(dd["masks"]["masks"][tg].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(img, cnt, -1, (255, 255, 255), 7)
                cv2.drawContours(img, cnt, -1, (235, 99, 37), 4)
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
                    "sim_video": [f.name for f in sorted(p.glob("sim_*.mp4"))],
                    "task_video": [f.name for f in sorted(p.glob("task_*.mp4"))]})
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
           "task": CONDUCT.view(), "auto": AUTO.view(), "boxes": boxes_view()["boxes"], "scan": SCAN.view(), "scan_img": (f"/scans/{SCAN.dir.name}/{SCAN.images[-1]}" if SCAN.dir and SCAN.images and EXEC.sim
                                     and (SCAN.state == "running" or time.time() - SCAN.t < 20) else None),
           "live_markers": LIVE_MARKERS["ids"] if time.time() - LIVE_MARKERS["t"] < 3 else [],
           "place_check": dict(PLACE.last, age=round(time.time() - PLACE.last["t"], 1)) if PLACE.last else None,
           "sim_shift": SIM_BOX["shift"],
           "grip": {"state": GRIP.state, "result": GRIP.result, "age": time.time() - GRIP.t},
           "cycle": {"placed": EXEC.placed, "empty": EXEC.empty, "verdict": EXEC.verdict,
                     "check_v": (lambda f: f.stat().st_mtime if f else 0)(hand_check_file())},
           "exec_reason": EXEC.reason, "now_pick": pnow, "last_line": EXEC.log[-1] if EXEC.active() and EXEC.log else "", "head_v": head_version(), "shown": show_result(), "warn": "⚠ no basket found: planned without walls (will not move)" if JOB.basket_none and JOB.state == "done" else ""}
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
    threading.Thread(target=AUTO.run, daemon=True).start()   # reads display_reader's order; sends only when Auto is on
    Scene3D(ARGS.v3_port)
    srv = ThreadingHTTPServer(("0.0.0.0", ARGS.port), H)
    print(f"g1replay viewer on :{ARGS.port} (3D on :{ARGS.v3_port}), watching {ROOT}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
