"""Browser viewer for perception.py: camera with markers and the left TCP drawn, depth, a top view, and the snapshot
fields. Parameters can be switched from the page. Read-only towards the robot.

Started by `perception.py --http PORT`; open http://<Thor IP>:PORT/ from any laptop on the same network.
"""
import collections
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

from real.kinematics import LEFT_ARM, WAIST, inv


def _xyz(T):
    return [round(float(v), 3) for v in T[:3, 3]]


def summary(s, now, brief=False):
    """Snapshot as plain JSON values, for the page and for printing."""
    tcp = {"torso_xyz": _xyz(s.T_torso_tcp), "pelvis_xyz": _xyz(s.T_pelvis_tcp),
           "px": None if s.tcp_px is None else [round(float(v)) for v in s.tcp_px], "roi": s.tcp_roi,
           "between_fingers": s.between_fingers, "roi_depth_valid": round(s.roi_depth_valid, 2),
           "cloud_points": int(len(s.tcp_cloud))}
    markers = []
    for m in s.markers:
        T = s.T_torso_markers[m.id]
        markers.append({"id": m.id, "box": m.box, "torso_xyz": _xyz(T), "cam_dist": round(float(np.linalg.norm(m.t)), 3),
                        "normal_torso": [round(float(v), 2) for v in T[:3, 2]], "reproj_err": round(m.reproj_err, 2),
                        "ambiguity": round(m.ambiguity, 2),
                        "depth_ratio": None if m.depth_ratio is None else round(m.depth_ratio, 3), "depth_ok": m.depth_ok})
    hand = None
    if s.hand is not None:
        h = s.hand
        hand = {"q": round(h.q, 3), "dq": round(h.dq, 3), "tau_est": round(h.tau_est, 3),
                "temperature": h.temperature, "reserve": h.reserve, "age_ms": round((s.t - h.t) * 1000, 1)}
    out = {"seq": s.seq, "age_ms": round((now - s.t) * 1000), "flags": s.flags, "markers_state": s.markers_state,
           "markers": markers, "tcp": tcp, "hand": hand}
    if brief:
        out["markers"] = [{"id": m["id"], "box": m["box"], "torso_xyz": m["torso_xyz"]} for m in markers]
        return out
    yaw = np.degrees(np.arctan2(s.T_pelvis_torso[1, 0], s.T_pelvis_torso[0, 0]))
    out.update({
        "skew_ms": round(s.skew_s * 1000, 1), "build_ms": round(s.build_ms, 1),
        "joint_offset_ms": None if s.t_joints is None else round((s.t_joints - s.t) * 1000, 1),
        "waist": [round(float(v), 3) for v in s.q[WAIST]], "left_arm": [round(float(v), 3) for v in s.q[LEFT_ARM]],
        "torso_yaw_deg": round(float(yaw), 1),
        "feet_pelvis": {"left": _xyz(s.T_pelvis_lfoot), "right": _xyz(s.T_pelvis_rfoot)},
        "feet_torso": {"left": _xyz(inv(s.T_pelvis_torso) @ s.T_pelvis_lfoot),
                       "right": _xyz(inv(s.T_pelvis_torso) @ s.T_pelvis_rfoot)},
    })
    return out


def draw(s, K, T_torso_cam, max_depth=2.0, markers=None):
    """BGR image: color with overlays | depth. markers: from an earlier detection when this frame skipped it."""
    markers = s.markers if markers is None else markers
    img = cv2.cvtColor(s.rgb, cv2.COLOR_RGB2BGR)
    d8 = np.clip(s.depth / max_depth * 255, 0, 255).astype(np.uint8)
    dcol = cv2.applyColorMap(d8, cv2.COLORMAP_JET)
    dcol[s.depth <= 0] = 0
    for m in markers:
        T = T_torso_cam @ m.T
        cv2.polylines(img, [m.corners.astype(np.int32)], True, (0, 220, 0), 2)
        rvec, _ = cv2.Rodrigues(m.R)
        cv2.drawFrameAxes(img, K, np.zeros(5), rvec, m.t, m.size / 2)
        x, y, z = T[:3, 3]
        label = f"{m.id}" + (f" box {m.box}" if m.box is not None else " calib") + f"  {x:+.2f} {y:+.2f} {z:+.2f}"
        org = tuple(int(v) for v in m.corners[0] - [0, 8])
        cv2.putText(img, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(img, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    held = s.between_fingers > 0
    col = (0, 255, 0) if held else (0, 200, 255)
    for im in (img, dcol):
        if s.tcp_roi is not None:
            x0, y0, x1, y1 = s.tcp_roi
            cv2.rectangle(im, (x0, y0), (x1 - 1, y1 - 1), col, 1)
        if s.tcp_px is not None and 0 <= s.tcp_px[0] < im.shape[1] and 0 <= s.tcp_px[1] < im.shape[0]:
            cv2.drawMarker(im, tuple(int(v) for v in s.tcp_px), col, cv2.MARKER_CROSS, 18, 2)
    if s.tcp_roi is not None:
        x0, y0 = s.tcp_roi[:2]
        txt = f"TCP between fingers: {s.between_fingers}"
        cv2.putText(img, txt, (x0, max(14, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(img, txt, (x0, max(14, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
    return np.hstack([img, dcol])


PAGE = """<!doctype html><meta charset=utf-8><title>G1 perception</title>
<style>
body{margin:0;background:#111;color:#ddd;font:13px system-ui,sans-serif}
header{padding:6px 10px;background:#1d1d1d;display:flex;gap:16px;align-items:center;flex-wrap:wrap}
main{display:grid;grid-template-columns:minmax(0,1fr) 360px;gap:10px;padding:10px}
img{width:100%;display:block;background:#000}
table{border-collapse:collapse;width:100%;margin-bottom:10px}
td,th{border-bottom:1px solid #333;padding:2px 6px;text-align:left;font-variant-numeric:tabular-nums}
th{color:#999;font-weight:normal}
h3{margin:12px 0 4px;font-size:13px;color:#aaa}
.flag{background:#a33;color:#fff;border-radius:3px;padding:1px 5px;margin-right:4px}
.ok{color:#6c6}.warn{color:#fc3}
canvas{background:#181818;width:100%;max-width:360px}
label{cursor:pointer}
@media(max-width:1100px){main{grid-template-columns:1fr}}
</style>
<header><b>G1 perception</b><span id=stat></span>
<label><input type=checkbox id=markers_enabled> markers</label>
<label>rate <input type=number id=markers_rate_hz min=0 step=1 style="width:4em"> Hz</label>
<label><input type=checkbox id=tcp_enabled> TCP depth points</label>
<span id=perr class=warn></span></header>
<main><div><img src="/stream.mjpg"><p>Left: color, markers with box number and torso-frame position [m], left TCP cross and
finger box (green when depth points are between the fingers). Right: depth, 0 to 2 m.</p>
<h3>Markers <span id=mstate></span></h3><table id=mk></table>
<h3>SAM3 (needs segment_server.py running)</h3>
<button id=sam_tcp>What is between the fingers</button>
<input id=sam_text placeholder="text prompts, comma separated" size=34> <button id=sam_go>Find</button>
<span id=sam_stat></span><img id=sam_img style="max-width:640px;margin-top:6px"><table id=sam_tab></table></div>
<div><h3>Top view, torso frame (x forward up, y left), 0.25 m grid</h3><canvas id=top width=360 height=360></canvas>
<h3>Left TCP</h3><table id=tcp></table><h3>Left Dex1-1 (raw, newest before the frame)</h3><table id=hand></table>
<h3>Joints and timing</h3><table id=jt></table><h3>Static</h3><table id=st></table></div></main>
<script>
const $=id=>document.getElementById(id);
const row=(k,v)=>`<tr><th>${k}</th><td>${v==null?'-':Array.isArray(v)?v.join(', '):v}</td></tr>`;
async function setp(name,value){const r=await fetch('/param',{method:'POST',body:JSON.stringify({[name]:value})});
 const j=await r.json();$('perr').textContent=j.ok?'':j.error;}
$('markers_enabled').onchange=e=>setp('markers.enabled',e.target.checked);
$('markers_rate_hz').onchange=e=>setp('markers.rate_hz',parseFloat(e.target.value));
$('tcp_enabled').onchange=e=>setp('tcp_cloud.enabled',e.target.checked);
function drawTop(s){const c=$('top').getContext('2d'),W=360,S=W/2.4,O=[W/2,W*0.75];
 const P=([x,y])=>[O[0]-y*S,O[1]-x*S];c.clearRect(0,0,W,W);c.strokeStyle='#2a2a2a';
 for(let g=-1.25;g<=1.25;g+=0.25){let a=P([g,-1.2]),b=P([g,1.2]);c.beginPath();c.moveTo(...a);c.lineTo(...b);c.stroke();
  a=P([-1.2,g]);b=P([1.2,g]);c.beginPath();c.moveTo(...a);c.lineTo(...b);c.stroke();}
 const dot=(p,col,t)=>{const [u,v]=P(p);c.fillStyle=col;c.beginPath();c.arc(u,v,5,0,7);c.fill();
  if(t){c.fillText(t,u+7,v+4);}};
 c.font='12px sans-serif';dot([0,0],'#888','');
 dot(s.feet_torso.left,'#555','L');dot(s.feet_torso.right,'#555','R');
 dot(s.tcp.torso_xyz,'#0c6','TCP');
 for(const m of s.markers){dot(m.torso_xyz,'#fc3',m.box!=null?'box '+m.box:'id '+m.id);}}
async function sam(body){$('sam_stat').textContent='running...';
 const j=await (await fetch('/sam',{method:'POST',body:JSON.stringify(body)})).json();
 if(!j.ok){$('sam_stat').textContent=j.error;return;}
 $('sam_stat').textContent=`seq ${j.seq} · ${j.latency_ms} ms · ${j.masks.length} masks`;
 $('sam_img').src='/sam.jpg?'+Date.now();
 $('sam_tab').innerHTML='<tr><th>prompt</th><th>score</th><th>points</th><th>center torso xyz</th></tr>'+
  j.masks.map(m=>`<tr><td>${m.prompt}</td><td>${m.score}</td><td>${m.points}</td><td>${m.center??'-'}</td></tr>`).join('');}
$('sam_tcp').onclick=()=>sam({mode:'tcp'});
$('sam_go').onclick=()=>sam({mode:'text',text:$('sam_text').value});
let staticDone=false;
async function tick(){try{const s=await (await fetch('/snap.json')).json();if(!s.seq&&s.seq!==0){throw 0}
 $('stat').innerHTML=`seq ${s.seq} · ${s.fps} fps · age ${s.age_ms} ms · build ${s.build_ms} ms `+
  s.flags.map(f=>`<span class=flag>${f}</span>`).join('');
 const p=s.params;if(document.activeElement!==$('markers_rate_hz'))$('markers_rate_hz').value=p['markers.rate_hz'];
 $('markers_enabled').checked=p['markers.enabled'];$('tcp_enabled').checked=p['tcp_cloud.enabled'];
 $('mstate').textContent='('+s.markers_state+(s.markers_from_seq!=null&&!s.markers.length?', none seen':'')+
  (s.markers_from_seq!=null&&s.markers_from_seq!==s.seq?', shown from seq '+s.markers_from_seq:'')+')';
 $('mk').innerHTML='<tr><th>id</th><th>box</th><th>torso xyz</th><th>dist</th><th>err px</th><th>amb</th><th>depth/z</th></tr>'+
  s.markers.map(m=>`<tr><td>${m.id}</td><td>${m.box??'calib'}</td><td>${m.torso_xyz.join(', ')}</td><td>${m.cam_dist}</td>
  <td>${m.reproj_err}</td><td>${m.ambiguity}</td><td class=${m.depth_ok===false?'warn':''}>${m.depth_ratio??'-'}</td></tr>`).join('');
 const t=s.tcp;$('tcp').innerHTML=row('torso xyz',t.torso_xyz)+row('pelvis xyz',t.pelvis_xyz)+row('pixel',t.px)+
  row('between fingers',t.between_fingers)+row('ROI depth valid',t.roi_depth_valid)+row('points kept',t.cloud_points);
 const h=s.hand;$('hand').innerHTML=h?row('q',h.q)+row('dq',h.dq)+row('tau_est',h.tau_est)+row('temperature',h.temperature)+
  row('reserve',h.reserve)+row('sample age at frame [ms]',h.age_ms):row('state','no rt/dex1/left/state');
 $('jt').innerHTML=row('waist y/r/p',s.waist)+row('torso yaw vs pelvis [deg]',s.torso_yaw_deg)+row('left arm',s.left_arm)+
  row('feet in pelvis L',s.feet_pelvis.left)+row('feet in pelvis R',s.feet_pelvis.right)+
  row('joint sample - frame [ms]',s.joint_offset_ms)+row('color - depth [ms]',s.skew_ms);
 drawTop(s);
 if(!staticDone){const st=await (await fetch('/static.json')).json();staticDone=true;
  $('st').innerHTML=row('camera -> torso xyz',st.T_torso_cam.map(r=>r[3].toFixed(4)).slice(0,3))+
   row('K fx fy cx cy',st.K&&[st.K[0][0],st.K[1][1],st.K[0][2],st.K[1][2]])+row('TCP offset [m]',st.tcp_offset)+
   row('camera latency [s]',st.camera_latency_s);}
}catch(e){$('stat').textContent='waiting for snapshots';}setTimeout(tick,250);}
tick();
</script>"""


class Viewer:
    def __init__(self, port, builder, max_depth=2.0, max_fps=15.0):
        self.builder, self.max_depth, self.period = builder, max_depth, 1.0 / max_fps
        self.snap, self.now, self.jpg, self.n, self.fps, self.t_last = None, 0.0, None, 0, 0.0, None
        self.watchers, self.t_drawn = 0, 0.0
        self.last_detected = None   # newest snapshot whose marker detection ran, shown between detections
        self.recent = collections.OrderedDict()   # seq -> snapshot with pixels, to draw SAM3 results on
        self.sam_jpg = None
        self.cond = threading.Condition()
        srv = ThreadingHTTPServer(("0.0.0.0", port), self._handler())
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        print(f"viewer on http://0.0.0.0:{port}/")

    def update(self, snap, now):
        if self.t_last is not None and snap.t_arrival > self.t_last:
            self.fps = 0.9 * self.fps + 0.1 / (snap.t_arrival - self.t_last)
        self.t_last = snap.t_arrival
        jpg = None
        mono = time.monotonic()
        if self.watchers and snap.rgb is not None and mono - self.t_drawn >= self.period:
            self.t_drawn = mono
            shown = snap.markers if snap.markers_state != "skipped" or self.last_detected is None \
                else self.last_detected.markers
            ok, buf = cv2.imencode(".jpg", draw(snap, self.builder.K, self.builder.kin.T_torso_cam, self.max_depth, shown), [cv2.IMWRITE_JPEG_QUALITY, 80])
            jpg = buf.tobytes() if ok else None
        with self.cond:
            self.snap, self.now = snap, now
            if snap.rgb is not None:
                self.recent[snap.seq] = snap
                while len(self.recent) > 60:
                    self.recent.popitem(last=False)
            if snap.markers_state == "detected":
                self.last_detected = snap
            elif snap.markers_state == "disabled":
                self.last_detected = None
            if jpg is not None:
                self.jpg, self.n = jpg, self.n + 1
                self.cond.notify_all()

    def snap_json(self):
        with self.cond:
            s, now = self.snap, self.now
        if s is None:
            return {}
        out = summary(s, now)
        out["markers_from_seq"] = s.seq if s.markers_state == "detected" else None
        if s.markers_state == "skipped" and self.last_detected is not None:
            out["markers"] = summary(self.last_detected, now)["markers"]
            out["markers_from_seq"] = self.last_detected.seq
        out["fps"] = round(self.fps, 1)
        out["params"] = self.builder.params.get()
        return out

    def sam(self, body):
        """Ask segment_server.py about the newest frame and draw the masks on it."""
        from real.segment_server import Segmenter
        seg = Segmenter(timeout=20.0)
        if body.get("mode") == "tcp":
            masks = seg.tcp()
        else:
            prompts = [p.strip() for p in str(body.get("text", "")).split(",") if p.strip()]
            if not prompts:
                raise ValueError("enter at least one text prompt")
            masks = seg.text("latest", prompts)
        head = seg.last
        with self.cond:
            snap = self.recent.get(head["seq"])
        rows = []
        if snap is not None:
            img = cv2.cvtColor(snap.rgb, cv2.COLOR_RGB2BGR)
            over = img.copy()
            pal = [(0, 0, 255), (255, 0, 255), (255, 255, 0), (0, 200, 255), (0, 255, 0), (255, 128, 0)]
            for i, m in enumerate(masks):
                over[m.mask] = pal[i % len(pal)]
            img = cv2.addWeighted(over, 0.45, img, 0.55, 0)
            for i, m in enumerate(masks):
                x0, y0, x1, y1 = m.bbox
                cv2.rectangle(img, (x0, y0), (x1, y1), pal[i % len(pal)], 1)
                cv2.putText(img, f"{m.prompt} {m.score:.2f}", (x0, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (255, 255, 255), 1)
            if snap.tcp_roi is not None:
                x0, y0, x1, y1 = snap.tcp_roi
                cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), (0, 255, 0), 1)
            self.sam_jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
        for m in masks:
            c = m.cloud_torso
            rows.append({"prompt": m.prompt, "score": round(m.score, 2), "points": int(len(c)),
                         "center": [round(float(v), 3) for v in np.median(c, 0)] if len(c) else None})
        return {"ok": True, "seq": head["seq"], "latency_ms": round(head["latency_s"] * 1000), "masks": rows}

    def static_json(self):
        st = self.builder.static()
        return {"K": None if st.K is None else st.K.tolist(), "T_torso_cam": st.T_torso_cam.tolist(), "tcp_offset": st.tcp_offset,
                "camera_latency_s": st.camera_latency_s}

    def _handler(self):
        v = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, body, ctype):
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/":
                    self._send(PAGE.encode(), "text/html; charset=utf-8")
                elif self.path == "/snap.json":
                    self._send(json.dumps(v.snap_json()).encode(), "application/json")
                elif self.path == "/static.json":
                    self._send(json.dumps(v.static_json()).encode(), "application/json")
                elif self.path.startswith("/sam.jpg"):
                    if v.sam_jpg is None:
                        return self.send_error(404)
                    self._send(v.sam_jpg, "image/jpeg")
                elif self.path == "/stream.mjpg":
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
                    self.end_headers()
                    with v.cond:
                        v.watchers += 1
                    n = 0
                    try:
                        while True:
                            with v.cond:
                                if not v.cond.wait_for(lambda: v.n > n, 5.0):
                                    continue
                                jpg, n = v.jpg, v.n
                            self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpg))
                            self.wfile.write(jpg + b"\r\n")
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    finally:
                        with v.cond:
                            v.watchers -= 1
                else:
                    self.send_error(404)

            def do_POST(self):
                if self.path not in ("/param", "/sam"):
                    return self.send_error(404)
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                    if self.path == "/param":
                        rep = {"ok": True, "values": v.builder.params.set(body)}
                    else:
                        rep = v.sam(body)
                except (ValueError, TypeError, TimeoutError) as e:
                    rep = {"ok": False, "error": str(e)}
                self._send(json.dumps(rep).encode(), "application/json")

        return H
