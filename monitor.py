# monitor.py — live proof dashboard: offline badge, GPU load, CPU, RAM and external network traffic (macOS)
#   uv run python monitor.py  → http://localhost:5006   (press P in Chrome for a floating always-on-top mini window)
import re, time, socket, subprocess, threading, traceback
import psutil
from flask import Flask, jsonify, Response

LOCK = threading.Lock()
PREV = dict(net=None, t=None)
NET_CACHE = dict(online=None, t=0.0)
psutil.cpu_percent(None)                      # prime the CPU counter

GPU_CMDS = [["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"],
            ["ioreg", "-r", "-d", "1", "-w", "0", "-c", "AGXAccelerator"],
            ["ioreg", "-r", "-w", "0", "-c", "IOAccelerator"]]
GPU_KEYS = [r'"Device Utilization %"\s*=\s*(\d+)', r'"GPU Activity\(%\)"\s*=\s*(\d+)', r'"Renderer Utilization %"\s*=\s*(\d+)']

def gpu_util():
    """Apple Silicon GPU utilization from the GPU driver statistics (no sudo needed)."""
    for cmd in GPU_CMDS:
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=2).stdout
        except Exception:
            continue
        for key in GPU_KEYS:
            m = re.search(key, out)
            if m:
                return int(m.group(1))
    return None

def online():
    """Cached internet check (every 2 s): can we reach a public DNS server?"""
    if time.time() - NET_CACHE["t"] > 2:
        try:
            socket.create_connection(("1.1.1.1", 53), timeout=0.6).close(); NET_CACHE["online"] = True
        except OSError:
            NET_CACHE["online"] = False
        NET_CACHE["t"] = time.time()
    return NET_CACHE["online"]

def measure():
    now, t = psutil.net_io_counters(pernic=True), time.time()
    rx = tx = 0.0
    with LOCK:
        if PREV["net"] is not None:
            dt = max(t - PREV["t"], 1e-3)
            for nic, c in now.items():
                if nic.startswith("lo") or nic not in PREV["net"]:     # skip loopback: your own demo pages talking locally
                    continue
                rx += max(c.bytes_recv - PREV["net"][nic].bytes_recv, 0) / dt
                tx += max(c.bytes_sent - PREV["net"][nic].bytes_sent, 0) / dt
        PREV.update(net=now, t=t)
    vm = psutil.virtual_memory()
    return dict(gpu=gpu_util(), cpu=psutil.cpu_percent(None), ram_used=vm.total - vm.available, ram_total=vm.total,
                net_in=rx, net_out=tx, online=online(), error=None)

app = Flask(__name__)

@app.get("/stats")
def stats():
    try:
        return jsonify(measure())
    except Exception as e:
        traceback.print_exc()
        return jsonify(gpu=None, cpu=0, ram_used=0, ram_total=1, net_in=0, net_out=0, online=None, error=str(e))

@app.get("/")
def index():
    return Response(PAGE, mimetype="text/html")

PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Live proof</title><style>
:root{--bg:#0b1020;--fg:#eef2ff;--muted:#8b93b8;--card:#18203a;--green:#3ddc97;--red:#ff4d6d;--acc:#ffcc4d;--blue:#4dd4ff;--purple:#b48cff}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font-family:system-ui,-apple-system,sans-serif;padding:28px 40px}
#badge{font-size:44px;font-weight:900;border-radius:20px;padding:16px 28px;text-align:center;transition:all .3s;background:#18203a;border:5px solid #2a3560}
#badge.off{background:#0f3d2c;border-color:var(--green);color:var(--green)}
#badge.on{background:#3a1424;border-color:var(--red);color:var(--red)}
#badge small{display:block;font-size:20px;color:var(--fg);font-weight:600;margin-top:4px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-top:20px}
.tile{background:#111733;border-radius:18px;padding:16px 20px}
.tl{font-size:18px;color:var(--muted);font-weight:700;letter-spacing:2px;text-transform:uppercase}
.tv{font-size:56px;font-weight:900;font-variant-numeric:tabular-nums;margin:4px 0}
.tv small{font-size:22px;color:var(--muted);font-weight:700}
canvas{width:100%;height:110px;display:block}
#err{color:var(--red);font-size:16px;margin-top:10px;min-height:20px}
.hint{position:fixed;bottom:6px;right:12px;font-size:12px;color:#3a4266}
#mini{display:none;gap:10px;padding:10px 12px;align-items:stretch;background:var(--bg);color:var(--fg);font-family:system-ui,-apple-system,sans-serif;height:100vh;box-sizing:border-box}
.m{flex:1;background:#111733;border-radius:12px;padding:8px 10px;display:flex;flex-direction:column;justify-content:center}
.m .l{font-size:12px;color:var(--muted);font-weight:800;letter-spacing:1px}
.m .v{font-size:26px;font-weight:900;font-variant-numeric:tabular-nums}
.m .bar{height:8px;background:#1e2748;border-radius:4px;overflow:hidden;margin-top:4px}
.m .bar i{display:block;height:100%;width:0;transition:width .4s}
#mbadge.off{color:var(--green)} #mbadge.on{color:var(--red)}
</style></head><body>
<div id="badge">Checking…</div>
<div class="grid">
  <div class="tile"><div class="tl">🧠 GPU load</div><div class="tv" id="gpu">–</div><canvas id="cg"></canvas></div>
  <div class="tile"><div class="tl">🌐 External network traffic</div><div class="tv" id="net">–</div><canvas id="cn"></canvas></div>
  <div class="tile"><div class="tl">⚙️ CPU</div><div class="tv" id="cpu">–</div><canvas id="cc"></canvas></div>
  <div class="tile"><div class="tl">💾 Memory in use</div><div class="tv" id="ram">–</div><canvas id="cr"></canvas></div>
</div>
<div id="err"></div>
<div class="hint">P = floating mini window (Chrome) · everything measured live on this laptop</div>

<div id="mini">
  <div class="m"><div class="l" id="mbadge">🔌 OFFLINE</div><div class="v" id="mnet">0 B/s</div><div class="l">network</div></div>
  <div class="m"><div class="l">🧠 GPU</div><div class="v" id="mgpu">–</div><div class="bar"><i id="mgb" style="background:#3ddc97"></i></div></div>
  <div class="m"><div class="l">⚙️ CPU</div><div class="v" id="mcpu">–</div><div class="bar"><i id="mcb" style="background:#4dd4ff"></i></div></div>
</div>
<script>
// Grab every element ONCE. These references keep working after #mini moves into the floating window
// (document.getElementById would return null for them → "Cannot set properties of null").
const EL={}; document.querySelectorAll('[id]').forEach(e=>EL[e.id]=e);
const $=id=>EL[id]||document.getElementById(id), N=120;
const H={gpu:[],net:[],cpu:[],ram:[]};
const fmtB=b=>b<1024?`${Math.round(b)} B/s`:b<1048576?`${(b/1024).toFixed(1)} KB/s`:`${(b/1048576).toFixed(1)} MB/s`;
function spark(id,arr,max,color){
  const c=$(id); if(!c) return;
  const r=devicePixelRatio||1, w=c.clientWidth, h=c.clientHeight; if(!w||!h) return;
  c.width=w*r; c.height=h*r; const x=c.getContext('2d'); x.scale(r,r); x.clearRect(0,0,w,h);
  x.strokeStyle='#1e2748'; x.lineWidth=1; for(let i=1;i<4;i++){ x.beginPath(); x.moveTo(0,h*i/4); x.lineTo(w,h*i/4); x.stroke(); }
  if(arr.length<2) return;
  const x0=i=>w*(i+N-arr.length)/(N-1), y0=v=>h-(Math.min(v,max)/max)*(h-4)-2;
  x.beginPath(); arr.forEach((v,i)=>{ i?x.lineTo(x0(i),y0(v)):x.moveTo(x0(i),y0(v)); });
  x.strokeStyle=color; x.lineWidth=3; x.stroke();
  x.lineTo(x0(arr.length-1),h); x.lineTo(x0(0),h); x.closePath(); x.fillStyle=color+'33'; x.fill();
}
function push(k,v){ H[k].push(v); if(H[k].length>N) H[k].shift(); }

let busy=false;
async function poll(){
  if(busy) return; busy=true;
  let s;
  try{ const r=await fetch('/stats',{cache:'no-store'}); s=await r.json(); }
  catch(e){ $('err').textContent='⚠️ Cannot reach monitor.py: is it still running? ('+e+')';
            $('mbadge').textContent='⚠️ monitor stopped'; busy=false; return; }
  finally{ busy=false; }
  const net=(s.net_in||0)+(s.net_out||0), off=s.online===false;

  // 1) floating mini window first, in its own try, so it never freezes because of the big page
  try{
    $('mbadge').className=s.online===null?'':off?'off':'on';
    $('mbadge').textContent=s.online===null?'… checking':off?'🔌 OFFLINE':'🌐 ONLINE';
    $('mnet').textContent=fmtB(net);
    $('mgpu').textContent=s.gpu===null?'n/a':s.gpu+'%'; $('mgb').style.width=(s.gpu??0)+'%';
    $('mcpu').textContent=Math.round(s.cpu||0)+'%'; $('mcb').style.width=(s.cpu||0)+'%';
  }catch(e){ console.warn('mini',e); }

  // 2) big dashboard
  try{
    $('err').textContent=s.error?'⚠️ '+s.error:(s.gpu===null?'GPU reading not available on this Mac.':'');
    const ramGB=(s.ram_used||0)/1073741824, ramMax=Math.max((s.ram_total||1)/1073741824,1);
    push('gpu',s.gpu??0); push('net',net); push('cpu',s.cpu||0); push('ram',ramGB);
    $('badge').className=s.online===null?'':off?'off':'on';
    $('badge').innerHTML=s.online===null?'Checking…':off?'🔌 OFFLINE<small>No internet. Everything runs on this laptop.</small>':'🌐 ONLINE<small>This laptop is connected to the internet</small>';
    $('gpu').innerHTML=s.gpu===null?'n/a':`${s.gpu}<small> %</small>`;
    $('net').innerHTML=`${fmtB(net)}<small> ↓ ${fmtB(s.net_in||0)} · ↑ ${fmtB(s.net_out||0)}</small>`;
    $('cpu').innerHTML=`${Math.round(s.cpu||0)}<small> %</small>`;
    $('ram').innerHTML=`${ramGB.toFixed(1)}<small> / ${Math.round(ramMax)} GB</small>`;
    if(!document.hidden){                                  // no need to draw charts nobody can see
      spark('cg',H.gpu,100,'#3ddc97'); spark('cn',H.net,Math.max(10240,...H.net),'#ff4d6d');
      spark('cc',H.cpu,100,'#4dd4ff'); spark('cr',H.ram,ramMax,'#b48cff');
    }
  }catch(e){ $('err').textContent='⚠️ Display error: '+e; }
}

let pip=null, pipTimer=null;
async function popOut(){
  if(!('documentPictureInPicture' in window)){ alert('The floating window needs Google Chrome.'); return; }
  if(pip && !pip.closed){ pip.focus(); return; }           // already open
  pip=await documentPictureInPicture.requestWindow({width:460,height:110});
  [...document.styleSheets].forEach(ss=>{ try{ const st=document.createElement('style'); st.textContent=[...ss.cssRules].map(r=>r.cssText).join(''); pip.document.head.appendChild(st);}catch(e){} });
  pip.document.title='Live proof';
  pip.document.body.style.margin='0';
  const m=EL.mini; m.style.display='flex'; pip.document.body.append(m);
  // the floating window is visible, so its timer is not throttled → keeps the numbers live
  pipTimer=pip.setInterval(poll,500);
  poll();
  pip.addEventListener('pagehide',()=>{
    try{ pip.clearInterval(pipTimer); }catch(e){}
    pipTimer=null; pip=null;
    m.style.display='none'; document.body.append(m);
  });
}
document.addEventListener('keydown',e=>{ if(e.key.toLowerCase()==='p'){ e.preventDefault(); popOut(); } });
document.addEventListener('visibilitychange',()=>{ if(!document.hidden) poll(); });
window.addEventListener('focus',poll);
setInterval(poll,500); poll();
</script></body></html>"""

if __name__ == "__main__":
    print("Live proof → http://localhost:5006   (press P in Chrome for the floating mini window)")
    print("First reading:", {k: v for k, v in measure().items() if k != "error"})
    app.run(port=5006, threaded=True)