# inside_the_brain.py — Round 2: a 3D (and 2D) galaxy of meaning.
# Topics: TOPICS below or topics.json. Live: N = new island (recalculates the whole galaxy), V = 2D/3D, [ ] = spacing.
import os, re, json, math, time, hashlib, threading
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
from flask import Flask, request, jsonify, Response
from sentence_transformers import SentenceTransformer
from sklearn.manifold import TSNE

EMB_ID = os.environ.get("EMB_ID", "sentence-transformers/all-MiniLM-L6-v2")
PER_ISLAND = int(os.environ.get("PER_ISLAND", "220"))      # words per island (chosen by the model)
N_BACKGROUND = int(os.environ.get("N_BACKGROUND", "900"))  # grey background haze
NEW_WORDS = int(os.environ.get("NEW_WORDS", "80"))         # words in an island added live

TOPICS = {
    "Medication":  ["paracetamol", "ibuprofen", "antibiotics", "painkiller", "prescription", "pharmacy", "fever", "headache"],
    "Care":        ["nurse", "doctor", "patient", "hospital", "elderly care", "wound care", "blood test", "ambulance"],
    "Logistics":   ["route", "driver", "delivery van", "parcel", "warehouse", "traffic jam", "truck", "GPS"],
    "Office life": ["meeting", "email", "deadline", "printer", "coffee", "PowerPoint", "spreadsheet", "manager"],
    "Technology":  ["computer", "algorithm", "robot", "software", "data", "Wi-Fi", "chatbot", "smartphone"],
    "December":    ["Sinterklaas", "presents", "Christmas", "snow", "Christmas tree", "reindeer", "gingerbread", "candy cane"],
}
if os.path.exists("topics.json"):
    TOPICS = json.load(open("topics.json", encoding="utf-8"))

PALETTE = ["#ff6b8b", "#4dd4ff", "#ffcc4d", "#b48cff", "#5ee6a8", "#ff9f43", "#f472b6",
           "#a3e635", "#38bdf8", "#facc15", "#fb7185", "#2dd4bf", "#c084fc", "#fdba74"]
NAMES = list(TOPICS)
K = len(NAMES)
ANCHORS = [w for ws in TOPICS.values() for w in ws]
ANCHOR_CAT = [ci for ci, ws in enumerate(TOPICS.values()) for _ in ws]
nA = len(ANCHORS)
TOPIC_KEY = hashlib.md5(json.dumps(TOPICS, sort_keys=True).encode()).hexdigest()[:8]
CACHE = f"brain_v4_{EMB_ID.split('/')[-1]}_{PER_ISLAND}_{N_BACKGROUND}_{TOPIC_KEY}.npz"
TSNE_KW = dict(perplexity=30, metric="cosine", random_state=7, n_jobs=-1)

print(f"Loading {EMB_ID} ...")
emb = SentenceTransformer(EMB_ID, device="cpu")

def sphere(k):
    ga, pts = math.pi * (3 - math.sqrt(5)), []
    for i in range(k):
        y = 1 - 2 * (i + 0.5) / k; r = math.sqrt(max(0.0, 1 - y * y)); th = ga * i
        pts.append([math.cos(th) * r, y, math.sin(th) * r])
    return np.array(pts)

def circle(k):
    return np.array([[math.cos(2 * math.pi * i / k), math.sin(2 * math.pi * i / k)] for i in range(k)])

def run_tsne(E_, init, dims):
    init = np.asarray(init, float)[:, :dims].copy()
    init = init / (init[:, 0].std() or 1.0) * 1e-4
    Y = TSNE(n_components=dims, init=init, **TSNE_KW).fit_transform(E_)
    Y = Y - Y.mean(0)
    return Y / np.abs(Y).max()

def build():
    taken = {a.lower() for a in ANCHORS}
    vocab = sorted(w for w in emb.tokenizer.get_vocab() if re.fullmatch(r"[a-z]{4,12}", w))
    print(f"Embedding the model's vocabulary: {len(vocab):,} words (first run only) ...")
    EV_all = emb.encode(vocab, normalize_embeddings=True, batch_size=512)
    EA = emb.encode(ANCHORS, normalize_embeddings=True)
    cent = np.stack([EA[np.array(ANCHOR_CAT) == c].mean(0) for c in range(K)])
    cent /= np.linalg.norm(cent, axis=1, keepdims=True)
    pool = np.array([i for i, w in enumerate(vocab) if w not in taken])
    S = EV_all[pool] @ cent.T
    owner = S.argmax(1)
    isl_idx, isl_cat = [], []
    for c in range(K):
        cand = np.where(owner == c)[0]
        cand = cand[np.argsort(-S[cand, c])][:PER_ISLAND]
        isl_idx += pool[cand].tolist(); isl_cat += [c] * len(cand)
    rest = np.setdiff1d(pool, np.array(isl_idx))
    bg = np.random.default_rng(1).choice(rest, min(N_BACKGROUND, len(rest)), replace=False)
    words = ANCHORS + [vocab[i] for i in isl_idx] + [vocab[i] for i in bg]
    col = ANCHOR_CAT + isl_cat + [-1] * len(bg)
    E = np.vstack([EA, EV_all[isl_idx], EV_all[bg]])
    rng = np.random.default_rng(7)
    V3, V2 = sphere(K), circle(K)
    init3 = np.array([V3[c] + rng.normal(0, .15, 3) if c >= 0 else rng.uniform(-1, 1, 3) for c in col])
    init2 = np.array([V2[c] + rng.normal(0, .15, 2) if c >= 0 else rng.uniform(-1, 1, 2) for c in col])
    print(f"Folding {E.shape[1]} dimensions into 3D and 2D ({len(words):,} words, ~1–3 min) ...")
    P = run_tsne(E, init3, 3)
    P2 = run_tsne(E, init2, 2)
    np.savez(CACHE, words=np.array(words), E=E, P=P, P2=P2, col=np.array(col),
             vocab=np.array(vocab), ev=EV_all.astype(np.float16))
    return words, E, P, P2, col, vocab, EV_all

if os.path.exists(CACHE):
    z = np.load(CACHE)
    WORDS, E, P, P2 = [str(w) for w in z["words"]], z["E"], z["P"], z["P2"]
    COL = [int(c) for c in z["col"]]
    VOCAB, EV = [str(w) for w in z["vocab"]], z["ev"].astype(np.float32)
else:
    WORDS, E, P, P2, COL, VOCAB, EV = build()
    COL = [int(c) for c in COL]

LOCK = threading.Lock()
ANCH = np.array([True] * nA + [False] * (len(WORDS) - nA))
COLORS = [PALETTE[i % len(PALETTE)] for i in range(K)]
RELAY = dict(running=False, dirty=False, version=0, msg="")
print(f"Ready. {len(WORDS):,} words on {K} islands, {E.shape[1]} dimensions each.")

def centroids():
    c = np.array(COL)
    C3 = [P[c == i].mean(0).tolist() if (c == i).any() else [0.0, 0.0, 0.0] for i in range(len(NAMES))]
    C2 = [P2[c == i].mean(0).tolist() if (c == i).any() else [0.0, 0.0] for i in range(len(NAMES))]
    return C3, C2

def nn(v, k=8):
    s = E @ v
    top = np.argsort(-s)[:k]
    w = np.exp(s[top] / 0.03); w /= w.sum()
    return (P[top] * w[:, None]).sum(0), (P2[top] * w[:, None]).sum(0)

def relayout():
    """Recalculate the whole galaxy (3D and 2D) in the background, starting from the current layout."""
    global P, P2
    while True:
        with LOCK:
            RELAY.update(running=True, dirty=False, msg="")
            E0, P0, P20, n = E.copy(), P.copy(), P2.copy(), len(E)
        t0 = time.time()
        print(f"Recalculating the galaxy for {n:,} words ...")
        P3n, P2n = run_tsne(E0, P0, 3), run_tsne(E0, P20, 2)
        with LOCK:
            if len(E) == n:
                P, P2 = P3n, P2n
                RELAY["version"] += 1
                RELAY["msg"] = f"{n:,} words in {time.time() - t0:.0f} s"
                print(f"Galaxy recalculated: {RELAY['msg']}")
                if not RELAY["dirty"]:
                    RELAY["running"] = False
                    return

app = Flask(__name__)

@app.get("/base")
def base():
    with LOCK:
        C3, C2 = centroids()
        return jsonify(words=WORDS, P=np.round(P, 4).tolist(), P2=np.round(P2, 4).tolist(), col=COL,
                       anchor=ANCH.tolist(), names=NAMES, colors=COLORS, centroids=C3, centroids2=C2,
                       dim=int(E.shape[1]), version=RELAY["version"])

@app.get("/layout_status")
def layout_status():
    with LOCK:
        return jsonify(running=RELAY["running"], version=RELAY["version"], msg=RELAY["msg"], n=len(WORDS))

@app.get("/layout")
def layout():
    with LOCK:
        C3, C2 = centroids()
        return jsonify(P=np.round(P, 4).tolist(), P2=np.round(P2, 4).tolist(), centroids=C3, centroids2=C2,
                       version=RELAY["version"])

@app.post("/place")
def place():
    w = request.json["word"].strip()
    e = emb.encode([w], normalize_embeddings=True)[0]
    with LOCK:
        s = E @ e
        top = np.argsort(-s)[:5]
        wts = np.exp(s[top] / 0.03); wts /= wts.sum()
        pos3 = (P[top] * wts[:, None]).sum(0) + np.random.uniform(-0.02, 0.02, 3)
        pos2 = (P2[top] * wts[:, None]).sum(0) + np.random.uniform(-0.02, 0.02, 2)
        aidx = np.where(ANCH)[0]
        near = aidx[np.argsort(-s[aidx])[:3]]          # labeled neighbors: curated island words only
        far = int(aidx[np.argmin(s[aidx])])
        return jsonify(word=w, pos=pos3.tolist(), pos2=pos2.tolist(), cat=COL[int(near[0])],
                       neighbors=[{"i": int(i), "word": WORDS[i], "sim": float(s[i])} for i in near],
                       far={"i": far, "word": WORDS[far], "sim": float(s[far])})

@app.post("/topic")
def topic():
    """Add a new island live: the model picks the words closest in meaning, then the whole galaxy is recalculated."""
    global E, P, P2, ANCH
    j = request.json or {}
    name = str(j.get("name", "")).strip()[:40]
    if not name:
        return jsonify(ok=False, error="Give the topic a name.")
    seeds = [str(w).strip() for w in j.get("words", []) if str(w).strip()][:12] or [name]
    ES = emb.encode(seeds, normalize_embeddings=True)
    c = ES.mean(0); c /= np.linalg.norm(c)
    with LOCK:
        have = set(WORDS) | {s.lower() for s in seeds}
        cand = [int(i) for i in np.argsort(-(EV @ c)) if VOCAB[i] not in have][:NEW_WORDS]
        new_words = seeds + [VOCAB[i] for i in cand]
        NE = np.vstack([ES, EV[cand]]) if cand else ES
        c3, c2 = nn(c)                                           # quick first placement, next to related words
        rng = np.random.default_rng(len(NAMES))
        pos3, pos2 = [], []
        for v in NE:
            a, b = nn(v)
            pos3.append(c3 + 0.35 * (a - c3) + rng.normal(0, 0.02, 3))
            pos2.append(c2 + 0.35 * (b - c2) + rng.normal(0, 0.02, 2))
        pos3, pos2 = np.array(pos3), np.array(pos2)
        k = len(NAMES)
        NAMES.append(name); COLORS.append(PALETTE[k % len(PALETTE)])
        WORDS.extend(new_words); COL.extend([k] * len(new_words))
        E = np.vstack([E, NE]); P = np.vstack([P, pos3]); P2 = np.vstack([P2, pos2])
        flags = [True] * len(seeds) + [False] * len(cand)
        ANCH = np.concatenate([ANCH, np.array(flags)])
        if RELAY["running"]:
            RELAY["dirty"] = True
        else:
            RELAY["running"] = True
            threading.Thread(target=relayout, daemon=True).start()
        return jsonify(ok=True, cat=k, name=name, color=COLORS[k], centroid=pos3.mean(0).tolist(),
                       centroid2=pos2.mean(0).tolist(), words=new_words, P=np.round(pos3, 4).tolist(),
                       P2=np.round(pos2, 4).tolist(), anchor=flags, version=RELAY["version"])

@app.get("/")
def index():
    return Response(PAGE, mimetype="text/html")

PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Inside the AI Brain</title>
<style>
:root{--fg:#eef2ff;--muted:#8b93b8;--card:#18203a;--acc:#ffcc4d}
body{margin:0;color:var(--fg);font-family:system-ui,-apple-system,sans-serif;height:100vh;overflow:hidden;
  background:radial-gradient(ellipse at center,#151b3d 0%,#05070f 75%)}
canvas{position:fixed;inset:0;cursor:grab}
canvas:active{cursor:grabbing}
#title{position:fixed;top:28px;left:44px;font-size:44px;font-weight:700;pointer-events:none}
#sub{position:fixed;top:86px;left:44px;font-size:22px;color:var(--muted);pointer-events:none}
#toast{position:fixed;top:28px;left:50%;transform:translateX(-50%);background:#0b1020ee;border:3px solid var(--acc);border-radius:16px;
  padding:12px 26px;font-size:26px;font-weight:800;opacity:0;transition:opacity .4s;pointer-events:none;white-space:nowrap}
#toast.show{opacity:1}
#center{position:fixed;inset:0;display:none;flex-direction:column;align-items:center;justify-content:center;pointer-events:none}
.pw{font-size:96px;font-weight:800;padding:10px 44px;border:4px solid var(--acc);border-radius:24px;background:#0b1020cc;animation:pulse 1.2s infinite}
@keyframes pulse{50%{border-color:#ffcc4d33}}
.pq{font-size:30px;color:var(--muted);margin-top:26px}
#panel{position:fixed;right:36px;top:50%;transform:translateY(-50%);width:440px;background:#0b1020ee;border:1px solid #2a3560;border-radius:22px;padding:26px 30px;display:none;box-shadow:0 10px 50px #000a}
.pt{font-size:44px;font-weight:800}
.pi{font-size:21px;color:var(--muted);margin:6px 0 16px}
.chip{display:inline-block;width:14px;height:14px;border-radius:50%;margin-right:10px;vertical-align:middle}
.nr{margin:16px 0}
.nl{display:flex;justify-content:space-between;font-size:26px;font-weight:700}
.track{height:16px;background:#1e2748;border-radius:8px;overflow:hidden;margin-top:7px}
.fill{height:100%;width:0;border-radius:8px;transition:width 1.1s cubic-bezier(.2,.8,.2,1)}
.sep{border-top:1px dashed #2a3560;margin:18px 0 4px}
#ask{position:fixed;left:50%;bottom:40px;transform:translateX(-50%);background:var(--card);border-radius:18px;padding:20px 30px;font-size:30px;display:none;box-shadow:0 10px 50px #000a;z-index:5}
#ask .al{font-size:20px;color:var(--muted);margin-bottom:8px}
input{font:inherit;background:#0b1020;color:var(--fg);border:2px solid #2a3560;border-radius:12px;padding:8px 14px;width:620px}
#mode{position:fixed;top:30px;right:40px;font-size:22px;font-weight:800;color:var(--muted);border:2px solid #2a3560;border-radius:12px;padding:6px 14px;pointer-events:none}
.hint{position:fixed;bottom:4px;right:12px;font-size:12px;color:#3a4266;pointer-events:none}
</style></head><body>
<canvas id="c"></canvas>
<div id="title">Inside the AI brain</div><div id="sub"></div><div id="mode">🌌 3D</div>
<div id="toast"></div>
<div id="center"></div><div id="panel"></div>
<div id="ask"><div class="al" id="asklabel"></div><input id="aw"></div>
<div class="hint">Space/→ form galaxy · land word · G add word · N new island · V 2D/3D · [ ] spacing · 1–8 presets · drag rotate (2D: pan) · shift+drag pan · scroll/pinch zoom · click word fly · R auto-rotate · Z reset · X clear</div>
<script>
const PRESETS=["The doctor's handwriting was so bad that even the","pharmacist","insulin","courier","ChatGPT","Monday morning","Santa Claus","oliebollen"];
const $=id=>document.getElementById(id), cv=$('c'), ctx=cv.getContext('2d');
let W,H; function resize(){const r=devicePixelRatio||1;W=innerWidth;H=innerHeight;cv.width=W*r;cv.height=H*r;cv.style.width=W+'px';cv.style.height=H+'px';ctx.setTransform(r,0,0,r,0,0);}
addEventListener('resize',resize); resize();
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const hex=h=>[parseInt(h.slice(1,3),16),parseInt(h.slice(3,5),16),parseInt(h.slice(5,7),16)];
const rgba=(c,a)=>`rgba(${c[0]},${c[1]},${c[2]},${a})`;
const ease=t=>t<.5?4*t*t*t:1-Math.pow(-2*t+2,3)/2;
const clamp=x=>Math.max(0,Math.min(1,x));
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
const lerp3=(a,b,t)=>[a[0]+(b[0]-a[0])*t,a[1]+(b[1]-a[1])*t,a[2]+(b[2]-a[2])*t];
const lerp2=(a,b,t)=>[a[0]+(b[0]-a[0])*t,a[1]+(b[1]-a[1])*t];
const NEUTRAL=[110,125,200], D0=3.0, TAU=Math.PI*2;
let D,RGB,start,born,relay=null,morph=0,morphing=false,structured=false,labelA=0,ay=0,ax=0.35,spot=0,offX=0;
let spread=0.8, flat=0, flatTarget=0;
const cam={t:[0,0,0],d:D0}, goal={t:[0,0,0],d:D0};
let added=[],current=null,pending=null,panelOn=false,askCb=null,toastT=null;
let autoRotate=true,dragging=false,moved=0,lastX=0,lastY=0,lastInteract=0,lastPos=null,S3=[],S2=[];

function rotY(v,a){const c=Math.cos(a),s=Math.sin(a);return[c*v[0]+s*v[2],v[1],-s*v[0]+c*v[2]];}
function rotX(v,a){const c=Math.cos(a),s=Math.sin(a);return[v[0],c*v[1]-s*v[2],s*v[1]+c*v[2]];}
function proj(p){const v=rotX(rotY([p[0]-cam.t[0],p[1]-cam.t[1],p[2]-cam.t[2]],ay),ax);const z=v[2]+cam.d;if(z<0.08)return null;
  const f=Math.min(W,H)*1.25;return{x:W/2+offX+v[0]*f/z,y:H/2-v[1]*f/z,s:f/z};}
function unproj(v){const w=rotY(rotX(v,-ax),-ay);return[w[0]+cam.t[0],w[1]+cam.t[1],w[2]+cam.t[2]];}
async function post(u,b){const r=await fetch(u,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)});return r.json();}
function randSphere(){let v;do{v=[Math.random()*2-1,Math.random()*2-1,Math.random()*2-1];}while(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]>1);return v.map(x=>x*1.1);}
function toast(t,ms=3500){ const el=$('toast'); el.textContent=t; el.classList.add('show'); clearTimeout(toastT); toastT=setTimeout(()=>el.classList.remove('show'),ms); }
function homeDist(){ return D0*(1+spread*0.5); }

// display position of a raw point: island spacing + 3D/2D blend
function disp(r3,r2,c){
  const t3=c>=0&&S3[c]?[r3[0]+S3[c][0],r3[1]+S3[c][1],r3[2]+S3[c][2]]:r3;
  const t2=c>=0&&S2[c]?[r2[0]+S2[c][0],r2[1]+S2[c][1],0]:[r2[0],r2[1],0];
  return flat>0.001?lerp3(t3,t2,flat):t3;
}

async function init(){
  D=await (await fetch('/base')).json(); RGB=D.colors.map(hex);
  start=D.P.map(randSphere); born=new Array(D.P.length).fill(0);
  goal.d=cam.d=homeDist();
  $('sub').textContent=`${D.words.length.toLocaleString('en-US')} words. Random. No meaning yet.`;
  requestAnimationFrame(frame);
}
function startMorph(){ if(structured||morphing) return; morphing=true; setSub(); }
function setSub(){ $('sub').textContent=flatTarget?`The same ${D.dim}-dimensional meaning, flattened into a 2D map.`
                                                  :`Every word is a point in ${D.dim}-dimensional space. Similar meaning → close together.`; }

function frame(){
  requestAnimationFrame(frame);
  const now=performance.now();
  flat+=(flatTarget-flat)*0.05;
  if(flatTarget){ ax+=(0-ax)*0.08; ay+=(Math.round(ay/TAU)*TAU-ay)*0.08; }
  else if(autoRotate&&!dragging&&now-lastInteract>4000) ay+=cam.d<2?0.0007:0.002;
  for(let k=0;k<3;k++) cam.t[k]+=(goal.t[k]-cam.t[k])*0.035;
  cam.d+=(goal.d-cam.d)*0.035;
  offX+=((panelOn?-W*0.14:0)-offX)*0.05;
  if(morphing){morph=Math.min(1,morph+0.007); if(morph>=1){morphing=false;structured=true;}}
  labelA+=((structured?1:0)-labelA)*0.04;
  spot+=((current&&current.arrived?1:0)-spot)*0.05;
  const kr=relay?ease(clamp((now-relay.t0)/2500)):1;
  const nc=D.names.length, Lab=[];
  for(let c=0;c<nc;c++){
    const a3=relay&&relay.c3[c]?lerp3(relay.c3[c],D.centroids[c],kr):D.centroids[c];
    const a2=relay&&relay.c2[c]?lerp2(relay.c2[c],D.centroids2[c],kr):D.centroids2[c];
    S3[c]=[a3[0]*spread,a3[1]*spread,a3[2]*spread]; S2[c]=[a2[0]*spread,a2[1]*spread];
    Lab[c]=lerp3([a3[0]*(1+spread),a3[1]*(1+spread),a3[2]*(1+spread)],[a2[0]*(1+spread),a2[1]*(1+spread),0],flat);
  }
  const e=ease(morph), n=D.P.length, pos=new Array(n), focus=current?current.cat:-99;
  const nb=new Set(current?current.neighbors.map(x=>x.i):[]);
  ctx.clearRect(0,0,W,H);
  ctx.globalCompositeOperation='lighter';
  for(let i=0;i<n;i++){
    const r3=relay&&relay.f3[i]?lerp3(relay.f3[i],D.P[i],kr):D.P[i];
    const r2=relay&&relay.f2[i]?lerp2(relay.f2[i],D.P2[i],kr):D.P2[i];
    let p=disp(r3,r2,D.col[i]), m;
    if(born[i]){ const k=clamp((now-born[i])/2200); if(k<1) p=lerp3(start[i],p,ease(k)); m=1; }
    else { if(morph<1) p=lerp3(start[i],p,e); m=e; }
    pos[i]=p;
    const q=proj(p); if(!q) continue;
    const ci=D.col[i], c=ci>=0?RGB[ci]:NEUTRAL, mm=ci>=0?m:0, anchor=D.anchor[i];
    const col=[0,1,2].map(j=>Math.round(NEUTRAL[j]+(c[j]-NEUTRAL[j])*mm));
    let a=anchor?0.95:(ci>=0?0.7:0.3); if(ci!==focus) a*=1-0.75*spot;
    const rad=Math.min(9,Math.max(0.8,q.s*(anchor?0.011:0.005)));
    ctx.fillStyle=rgba(col,a); ctx.beginPath(); ctx.arc(q.x,q.y,rad,0,6.2832); ctx.fill();
  }
  if(relay&&kr>=1) relay=null;
  lastPos=pos;
  ctx.globalCompositeOperation='source-over';
  if(labelA>0.01){
    ctx.textAlign='center';
    D.names.forEach((nm,ci)=>{const q=proj(Lab[ci]); if(!q) return;
      const fs=Math.max(20,Math.min(50,q.s*0.12)); ctx.font=`800 ${fs}px system-ui`;
      ctx.fillStyle=rgba(RGB[ci],0.45*labelA*(ci===focus?1:1-0.6*spot)); ctx.fillText(nm.toUpperCase(),q.x,q.y-fs*1.2);});
    ctx.textAlign='left';
    for(let i=0;i<n;i++){ if(!D.anchor[i]) continue; if(spot>0.3&&nb.has(i)) continue;
      const q=proj(pos[i]); if(!q) continue;
      const fs=Math.max(12,Math.min(24,q.s*0.045)); ctx.font=`500 ${fs}px system-ui`;
      ctx.fillStyle=`rgba(225,230,255,${0.85*labelA*(D.col[i]===focus?1:1-0.7*spot)})`; ctx.fillText(D.words[i],q.x+9,q.y+5);}
  }
  added.forEach(a=>{ const t=ease(Math.min(1,(now-a.t0)/1800)); a.target=disp(a.to3,a.to2,a.cat); a.p=lerp3(a.from,a.target,t); a.arrived=t>=1; });
  if(current&&current.arrived) drawLinks(current,pos,now);
  added.forEach(a=>drawWord(a,a===current));
}
function drawLinks(a,pos,now){
  const q0=proj(a.p); if(!q0) return;
  a.neighbors.forEach((n,k)=>{
    const q=proj(pos[n.i]); if(!q) return;
    const al=clamp((now-a.t0-1800-k*300)/500); if(al<=0) return;
    const c=RGB[D.col[n.i]]||NEUTRAL;
    ctx.globalAlpha=al;
    ctx.strokeStyle=rgba(c,0.9); ctx.lineWidth=3; ctx.beginPath(); ctx.moveTo(q0.x,q0.y); ctx.lineTo(q.x,q.y); ctx.stroke();
    ctx.fillStyle=rgba(c,1); ctx.beginPath(); ctx.arc(q.x,q.y,7,0,6.2832); ctx.fill();
    const pct=Math.round(n.sim*100)+'%';
    ctx.font='700 24px system-ui'; const tw=ctx.measureText(n.word).width;
    ctx.font='800 24px system-ui'; const pw=ctx.measureText(pct).width;
    const bw=tw+pw+42, bh=42, bx=q.x+14, by=q.y-bh/2;
    ctx.fillStyle='rgba(11,16,32,.92)'; ctx.strokeStyle=rgba(c,1); ctx.lineWidth=2;
    ctx.beginPath(); ctx.roundRect(bx,by,bw,bh,12); ctx.fill(); ctx.stroke();
    ctx.textAlign='left'; ctx.font='700 24px system-ui'; ctx.fillStyle='#fff'; ctx.fillText(n.word,bx+14,by+29);
    ctx.font='800 24px system-ui'; ctx.fillStyle='#ffcc4d'; ctx.fillText(pct,bx+28+tw,by+29);
    ctx.globalAlpha=1;
  });
}
function drawWord(a,cur){
  const q=proj(a.p); if(!q) return; const c=RGB[a.cat]||NEUTRAL;
  const R=Math.max(10,Math.min(60,q.s*0.06))*(cur?1:0.6);
  const g=ctx.createRadialGradient(q.x,q.y,0,q.x,q.y,R);
  g.addColorStop(0,'rgba(255,255,255,1)'); g.addColorStop(0.25,rgba(c,0.9)); g.addColorStop(1,rgba(c,0));
  ctx.fillStyle=g; ctx.beginPath(); ctx.arc(q.x,q.y,R,0,6.2832); ctx.fill();
  const fs=cur?Math.max(30,Math.min(64,q.s*0.09)):18;
  ctx.font=`800 ${fs}px system-ui`; ctx.textAlign='center'; ctx.fillStyle=cur?'#fff':'rgba(220,225,255,.8)';
  const label=a.word.length>26?a.word.slice(0,24)+'…':a.word;
  ctx.fillText(label,q.x,q.y-R*0.6-10);
}
function bar(word,sim,color){
  return `<div class="nr"><div class="nl"><span><span class="chip" style="background:${color}"></span>${esc(word)}</span>
    <span style="color:var(--acc)">${Math.round(sim*100)}%</span></div>
    <div class="track"><div class="fill" style="background:${color}" data-w="${Math.max(0,sim)*100}"></div></div></div>`;
}
function showPanel(r){
  const c=D.colors[r.cat];
  $('panel').innerHTML=`<div class="pt" style="font-size:${r.word.length>20?28:44}px">${esc(r.word)}</div>
    <div class="pi"><span class="chip" style="background:${c}"></span>lands on the <b style="color:${c}">${esc(D.names[r.cat].toUpperCase())}</b> island</div>
    <div class="pi" style="margin:0">Closest in meaning:</div>`+
    r.neighbors.map(n=>bar(n.word,n.sim,D.colors[D.col[n.i]])).join('')+
    `<div class="sep"></div><div class="pi" style="margin:8px 0 0">Far away:</div>`+bar(r.far.word,r.far.sim,D.colors[D.col[r.far.i]]);
  $('panel').style.display='block'; panelOn=true;
  setTimeout(()=>document.querySelectorAll('#panel .fill').forEach(f=>f.style.width=f.dataset.w+'%'),60);
}
function hidePanel(){ $('panel').style.display='none'; panelOn=false; }

async function prepare(word){
  word=word.trim(); if(!word||!D) return; startMorph(); hidePanel();
  pending=await post('/place',{word});
  const big=word.length>20;
  $('center').innerHTML=`<div class="pw" style="font-size:${big?52:96}px;max-width:80vw;text-align:center">${esc(word)}</div><div class="pq">Where will it land? Point at the island! 👉</div>`;
  $('center').style.display='flex';
}
function land(){
  if(!pending) return; const r=pending; pending=null; $('center').style.display='none';
  const from=unproj([0,0,0.5-cam.d]);
  const a={word:r.word,cat:r.cat,from,to3:r.pos,to2:r.pos2,p:from,t0:performance.now(),neighbors:r.neighbors};
  added.push(a); current=a; goal.t=disp(r.pos,r.pos2,r.cat); goal.d=1.35*(1+spread*0.3);
  setTimeout(()=>{ if(current===a) showPanel(r); },1900);
}

// ---- live islands + full recalculation ----
async function addTopic(text){
  let name=text, words=[]; const k=text.indexOf(':');
  if(k>=0){ name=text.slice(0,k); words=text.slice(k+1).split(',').map(s=>s.trim()).filter(Boolean); }
  name=name.trim(); if(!name) return;
  startMorph(); toast(`🏝️ Building island “${name}”…`);
  const r=await post('/topic',{name,words});
  if(!r.ok){ toast('⚠️ '+(r.error||'Could not build the island')); return; }
  D.names.push(r.name); D.colors.push(r.color); RGB.push(hex(r.color));
  D.centroids.push(r.centroid); D.centroids2.push(r.centroid2);
  const from=unproj([0,0,0.6-cam.d]), now=performance.now();
  r.words.forEach((w,i)=>{ D.words.push(w); D.P.push(r.P[i]); D.P2.push(r.P2[i]); D.col.push(r.cat); D.anchor.push(r.anchor[i]);
    start.push(from.slice()); born.push(now+i*18); });
  current=null; hidePanel(); lastInteract=now;
  S3[r.cat]=r.centroid.map(v=>v*spread); S2[r.cat]=r.centroid2.map(v=>v*spread);
  goal.t=disp(r.centroid,r.centroid2,r.cat); goal.d=1.7*(1+spread*0.3);
  toast(`🏝️ New island: ${r.name} · ${r.words.length} words chosen by the model. Recalculating the whole brain…`,8000);
  watchLayout(r.version);
}
let watching=false;
async function watchLayout(v0){
  if(watching) return; watching=true;
  try{
    for(;;){
      await sleep(1500);
      const s=await (await fetch('/layout_status')).json();
      if(s.running||s.version<=v0) continue;
      const L=await (await fetch('/layout')).json();
      if(L.P.length!==D.P.length){ v0=L.version; continue; }
      applyLayout(L); toast(`🧠 Brain reorganized: ${s.msg}`,5000); break;
    }
  } finally { watching=false; }
}
function applyLayout(L){
  const now=performance.now(), n=D.P.length;
  const f3=D.P.map(p=>p.slice()), f2=D.P2.map(p=>p.slice());
  relay={t0:now,f3,f2,c3:D.centroids.map(c=>c.slice()),c2:D.centroids2.map(c=>c.slice())};
  D.P=L.P; D.P2=L.P2; D.centroids=L.centroids; D.centroids2=L.centroids2;
  for(let i=0;i<n;i++) if(born[i]&&now-born[i]>2200) born[i]=0;
}

// ---- 2D / 3D and spacing ----
function toggleFlat(){
  flatTarget=flatTarget?0:1;
  $('mode').textContent=flatTarget?'🗺️ 2D':'🌌 3D';
  toast(flatTarget?'🗺️ 2D view: the same words, flattened into a map':'🌌 3D view');
  setSub(); goal.t=[0,0,0]; goal.d=homeDist()*(flatTarget?1.15:1); lastInteract=performance.now();
}
function setSpread(v){ spread=Math.max(0,Math.min(2,Math.round(v*10)/10)); toast(`↔️ Space between islands: ${spread.toFixed(1)}`,1800); goal.d=homeDist(); }

function zoomOut(){ goal.t=[0,0,0]; goal.d=homeDist()*(flatTarget?1.15:1); }
function openAsk(label,placeholder,cb){ $('asklabel').textContent=label; const i=$('aw'); i.value=''; i.placeholder=placeholder; askCb=cb; $('ask').style.display='block'; i.focus(); }
function closeAsk(){ $('ask').style.display='none'; $('aw').blur(); askCb=null; }
$('aw').onkeydown=e=>{ if(e.key==='Enter'){ const v=e.target.value, cb=askCb; closeAsk(); if(cb&&v.trim()) cb(v); } if(e.key==='Escape') closeAsk(); };

document.addEventListener('keydown',e=>{
  if(e.target.tagName==='INPUT') return;
  const k=e.key.toLowerCase();
  if(k===' '||k==='arrowright'||k==='pagedown'){ e.preventDefault(); if(!structured&&!morphing) startMorph(); else land(); }
  else if(k==='g'){ e.preventDefault(); openAsk("The room's word:","e.g. insulin",prepare); }
  else if(k==='n'){ e.preventDefault(); openAsk('New island (name: a few words):','Sports: football, tennis, cycling',addTopic); }
  else if(k==='v') toggleFlat();
  else if(k==='[') setSpread(spread-0.2);
  else if(k===']') setSpread(spread+0.2);
  else if(/^[1-9]$/.test(k)&&PRESETS[+k-1]) prepare(PRESETS[+k-1]);
  else if(k==='z') zoomOut();
  else if(k==='x'){ added=[]; current=null; pending=null; $('center').style.display='none'; hidePanel(); zoomOut(); }
  else if(k==='r') autoRotate=!autoRotate;
  else if(k==='arrowup'||k==='+'||k==='='){ e.preventDefault(); goal.d=Math.max(0.5,goal.d*0.8); }
  else if(k==='arrowdown'||k==='-'){ e.preventDefault(); goal.d=Math.min(8,goal.d*1.25); }
  else if(k==='escape') closeAsk();
});
// ---- Mouse / trackpad: drag = rotate (2D: pan), shift+drag = pan, scroll/pinch = zoom, click = fly to word ----
cv.addEventListener('pointerdown',e=>{ dragging=true; moved=0; lastX=e.clientX; lastY=e.clientY; cv.setPointerCapture(e.pointerId); });
cv.addEventListener('pointermove',e=>{
  if(!dragging) return;
  const dx=e.clientX-lastX, dy=e.clientY-lastY; moved+=Math.abs(dx)+Math.abs(dy);
  if(e.shiftKey||flatTarget){ const s=cam.d/(Math.min(W,H)*1.25), w=rotY(rotX([-dx*s,dy*s,0],-ax),-ay);
    for(let k=0;k<3;k++){ goal.t[k]+=w[k]; cam.t[k]+=w[k]; } }
  else { ay+=dx*0.005; ax=Math.max(-1.4,Math.min(1.4,ax+dy*0.005)); }
  lastX=e.clientX; lastY=e.clientY; lastInteract=performance.now();
});
cv.addEventListener('pointerup',e=>{ dragging=false; lastInteract=performance.now(); if(moved<6) flyTo(e.clientX,e.clientY); });
addEventListener('wheel',e=>{ e.preventDefault();
  const k=e.ctrlKey?0.012:0.0015;
  goal.d=Math.max(0.5,Math.min(8,goal.d*Math.exp(e.deltaY*k))); lastInteract=performance.now(); },{passive:false});
function flyTo(x,y){
  if(!lastPos||!structured) return;
  let best=null, bd=30*30;
  const cands=[]; for(let i=0;i<lastPos.length;i++) if(D.anchor[i]) cands.push(lastPos[i]);
  added.forEach(a=>cands.push(a.p));
  for(const p of cands){ const q=proj(p); if(!q) continue; const d=(q.x-x)**2+(q.y-y)**2; if(d<bd){ bd=d; best=p; } }
  if(best){ goal.t=best.slice(); goal.d=Math.min(goal.d,1.4*(1+spread*0.3)); lastInteract=performance.now(); }
}
init();
</script></body></html>"""

if __name__ == "__main__":
    app.run(port=5001, threaded=True)