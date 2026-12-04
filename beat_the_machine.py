# beat_the_machine.py — Round 1 "Beat the Machine": local next-word prediction
import os
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
import re, random
from functools import lru_cache
import torch
from flask import Flask, request, jsonify, Response
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = os.environ.get("MODEL_ID", "HuggingFaceTB/SmolLM3-3B-Base")
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
DTYPE = torch.float16 if DEVICE != "cpu" else torch.float32

print(f"Loading {MODEL_ID} on {DEVICE} ...")
tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=DTYPE).to(DEVICE).eval()
VOCAB = len(tok)
print(f"Ready. Vocabulary size N = {VOCAB:,}")

def show(i):
    s = tok.decode([i])
    s = s.replace("\n", "↵").strip()
    return s if s else "␣"

# Random real tokens for the "cloud" (word-like ones look best)
_ids = random.sample(range(VOCAB), min(VOCAB, 40000))
WALL = [w for w in (tok.decode([i]).strip() for i in _ids) if re.fullmatch(r"[A-Za-z]{3,12}", w)][:2500]

@lru_cache(maxsize=64)
@torch.no_grad()
def probs(text):
    ids = tok(text.rstrip(), return_tensors="pt").input_ids.to(DEVICE)
    logits = model(ids).logits[0, -1, :VOCAB].float()
    return torch.softmax(logits, dim=-1).cpu()

app = Flask(__name__)

@app.post("/predict")
def predict():
    p = probs(request.json["text"].rstrip())
    top = torch.topk(p, 20)
    return jsonify(vocab=VOCAB, wall=WALL,
                   top=[{"token": show(i), "p": v} for v, i in zip(top.values.tolist(), top.indices.tolist())])

@app.post("/rank")
def rank():
    text, word = request.json["text"].rstrip(), request.json["word"].strip()
    p = probs(text)
    pieces = tok.encode(" " + word, add_special_tokens=False)
    i = pieces[0]
    r = int((p > p[i]).sum().item()) + 1
    return jsonify(word=word, rank=r, p=p[i].item(), vocab=VOCAB, pieces=len(pieces), first=show(i))

@app.post("/dice")
@torch.no_grad()
def dice():
    text = request.json["text"].rstrip()
    t = float(request.json.get("temperature", 1.2))
    enc = tok(text, return_tensors="pt").to(DEVICE)
    outs = []
    for _ in range(3):
        kw = dict(max_new_tokens=14, pad_token_id=tok.eos_token_id)
        kw.update(dict(do_sample=True, temperature=t, top_k=0, top_p=0.98) if t > 0 else dict(do_sample=False))
        g = model.generate(**enc, **kw)
        s = tok.decode(g[0, enc.input_ids.shape[1]:], skip_special_tokens=True)
        outs.append(re.split(r"[.!?\n]", s)[0].strip() or "…")
    return jsonify(outs=outs)

@app.get("/")
def index():
    return Response(PAGE, mimetype="text/html")

PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Beat the Machine</title>
<style>
:root{--bg:#0b1020;--fg:#eef2ff;--muted:#8b93b8;--acc:#ffcc4d;--acc2:#4dd4ff;--card:#18203a}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font-family:system-ui,-apple-system,"Segoe UI",sans-serif;height:100vh;overflow:hidden}
#wall{position:fixed;inset:0;opacity:0;transition:opacity 1s;pointer-events:none}
#wall.on{opacity:1}
#score{position:fixed;top:18px;right:28px;font-size:24px;color:var(--muted)}
#score b{color:var(--fg);font-size:30px}
#top{position:relative;padding:56px 64px 0}
#sentence{font-size:58px;font-weight:700;line-height:1.2;max-width:1400px}
.blank{color:var(--acc);border-bottom:6px solid var(--acc);padding:0 .3em;animation:blink 1.2s infinite}
@keyframes blink{50%{opacity:.35}}
#stage{position:relative;padding:36px 64px}
.big{font-size:150px;font-weight:800;color:var(--acc);font-variant-numeric:tabular-nums;line-height:1}
.sub{font-size:34px;color:var(--muted);margin:10px 0}
.grid{display:grid;grid-template-columns:repeat(5,1fr);gap:18px;margin-top:16px}
.card{background:var(--card);border-radius:16px;padding:24px 10px;text-align:center;font-size:36px;font-weight:600;opacity:0;transform:rotateY(90deg);animation:flip .5s forwards}
@keyframes flip{to{opacity:1;transform:none}}
.row{display:flex;align-items:center;gap:22px;margin:16px 0;font-size:44px}
.lbl{width:320px;text-align:right;font-weight:700}
.row:first-child .lbl{color:var(--acc)}
.bar{height:60px;width:0;background:linear-gradient(90deg,var(--acc2),var(--acc));border-radius:10px;transition:width 1.4s cubic-bezier(.2,.8,.2,1)}
.pct{color:var(--muted);font-variant-numeric:tabular-nums}
#guess{position:fixed;left:50%;bottom:50px;transform:translateX(-50%);background:var(--card);border-radius:20px;padding:26px 40px;font-size:34px;display:none;text-align:center;box-shadow:0 10px 50px #000a;min-width:560px}
input{font:inherit;background:var(--bg);color:var(--fg);border:2px solid #2a3560;border-radius:12px;padding:10px 16px;width:100%}
#entry{position:fixed;bottom:18px;left:64px;right:64px;font-size:22px;opacity:0;transition:opacity .3s}
#entry:focus-within{opacity:1}
.line{font-size:42px;margin:22px 0;opacity:0;animation:fade .6s forwards}
@keyframes fade{to{opacity:1}}
.hint{position:fixed;bottom:4px;right:12px;font-size:12px;color:#3a4266}
.twins{display:grid;grid-template-columns:1fr 1fr;gap:56px;margin-top:10px}
.ts{font-size:36px;font-weight:700;line-height:1.3;min-height:3.2em;margin-bottom:16px}
.hl{color:var(--acc);text-decoration:underline;text-underline-offset:6px}
.row.sm{font-size:30px;margin:10px 0;gap:16px}
.row.sm .lbl{width:210px}
.row.sm .bar{height:42px}
/* ---- Intro / instructions screen ---- */
#intro{position:fixed;inset:0;z-index:20;background:var(--bg);display:flex;flex-direction:column;justify-content:center;padding:0 120px;cursor:pointer}
#intro.hide{display:none}
#intro h1{font-size:110px;margin:0;color:var(--acc);line-height:1}
#intro .tag{font-size:40px;color:var(--muted);margin:14px 0 40px}
#intro ol{list-style:none;padding:0;margin:0;counter-reset:s}
#intro li{counter-increment:s;font-size:40px;line-height:1.3;margin:20px 0;display:flex;gap:28px;align-items:baseline;opacity:0;animation:fade .6s forwards}
#intro li::before{content:counter(s);flex:none;width:64px;height:64px;border-radius:50%;background:var(--card);color:var(--acc2);font-weight:800;display:flex;align-items:center;justify-content:center;font-size:36px}
#intro li:nth-child(2){animation-delay:.3s}
#intro li:nth-child(3){animation-delay:.6s}
#intro li:nth-child(4){animation-delay:.9s}
#intro b{color:var(--acc)}
#intro .vs{margin-top:44px;font-size:52px;font-weight:800}
#intro .go{margin-top:30px;font-size:26px;color:var(--muted);animation:blink 1.6s infinite}
</style></head><body>
<div id="intro">
  <h1>Beat the Machine 🤖</h1>
  <div class="tag">Can this room predict the next word better than an AI?</div>
  <ol>
    <li><span>One <b>volunteer</b> thinks of a sentence and keeps the ending secret 🤫</span></li>
    <li><span>They tell us only the <b>beginning</b>. We type it in.</span></li>
    <li><span><b>The room</b> guesses the next word, then <b>the AI</b> shows its prediction.</span></li>
    <li><span>The volunteer reveals the real word. A correct guess scores <b>1 point</b>. If both are right, both score 🏆</span></li>
  </ol>
  <div class="vs">🙋 Room &nbsp;vs&nbsp; Machine 🤖</div>
  <div class="go">Press Space to start</div>
</div>
<canvas id="wall"></canvas>
<div id="score">Room <b id="sr">0</b> : <b id="sm">0</b> Machine</div>
<div id="top"><div id="sentence"></div></div>
<div id="stage"><div class="sub">Press T to type a sentence, 1–8 for a preset, or V for twin sentences.</div></div>
<div id="guess"></div>
<div id="entry"><input id="txt" placeholder="Type a sentence, press Enter"></div>
<div class="hint">1–8 presets · →/Space next · ← back · G rank a guess · V twins · D dice 🎲 · C dice 🧊 · R/M score · T type · I rules · Esc close</div>
<script>
const PRESETS=[
 "Sorry, I think you're still on",                                   // 1 warm-up
 "The doctor's handwriting was so bad that even the",               // 2 main funnel
 "Yesterday we visited Google, KPMG and",                           // 3 callback → Round 3
 "Our new AI assistant accidentally",                               // 4 dice
 "In the Netherlands, it is completely normal to eat bread with",   // 5 spare: hagelslag
 "Tonight, Dutch children put their shoe next to the",              // 6 spare: Sinterklaas
 "Dear Sinterklaas, this year I would really like",                 // 7 spare dice
 "This meeting could have been an"];                                // 8 spare warm-up
const TWINS=[
 ["At the hospital, they gave me a shot of","At the bar, they gave me a shot of"],
 ["The pharmacist checked the best route for the","The driver checked the best route for the"],
 ["After fishing in the river all day, I was at the bank and counted the","After getting my salary, I was at the bank and counted the"]];
const $=id=>document.getElementById(id);
const fmt=n=>n.toLocaleString('en-US');
const esc=s=>s.replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const pct=p=>p>=0.1?(p*100).toFixed(0)+'%':p>=0.001?(p*100).toFixed(1)+'%':(p*100).toPrecision(2)+'%';
let data=null,text="",stage=-1,score={r:0,m:0},wallOn=false,twinIdx=-1,twinData=null;
async function post(u,b){const r=await fetch(u,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)});return r.json();}
function shuffle(a){a=a.slice();for(let i=a.length-1;i>0;i--){const j=Math.floor(Math.random()*(i+1));[a[i],a[j]]=[a[j],a[i]];}return a;}

async function load(t){
  text=t.trim(); if(!text) return;
  $('sentence').innerHTML=esc(text)+' <span class="blank">&nbsp;?&nbsp;</span>';
  $('stage').innerHTML='<div class="sub">…</div>';
  data=await post('/predict',{text}); setStage(0);
}
function setStage(s){
  stage=s; hideGuess(); wallOn=(s===1); $('wall').classList.toggle('on',wallOn); if(wallOn) startWall();
  const st=$('stage');
  if(s===0) st.innerHTML='<div class="sub">What comes next? Shout it out! 🗣️</div>';
  if(s===1){ st.innerHTML='<div class="big" id="cnt">0</div><div class="sub">possible next pieces the model can choose from.<br>Still sure? 🤔</div>'; countUp(data.vocab); }
  if(s===2){ st.innerHTML='<div class="sub">The model narrowed it down to these 20. Guess again!</div><div class="grid">'+
      shuffle(data.top).map((t,i)=>`<div class="card" style="animation-delay:${i*70}ms">${esc(t.token)}</div>`).join('')+'</div>'; }
  if(s===3){
    const t5=data.top.slice(0,5), max=t5[0].p, rest=1-t5.reduce((a,b)=>a+b.p,0);
    st.innerHTML=t5.map((t,i)=>`<div class="row"><div class="lbl">${esc(t.token)}</div><div class="bar" data-w="${t.p/max*60}" style="transition-delay:${(4-i)*250}ms"></div><div class="pct">${pct(t.p)}</div></div>`).join('')+
      `<div class="sub" style="margin-top:26px">All other ${fmt(data.vocab-5)} pieces together: ${pct(Math.max(rest,0))}</div>`;
    setTimeout(()=>document.querySelectorAll('.bar').forEach(b=>b.style.width=b.dataset.w+'%'),60);
  }
}
function countUp(n){const t0=performance.now(),d=2500;(function f(t){const k=Math.min(1,(t-t0)/d),e=1-Math.pow(1-k,3);const c=$('cnt');if(!c)return;c.textContent=fmt(Math.round(n*e));if(k<1)requestAnimationFrame(f);})(t0);}

function startWall(){
  const cv=$('wall'),ctx=cv.getContext('2d');cv.width=innerWidth;cv.height=innerHeight;
  const P=data.wall.slice(0,1400).map(w=>({w,x:Math.random()*cv.width,y:Math.random()*cv.height,vx:(Math.random()-.5)*.4,vy:(Math.random()-.5)*.4,s:10+Math.random()*14,a:.08+Math.random()*.3}));
  (function draw(){ if(!wallOn) return; ctx.clearRect(0,0,cv.width,cv.height);
    for(const p of P){p.x=(p.x+p.vx+cv.width)%cv.width;p.y=(p.y+p.vy+cv.height)%cv.height;
      ctx.font=p.s+'px system-ui';ctx.fillStyle=`rgba(140,160,255,${p.a})`;ctx.fillText(p.w,p.x,p.y);}
    requestAnimationFrame(draw); })();
}

function openGuess(){
  const g=$('guess');g.style.display='block';
  g.innerHTML='<div class="sub" style="font-size:24px">The room\'s guess:</div><input id="gw">';
  const i=$('gw');i.focus();
  i.onkeydown=async e=>{ if(e.key==='Enter'&&i.value.trim()){ const r=await post('/rank',{text,word:i.value}); g.innerHTML=rankHTML(r);} if(e.key==='Escape') hideGuess(); };
}
function rankHTML(r){
  const msg=r.rank===1?'🎯 You think exactly like the machine!':r.rank<=5?'🔥 Top 5. Impressive.':r.rank<=20?'👍 Top 20. The model considered it.':r.rank<=1000?'🤏 It crossed its mind… briefly.':'😅 The model would never.';
  return `<div style="font-size:32px">“${esc(r.word)}”</div><div class="big" style="font-size:96px">#${fmt(r.rank)}</div>
  <div class="sub">of ${fmt(r.vocab)} · ${pct(r.p)}</div><div style="margin-top:8px">${msg}</div>`+
  (r.pieces>1?`<div class="sub" style="font-size:20px">The model splits this word into ${r.pieces} pieces; ranked the first: “${esc(r.first)}”</div>`:'');
}
function hideGuess(){$('guess').style.display='none';}

async function dice(temp){
  if(!text) return; stage=9; wallOn=false; $('wall').classList.remove('on'); hideGuess();
  const label=temp>0?`🎲 Temperature ${temp}: creative`:'🧊 Temperature 0: strict';
  $('stage').innerHTML=`<div class="sub">${label}</div><div class="sub">rolling…</div>`;
  const r=await post('/dice',{text,temperature:temp});
  $('stage').innerHTML=`<div class="sub">${label}</div>`+r.outs.map((o,i)=>`<div class="line" style="animation-delay:${i*600}ms">… <b style="color:var(--acc)">${esc(o)}</b></div>`).join('');
}

// ---- Twin sentences: same ending, different meaning ----
function twinCols(pair,res){
  const sets=pair.map(s=>new Set(s.toLowerCase().split(/\s+/)));
  const mark=(s,other)=>s.split(/\s+/).map(w=>other.has(w.toLowerCase())?esc(w):`<span class="hl">${esc(w)}</span>`).join(' ');
  const bars=d=>{const t5=d.top.slice(0,5),max=t5[0].p;return t5.map((t,i)=>`<div class="row sm"><div class="lbl">${esc(t.token)}</div><div class="bar" data-w="${t.p/max*55}" style="transition-delay:${(4-i)*200}ms"></div><div class="pct">${pct(t.p)}</div></div>`).join('');};
  return '<div class="twins">'+pair.map((s,k)=>`<div><div class="ts">${mark(s,sets[1-k])} <span class="blank">&nbsp;?&nbsp;</span></div>${res?bars(res[k]):''}</div>`).join('')+'</div>';
}
async function twin(){
  twinIdx=(twinIdx+1)%TWINS.length; const pair=TWINS[twinIdx];
  stage=8; twinData=null; wallOn=false; $('wall').classList.remove('on'); hideGuess();
  $('sentence').textContent='Same ending. Same prediction?';
  $('stage').innerHTML=twinCols(pair,null)+'<div class="sub" style="margin-top:34px;text-align:center">🟩 same answer &nbsp;·&nbsp; 🟥 different answer</div>';
  twinData=await Promise.all(pair.map(t=>post('/predict',{text:t})));
}
function twinReveal(){
  if(!twinData) return; stage=81;
  $('stage').innerHTML=twinCols(TWINS[twinIdx],twinData);
  setTimeout(()=>document.querySelectorAll('.bar').forEach(b=>b.style.width=b.dataset.w+'%'),60);
}

function bump(k){score[k]++;$('sr').textContent=score.r;$('sm').textContent=score.m;}

// ---- Intro screen ----
const intro=$('intro'); intro.onclick=()=>intro.classList.add('hide');

$('txt').onkeydown=e=>{ if(e.key==='Enter'){load(e.target.value);e.target.value='';e.target.blur();} if(e.key==='Escape') e.target.blur(); };
document.addEventListener('keydown',e=>{
  if(e.target.tagName==='INPUT') return;
  const k=e.key.toLowerCase();
  if(!intro.classList.contains('hide')){
    if([' ','enter','arrowright','pagedown','escape'].includes(k)){ e.preventDefault(); intro.classList.add('hide'); }
    return;
  }
  if(k==='i'){ intro.classList.remove('hide'); return; }
  if(k==='arrowright'||k===' '||k==='pagedown'){ e.preventDefault(); if(stage===8) twinReveal(); else if(data&&stage>=0&&stage<3) setStage(stage+1); }
  else if(k==='arrowleft'||k==='pageup'){ if(data&&stage>0&&stage<=3) setStage(stage-1); }
  else if(k==='v') twin();
  else if(k==='g'){ if(data){ e.preventDefault(); openGuess(); } }
  else if(k==='d') dice(1.2);
  else if(k==='c') dice(0);
  else if(k==='r') bump('r');
  else if(k==='m') bump('m');
  else if(k==='t'){ e.preventDefault(); $('txt').focus(); }
  else if(k==='escape') hideGuess();
  else if(/^[1-9]$/.test(k)&&PRESETS[+k-1]) load(PRESETS[+k-1]);
});
</script></body></html>"""

if __name__ == "__main__":
    app.run(port=5000)