# verdict.py — The Verdict (projector) + Takeaways (printable A4 handout)
# Run: uv run python verdict.py  → http://localhost:5004  ·  print: http://localhost:5004/takeaways
import os, html
from flask import Flask, Response

PRESENTER = os.environ.get("PRESENTER", "Mohammadali Azani · RoutiGo")
CONTACT = os.environ.get("CONTACT", "")              # e.g. CONTACT="ali@… · linkedin.com/in/…"
NEXT_UP = os.environ.get("NEXT_UP", "RoutiGo Studio, live")
EVENT = os.environ.get("EVENT", "InnovatietripNL · RoutiGo, Maarssen · 4 December 2026")

# ---- What ran on this laptop (edit here if you change a model) ----
MODELS = [
    dict(round="Round 1 · Beat the Machine", icon="🎯", model="SmolLM3-3B-Base", by="Hugging Face",
         size="3 billion parameters", license="Apache 2.0",
         job="Predicts the next word: a probability for every one of its 128,000+ word pieces."),
    dict(round="Round 2 · Inside the AI brain", icon="🌌", model="all-MiniLM-L6-v2", by="sentence-transformers",
         size="22 million parameters", license="Apache 2.0",
         job="Turns every word into a point in 384 dimensions: meaning as distance."),
    dict(round="Round 3 · AI on Trial", icon="⚖️", model="SmolLM3-3B + MiniLM", by="Hugging Face · sentence-transformers",
         size="3 billion + 22 million", license="Apache 2.0",
         job="Answers from the evidence: from nothing, one page, 200 pages, or a smart search."),
    dict(round="Round 4 · The Planning Challenge", icon="🩸", model="Qwen3-4B-Instruct", by="Qwen (Alibaba)",
         size="4 billion parameters", license="Apache 2.0",
         job="Reads the planner's message and lists the facts. It never calculates.",
         tool="🧮 HiGHS optimizer (MILP)", tool_job="calculates and proves the best route · open source, MIT license"),
]

def models_html():
    out = []
    for i, m in enumerate(MODELS):
        e = {k: html.escape(str(v)) for k, v in m.items()}
        tool = (f'<div class="tool"><b>+ {e["tool"]}</b><span>{e["tool_job"]}</span></div>' if m.get("tool") else "")
        out.append(f'<div class="mcard" style="transition-delay:{i * 0.18:.2f}s"><div class="mr">{e["icon"]} {e["round"]}</div>'
                   f'<div class="mn">{e["model"]}</div><div class="mb">{e["by"]} · {e["size"]} · {e["license"]}</div>'
                   f'<div class="mj">{e["job"]}</div>{tool}</div>')
    return "".join(out)

app = Flask(__name__)

@app.get("/")
def verdict():
    return Response(VERDICT_PAGE.replace("{{NEXT_UP}}", html.escape(NEXT_UP)).replace("{{MODELS}}", models_html()),
                    mimetype="text/html")

@app.get("/takeaways")
def takeaways():
    return Response(TAKEAWAYS_PAGE.replace("{{PRESENTER}}", PRESENTER).replace("{{CONTACT}}", CONTACT)
                    .replace("{{EVENT}}", EVENT), mimetype="text/html")

VERDICT_PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>The Verdict</title>
<style>
:root{--bg:#0b1020;--fg:#eef2ff;--muted:#8b93b8;--card:#18203a;--acc:#ffcc4d;--red:#ff4d6d;--green:#3ddc97;--blue:#4dd4ff}
*{box-sizing:border-box}
body{margin:0;background:radial-gradient(ellipse at center,#151b3d 0%,#05070f 80%);color:var(--fg);font-family:system-ui,-apple-system,sans-serif;height:100vh;overflow:hidden}
.slide{position:absolute;inset:0;display:none;flex-direction:column;align-items:center;justify-content:center;padding:40px 80px;text-align:center}
.slide.on{display:flex}
.kicker{font-size:28px;letter-spacing:6px;color:var(--muted);text-transform:uppercase;font-weight:700}
.q{font-size:70px;font-weight:900;line-height:1.15;margin:24px 0 50px;max-width:1300px}
.cards{display:flex;gap:60px}
.card{width:300px;height:190px;border-radius:24px;display:flex;flex-direction:column;align-items:center;justify-content:center;font-size:44px;font-weight:900;animation:bob 2s ease-in-out infinite}
.card.g{background:#0f3d2c;border:6px solid var(--green);color:var(--green)}
.card.r{background:#3a1424;border:6px solid var(--red);color:var(--red);animation-delay:.5s}
.card span{font-size:22px;color:var(--fg);font-weight:600;margin-top:8px}
.hold{font-size:26px;color:var(--muted);margin-top:40px}
#stamp{border:10px solid var(--green);color:var(--green);border-radius:26px;padding:16px 60px;margin-top:20px;transform:rotate(-6deg) scale(3);opacity:0;transition:all .45s cubic-bezier(.3,1.6,.5,1)}
#stamp.show{transform:rotate(-6deg) scale(1);opacity:1}
#stamp .big{font-size:100px;font-weight:900;letter-spacing:6px}
#prob{font-size:44px;font-weight:800;color:var(--acc);margin-top:30px;opacity:0;transition:opacity .8s .4s}
#prob.show{opacity:1}
.conds{display:flex;flex-direction:column;gap:18px;margin-top:28px;width:min(1250px,92vw)}
.cond{display:flex;align-items:center;gap:28px;background:var(--card);border-radius:22px;padding:18px 30px;text-align:left;border-left:10px solid var(--acc);
  opacity:0;transform:translateX(-60px);transition:all .6s cubic-bezier(.2,.8,.2,1)}
.cond.show{opacity:1;transform:none}
.cond .ic{font-size:60px}
.cond b{font-size:38px;display:block}
.cond small{font-size:22px;color:var(--muted);line-height:1.4;display:block;margin-top:4px}
.cond .from{margin-left:auto;font-size:17px;color:var(--muted);white-space:nowrap;text-transform:uppercase;letter-spacing:2px}
.mtitle{font-size:54px;font-weight:900;margin:12px 0 26px}
.mgrid{display:grid;grid-template-columns:1fr 1fr;gap:20px;width:min(1400px,94vw)}
.mcard{background:var(--card);border-radius:20px;padding:20px 26px;text-align:left;border-top:6px solid var(--blue);
  opacity:0;transform:translateY(30px);transition:all .6s cubic-bezier(.2,.8,.2,1)}
.mgrid.show .mcard{opacity:1;transform:none}
.mr{font-size:17px;color:var(--muted);text-transform:uppercase;letter-spacing:2px;font-weight:700}
.mn{font-size:38px;font-weight:900;margin:6px 0 2px}
.mb{font-size:18px;color:var(--acc);font-weight:700}
.mj{font-size:20px;color:var(--fg);margin-top:8px;line-height:1.35}
.tool{margin-top:10px;background:#0f3d2c;border-left:5px solid var(--green);border-radius:10px;padding:8px 12px}
.tool b{display:block;font-size:22px;color:var(--green)}
.tool span{font-size:17px;color:var(--fg)}
.mfoot{margin-top:26px;font-size:26px;font-weight:800;color:var(--green);border:3px solid var(--green);border-radius:16px;padding:10px 26px;
  opacity:0;transition:opacity .8s 1s}
.mgrid.show + .mfoot{opacity:1}
.h1{font-size:64px;font-weight:900;margin-bottom:18px}
.line{font-size:34px;color:var(--muted);margin:10px 0}
.line b{color:var(--fg)}
.next{margin-top:50px;font-size:36px;font-weight:800;color:var(--green);border:4px solid var(--green);border-radius:18px;padding:16px 34px}
.hint{position:fixed;bottom:6px;right:12px;font-size:12px;color:#3a4266}
@keyframes bob{50%{transform:translateY(-10px)}}
</style></head><body>

<section class="slide on" id="s0">
  <div class="kicker">⚖️ Jury, your final verdict</div>
  <div class="q">After everything you've seen this morning: would you trust AI in your organization?</div>
  <div class="cards"><div class="card g">🟩 YES<span>I'd trust it</span></div><div class="card r">🟥 NO<span>Not yet</span></div></div>
  <div class="hold">Hold up your card.</div>
</section>

<section class="slide" id="s1">
  <div class="kicker">⚖️ The verdict</div>
  <div id="stamp"><div class="big">NOT GUILTY</div></div>
  <div id="prob">… but on probation. Three conditions:</div>
  <div class="conds">
    <div class="cond" id="c1"><div class="ic">📄</div><div><b>Give it the source</b><small>No evidence: it makes things up. Everything at once: it gets lost. The right page, from the right version.</small></div><div class="from">Round 3</div></div>
    <div class="cond" id="c2"><div class="ic">🧮</div><div><b>Give it the right tools</b><small>It predicts, it doesn't calculate. Let the model talk, and let the optimizer calculate.</small></div><div class="from">Round 4</div></div>
    <div class="cond" id="c3"><div class="ic">🧑‍⚕️</div><div><b>Keep a human in charge</b><small>The AI understands. The tool calculates. You decide.</small></div><div class="from">Approved ✓</div></div>
  </div>
</section>

<section class="slide" id="s3">
  <div class="kicker">🔌 Behind the scenes</div>
  <div class="mtitle">Everything you saw ran on this laptop</div>
  <div class="mgrid" id="mgrid">{{MODELS}}</div>
  <div class="mfoot">Wi-Fi off · no cloud · all open source · your data never left the room</div>
</section>

<section class="slide" id="s2">
  <div class="h1">It predicts. It doesn't know.</div>
  <div class="line">📄 <b>Give it the source</b> &nbsp;·&nbsp; 🧮 <b>Give it the tools</b> &nbsp;·&nbsp; 🧑‍⚕️ <b>Keep a human in charge</b></div>
  <div class="next">Next: {{NEXT_UP}} →</div>
</section>

<div class="hint">Space/→ next · ← back · B behind the scenes · M mute</div>
<script>
const $=id=>document.getElementById(id);
let s=0, muted=false, AC=null;
const MAX=6;   // 0 question · 1 stamp · 2-4 conditions · 5 models · 6 handover
function beep(f,d,type='triangle',v=.18){ if(muted) return; AC=AC||new AudioContext();
  const o=AC.createOscillator(), g=AC.createGain(); o.type=type; o.frequency.value=f; g.gain.value=v;
  o.connect(g); g.connect(AC.destination); o.start(); g.gain.exponentialRampToValueAtTime(0.0001,AC.currentTime+d); o.stop(AC.currentTime+d); }
const fanfare=()=>[523,659,784,1047].forEach((f,i)=>setTimeout(()=>beep(f,.3),i*120));
const gavel=()=>{ beep(120,.25,'square',.25); setTimeout(()=>beep(90,.3,'square',.25),180); };

function render(prev){
  document.querySelectorAll('.slide').forEach(x=>x.classList.remove('on'));
  $(s===0?'s0':s<=4?'s1':s===5?'s3':'s2').classList.add('on');
  if(s===1 && prev===0){            // entering the verdict: animate the stamp
    $('stamp').classList.remove('show'); $('prob').classList.remove('show');
    setTimeout(()=>{ $('stamp').classList.add('show'); $('prob').classList.add('show'); gavel(); setTimeout(fanfare,350); },120);
  } else {
    $('stamp').classList.toggle('show',s>=1); $('prob').classList.toggle('show',s>=1);
  }
  ['c1','c2','c3'].forEach((c,i)=>{ const on=s>=i+2; if(on && !$(c).classList.contains('show') && s===i+2) beep(660+i*110,.15); $(c).classList.toggle('show',on); });
  const g=$('mgrid');
  if(s===5){ g.classList.remove('show'); setTimeout(()=>{ g.classList.add('show'); beep(880,.12); },80); }
  else g.classList.remove('show');
}
document.addEventListener('keydown',e=>{
  const k=e.key.toLowerCase(), prev=s;
  if(k===' '||k==='arrowright'||k==='pagedown'){ e.preventDefault(); if(s<MAX){ s++; render(prev); } }
  else if(k==='arrowleft'||k==='pageup'){ if(s>0){ s--; render(prev); } }
  else if(k==='b'){ s=5; render(prev); }
  else if(k==='m'){ muted=!muted; }
});
render(0);
</script></body></html>"""

TAKEAWAYS_PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>AI on Trial: what to take home</title>
<style>
@page{size:A4;margin:12mm}
*{box-sizing:border-box}
body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;color:#141a2e;max-width:780px;margin:0 auto;font-size:12.5px;line-height:1.45}
h1{font-size:26px;margin:0}
.event{color:#667;margin:2px 0 12px;font-size:12px}
.verdict{background:#0b1020;color:#eef2ff;border-radius:12px;padding:12px 16px;margin-bottom:12px}
.verdict .t{font-size:18px;font-weight:900;letter-spacing:1px}
.verdict .t span{color:#ffcc4d}
.conds{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-top:10px}
.cond{background:#18203a;border-radius:10px;padding:8px 10px;border-left:4px solid #ffcc4d}
.cond b{display:block;font-size:13.5px;margin-bottom:2px}
.cond span{color:#b9c0dd;font-size:11.5px}
h2{font-size:15px;margin:14px 0 6px;border-bottom:2px solid #141a2e;padding-bottom:3px}
.rounds{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.round{border:1px solid #d7dbe8;border-radius:10px;padding:8px 10px}
.round .n{font-size:10.5px;color:#667;text-transform:uppercase;letter-spacing:1px}
.round b{display:block;font-size:13.5px;margin:1px 0 3px}
ol{margin:4px 0 0 18px;padding:0}
ol li{margin:3px 0}
.try{background:#fff6d6;border:1px solid #f0d77a;border-radius:10px;padding:9px 12px;margin-top:12px}
.try b{display:block;margin-bottom:2px}
.foot{margin-top:14px;display:flex;justify-content:space-between;color:#667;font-size:11.5px;border-top:1px solid #d7dbe8;padding-top:6px}
@media print{.noprint{display:none}}
.noprint{background:#eef2ff;border-radius:8px;padding:8px 12px;margin:10px 0;font-size:12px}
</style></head><body>
<div class="noprint">🖨️ Press ⌘P to print (A4, one page). This box is not printed.</div>

<h1>⚖️ AI on Trial: what to take home</h1>
<div class="event">{{EVENT}}</div>

<div class="verdict">
  <div class="t">The verdict: <span>not guilty, but on probation.</span> A language model predicts. It doesn't know.</div>
  <div class="conds">
    <div class="cond"><b>📄 Give it the source</b><span>Without evidence it makes things up. With everything at once it gets lost. Give it the right page, from the right version.</span></div>
    <div class="cond"><b>🧮 Give it the right tools</b><span>It predicts, it doesn't calculate. Let the model talk and let a tool (an optimizer, a database) do the math.</span></div>
    <div class="cond"><b>🧑‍⚕️ Keep a human in charge</b><span>The AI understands. The tool calculates. You decide and approve.</span></div>
  </div>
</div>

<h2>What you saw this morning</h2>
<div class="rounds">
  <div class="round"><div class="n">Round 1 · Beat the Machine</div><b>It predicts the next word</b>
    A language model chooses from more than 100,000 possible next pieces of text and picks the most likely one. It reads the whole sentence, not just the last word: a "shot" at the hospital is not a "shot" at the bar.</div>
  <div class="round"><div class="n">Round 2 · Inside the AI brain</div><b>Meaning is distance</b>
    Every word is a point in a space with hundreds of dimensions. Similar meaning, close together. That's how AI can search your documents by meaning instead of by keyword.</div>
  <div class="round"><div class="n">Round 3 · AI on Trial</div><b>Context is king, but only the right context</b>
    Asked about a protocol that doesn't exist, it confidently made up an answer. Given 200 pages with old versions, it got lost. Given the right page, it answered correctly, with a source.</div>
  <div class="round"><div class="n">Round 4 · The Planning Challenge</div><b>The model talks, the optimizer calculates</b>
    The chatbot promised a time it couldn't keep. The optimizer proved the best route, but needed exact input. Together: a plain-language request in, a proven plan out, a human approves.</div>
</div>

<h2>Five questions to ask before you use AI in a process</h2>
<ol>
  <li><b>Where does the answer come from?</b> Can it show the source, so someone can check it?</li>
  <li><b>Is that source the current version?</b> Old copies in mailboxes and shared drives are the most common trap.</li>
  <li><b>Is it predicting or calculating?</b> Times, doses, routes and totals belong in a tool that calculates, not in a chatbot.</li>
  <li><b>Who checks and approves</b> before anything reaches a patient, a client or a colleague?</li>
  <li><b>Does our data need to leave the building?</b> This morning's models ran on a laptop with the Wi-Fi off.</li>
</ol>

<div class="try"><b>🧪 Try this on Monday</b>
  Ask your AI tool the same question three times. Different answers? Then it's guessing. Give it the source document and ask again, and ask it to quote where its answer comes from.</div>

<div class="foot"><span>{{PRESENTER}}</span><span>{{CONTACT}}</span></div>
</body></html>"""

if __name__ == "__main__":
    print("Verdict → http://localhost:5004   ·   Takeaways (print) → http://localhost:5004/takeaways")
    app.run(port=5004)