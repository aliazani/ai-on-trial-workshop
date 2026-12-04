# planning_challenge.py — Round 4: The Planning Challenge (standalone)
# 1 The problem · 2 Optimizer alone · 3 AI only · 4 AI + optimizer · (T tables · 5 chaos wheel · E room rule)
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
import re, json, time, math, threading, unicodedata, warnings, logging
warnings.filterwarnings("ignore", category=FutureWarning)
import torch
import pulp
from flask import Flask, request, jsonify, Response
from transformers import AutoTokenizer, AutoModelForCausalLM, TextIteratorStreamer

CHAT_ID = os.environ.get("CHAT_ID", "Qwen/Qwen3-4B-Instruct-2507")
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
DTYPE = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[
    os.environ.get("DTYPE", "bfloat16" if DEVICE != "cpu" else "float32")]

NURSE = os.environ.get("NURSE", "Sanne")            # the nurse who drives the route and does the blood draws
NURSE_ROLE = "blood-draw nurse"
MPB, SERVICE = 2, 10            # minutes per block, minutes per blood draw
LAB = (6, 4)
BOOK = {                        # the optimizer's address book
    "A": dict(name="Mrs. De Vries", key="de vries", xy=(1, 7)),
    "B": dict(name="Mr. Bakker", key="bakker", xy=(11, 1)),
    "C": dict(name="Mr. Jansen", key="jansen", xy=(3, 2)),
    "D": dict(name="Mrs. Yılmaz", key="yilmaz", xy=(8, 7)),
    "E": dict(name="Mrs. Visser", key="visser", xy=(10, 5)),
    "F": dict(name="Mr. El Amrani", key="el amrani", xy=(2, 4)),
    "G": dict(name="Mr. Smit", key="smit", xy=(5, 1)),    # only appears with the 'urgent patient' chaos card
}
PUZZLE = ["A", "B", "C", "D", "E", "F"]
START = "08:00"
WINDOWS = {"A": (None, "08:30"), "B": ("09:30", None)}       # (not before, before)
FLAVOR = {"A": "🥐 Mrs. De Vries already had breakfast. Fasting blood draw ruined!"}
REQUEST = (f"Plan tomorrow's blood draws for {NURSE}, our {NURSE_ROLE}. She starts at the lab at 8:00. "
           "Mrs. De Vries must be drawn before 8:30 because she is fasting, and Mr. Bakker can't be visited before 9:30. "
           f"Also visit Mr. Jansen, Mrs. Yılmaz, Mrs. Visser and Mr. El Amrani. {NURSE} ends back at the lab.")
CHAOS = [
    dict(icon="❄️", title="Snow!", text="It is snowing: today every block takes 4 minutes."),
    dict(icon="🚨", title="Urgent patient", text="Urgent: Mr. Smit also needs a blood draw before 10:00."),
    dict(icon="📞", title="Not home", text="Mrs. Visser just called: she is not home before 11:00."),
    dict(icon="🏥", title="Cancelled", text="Mr. Jansen was admitted to hospital, so cancel his visit."),
    dict(icon="☕", title="Team meeting", text=f"{NURSE} must be back at the lab before 10:30 for the team meeting."),
    dict(icon="🎁", title="Sinterklaas", text="Mrs. Yılmaz wants her visit before 9:00 because she is going to buy Sinterklaas presents."),
]
for i, c in enumerate(CHAOS):
    c["idx"] = i

def hm(s):
    h, m = re.match(r"(\d{1,2})[:.](\d{2})", s).groups()
    return int(h) * 60 + int(m)
def fmt(t): return f"{int(t) // 60:02d}:{int(t) % 60:02d}"
def dist(a, b): return abs(a[0] - b[0]) + abs(a[1] - b[1])
def norm(s):
    s = str(s).lower().replace("ı", "i")
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))
def find_stop(name, allowed=None):
    n = norm(name)
    return next((sid for sid, st in BOOK.items() if (allowed is None or sid in allowed) and st["key"] in n), None)
def clean_time(v):
    if v is None or str(v).strip().lower() in ("", "null", "none"):
        return None
    m = re.search(r"(\d{1,2})[:.](\d{2})", str(v))
    if m:
        return f"{int(m.group(1)):02d}:{m.group(2)}"
    m = re.search(r"\b(\d{1,2})\b", str(v))
    return f"{int(m.group(1)):02d}:00" if m else None
def window_text(sid):
    nb, bf = WINDOWS.get(sid, (None, None))
    return f"before {bf}" if bf else (f"not before {nb}" if nb else "")

def puzzle_form():
    """The rules as an expert would type them into the optimizer by hand."""
    return dict(ok=True, start=START, mpb=MPB, back_before=None, unknown=[], cancelled=[], notes=[], facts=[],
                visits=[dict(id=s, name=BOOK[s]["name"], not_before=WINDOWS.get(s, (None, None))[0],
                             before=WINDOWS.get(s, (None, None))[1]) for s in PUZZLE])

def simulate(order, start, windows, mpb=MPB, back_before=None, required=()):
    """Drive a given order and report what really happens. The one rulebook for tables, AI and optimizer."""
    seen = []
    for s in order:
        if s in BOOK and s not in seen:
            seen.append(s)
    t, pos, legs, travel, ok = start, LAB, [], 0, True
    for sid in seen:
        st = BOOK[sid]
        d = dist(pos, st["xy"]) * mpb; travel += d; dep = t; t += d; arrive = t
        nb, bf = windows.get(sid, (None, None))
        if nb and t < hm(nb):
            t = hm(nb)                                   # early: wait at the door
        good = not (bf and t > hm(bf))
        ok = ok and good
        why = "" if good else FLAVOR.get(sid, f"Too late for {st['name']}: needed before {bf}.")
        legs.append(dict(id=sid, name=st["name"], frm=list(pos), to=list(st["xy"]), dep=dep, arr=arrive,
                         start=t, wait=t - arrive, ok=good, why=why))
        t += SERVICE; pos = st["xy"]
    d = dist(pos, LAB) * mpb; travel += d; dep = t; t += d
    late = bool(back_before and t > hm(back_before))
    missing = [BOOK[s]["name"] for s in required if s not in seen]
    return dict(order=seen, legs=legs, home=dict(frm=list(pos), dep=dep, arr=t), back=fmt(t), back_min=t,
                travel=travel, late=late, back_before=back_before, missing=missing, start=start,
                ok=ok and not missing and not late)

# ---------------- The optimizer: a mixed-integer linear program (MILP) ----------------
def make_solver():
    avail = pulp.listSolvers(onlyAvailable=True)
    if "HiGHS" in avail:
        return pulp.HiGHS(msg=False, timeLimit=20), "HiGHS (MILP)"
    if "HiGHS_CMD" in avail:
        return pulp.HiGHS_CMD(msg=False, timeLimit=20), "HiGHS (MILP)"
    return pulp.PULP_CBC_CMD(msg=False, timeLimit=20), "CBC (MILP)"

def milp_build(f, cap=None, optimize=True):
    """The route model. cap = 'back at the lab no later than this minute'. optimize=False = just find ANY valid route."""
    vs = [v for v in f["visits"] if v.get("id")]
    ids = [v["id"] for v in vs]
    start, mpb, bb = hm(f["start"]), int(f.get("mpb") or MPB), f.get("back_before")
    win = {v["id"]: (v.get("not_before"), v.get("before")) for v in vs}
    xy = {"LAB": LAB, "END": LAB, **{i: BOOK[i]["xy"] for i in ids}}
    drive_time = lambda a, b: dist(xy[a], xy[b]) * mpb
    BIG = 24 * 60

    prob = pulp.LpProblem("blood_draw_route", pulp.LpMinimize)
    origins, dests = ["LAB"] + ids, ids + ["END"]
    arcs = [(i, j) for i in origins for j in dests if i != j and not (i == "LAB" and j == "END" and ids)]
    drive = {a: pulp.LpVariable(f"drive_{a[0]}_{a[1]}", cat="Binary") for a in arcs}   # 1 = drives straight from i to j
    draw_at = {i: pulp.LpVariable(f"draw_at_{i}", lowBound=0) for i in ids}             # minute the blood draw starts
    back = pulp.LpVariable("back_at_lab", lowBound=0)

    if optimize:   # back at the lab as early as possible (tiny tie-breaker: less driving)
        prob += back + 0.001 * pulp.lpSum(drive_time(i, j) * drive[(i, j)] for (i, j) in arcs)
    else:          # any route that meets every rule will do
        prob += 0 * back

    # Every patient visited exactly once; the nurse leaves the lab once and comes back once
    for j in ids:
        prob += pulp.lpSum(drive[(i, j)] for i in origins if (i, j) in drive) == 1
    for i in ids:
        prob += pulp.lpSum(drive[(i, j)] for j in dests if (i, j) in drive) == 1
    prob += pulp.lpSum(drive[("LAB", j)] for j in dests if ("LAB", j) in drive) == 1
    prob += pulp.lpSum(drive[(i, "END")] for i in origins if (i, "END") in drive) == 1

    # Time flows along the chosen drives (big-M switches the constraint off for drives not taken).
    # This also rules out loops that skip the lab, because time can only go forward.
    for (i, j) in arcs:
        t_i = start if i == "LAB" else draw_at[i]
        service = 0 if i == "LAB" else SERVICE
        t_j = back if j == "END" else draw_at[j]
        prob += t_j >= t_i + service + drive_time(i, j) - BIG * (1 - drive[(i, j)])

    # The rules from the form
    for j in ids:
        nb, bf = win[j]
        if nb:
            prob += draw_at[j] >= hm(nb)
        if bf:
            prob += draw_at[j] <= hm(bf)
    if bb:
        prob += back <= hm(bb)
    if cap is not None:
        prob += back <= cap                      # "can you do better than the last route?"
    return prob, dict(ids=ids, start=start, mpb=mpb, bb=bb, win=win, drive=drive, dests=dests, arcs=arcs)

def run_solver(prob):
    solver, name = make_solver()
    t0 = time.perf_counter()
    prob.solve(solver)
    return pulp.LpStatus[prob.status], round((time.perf_counter() - t0) * 1000, 1), name

def extract_order(m):
    order, cur = [], "LAB"
    for _ in range(len(m["ids"]) + 1):
        nxt = next((j for j in m["dests"] if (cur, j) in m["drive"] and (m["drive"][(cur, j)].value() or 0) > 0.5), None)
        if nxt is None or nxt == "END":
            break
        order.append(nxt); cur = nxt
    return order

def nearest_first(m):
    """A quick human-style guess: always drive to the nearest remaining stop."""
    left, pos, order = list(m["ids"]), LAB, []
    while left:
        nxt = min(left, key=lambda s: (dist(pos, BOOK[s]["xy"]), s))
        order.append(nxt); left.remove(nxt); pos = BOOK[nxt]["xy"]
    return order

def milp_route(f, max_steps=30):
    prob0, m = milp_build(f, optimize=True)      # used for the model card
    lines = ["minimize   back_at_lab",
             f"such that  every patient is visited exactly once      ({len(m['ids'])}×)",
             f"           {NURSE} leaves the lab once and returns once",
             f"           draw_at[j] ≥ draw_at[i] + {SERVICE} + drive(i→j)   if she drives i → j"]
    for j in m["ids"]:
        nb, bf = m["win"][j]
        if nb:
            lines.append(f"           draw_at[{BOOK[j]['name']}] ≥ {nb}")
        if bf:
            lines.append(f"           draw_at[{BOOK[j]['name']}] ≤ {bf}")
    if m["bb"]:
        lines.append(f"           back_at_lab ≤ {m['bb']}")
    lines.append(f"           drive = blocks × {m['mpb']} min")
    model = dict(lines=lines, solver=make_solver()[1], binaries=len(m["arcs"]), constraints=len(prob0.constraints),
                 routes=math.factorial(len(m["ids"])))

    steps, cap, total, proof = [], None, 0.0, None
    sim = lambda order: simulate(order, m["start"], m["win"], m["mpb"], m["bb"])

    # Step 0: a quick human-style guess
    g = sim(nearest_first(m))
    steps.append(dict(kind="guess", order=g["order"], back=g["back"], ok=g["ok"], ms=0))
    if g["ok"]:
        cap = g["back_min"] - 1

    # Then: "find a valid route back by <cap>", tighten, repeat, until the math says it's impossible
    for _ in range(max_steps):
        prob, mm = milp_build(f, cap=cap, optimize=False)
        status, ms, _ = run_solver(prob); total += ms
        if status != "Optimal":
            proof = dict(cap=fmt(cap) if cap is not None else None, ms=ms)
            break
        r = sim(extract_order(mm))
        steps.append(dict(kind="try", order=r["order"], back=r["back"], ok=r["ok"], ms=ms,
                          ask=fmt(cap) if cap is not None else None))
        cap = r["back_min"] - 1
    else:   # safety net: still improving after many steps, so let the solver finish in one optimizing run
        prob, mm = milp_build(f, optimize=True)
        status, ms, _ = run_solver(prob); total += ms
        r = sim(extract_order(mm))
        steps.append(dict(kind="try", order=r["order"], back=r["back"], ok=r["ok"], ms=ms, ask=None))
        proof = dict(cap=None, ms=ms)

    solved = [s for s in steps if s["kind"] == "try"]
    model.update(ms=round(total, 1), solves=len(solved) + 1)
    if not solved:
        model["status"] = "Infeasible"
        return dict(ok=False, model=model, steps=steps, proof=proof)
    model["status"] = "Proven optimal"
    best = sim(solved[-1]["order"])
    best.update(model=model, steps=steps, proof=proof)
    return best

# ---------------- The language model ----------------
print(f"Loading {CHAT_ID} on {DEVICE} ...")
tok = AutoTokenizer.from_pretrained(CHAT_ID)
model = AutoModelForCausalLM.from_pretrained(CHAT_ID, dtype=DTYPE).to(DEVICE).eval()
LOCK = threading.Lock()
with torch.inference_mode():                                  # warm-up, so the first live call is quick
    model.generate(**tok("Hello", return_tensors="pt").to(DEVICE), max_new_tokens=2, pad_token_id=tok.eos_token_id)
print(f"Optimizer: {make_solver()[1]}   ·   Nurse: {NURSE}")
print("Ready → http://localhost:5003   (print the table sheets at /print)")

def llm_stream(messages, max_new_tokens):
    p = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    enc = tok(p, return_tensors="pt", add_special_tokens=False).to(DEVICE)
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True, timeout=300)
    def run():
        with LOCK, torch.inference_mode():
            try:
                model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, streamer=streamer,
                               pad_token_id=tok.eos_token_id)
            except Exception as e:
                streamer.on_finalized_text(f"\n[Error: {e}]", stream_end=True)
            finally:
                if DEVICE == "mps":
                    torch.mps.empty_cache()
    threading.Thread(target=run, daemon=True).start()
    return Response((x for x in streamer), mimetype="text/plain")

def coords_text():
    return "\n".join([f"- Lab: ({LAB[0]}, {LAB[1]})"] +
                     [f"- {BOOK[s]['name']}: ({BOOK[s]['xy'][0]}, {BOOK[s]['xy'][1]})" for s in PUZZLE])

def alone_messages():
    return [{"role": "system", "content": "You are a planning assistant for a home care organization. /no_think"},
            {"role": "user", "content":
                f"{REQUEST}\n\nAddresses on a city grid (x, y):\n{coords_text()}\n\n"
                f"Travel: every block (one step in x or y) takes {MPB} minutes. Each blood draw takes {SERVICE} minutes.\n"
                "Find the fastest route that respects all time limits.\n"
                "Answer in exactly this format:\nROUTE: Lab → name → name → … → Lab\n"
                "TIMES: name hh:mm, name hh:mm, …\nBACK AT LAB: hh:mm"}]

def extract_messages(req):
    return [{"role": "system", "content": "You read a planner's message and list every scheduling fact in it, in order. Output only a JSON array. /no_think"},
            {"role": "user", "content":
                "Fact types:\n"
                '- {"type":"start","time":"HH:MM"}  when the nurse starts\n'
                '- {"type":"visit","name":"..."}  a patient to visit, no time limit\n'
                '- {"type":"earliest","name":"...","time":"HH:MM"}  NOT BEFORE a time: "not before 9", "can\'t be visited before 9", '
                '"after 9", "from 9", "not home before 9", "not home until 9"\n'
                '- {"type":"latest","name":"...","time":"HH:MM"}  BEFORE a time: "before 9", "by 9", "no later than 9"\n'
                '- {"type":"window","name":"...","time":"HH:MM","time2":"HH:MM"}  "between 9 and 9:30", "9 to 9:30", "only available 9 to 9:30"\n'
                '- {"type":"cancel","name":"..."}  "cancel", "skip", "not home today", "admitted to hospital", "no visit today"\n'
                '- {"type":"speed","minutes":N}  "every block takes N minutes"\n'
                '- {"type":"back_by","time":"HH:MM"}  the nurse must be back at the lab before or by a time\n'
                'Every fact gets "say": the exact words from the message it comes from. '
                'If the message says "him" or "her", use the patient\'s name. '
                'Only use facts and times that are written in THIS message. '
                '"Ends back at the lab" without a time is not a fact.\n\n'
                'Example message: "Kim starts at 7:30. Visit Mr. Peters before 9 and Mrs. Mulder. Mr. Bos can\'t be visited before 10. '
                'Skip Mrs. Mulder today, she is not home. Heavy traffic: every block takes 3 minutes. '
                'Mrs. Kok is only available between 11 and 11:30. Mr. Bos changed his plans, visit him between 14 and 14:30 instead. '
                'Kim must be back by 15:15."\n'
                'Example answer: ['
                '{"type":"start","time":"07:30","say":"Kim starts at 7:30"},'
                '{"type":"latest","name":"Mr. Peters","time":"09:00","say":"Visit Mr. Peters before 9"},'
                '{"type":"visit","name":"Mrs. Mulder","say":"and Mrs. Mulder"},'
                '{"type":"earliest","name":"Mr. Bos","time":"10:00","say":"Mr. Bos can\'t be visited before 10"},'
                '{"type":"cancel","name":"Mrs. Mulder","say":"Skip Mrs. Mulder today"},'
                '{"type":"speed","minutes":3,"say":"every block takes 3 minutes"},'
                '{"type":"window","name":"Mrs. Kok","time":"11:00","time2":"11:30","say":"Mrs. Kok is only available between 11 and 11:30"},'
                '{"type":"window","name":"Mr. Bos","time":"14:00","time2":"14:30","say":"visit him between 14 and 14:30 instead"},'
                '{"type":"back_by","time":"15:15","say":"Kim must be back by 15:15"}]\n\n'
                f'Message: "{req}"\nAnswer:'}]

# ---------------- Facts → form: rule checks + plain code ----------------
EARLY_WORDS = re.compile(r"(not|n't|cannot|can not|never)\s+(be\s+)?(\w+\s+){0,3}(before|until|till)|\bafter\b|\bfrom\b|\bearliest\b|\bnot home\b", re.I)
LATE_WORDS = re.compile(r"\bbefore\b|\bby\b|\bno later than\b|\blatest\b", re.I)
RANGE_WORDS = re.compile(r"\bbetween\b|\bto\b|\buntil\b|\btill\b|[-–]", re.I)
CLAUSE_CUT = re.compile(r"[;,]|(?<!Mr)(?<!Mrs)(?<!Ms)(?<!Dr)\.|\band\b|\bbut\b|\bbecause\b|\bwhile\b|\bso\b", re.I)
TIME_RE = re.compile(r"\b(\d{1,2})(?:[:.](\d{2}))?\b")

def times_at(text):
    """(HH:MM, position) for every clock time written in a piece of text ('9' → 09:00)."""
    out = []
    for m in TIME_RE.finditer(str(text)):
        h, mm = int(m.group(1)), m.group(2) or "00"
        if 0 <= h <= 23 and int(mm) < 60:
            out.append((f"{h:02d}:{mm}", m.start()))
    return out

def words(s):
    return re.findall(r"[a-z0-9]+", norm(s))

def in_message(say, req):
    """Is the quoted evidence really in the planner's message? (blocks facts copied from the prompt's example)"""
    w = words(say)
    if not w:
        return False
    if " ".join(w) in " ".join(words(req)):
        return True
    rs = set(words(req))
    return sum(x in rs for x in w) / len(w) >= 0.8

ABBR = re.compile(r"\b(Mr|Mrs|Ms|Dr|St)\.$", re.I)

def sentences(req):
    """Split into sentences, also when the next one starts lowercase, but never after 'Mr.' / 'Mrs.' / 'Dr.'."""
    parts, out = re.split(r"(?<=[.!?])\s+", req.strip()), []
    for p in parts:
        if out and ABBR.search(out[-1]):
            out[-1] += " " + p
        else:
            out.append(p)
    return [s.strip() for s in out if s.strip()]


def sentence_of(say, req):
    w = set(words(say))
    ss = sentences(req)
    return max(ss, key=lambda s: len(w & set(words(s)))) if ss else req

def clause_before(text, pos):
    """The words right before a time, up to the previous comma / 'and' / 'because' / full stop."""
    pre = text[:pos]
    cuts = [m.end() for m in CLAUSE_CUT.finditer(pre)]
    return pre[cuts[-1]:] if cuts else pre

def check_fact(f, req):
    """Rule checks on one fact from the model. Marks f['dropped'] when it can't be trusted."""
    t, say = f.get("type"), str(f.get("say", "")).strip()
    if not say or not in_message(say, req):
        f["dropped"] = "not in your message"; return f
    sent = sentence_of(say, req)
    
    # A "start" or "back by" fact must be about the nurse. If the quote names a patient and doesn't talk about
    # returning to the lab, it's really a patient rule: "Mr. Jansen ... between 10 and 10:30" is not "Sanne back by 10".
    if t in ("start", "back_by"):
        about_nurse = re.search(r"\b(back|return|lab|meeting|starts?|begin)\b", say, re.I)
        sid = find_stop(say) or (find_stop(sent) if not about_nurse else None)
        if sid and not (about_nurse and not find_stop(say)):
            f.update(type="latest" if t == "back_by" else "earliest", name=BOOK[sid]["name"],
                     fixed=f"about {BOOK[sid]['name']}, not about {NURSE}")
            t = f["type"]
    if t not in ("start", "speed", "back_by"):                           # who? resolve 'him', 'her', typos
        sid = find_stop(f.get("name", "")) or find_stop(say) or find_stop(sent)
        if sid:
            if find_stop(f.get("name", "")) != sid:
                f["fixed"] = f"“{f.get('name', '?')}” is {BOOK[sid]['name']}"
            f["name"] = BOOK[sid]["name"]
    for k in ("time", "time2"):
        f[k] = clean_time(f[k]) if f.get(k) is not None else None
    if t in ("start", "earliest", "latest", "window", "back_by"):
        src = say if times_at(say) else sent
        tl = times_at(src)
        said = [x for x, _ in tl]
        if not said:
            f["dropped"] = "no time in your message"; return f
        if not f.get("time") or f["time"] not in said:                   # time not in the quoted words: invented
            f["time"] = said[0]; f["fixed"] = "time taken from your words"
        idx = said.index(f["time"]); pos = tl[idx][1]
        clause = clause_before(src, pos)
        if t == "latest" and EARLY_WORDS.search(clause):                  # "can't ... before 9" is NOT a deadline
            f["type"] = "earliest"; f["fixed"] = "“not before”, not “before”"
        elif t == "earliest" and not EARLY_WORDS.search(clause) and LATE_WORDS.search(clause):
            f["type"] = "latest"; f["fixed"] = "“before” is a deadline"
        if f["type"] in ("earliest", "latest", "window") and idx + 1 < len(tl):
            between = src[pos:tl[idx + 1][1]]
            if len(between) <= 25 and RANGE_WORDS.search(between):       # "10 to 10:30", "between 9 and 9:30"
                if f["type"] != "window" or not f.get("time2"):
                    f.update(type="window", time2=said[idx + 1])
                    if t != "window":
                        f["fixed"] = "a time window, not a single time"
        if f["type"] == "window" and not f.get("time2"):
            f["type"] = "earliest"
    return f

def merge_facts(facts):
    """Plain code turns the facts into the form: later facts override earlier ones, cancellations win."""
    start, mpb, bb = START, MPB, None
    visits, order, cancelled, unknown, notes = {}, [], [], [], []
    for f in facts:
        t, name = f["type"], f.get("name")
        sid = find_stop(name) if name else None
        if name and not sid:
            unknown.append(str(name)); continue
        if t == "start":
            start = f["time"]
        elif t == "speed":
            try:
                mpb = max(1, min(10, int(float(f.get("minutes")))))
            except Exception:
                pass
        elif t == "back_by":
            bb = f["time"]
        elif t in ("visit", "earliest", "latest", "window") and sid:
            v = visits.setdefault(sid, dict(id=sid, name=BOOK[sid]["name"], not_before=None, before=None))
            if sid not in order:
                order.append(sid)
            if t == "earliest":
                v["not_before"] = f["time"]
            elif t == "latest":
                v["before"] = f["time"]
            elif t == "window":
                v["not_before"], v["before"] = f["time"], f["time2"]
        elif t == "cancel" and sid and sid not in cancelled:
            cancelled.append(sid)
    for sid in cancelled:
        v = visits.get(sid)
        if v and (v["not_before"] or v["before"]):
            notes.append(f"{BOOK[sid]['name']} is cancelled but also has a time window. Cancelled wins: check with the planner.")
    final = [visits[s] for s in order if s not in cancelled]
    return dict(ok=True, start=start, mpb=mpb, back_before=bb, visits=final, unknown=sorted(set(unknown)),
                cancelled=[BOOK[s]["name"] for s in cancelled], notes=notes)

def missed_sentences(facts, req):
    """Sentences that clearly contain a rule (a patient + a time, or a cancellation/speed/back-by) but produced no fact."""
    covered = {sentence_of(f.get("say", ""), req) for f in facts}
    out = []
    for s in sentences(req):
        if s in covered:
            continue
        if (find_stop(s) and times_at(s)) or re.search(r"\bcancel|\bskip|not home|hospital|every block|back at the lab (before|by)", s, re.I):
            out.append(s)
    return out
    
# ---------------- Web app ----------------
logging.getLogger("werkzeug").setLevel(logging.ERROR)
app = Flask(__name__)

@app.get("/puzzle")
def puzzle():
    return jsonify(lab=LAB, book={k: dict(name=v["name"], xy=v["xy"]) for k, v in BOOK.items()}, puzzle=PUZZLE,
                   windows={k: list(v) for k, v in WINDOWS.items()}, request=REQUEST, startMin=hm(START),
                   mpb=MPB, service=SERVICE, chaos=CHAOS, form=puzzle_form(), nurse=NURSE, nurse_role=NURSE_ROLE)

@app.post("/alone")
def alone():
    return llm_stream(alone_messages(), 220)

@app.post("/extract")
def extract():
    return llm_stream(extract_messages(request.json.get("request", REQUEST)), 900)

@app.post("/check")
def check():
    return jsonify(simulate(request.json["order"], hm(START), WINDOWS, required=PUZZLE))

@app.post("/check_text")
def check_text():
    text = request.json["text"]
    m = re.search(r"ROUTE:(.*)", text, re.I)
    line = norm(m.group(1) if m else text)
    order = [sid for _, sid in sorted((line.find(BOOK[s]["key"]), s) for s in PUZZLE if line.find(BOOK[s]["key"]) >= 0)]
    c = re.search(r"BACK AT (?:THE )?LAB:?\s*(\d{1,2})[:.](\d{2})", text, re.I)
    r = simulate(order, hm(START), WINDOWS, required=PUZZLE)
    r["claimed"] = f"{int(c.group(1)):02d}:{c.group(2)}" if c else None
    return jsonify(r)

@app.post("/form")
def form():
    text = request.json["text"]
    req = request.json.get("request", REQUEST)
    try:
        raw = json.loads(text[text.index("["): text.rindex("]") + 1])
    except Exception:
        return jsonify(ok=False, error="The model's answer was not a valid list of facts.")
    allowed = {"start", "visit", "earliest", "latest", "window", "cancel", "speed", "back_by"}
    facts, dropped = [], []
    for f in raw:
        if isinstance(f, dict) and f.get("type") in allowed:
            f = check_fact(dict(f), req)
            (dropped if f.get("dropped") else facts).append(f)
    out = merge_facts(facts)
    out.update(facts=facts, dropped=dropped, missed=missed_sentences(facts, req))
    return jsonify(out)
    
@app.post("/solve")
def solve():
    return jsonify(milp_route(request.json["form"]))

def map_svg(cell=46, m=30):
    W, H = 2 * m + 12 * cell, 2 * m + 8 * cell
    X = lambda x: m + x * cell
    Y = lambda y: m + y * cell
    s = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" style="width:100%">']
    for x in range(13):
        s.append(f'<line x1="{X(x)}" y1="{Y(0)}" x2="{X(x)}" y2="{Y(8)}" stroke="#bbb"/>')
    for y in range(9):
        s.append(f'<line x1="{X(0)}" y1="{Y(y)}" x2="{X(12)}" y2="{Y(y)}" stroke="#bbb"/>')
    lx, ly = LAB
    s.append(f'<rect x="{X(lx) - 16}" y="{Y(ly) - 16}" width="32" height="32" rx="5" fill="#222"/>'
             f'<text x="{X(lx)}" y="{Y(ly) + 5}" font-size="12" font-weight="700" fill="#fff" text-anchor="middle">LAB</text>')
    for sid in PUZZLE:
        st = BOOK[sid]; x, y = st["xy"]; w = window_text(sid)
        s.append(f'<circle cx="{X(x)}" cy="{Y(y)}" r="15" fill="#fff" stroke="#222" stroke-width="{3 if w else 2}"/>'
                 f'<text x="{X(x)}" y="{Y(y) + 5}" font-size="15" font-weight="800" text-anchor="middle">{sid}</text>'
                 f'<text x="{X(x)}" y="{Y(y) + 32}" font-size="12" text-anchor="middle">{st["name"]}</text>')
        if w:
            s.append(f'<text x="{X(x)}" y="{Y(y) - 21}" font-size="12" font-weight="700" text-anchor="middle">⏰ {w}</text>')
    s.append("</svg>")
    return "".join(s)

@app.get("/print")
def print_sheet():
    return Response(f"""<!doctype html><html><head><meta charset="utf-8"><title>The Planning Challenge</title>
<style>@page{{size:A4;margin:14mm}} body{{font-family:system-ui,sans-serif;color:#111;max-width:760px;margin:0 auto}}
h1{{margin:0 0 6px}} .mission{{font-size:15px;line-height:1.45;background:#f4f4f4;padding:10px 14px;border-radius:8px}}
ul{{font-size:15px;line-height:1.6;margin:10px 0}} .ans{{font-size:18px;margin:14px 0;line-height:2.2}}
.box{{display:inline-block;width:34px;height:30px;border:2px solid #111;border-radius:5px;vertical-align:middle;margin:0 2px}}</style></head><body>
<h1>🩸 The Planning Challenge</h1>
<div class="mission"><b>Your mission:</b> {REQUEST}</div>
<ul><li>👩‍⚕️ <b>{NURSE}</b>, our {NURSE_ROLE}, drives the route. Each blood draw takes <b>{SERVICE} minutes</b>. Too early? She waits at the door.</li>
<li><b>1 block</b> (one step along a street) = <b>{MPB} minutes</b> of driving</li>
<li>⏰ Mrs. De Vries (A): drawn <b>before 08:30</b> · ⏰ Mr. Bakker (B): <b>not before 09:30</b></li>
<li><b>Goal:</b> {NURSE} back at the lab as early as possible. You have <b>2 minutes</b>.</li></ul>
{map_svg()}
<div class="ans">Route: LAB → <span class="box"></span> → <span class="box"></span> → <span class="box"></span> → <span class="box"></span> → <span class="box"></span> → <span class="box"></span> → LAB<br>
Back at the lab at: ______ : ______ &nbsp;&nbsp;&nbsp; Table: ____________________</div>
</body></html>""", mimetype="text/html")

@app.get("/")
def index():
    return Response(PAGE, mimetype="text/html")

PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>The Planning Challenge</title>
<style>
:root{--bg:#0b1020;--fg:#eef2ff;--muted:#8b93b8;--card:#18203a;--acc:#ffcc4d;--red:#ff4d6d;--green:#3ddc97;--blue:#4dd4ff;--purple:#b48cff}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font-family:system-ui,-apple-system,sans-serif;height:100vh;overflow:hidden}
#hdr{display:flex;justify-content:space-between;align-items:center;padding:16px 36px 0}
.logo{font-size:28px;font-weight:800;letter-spacing:3px}
#clock{font-size:40px;font-weight:800;font-variant-numeric:tabular-nums}
#timer{font-size:40px;font-weight:800;color:var(--acc);font-variant-numeric:tabular-nums;min-width:170px;text-align:right}
#timer.done{color:var(--red);animation:blink .6s infinite}
#steps-nav{display:flex;gap:10px;margin:10px 36px 0}
.nav{flex:1;text-align:center;font-size:18px;font-weight:800;padding:8px 10px;border-radius:12px;background:#111733;color:var(--muted);border:2px solid transparent}
.nav.on{color:var(--fg);border-color:var(--acc);background:var(--card)}
#main{display:grid;grid-template-columns:60fr 40fr;gap:20px;margin:10px 36px 0;height:calc(100vh - 150px)}
#mapbox{position:relative;background:#111733;border-radius:18px;padding:8px;display:flex;align-items:center;justify-content:center}
#map{width:100%;height:100%}
.street{stroke:#1e2748;stroke-width:2}
.stopg{cursor:pointer}
.stop{fill:#18203a;stroke:#8b93b8;stroke-width:3;transition:all .3s}
.stopg.tw .stop{stroke:var(--acc);stroke-width:4}
.stopg:hover .stop{fill:#26315a}
.stopg.hidden{display:none}
.stopg.cancel{opacity:.25}
.sl{fill:#fff;font-size:22px;font-weight:800;text-anchor:middle;pointer-events:none}
.sn{fill:#c9d0f0;font-size:17px;text-anchor:middle;font-weight:600;pointer-events:none}
.sw{fill:var(--acc);font-size:16px;text-anchor:middle;font-weight:700;pointer-events:none}
.lab{fill:var(--blue)} .labt{fill:#0b1020;font-size:16px;font-weight:900;text-anchor:middle}
.popt{fill:#fff;font-size:17px;font-weight:800}
#mapinfo{fill:var(--acc);font-size:22px;font-weight:800}
#feed{position:absolute;left:18px;bottom:14px;width:64%;pointer-events:none}
.fl{background:#0b1020e6;border-radius:10px;padding:6px 12px;margin-top:5px;font-size:19px;font-weight:600;animation:fadein .3s}
.fl.good{border-left:5px solid var(--green)} .fl.bad{border-left:5px solid var(--red);color:#ffd0d8}
#side{display:flex;flex-direction:column;gap:12px;min-height:0}
#board{background:#111733;border-radius:18px;padding:12px 18px}
.bh{font-size:19px;font-weight:800;margin-bottom:4px}
.br{display:flex;justify-content:space-between;align-items:center;font-size:19px;padding:5px 10px;border-radius:10px;margin:4px 0;background:var(--card);animation:fadein .4s}
.br.bad{opacity:.75} .br i{display:inline-block;width:12px;height:12px;border-radius:50%;margin-right:8px}
.br b{font-variant-numeric:tabular-nums}
.be{color:var(--muted);font-size:17px}
#panel{flex:1;background:#111733;border-radius:18px;padding:14px 18px;overflow:hidden;min-height:0}
#panel h2{margin:0 0 6px;font-size:27px} #panel h2 small{font-size:16px;color:var(--muted);font-weight:600}
.sub{font-size:17px;color:var(--muted);margin:6px 0}
.mission{font-size:21px;line-height:1.45;background:var(--card);border-radius:14px;padding:12px 16px}
.rules{font-size:20px;line-height:1.7;margin-top:10px}
.out{white-space:pre-wrap;font-family:ui-monospace,Menlo,monospace;font-size:17px;line-height:1.4;background:var(--card);border-radius:12px;padding:10px 12px;max-height:40vh;overflow:hidden}
.out.small{font-size:13px;max-height:16vh}
.out.model{font-size:14px;max-height:none;border-left:4px solid var(--green)}
.out:empty{display:none}
.sh{font-size:19px;font-weight:800;color:var(--acc);margin:10px 0 4px}
.req{font-size:16px;color:var(--muted);font-style:italic}
.fx{font-size:17px;margin:6px 0}
table.form{width:100%;border-collapse:collapse;font-size:17px}
table.form th{width:36px;text-align:left;color:var(--muted);padding:4px 6px}
table.form td{padding:4px 8px;background:var(--card)}
table.form tr{border-bottom:3px solid #111733}
table.form tr.new td{background:#0f3d2c} table.form tr.chg td{background:#4a3a0a} table.form tr.gone td{background:#3a1424;text-decoration:line-through;color:var(--muted)}
td.tag{width:96px;font-size:13px;font-weight:800;text-align:right;text-decoration:none!important}
.chgt{color:var(--acc);font-size:13px}
.warn{color:var(--red);font-size:19px;margin-top:8px;font-weight:700;line-height:1.4}
.lesson{margin-top:10px;font-size:19px;font-weight:700;background:var(--card);border-radius:12px;padding:10px 14px;border-left:5px solid var(--acc);animation:fadein .5s}
.pickr{font-size:30px;font-weight:800;margin:14px 0;line-height:1.4}
.pickr b{color:var(--acc)}
.event{display:flex;gap:16px;align-items:center;background:var(--card);border-radius:16px;padding:14px 18px;font-size:21px;line-height:1.4;border:3px solid var(--acc);animation:fadein .4s}
.ei{font-size:60px}
.steps{margin-top:6px}
.step{font-size:17px;padding:5px 10px;border-radius:8px;background:var(--card);margin:4px 0;animation:fadein .3s;border-left:4px solid #8b93b8}
.step.bad{border-left-color:var(--red)} .step.good{border-left-color:var(--acc)}
.step.proof{border-left-color:var(--green);font-size:18px;background:#0f3d2c}
.step small{color:var(--muted)}
.facts{max-height:30vh;overflow:hidden;margin:6px 0}
.fact{font-size:14.5px;padding:3px 8px;border-radius:6px;background:var(--card);margin:3px 0;animation:fadein .3s}
.fact .q{color:var(--muted);font-style:italic}
.fact.fixed{border-left:4px solid var(--acc)}
.fact small{color:var(--acc)}
#ask{position:fixed;left:50%;bottom:40px;transform:translateX(-50%);background:var(--card);border-radius:18px;padding:18px 26px;display:none;box-shadow:0 10px 50px #000a;width:720px;z-index:20}
.al{font-size:20px;color:var(--muted);margin-bottom:8px}
#ask input{font:inherit;font-size:26px;background:var(--bg);color:var(--fg);border:2px solid #2a3560;border-radius:12px;padding:8px 14px;width:100%}
#stamp{position:fixed;right:110px;top:40%;transform:rotate(-10deg) scale(3);opacity:0;pointer-events:none;border:8px solid var(--green);color:var(--green);
  border-radius:18px;padding:16px 30px;background:#0b1020ee;text-align:center;transition:all .35s cubic-bezier(.3,1.6,.5,1);z-index:15}
#stamp.show{opacity:1;transform:rotate(-10deg) scale(1)}
.sb{font-size:64px;font-weight:900;letter-spacing:4px} .ss{font-size:21px;color:var(--fg)}
#wheelov{position:fixed;inset:0;background:#05070fdd;display:none;flex-direction:column;align-items:center;justify-content:center;z-index:30}
#wheelwrap{position:relative;width:520px;height:520px}
#wheel{width:520px;height:520px;transform-origin:50% 50%}
#pointer{position:absolute;left:50%;top:-18px;transform:translateX(-50%);width:0;height:0;border-left:24px solid transparent;border-right:24px solid transparent;border-top:44px solid #fff;filter:drop-shadow(0 4px 8px #000);z-index:2}
#wres{font-size:56px;font-weight:900;margin-top:24px;min-height:70px;color:var(--acc)}
.wt{font-size:30px;color:var(--muted);margin-bottom:18px;font-weight:700}
.hint{position:fixed;bottom:3px;right:12px;font-size:11px;color:#3a4266}
@keyframes blink{50%{opacity:.35}} @keyframes fadein{from{opacity:0;transform:translateY(6px)}}
</style></head><body>
<div id="hdr"><span class="logo">🩸 THE PLANNING CHALLENGE</span><span id="clock">🕗 08:00</span><span id="timer"></span></div>
<div id="steps-nav">
  <div class="nav" id="n_mission">1 · 🩸 The problem</div>
  <div class="nav" id="n_opt">2 · 🧮 Optimizer alone</div>
  <div class="nav" id="n_alone">3 · 🤖 AI only</div>
  <div class="nav" id="n_engine">4 · 🧠 AI + optimizer</div>
</div>
<div id="main">
  <div id="mapbox"><svg id="map"></svg><div id="feed"></div></div>
  <div id="side"><div id="board"></div><div id="panel"><div id="pbody"></div></div></div>
</div>
<div id="ask"></div>
<div id="stamp"><div class="sb">APPROVED ✓</div><div class="ss">by the planner, not by the AI</div></div>
<div id="wheelov"><div class="wt">🎡 What goes wrong today?</div><div id="wheelwrap"><div id="pointer"></div><svg id="wheel" viewBox="0 0 500 500"></svg></div><div id="wres"></div></div>
<div class="hint">1 problem · 2 optimizer · 3 AI only · 4 AI+optimizer · Space next · S timer · T table route · 5 chaos · E room rule · U undo chaos · M mute · X reset</div>
<script>
const $=id=>document.getElementById(id);
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const clean=s=>s.replace(/<think>[\s\S]*?(<\/think>|$)/g,'').trim();
const fmtT=t=>{t=Math.round(t);return `${String(Math.floor(t/60)).padStart(2,'0')}:${String(t%60).padStart(2,'0')}`;};
const fmtN=n=>Number(n).toLocaleString('en-US');
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
const NS='http://www.w3.org/2000/svg', CELL=64, M=52, X=x=>M+x*CELL, Y=y=>M+y*CELL, MS_PER_MIN=70;
const TABLE_COLORS=['#4dd4ff','#ff9f43','#f472b6','#facc15','#a3e635'];
const C_OPT='#b48cff', C_AI='#ff4d6d', C_BOTH='#3ddc97';
let P=null, mode='mission', step=0, busy=false, board=[], tableNo=1, pick=null, events=[], usedChaos=new Set(),
    form=null, prevForm=null, aloneText='', timerIv=null, muted=false, AC=null;

// ---------- sound (offline, generated) ----------
function beep(f,d,type='sine',v=.15){ if(muted) return; AC=AC||new AudioContext();
  const o=AC.createOscillator(), g=AC.createGain(); o.type=type; o.frequency.value=f; g.gain.value=v;
  o.connect(g); g.connect(AC.destination); o.start(); g.gain.exponentialRampToValueAtTime(0.0001,AC.currentTime+d); o.stop(AC.currentTime+d); }
const ding=()=>{beep(880,.15); setTimeout(()=>beep(1320,.2),90);};
const buzz=()=>beep(140,.4,'sawtooth',.2);
const fanfare=()=>[523,659,784,1047].forEach((f,i)=>setTimeout(()=>beep(f,.28,'triangle',.18),i*120));

function svgEl(tag,attrs,parent){const e=document.createElementNS(NS,tag);for(const k in attrs)e.setAttribute(k,attrs[k]);if(parent)parent.appendChild(e);return e;}
async function post(u,b){const r=await fetch(u,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)});return r.json();}
async function streamTo(u,b,el){
  const r=await fetch(u,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)});
  const rd=r.body.getReader(),dec=new TextDecoder(); let out='';
  for(;;){const {value,done}=await rd.read(); if(done) break; out+=dec.decode(value,{stream:true}); el.textContent=clean(out)||'💭 …';}
  return clean(out);
}

// ---------- map ----------
function drawMap(){
  const s=$('map'); s.setAttribute('viewBox',`0 0 ${2*M+12*CELL} ${2*M+8*CELL+20}`); s.innerHTML='';
  const g=svgEl('g',{},s);
  for(let x=0;x<=12;x++) svgEl('line',{class:'street',x1:X(x),y1:Y(0),x2:X(x),y2:Y(8)},g);
  for(let y=0;y<=8;y++) svgEl('line',{class:'street',x1:X(0),y1:Y(y),x2:X(12),y2:Y(y)},g);
  svgEl('g',{id:'trail'},s); svgEl('g',{id:'preview'},s);
  svgEl('rect',{class:'lab',x:X(P.lab[0])-28,y:Y(P.lab[1])-28,width:56,height:56,rx:10},s);
  svgEl('text',{class:'labt',x:X(P.lab[0]),y:Y(P.lab[1])+6},s).textContent='LAB';
  svgEl('text',{class:'sn',x:X(P.lab[0]),y:Y(P.lab[1])+48},s).textContent=`${P.nurse} starts here`;
  for(const [id,st] of Object.entries(P.book)){
    const sg=svgEl('g',{class:'stopg',id:'s_'+id},s);
    svgEl('circle',{class:'stop',cx:X(st.xy[0]),cy:Y(st.xy[1]),r:22},sg);
    svgEl('text',{class:'sl',x:X(st.xy[0]),y:Y(st.xy[1])+8},sg).textContent=id;
    svgEl('text',{class:'sn',x:X(st.xy[0]),y:Y(st.xy[1])+46},sg).textContent=st.name;
    svgEl('text',{class:'sw',id:'w_'+id,x:X(st.xy[0]),y:Y(st.xy[1])-32},sg);
    sg.addEventListener('click',()=>clickStop(id));
  }
  svgEl('g',{id:'pops'},s);
  const car=svgEl('g',{id:'car'},s); car.style.display='none';
  svgEl('text',{'text-anchor':'middle','dominant-baseline':'central','font-size':40},car).textContent='🚗';
  svgEl('rect',{x:-50,y:22,width:100,height:26,rx:8,fill:'#0b1020',stroke:'#ffcc4d','stroke-width':2},car);
  svgEl('text',{y:40,'text-anchor':'middle','font-size':16,'font-weight':800,fill:'#ffcc4d'},car).textContent='👩‍⚕️ '+P.nurse;
  svgEl('text',{id:'mapinfo',x:X(0),y:Y(8)+52},s);
}
function setRules(rules){
  for(const id of Object.keys(P.book)){
    const sg=$('s_'+id), v=rules.visits[id], inPuzzle=P.puzzle.includes(id);
    sg.classList.toggle('hidden',!v&&!inPuzzle);
    sg.classList.toggle('cancel',!v&&inPuzzle);
    sg.classList.toggle('tw',!!(v&&(v.nb||v.bf)));
    $('w_'+id).textContent=v&&(v.bf||v.nb)?'⏰ '+[v.nb?'not before '+v.nb:'',v.bf?'before '+v.bf:''].filter(Boolean).join(' · '):'';
  }
  const info=[]; if(rules.mpb!==P.mpb) info.push(`❄️ ${rules.mpb} min per block`); if(rules.back_before) info.push(`☕ back before ${rules.back_before}`);
  $('mapinfo').textContent=info.join('     ');
}
function puzzleRules(){ const v={}; P.puzzle.forEach(id=>{const w=P.windows[id]||[null,null]; v[id]={nb:w[0],bf:w[1]};}); return {visits:v,mpb:P.mpb,back_before:null}; }
function formRules(f){ const v={}; f.visits.forEach(x=>{ if(x.id) v[x.id]={nb:x.not_before,bf:x.before}; }); return {visits:v,mpb:f.mpb,back_before:f.back_before}; }
function setClock(t){ $('clock').textContent='🕗 '+fmtT(t); }
function placeCar(p){ $('car').setAttribute('transform',`translate(${X(p[0])},${Y(p[1])})`); }
function clearRoute(){ $('trail').innerHTML=''; $('pops').innerHTML=''; $('preview').innerHTML=''; $('car').style.display='none'; $('feed').innerHTML=''; setClock(P.startMin); }
function feed(msg,cls=''){ const f=$('feed'), d=document.createElement('div'); d.className='fl '+cls; d.textContent=msg; f.appendChild(d); while(f.children.length>6) f.removeChild(f.firstChild); }

// ---------- the drive ----------
function manhattanAt(a,b,k){ const dx=b[0]-a[0], dy=b[1]-a[1], L=Math.abs(dx)+Math.abs(dy); if(!L) return a; const s=k*L;
  return s<=Math.abs(dx)?[a[0]+Math.sign(dx)*s,a[1]]:[b[0],a[1]+Math.sign(dy)*(s-Math.abs(dx))]; }
function moveLeg(a,b,t0,t1,color){
  return new Promise(res=>{
    const dur=Math.max(350,(t1-t0)*MS_PER_MIN);
    const p=svgEl('path',{d:`M${X(a[0])},${Y(a[1])} H${X(b[0])} V${Y(b[1])}`,fill:'none',stroke:color,'stroke-width':8,'stroke-linecap':'round','stroke-linejoin':'round',opacity:.9},$('trail'));
    const L=p.getTotalLength()||1; p.style.strokeDasharray=L; p.style.strokeDashoffset=L;
    const st=performance.now();
    (function f(now){ const k=Math.min(1,(now-st)/dur);
      p.style.strokeDashoffset=L*(1-k); placeCar(manhattanAt(a,b,k)); setClock(t0+(t1-t0)*k);
      if(k<1) requestAnimationFrame(f); else res(); })(st);
  });
}
function tick(t0,t1,ms){ return new Promise(res=>{ const st=performance.now();
  (function f(now){ const k=Math.min(1,(now-st)/ms); setClock(t0+(t1-t0)*k); if(k<1) requestAnimationFrame(f); else res(); })(st); }); }
function pop(leg,idx){
  const st=P.book[leg.id], right=st.xy[0]<10, x=right?X(st.xy[0])+30:X(st.xy[0])-150, y=Y(st.xy[1])-14;
  const g=svgEl('g',{},$('pops'));
  svgEl('rect',{x,y:y-20,width:120,height:34,rx:10,fill:leg.ok?'#0f3d2c':'#4a1020',stroke:leg.ok?'#3ddc97':'#ff4d6d','stroke-width':2},g);
  svgEl('text',{x:x+10,y:y+3,class:'popt'},g).textContent=`${idx}. ${leg.ok?'✅':'❌'} ${fmtT(leg.start)}`;
}
async function drive(r,color){
  $('trail').innerHTML=''; $('pops').innerHTML=''; $('car').style.display='block'; placeCar(P.lab); setClock(r.start);
  let i=0;
  for(const leg of r.legs){ i++;
    await moveLeg(leg.frm,leg.to,leg.dep,leg.arr,color);
    if(leg.wait>0){ feed(`⏳ ${fmtT(leg.arr)} ${P.nurse} waits ${leg.wait} min at ${leg.name}'s door`); await tick(leg.arr,leg.start,700); }
    pop(leg,i);
    if(leg.ok){ ding(); feed(`✅ ${fmtT(leg.start)} ${leg.name}`,'good'); } else { buzz(); feed(`❌ ${fmtT(leg.start)} ${leg.why}`,'bad'); }
    await sleep(500); await tick(leg.start,leg.start+P.service,300);
  }
  await moveLeg(r.home.frm,P.lab,r.home.dep,r.home.arr,color);
  for(const n of r.missing){ buzz(); feed(`😱 Forgot ${n}!`,'bad'); await sleep(400); }
  if(r.late){ buzz(); feed(`☕ Missed the team meeting (needed back before ${r.back_before})`,'bad'); await sleep(300); }
  feed(`🏁 ${P.nurse} is back at the lab at ${r.back}`,r.ok?'good':'bad'); if(r.ok) fanfare();
}

// ---------- leaderboard ----------
function addBoard(label,r,color){ board=board.filter(b=>b.label!==label); board.push({label,back:r.back_min,ok:r.ok,color}); renderBoard(); }
function renderBoard(){
  const s=[...board].sort((a,b)=>(b.ok-a.ok)||(a.back-b.back)); let medal=0;
  $('board').innerHTML='<div class="bh">🏆 Leaderboard</div>'+(s.length?s.map(b=>{const m=b.ok?(['🥇','🥈','🥉'][medal++]||''):'';
    return `<div class="br ${b.ok?'':'bad'}"><span><i style="background:${b.color}"></i>${m} ${esc(b.label)}</span><b>${fmtT(b.back)} ${b.ok?'✅':'❌'}</b></div>`;}).join(''):'<div class="be">No plans yet</div>');
}

// ---------- modes ----------
function setNav(m){ ['mission','opt','alone','engine'].forEach(k=>$('n_'+k).classList.toggle('on',k===m)); }
function setMode(m){
  mode=m; step=0; pick=null; $('stamp').className=''; clearRoute(); setNav(m);
  if(m!=='chaos') setRules(puzzleRules());
  const pb=$('pbody');
  if(m==='mission') pb.innerHTML=`<h2>🩸 The problem</h2><div class="sub" style="font-size:20px">👩‍⚕️ <b style="color:var(--fg)">${esc(P.nurse)}</b> is our ${esc(P.nurse_role)}. One car, one morning.</div>
    <div class="mission">${esc(P.request)}</div><div class="rules">
    🚗 1 block = <b>${P.mpb} min</b> · 🩸 draw = <b>${P.service} min</b><br>⏰ A <b>before ${P.windows.A[1]}</b> · ⏰ B <b>not before ${P.windows.B[0]}</b><br>
    🏁 ${esc(P.nurse)} back at the lab as early as possible<br>⏱ Tables: <b>2 minutes</b>. Go!</div>`;
  if(m==='opt'){ pb.innerHTML=`<h2>🧮 Optimizer alone <small>no AI</small></h2><div class="sub">An expert typed the rules into the system, field by field. Space: solve.</div>
      <div id="eng"><div id="formbox"><pre class="out small">${esc(expertInput(P.form))}</pre>${formHTML(P.form,null)}</div><div id="calc"></div></div>`; }
  if(m==='table') pb.innerHTML=`<h2>👥 Tables</h2><div class="sub">Space or T: enter a table's route.</div>`;
  if(m==='alone') pb.innerHTML=`<h2>🤖 AI only <small>just chatting</small></h2><div class="sub">Space: the chatbot reads the request, plans, and does the math itself.</div><div class="req">“${esc(P.request)}”</div><pre id="out" class="out"></pre>`;
  if(m==='engine') pb.innerHTML=`<h2>🧠 AI + optimizer</h2><div class="sub">Space: ① the AI reads every sentence · ② the optimizer calculates · ③ you decide.</div><div id="eng"></div>`;
  if(m==='chaos'){ pb.innerHTML=`<h2>🎡 Chaos round</h2><div class="sub">Space: spin the wheel.${events.length?' Active: '+events.map(e=>e.icon).join(' '):''}</div><div id="eng"></div>`;
    if(form) setRules(formRules(form)); }
}
function expertInput(f){
  return JSON.stringify({start_time:f.start,minutes_per_block:f.mpb,back_before:f.back_before,
    visits:f.visits.map(v=>({id:v.id,not_before:v.not_before,before:v.before}))});
}
function lesson(html){ const pb=$('pbody'); pb.insertAdjacentHTML('beforeend',`<div class="lesson">${html}</div>`); }

// tables (extra)
function startPick(){
  setMode('table');
  askInput('Which table? (name)',`Table ${tableNo}`,name=>{ pick={name:name.trim()||`Table ${tableNo}`,order:[]}; renderPick(); });
}
function renderPick(){
  $('pbody').innerHTML=`<h2>👥 ${esc(pick.name)}</h2><div class="sub">Click the stops in order (or type A–F).<br>Enter/Space = drive · Backspace = undo · Esc = cancel</div>
    <div class="pickr">LAB → ${pick.order.map(id=>`<b>${id}</b>`).join(' → ')}${pick.order.length?' → ':''}…</div>`;
  const pv=$('preview'); pv.innerHTML='';
  const pts=[P.lab,...pick.order.map(id=>P.book[id].xy)];
  if(pts.length>1){ let d=`M${X(pts[0][0])},${Y(pts[0][1])}`; for(let i=1;i<pts.length;i++) d+=` H${X(pts[i][0])} V${Y(pts[i][1])}`;
    svgEl('path',{d,fill:'none',stroke:'#8b93b8','stroke-width':4,'stroke-dasharray':'8 8'},pv); }
}
function clickStop(id){ if(!pick||busy||!P.puzzle.includes(id)||pick.order.includes(id)) return; pick.order.push(id); beep(660,.08); renderPick(); }
async function finishPick(){
  if(!pick||!pick.order.length) return;
  const p=pick; pick=null; $('preview').innerHTML=''; busy=true;
  const r=await post('/check',{order:p.order}); const color=TABLE_COLORS[(tableNo-1)%TABLE_COLORS.length]; tableNo++;
  $('pbody').innerHTML=`<h2>👥 ${esc(p.name)}</h2><div class="pickr">LAB → ${r.order.join(' → ')} → LAB</div><div class="sub">Space: next table</div>`;
  await drive(r,color); addBoard('👥 '+p.name,r,color); busy=false;
}

// 3 · AI only
async function aloneAsk(){ busy=true; $('feed').innerHTML=''; aloneText=await streamTo('/alone',{},$('out')); step=1; busy=false;
  feed('Space: let\'s drive the AI\'s plan and see'); }
async function aloneDrive(){
  busy=true; step=2;
  const r=await post('/check_text',{text:aloneText});
  if(!r.order.length){ buzz(); feed('🤷 The AI gave no usable route','bad'); busy=false; return; }
  $('feed').innerHTML=''; feed(`🤖 The AI promised: back at ${r.claimed||'??'}, all rules OK`); await sleep(1200);
  await drive(r,C_AI);
  if(r.claimed) feed(`🤖 Promised ${r.claimed} · reality ${r.back}`,r.claimed===r.back&&r.ok?'good':'bad');
  addBoard('🤖 AI only',r,C_AI);
  $('out').style.maxHeight='22vh';
  lesson(r.ok&&r.claimed===r.back?'It got lucky this time. But nothing guarantees it, and nothing proves it.'
                                  :'It understood the request perfectly, and sounded sure. But it <b>predicts</b> words, it doesn\'t calculate.');
  busy=false;
}

// form + facts (shared by 2, 4 and chaos)
function ruleTxt(v){ return [v.not_before?`not before ${v.not_before}`:'',v.before?`before ${v.before}`:''].filter(Boolean).join(' · '); }
function formHTML(f,prev){
  const pv={}; if(prev) prev.visits.forEach(v=>{ if(v.id) pv[v.id]=v; });
  let rows=f.visits.map(v=>{ let cls='',tag='';
    if(prev){ const o=v.id&&pv[v.id]; if(!o){cls='new';tag='NEW';} else if(ruleTxt(o)!==ruleTxt(v)){cls='chg';tag='CHANGED';} }
    return `<tr class="${cls}"><th>${v.id||'?'}</th><td>${esc(v.name)}${ruleTxt(v)?' · ⏰ '+ruleTxt(v):''}</td><td class="tag">${tag}</td></tr>`;}).join('');
  if(prev){ const ids=new Set(f.visits.map(v=>v.id));
    prev.visits.filter(v=>v.id&&!ids.has(v.id)).forEach(v=>{ rows+=`<tr class="gone"><th>${v.id}</th><td>${esc(v.name)}</td><td class="tag">CANCELLED</td></tr>`; }); }
  const ex=[`🕗 start ${f.start}`,`🚗 ${f.mpb} min/block`+(prev&&prev.mpb!==f.mpb?' <b class="chgt">CHANGED</b>':'')];
  if(f.back_before) ex.push(`☕ back before ${f.back_before}`+(prev&&prev.back_before!==f.back_before?' <b class="chgt">NEW</b>':''));
  return `<div class="fx">${ex.join(' &nbsp;·&nbsp; ')}</div><table class="form">${rows}</table>`+
    (f.unknown&&f.unknown.length?`<div class="warn">⚠️ Not in the address book: ${esc(f.unknown.join(', '))}. The optimizer won't guess.</div>`:'');
}
function factLabel(f){
  switch(f.type){
    case 'start': return `🕗 start ${f.time}`;
    case 'visit': return `👤 ${f.name}`;
    case 'earliest': return `⏰ ${f.name} not before ${f.time}`;
    case 'latest': return `⏰ ${f.name} before ${f.time}`;
    case 'window': return `⏰ ${f.name} ${f.time}–${f.time2}`;
    case 'cancel': return `🚫 cancel ${f.name}`;
    case 'speed': return `🚗 ${f.minutes} min per block`;
    case 'back_by': return `☕ back at the lab by ${f.time}`;
    default: return f.type;
  }
}
function factsHTML(facts){
  return '<div class="facts">'+(facts||[]).map(f=>`<div class="fact ${f.fixed?'fixed':''}"><span class="q">“${esc(f.say||'')}”</span> → <b>${esc(factLabel(f))}</b>`+
    (f.fixed?` <small>🛡️ rule check: ${esc(f.fixed)}</small>`:'')+`</div>`).join('')+'</div>';
}
async function understand(reqText){
  busy=true;
  $('eng').innerHTML=`<div class="sh">① The AI reads every sentence</div><div class="req">“${esc(reqText)}”</div><pre id="jout" class="out small"></pre><div id="formbox"></div><div id="calc"></div>`;
  const text=await streamTo('/extract',{request:reqText},$('jout'));
  const f=await post('/form',{text,request:reqText}); busy=false;
  if(!f.ok){ buzz(); $('formbox').innerHTML=`<div class="warn">${esc(f.error)} Space: try again.</div>`; return false; }
  $('jout').style.display='none'; prevForm=form; form=f;
  $('formbox').innerHTML=factsHTML(f.facts)+
    (f.dropped||[]).map(d=>`<div class="fact fixed"><span class="q">“${esc(d.say||'')}”</span> <small>🛡️ ignored: ${esc(d.dropped)}</small></div>`).join('')+
    formHTML(f,mode==='chaos'?prevForm:null)+
    (f.cancelled&&f.cancelled.length?`<div class="sub">🚫 Cancelled: ${esc(f.cancelled.join(', '))}</div>`:'')+
    (f.notes||[]).map(n=>`<div class="warn">⚠️ ${esc(n)}</div>`).join('')+
    (f.missed||[]).map(s=>`<div class="warn">⚠️ The AI may have missed: “${esc(s)}”. Check before planning.</div>`).join('');
  if((f.missed||[]).length) buzz();
  if(mode==='chaos') setRules(formRules(f));
  return true;
}

// the optimizer, step by step (shared by 2, 4 and chaos)
function ghost(order,color){
  [...$('trail').children].forEach(p=>p.setAttribute('opacity',.15));
  const pts=[P.lab,...order.map(id=>P.book[id].xy),P.lab];
  let d=`M${X(pts[0][0])},${Y(pts[0][1])}`; for(let i=1;i<pts.length;i++) d+=` H${X(pts[i][0])} V${Y(pts[i][1])}`;
  svgEl('path',{d,fill:'none',stroke:color,'stroke-width':5,'stroke-linecap':'round','stroke-linejoin':'round',opacity:.85},$('trail'));
}
async function calculate(color,title){
  busy=true;
  const r=await post('/solve',{form});
  const m=r.model||{};
  if($('formbox')) $('formbox').style.display='none';
  $('calc').innerHTML=`<div class="sh">${title} <span style="color:var(--muted);font-size:15px">${esc(m.solver||'MILP')}</span></div>
    <pre class="out model">${esc((m.lines||[]).join('\n'))}</pre>
    <div class="sub">${m.binaries} yes/no decisions · ${m.constraints} constraints · ${fmtN(m.routes||0)} possible routes</div>
    <div id="steps" class="steps"></div>`;
  const box=$('steps'); $('feed').innerHTML=''; $('trail').innerHTML=''; $('pops').innerHTML='';
  const add=(html,cls)=>{ const d=document.createElement('div'); d.className='step '+cls; d.innerHTML=html; box.appendChild(d); while(box.children.length>5) box.removeChild(box.firstChild); };
  let n=0;
  for(const s of (r.steps||[])){
    if(s.kind==='guess'){
      ghost(s.order,s.ok?'#8b93b8':'#ff4d6d');
      add(`💡 Quick guess (nearest stop first): back ${s.back} ${s.ok?'✅':'❌ breaks a rule'}`, s.ok?'':'bad');
      s.ok?beep(520,.1):buzz();
    } else {
      n++; ghost(s.order,'#ffcc4d');
      add(`🔎 Try ${n}: ${s.ask?`“back by ${s.ask}?”`:'“any route that meets every rule?”'} → ${s.back} ✅ <small>${s.ms} ms</small>`,'good');
      beep(560+n*70,.1);
    }
    await sleep(900);
  }
  if(r.ok===false){
    buzz();
    add(`🧮 ${r.proof&&r.proof.cap?`“Back by ${r.proof.cap}?”`:'“Any route that meets every rule?”'} → <b>impossible</b>`,'bad');
    $('calc').insertAdjacentHTML('beforeend',`<div class="warn">🚫 Infeasible: mathematically, no route can meet all rules.<br>The optimizer says no instead of guessing. Planner, your call!</div>`);
    busy=false; return null;
  }
  add(r.proof&&r.proof.cap?`🧮 “Back by ${r.proof.cap}?” → <b>impossible</b>. <b>${r.back} is proven optimal.</b> <small>${m.solves} solves · ${m.ms} ms</small>`
                          :`🧮 Solver confirms: <b>${r.back} is proven optimal.</b> <small>${m.ms} ms</small>`,'proof');
  fanfare(); await sleep(1400);
  $('trail').innerHTML=''; await drive(r,color);
  busy=false; return r;
}
function approve(){ $('stamp').className='show'; fanfare(); }

// chaos (extra)
function drawWheel(){
  const n=P.chaos.length, R=240, cx=250, cy=250, cols=['#ff6b8b','#4dd4ff','#ffcc4d','#b48cff','#5ee6a8','#ff9f43']; let h='';
  P.chaos.forEach((c,i)=>{ const a0=(i*360/n-90)*Math.PI/180, a1=((i+1)*360/n-90)*Math.PI/180;
    h+=`<path d="M${cx},${cy} L${cx+R*Math.cos(a0)},${cy+R*Math.sin(a0)} A${R},${R} 0 0 1 ${cx+R*Math.cos(a1)},${cy+R*Math.sin(a1)} Z" fill="${cols[i%cols.length]}" stroke="#0b1020" stroke-width="5"/>`;
    const am=((i+.5)*360/n-90)*Math.PI/180;
    h+=`<text x="${cx+R*.64*Math.cos(am)}" y="${cy+R*.64*Math.sin(am)}" text-anchor="middle" dominant-baseline="central" font-size="54">${c.icon}</text>`; });
  $('wheel').innerHTML=h+`<circle cx="${cx}" cy="${cy}" r="36" fill="#0b1020" stroke="#fff" stroke-width="4"/>`;
}
function spin(){
  const avail=P.chaos.map((c,i)=>i).filter(i=>!usedChaos.has(i));
  if(!avail.length){ feed('No chaos left. What a day 😅'); return; }
  busy=true;
  const i=avail[Math.floor(Math.random()*avail.length)]; usedChaos.add(i);
  const ov=$('wheelov'), w=$('wheel'); ov.style.display='flex'; $('wres').textContent='';
  w.style.transition='none'; w.style.transform='rotate(0deg)'; w.getBoundingClientRect();
  const seg=360/P.chaos.length, target=360*6+(360-(i*seg+seg/2));
  w.style.transition='transform 4.2s cubic-bezier(.12,.8,.2,1)'; w.style.transform=`rotate(${target}deg)`;
  const tv=setInterval(()=>beep(900+Math.random()*300,.03,'square',.05),110);
  setTimeout(()=>{ clearInterval(tv); fanfare(); const c=P.chaos[i]; $('wres').textContent=`${c.icon} ${c.title}`;
    setTimeout(()=>{ ov.style.display='none'; addEvent(c); busy=false; },1600); },4300);
}
function addEvent(c){
  events.push(c); mode='chaos'; setNav('engine'); clearRoute(); $('stamp').className='';
  $('pbody').innerHTML=`<h2>🎡 Chaos round</h2><div class="event"><div class="ei">${c.icon}</div><div><b>${esc(c.title)}</b><br>${esc(c.text)}</div></div>
    <div class="sub">Space: tell the AI. It re-reads the whole request.</div><div id="eng"></div>`;
  step=1;
}
function chaosReq(){ return P.request+' '+events.map(e=>e.text).join(' '); }

async function next(){
  if(busy) return;
  if(mode==='mission') return;
  if(mode==='opt'){
    if(step===0){ form=P.form; const r=await calculate(C_OPT,'The optimizer calculates'); if(r){ addBoard('🧮 Optimizer alone',r,C_OPT);
      lesson('Perfect, and proven. But an expert had to turn the request into exact rules first. Every change, every phone call: the same again.'); } step=1; }
    return;
  }
  if(mode==='table'){ if(pick) return finishPick(); return startPick(); }
  if(mode==='alone'){ if(step===0) return aloneAsk(); if(step===1) return aloneDrive(); return; }
  if(mode==='engine'){
    if(step===0){ form=null; if(await understand(P.request)) step=1; return; }
    if(step===1){ const r=await calculate(C_BOTH,'② The optimizer calculates'); if(r){ addBoard('🧠 AI + optimizer',r,C_BOTH);
      $('calc').insertAdjacentHTML('beforeend',`<div class="sh">③ You decide</div><div class="sub">Space: the planner approves.</div>`); step=2; } return; }
    if(step===2){ approve(); lesson('The AI understands you. The optimizer calculates. <b>You decide.</b>'); step=3; return; }
    return;
  }
  if(mode==='chaos'){
    if(step===0) return spin();
    if(step===1){ if(await understand(chaosReq())) step=2; return; }
    if(step===2){ const r=await calculate(C_BOTH,'② The optimizer recalculates'); if(r){
      $('calc').insertAdjacentHTML('beforeend',`<div class="sh">③ You decide</div><div class="sub">Space: the planner approves.</div>`); step=3; } return; }
    if(step===3){ approve(); step=0; return; }
  }
}

// input box + timer
function askInput(label,value,cb){
  const a=$('ask'); a.style.display='block';
  a.innerHTML=`<div class="al">${label}</div><input id="ai" value="${esc(value)}">`;
  const i=$('ai'); i.focus(); i.select();
  i.onkeydown=e=>{ if(e.key==='Enter'){ e.preventDefault(); a.style.display='none'; cb(i.value); } if(e.key==='Escape'){ a.style.display='none'; } };
}
function timer(){
  if(timerIv){ clearInterval(timerIv); timerIv=null; $('timer').textContent=''; $('timer').classList.remove('done'); return; }
  const end=Date.now()+120000;
  timerIv=setInterval(()=>{ const s=Math.max(0,Math.round((end-Date.now())/1000));
    $('timer').textContent=s?`⏱ ${Math.floor(s/60)}:${String(s%60).padStart(2,'0')}`:'TIME! ✋';
    if(s<=10&&s>0) beep(700,.05,'square',.06);
    $('timer').classList.toggle('done',!s); if(!s){ buzz(); clearInterval(timerIv); timerIv=null; } },1000);
}

document.addEventListener('keydown',e=>{
  if(['INPUT','TEXTAREA'].includes(e.target.tagName)) return;
  const k=e.key.toLowerCase();
  if(k==='s'){ timer(); return; }
  if(k==='m'){ muted=!muted; feed(muted?'🔇 sound off':'🔊 sound on'); return; }
  if(pick){
    if(/^[a-f]$/.test(k)){ clickStop(k.toUpperCase()); return; }
    if(k==='enter'||k===' '){ e.preventDefault(); finishPick(); return; }
    if(k==='backspace'){ pick.order.pop(); renderPick(); return; }
    if(k==='escape'){ pick=null; setMode('table'); return; }
    return;
  }
  if(busy) return;
  if(k==='1') setMode('mission');
  else if(k==='2') setMode('opt');
  else if(k==='3') setMode('alone');
  else if(k==='4') setMode('engine');
  else if(k==='5') setMode('chaos');
  else if(k==='t') startPick();
  else if(k===' '||k==='arrowright'||k==='pagedown'){ e.preventDefault(); next(); }
  else if(k==='e'){ e.preventDefault(); askInput('The room\'s new rule:','',t=>{ if(t.trim()) addEvent({icon:'🗣️',title:'The room says',text:t.trim()}); }); }
  else if(k==='u'&&events.length){ const c=events.pop(); if(c.idx!==undefined) usedChaos.delete(c.idx); setMode('chaos'); feed(`↩️ Undid: ${c.title}`); }
  else if(k==='x'){ board=[]; tableNo=1; events=[]; usedChaos=new Set(); form=null; prevForm=null; renderBoard(); setMode('mission'); }
});

(async function init(){
  P=await (await fetch('/puzzle')).json();
  drawMap(); drawWheel(); renderBoard(); setMode('mission');
})();
</script></body></html>"""

if __name__ == "__main__":
    app.run(port=5003, threaded=True)