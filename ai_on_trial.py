# ai_on_trial.py — Round 3: AI on Trial (hallucination · the right source · the haystack · smart search)
# Also serves /generate for Round 4 (planning_challenge.py), so only one chat model sits in memory.
import os
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import re, time, random, threading, warnings
import numpy as np, torch
warnings.filterwarnings("ignore", category=FutureWarning)
from flask import Flask, request, Response, jsonify
from transformers import AutoTokenizer, AutoModelForCausalLM, TextIteratorStreamer, DynamicCache
from sentence_transformers import SentenceTransformer

CHAT_ID  = os.environ.get("CHAT_ID", "HuggingFaceTB/SmolLM3-3B")
EMB_ID   = os.environ.get("EMB_ID", "sentence-transformers/all-MiniLM-L6-v2")
TARGET   = float(os.environ.get("TARGET", "0.90"))  # fill the context window to this fraction (0 = use PAGES)
PAGES    = int(os.environ.get("PAGES", "200"))      # only used when TARGET=0
SECTIONS = int(os.environ.get("SECTIONS", "5"))     # topics per page (longer pages)
COPIES   = int(os.environ.get("COPIES", "6"))       # copies of the outdated version spread through the pile
KEEP     = int(os.environ.get("KEEP", "2"))         # pages smart search hands to the AI
CHUNK    = int(os.environ.get("CHUNK", "512"))      # tokens read per step (lower = less memory)
PRELOAD  = os.environ.get("PRELOAD", "1") == "1"    # read the haystack at startup instead of on stage
LITERAL  = os.environ.get("LITERAL", "0") == "1"    # one single pass for Exhibit C: no chunks, no pre-reading
if LITERAL:
    PRELOAD = False
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
DTYPE = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[
    os.environ.get("DTYPE", "bfloat16" if DEVICE != "cpu" else "float32")]

QUESTION = "Under protocol RC-2045, what is the maximum time a medication courier waits at a care location?"
ASKED = re.search(r"RC-\d+", QUESTION).group(0)
SYS_A = "You are a helpful assistant for a Dutch care organization. Answer in at most two sentences. /no_think"
SYS_DOCS = ("You are an assistant for a Dutch care organization. Answer the question using only the documents provided. "
            "Mention the document, version and section you used. Answer in at most two sentences. /no_think")

def doc(title, version, status, section, body, kind, proto=None, wrong=None, label_status=True):
    # status is always known to the document system; label_status decides if it's written in the text itself
    head = f"[{title} | {version}" + (f" | status: {status}" if label_status else "") + (f" | {section}" if section else "") + "]"
    return dict(title=title, version=version, status=status, section=section, body=body,
                kind=kind, proto=proto, wrong=wrong, text=f"{head}\n{body}")

T = "Protocol RC-2045: Medication transport to care locations"
V4 = "version 4, valid from 1 March 2026"

# ---- The needle: the one correct answer (15 minutes) ----
CURRENT = [
    doc(T, V4, "current", "§3.2 Waiting time",
        "A courier waits a maximum of 15 minutes at a care location. If nobody is available to receive the medication "
        "within 15 minutes, the courier calls the pharmacy and returns the medication to the pharmacy. "
        "Medication is never left at the door or with a neighbour.", "current", "RC-2045"),
    doc(T, V4, "current", "§3.3 Cold chain",
        "Refrigerated medication such as insulin is transported between 2 and 8 °C. "
        "The courier checks the temperature logger at pickup and at handover.", "current", "RC-2045"),
    doc(T, V4, "current", "§3.4 Handover",
        "Every handover is signed digitally by a care professional. The signature, time and location are stored with the delivery.",
        "current", "RC-2045"),
]

# ---- Old unlabelled copies of version 1 (30 minutes), like the ones in real mailboxes ----
OLD = "A courier waits a maximum of 30 minutes at a care location. If nobody is available, the medication may be left at the reception desk."
WHERE = ["intranet copy", "attachment from an old email", "scanned from the office binder", "team drive",
         "printed in the courier handbook", "forwarded by the regional office", "saved on the planning desktop", "old onboarding pack"]
COPY_DOCS = [doc(T, f"version 1 ({w})", "withdrawn", "§3.2 Waiting time", OLD, "decoy", "RC-2045",
                 (30, f"an outdated copy of version 1, which appears {COPIES} times in the pile"), label_status=False)
             for w in WHERE[:COPIES]]

# ---- Other look-alikes: same wording, different (wrong) answers ----
OTHERS = [
    doc(T, "version 3, draft, not approved", "draft", "§3.2 Waiting time",
        "Proposal: a courier waits a maximum of 20 minutes at a care location before contacting the pharmacy.",
        "decoy", "RC-2045", (20, "a draft that was never approved")),
    doc("Regional addendum Flevoland to RC-2045", "pilot 2023–2024", "pilot ended", "§2 Waiting time",
        "During the pilot, a courier in Flevoland waits a maximum of 25 minutes at a care location because of longer travel distances.",
        "decoy", "RC-2045", (25, "the Flevoland pilot that ended in 2024")),
    doc("Protocol RC-2045 Appendix B: Pickups at the pharmacy", V4, "current", "§B.1 Waiting time",
        "At the pharmacy counter, a courier waits a maximum of 50 minutes for an order to be prepared before reporting a delay.",
        "decoy", "RC-2045", (50, "Appendix B, which is about the pharmacy counter, not a care location")),
    doc("Protocol RC-2054: Night and weekend medication deliveries", "version 2, valid from 2025", "current", "§4.1 Waiting time",
        "Outside office hours, a courier waits a maximum of 45 minutes at a care location, because fewer care staff are available.",
        "decoy", "RC-2054", (45, "RC-2054, the night and weekend protocol")),
    doc("Protocol RC-2044: Transport of laboratory samples", "version 4, valid from 2025", "current", "§3.2 Waiting time",
        "A courier waits a maximum of 35 minutes at a care location for blood and urine samples to be handed over.",
        "decoy", "RC-2044", (35, "RC-2044, the protocol for laboratory samples")),
    doc("Protocol RC-2046: Transport of blood products", "version 3, valid from 2024", "current", "§3.2 Waiting time",
        "A courier with blood products waits a maximum of 40 minutes at a care location, provided the validated cool box stays closed.",
        "decoy", "RC-2046", (40, "RC-2046, the protocol for blood products")),
    doc("Service agreement with the health insurer", "contract 2026", "current", "Article 7 Delivery times",
        "Medication deliveries to care locations are completed within 60 minutes of the agreed time window.",
        "decoy", None, (60, "the health insurer contract about delivery windows")),
    doc("Zorggroep Oost: Medication transport protocol MT-12", "version 2 (another organization)", "current", "§3 Waiting time",
        "At our care locations, a courier waits a maximum of 18 minutes before the delivery is returned.",
        "decoy", "MT-12", (18, "the protocol of a different organization")),
    doc("Home care visit protocol", "version 5", "current", "§2.4 Client does not open",
        "If a client does not open the door, the home care nurse waits 7 minutes, calls the client and then contacts the coordinator.",
        "decoy", None, (7, "the home care visit protocol for nurses")),
]
ALL_DECOYS = COPY_DOCS + OTHERS

# Where the look-alikes go (fraction of the pile). Copies are spread from the very first to the very last page:
# models pay most attention to the start and the end, least to the middle, where the needle is.
PLACEMENTS = [(float(f), d) for f, d in zip(np.linspace(0.005, 1.0, len(COPY_DOCS)), COPY_DOCS)] + \
             list(zip([0.04, 0.08, 0.12, 0.22, 0.35, 0.62, 0.78, 0.90, 0.95], OTHERS))

FILLER = {
    "Canteen menu": ["On Monday the canteen serves pea soup with rye bread.", "Tuesday is pasta day; the vegetarian option is spinach lasagne.",
        "The salad bar is open from 11:30 to 13:30.", "On Friday there are fresh oliebollen at the coffee corner.",
        "Please return trays to the trolley next to the exit.", "Allergy information is available at the cash register."],
    "Parking policy": ["Staff park on level -2 of the garage.", "Visitors use the barrier at the main entrance and pay at the machine.",
        "Bicycles must be placed in the racks, not against the façade.", "Electric car chargers are for pool cars only.",
        "Ambulance bays must be kept free at all times.", "Lost parking cards cost 12 euros to replace."],
    "IT newsletter": ["Passwords must be changed every 90 days.", "Never share your password, not even with the helpdesk.",
        "Phishing emails often ask you to act urgently.", "The guest Wi-Fi network is called Guest-Care.",
        "Meetings are only recorded with consent of all participants.", "The helpdesk is open from 08:00 to 17:00."],
    "Sinterklaas party": ["The Sinterklaas party for staff children is on Saturday afternoon.", "Every child receives a present and a bag of pepernoten.",
        "Volunteers can sign up with the secretary.", "Please bring a self-made poem for the surprise exchange.",
        "Hot chocolate and speculaas will be served.", "The party is in the large meeting room on the ground floor."],
    "Fire drill": ["The yearly fire drill takes place in October.", "Assemble at the meeting point next to the bicycle shed.",
        "Do not use the lifts during an evacuation.", "Floor wardens wear an orange vest.", "Report to your floor warden once you are outside."],
    "Team meeting notes": ["The team discussed the holiday schedule for December.", "The new colleague in planning was welcomed.",
        "Action point: update the phone list before the end of the month.", "The coffee budget was approved for another year.",
        "Next meeting: Thursday at 10:00 in room 2.14."],
    "Logistics newsletter": ["Last month, the average delivery route took 42 minutes.", "Couriers wait up to 10 minutes at the hospital loading dock for pickups.",
        "Two new delivery vans with cooling were added to the fleet.", "Traffic on the A12 caused delays on Tuesday mornings.",
        "Drivers rated the new route planning app 8 out of 10.", "The pickup window at the central pharmacy is between 07:00 and 08:00."],
    "Cleaning schedule": ["Offices are cleaned on Monday, Wednesday and Friday.", "Kitchens are cleaned daily after 18:00.",
        "Please empty your mug before leaving for the weekend.", "Windows are cleaned twice a year.", "Report spills to the facility desk at extension 2200."],
    "Visitor hours": ["Visitors are welcome between 10:00 and 20:00.", "A maximum of two visitors per client at the same time.",
        "Children under 12 visit under supervision.", "Flowers are not allowed on the intensive care unit.", "Visitors sign in at the front desk."],
    "Infection prevention": ["Wash or disinfect your hands before and after every client contact.", "Gloves are not a replacement for hand hygiene.",
        "Rings and watches are not worn during care.", "Report suspected outbreaks to the infection prevention team.", "Clean shared equipment after every use."],
    "Medication fridge": ["The medication fridge is checked every morning.", "Food is never stored in the medication fridge.",
        "Temperature deviations are reported to the pharmacy.", "The fridge is defrosted once per quarter.", "Keys to the fridge are kept by the shift leader."],
    "HR: leave requests": ["Leave requests are submitted through the staff portal.", "Requests for the summer period close on 1 April.",
        "Unused leave can be carried over for one year.", "Sick leave is reported to your manager before 08:00.", "Special leave applies for weddings and funerals."],
    "Quality audit": ["The external quality audit takes place in the spring.", "Auditors may visit any department unannounced.",
        "Make sure protocols on the intranet are up to date.", "Findings are discussed in the quality committee.", "Improvement actions are tracked in the quality system."],
    "Falls prevention": ["Clients at risk of falling wear non-slip socks.", "Keep walkways free of cables and boxes.",
        "Night lights are used in client rooms.", "Every fall is reported in the incident system.", "The physiotherapist gives a falls workshop each year."],
}
rng = random.Random(42)
def filler_page():
    topics = rng.sample(list(FILLER), min(SECTIONS, len(FILLER)))
    body = " ".join(f"{t}: " + " ".join(rng.sample(FILLER[t], 5)) for t in topics)
    return doc(topics[0], "staff bulletin", "info", "", body, "filler")


def reset_cache(cache, keep):
    """Trim the cache back to the first `keep` tokens (the pre-read pile)."""
    extra = cache.get_seq_length() - keep
    if extra <= 0:
        return
    try:
        cache.crop(-extra)                      # newer transformers: negative = remove N tokens
    except Exception:
        # Fallback: slice the stored keys/values directly
        if hasattr(cache, "layers"):            # transformers >= 4.56
            for L in cache.layers:
                if getattr(L, "keys", None) is not None and L.keys.numel():
                    L.keys = L.keys[..., :keep, :]
                    L.values = L.values[..., :keep, :]
        else:                                   # older versions
            for i in range(len(cache.key_cache)):
                cache.key_cache[i] = cache.key_cache[i][..., :keep, :]
                cache.value_cache[i] = cache.value_cache[i][..., :keep, :]

# ---- Load the model first: we need its tokenizer to fill the context window precisely ----
print(f"Loading {CHAT_ID} on {DEVICE} ({str(DTYPE).replace('torch.', '')}) ...")
tok = AutoTokenizer.from_pretrained(CHAT_ID)
model = AutoModelForCausalLM.from_pretrained(CHAT_ID, dtype=DTYPE).to(DEVICE).eval()
CTX_MAX = int(getattr(model.config, "max_position_embeddings", 65536))

def doc_messages(docs):
    # One single chat message with everything in it, exactly like pasting it all into a chatbot
    ctx = "\n\n".join(d["text"] for d in docs)
    return [{"role": "system", "content": SYS_DOCS},
            {"role": "user", "content": f"DOCUMENTS:\n\n{ctx}\n\nQUESTION: {QUESTION}"}]

def to_prompt(msgs):
    return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)

def n_tokens(docs):
    return len(tok(to_prompt(doc_messages(docs)), add_special_tokens=False).input_ids)

def assemble(fill):
    pages = fill[:]
    for f, d in sorted(PLACEMENTS, key=lambda x: -x[0]):
        pages.insert(int(f * len(fill)), d)
    mid = len(pages) // 2
    pages[mid:mid] = CURRENT                        # the needle: buried in the exact middle
    return pages, mid + 1

# ---- Build the haystack: fill until the context window is TARGET full ----
if TARGET > 0:
    limit = int(TARGET * CTX_MAX) - 150             # leave room for the answer
    base = n_tokens(assemble([])[0])
    sample = [filler_page() for _ in range(30)]
    per = float(np.mean([len(tok(p["text"] + "\n\n", add_special_tokens=False).input_ids) for p in sample]))
    fill = sample + [filler_page() for _ in range(max(0, int((limit - base) / per) - len(sample)))]
    HAYSTACK, NEEDLE_PAGE = assemble(fill)
    while n_tokens(HAYSTACK) > limit and fill:
        fill = fill[:-3]
        HAYSTACK, NEEDLE_PAGE = assemble(fill)
else:
    HAYSTACK, NEEDLE_PAGE = assemble([filler_page() for _ in range(PAGES)])

WRONGS = {}
for d in ALL_DECOYS:
    WRONGS.setdefault(d["wrong"][0], d["wrong"][1])
WRONGS.setdefault(10, "the logistics newsletter about the hospital loading dock")

emb = SentenceTransformer(EMB_ID, device="cpu")
E = emb.encode([p["text"] for p in HAYSTACK], normalize_embeddings=True)
QE = emb.encode([QUESTION], normalize_embeddings=True)[0]
LOCK = threading.Lock()

def free_memory():
    if DEVICE == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()

def ok(p):
    return p["status"] == "current" and p["proto"] == ASKED

def reason(p):
    if p["status"] != "current":
        return p["status"]
    if p["proto"] != ASKED:
        return "other document" + (f" ({p['proto']})" if p["proto"] else "")
    return f"current · {ASKED}"

def retrieve():
    s = E @ QE
    order = [int(i) for i in np.argsort(-s)]
    top = order[:6]
    keep = [i for i in order[:12] if ok(HAYSTACK[i])][:KEEP] or [next(i for i in order if ok(HAYSTACK[i]))]
    return s, top, keep

def messages(ex):
    if ex == "A":
        return [{"role": "system", "content": SYS_A}, {"role": "user", "content": QUESTION}]
    return doc_messages(CURRENT if ex == "B" else HAYSTACK if ex == "C" else [HAYSTACK[i] for i in retrieve()[2]])

def prompt(ex):
    return to_prompt(messages(ex))

# ---- Reading a very long message in pieces (same input, same result, far less memory) ----
def prefill(ids, progress=None):
    cache = DynamicCache()
    n = ids.shape[1] - 1
    with torch.inference_mode():
        for s in range(0, n, CHUNK):
            e = min(s + CHUNK, n)
            model(input_ids=ids[:, s:e], past_key_values=cache, use_cache=True, logits_to_keep=1)
            free_memory()                           # return leftover memory after every piece
            if progress:
                progress(e, n)
    return cache

C_IDS = tok(prompt("C"), return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE)
HAY_TOKENS = int(C_IDS.shape[1])
HAY_WORDS = sum(len(p["body"].split()) for p in HAYSTACK)
print(f"Haystack: {len(HAYSTACK)} pages, {HAY_WORDS:,} words, {HAY_TOKENS:,} tokens "
      f"= {HAY_TOKENS / CTX_MAX:.0%} of the {CTX_MAX:,}-token context window.")
print(f"  Needle on page {NEEDLE_PAGE}; {len(ALL_DECOYS)} look-alikes ({COPIES} unlabelled old copies, the last one right before the question).")
if HAY_TOKENS > CTX_MAX:
    raise SystemExit("Haystack is larger than the context window: lower TARGET.")
print("Mode for Exhibit C: " + ("LITERAL (one single pass)" if LITERAL else
      "read in pieces" + (", in advance at startup" if PRELOAD else ", live on stage")))

C_CACHE, READ_SECS = None, None
if PRELOAD:
    t0 = time.time()
    C_CACHE = prefill(C_IDS, lambda e, n: print(f"\r  Reading the haystack in advance: {e / n:6.1%}", end="", flush=True))
    READ_SECS = time.time() - t0
    print(f"\n  Done in {READ_SECS:.0f} s.")
    free_memory()
print("Ready.")

app = Flask(__name__)

@app.get("/info")
def info():
    return jsonify(question=QUESTION,
                   current=[{k: d[k] for k in ("title", "version", "section", "body")} for d in CURRENT],
                   pages=[{"title": p["title"], "kind": p["kind"]} for p in HAYSTACK],
                   words=HAY_WORDS, tokens=HAY_TOKENS, ctx_max=CTX_MAX, needle=NEEDLE_PAGE,
                   decoys=len(ALL_DECOYS), read_secs=READ_SECS, preload=PRELOAD,
                   wrongs=[{"n": n, "why": w} for n, w in WRONGS.items()])

@app.get("/retrieve")
def retr():
    s, top, keep = retrieve()
    return jsonify(sent=len(keep),
                   items=[dict(title=HAYSTACK[i]["title"], version=HAYSTACK[i]["version"], section=HAYSTACK[i]["section"],
                               reason=reason(HAYSTACK[i]), sim=float(s[i]), kept=i in keep) for i in top])

@app.post("/ask")
def ask():
    ex = request.json["exhibit"]
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True, timeout=900)
    gen = dict(max_new_tokens=90, streamer=streamer, pad_token_id=tok.eos_token_id)
    gen.update(dict(do_sample=True, temperature=0.8, top_p=0.95) if ex == "A" else dict(do_sample=False))
    def run():
        with LOCK, torch.inference_mode():
            try:
                if ex == "C" and not LITERAL:
                    cache = C_CACHE if C_CACHE is not None else prefill(C_IDS)
                    try:
                        model.generate(input_ids=C_IDS, attention_mask=torch.ones_like(C_IDS), past_key_values=cache, **gen)
                    finally:
                        if C_CACHE is not None:
                            reset_cache(C_CACHE, HAY_TOKENS - 1)   # forget this answer, keep the pre-read pile
                else:
                    enc = tok(prompt(ex), return_tensors="pt", add_special_tokens=False).to(DEVICE)
                    model.generate(**enc, **gen)
            except Exception as e:
                streamer.on_finalized_text(f"\n[Error: {e}]", stream_end=True)
            finally:
                free_memory()
    threading.Thread(target=run, daemon=True).start()
    return Response((piece for piece in streamer), mimetype="text/plain")

# ---- Shared endpoint so Round 4 can use this model (no second copy in memory) ----
@app.post("/generate")
def generate_api():
    msgs = request.json["messages"]
    maxt = int(request.json.get("max_new_tokens", 300))
    enc = tok(to_prompt(msgs), return_tensors="pt", add_special_tokens=False).to(DEVICE)
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True, timeout=300)
    def run():
        with LOCK, torch.inference_mode():
            try:
                model.generate(**enc, max_new_tokens=maxt, do_sample=False, streamer=streamer, pad_token_id=tok.eos_token_id)
            except Exception as e:
                streamer.on_finalized_text(f"\n[Error: {e}]", stream_end=True)
            finally:
                free_memory()
    threading.Thread(target=run, daemon=True).start()
    return Response((x for x in streamer), mimetype="text/plain")

@app.get("/")
def index():
    return Response(PAGE, mimetype="text/html")

PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>AI on Trial</title>
<style>
:root{--bg:#0b1020;--fg:#eef2ff;--muted:#8b93b8;--card:#18203a;--acc:#ffcc4d;--red:#ff4d6d;--green:#3ddc97;--amber:#ffb020}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font-family:system-ui,-apple-system,sans-serif;height:100vh;overflow:hidden}
#hdr{display:flex;justify-content:space-between;align-items:center;padding:22px 48px 0}
.logo{font-size:30px;font-weight:800;letter-spacing:3px}
#ex{font-size:28px;color:var(--acc);font-weight:700}
#q{margin:16px 48px;background:var(--card);border-radius:18px;padding:20px 28px;font-size:34px;font-weight:700;line-height:1.3}
.ql,.lab{display:block;font-size:16px;letter-spacing:3px;color:var(--muted);text-transform:uppercase;margin-bottom:8px;font-weight:600}
#main{display:grid;grid-template-columns:2fr 3fr;gap:28px;margin:0 48px;height:calc(100vh - 300px)}
#ev,#ans{background:#111733;border-radius:18px;padding:20px 24px;overflow:hidden;display:flex;flex-direction:column}
#evb,#ansb{flex:1;overflow:hidden}
.empty{height:100%;display:flex;flex-direction:column;align-items:center;justify-content:center;font-size:34px;color:var(--muted);text-align:center}
.paper{background:#f5f1e6;color:#1d2233;border-radius:8px;padding:18px 22px;font-family:Georgia,serif;height:100%;overflow:hidden;box-shadow:0 8px 30px #0008}
.paper h3{margin:0;font-size:22px}.paper .ver{font-size:14px;color:#666;margin-bottom:6px}
.paper h4{margin:12px 0 4px;font-size:18px}.paper p{margin:0;font-size:16px;line-height:1.4}
.stats{font-size:20px;color:var(--acc);margin-bottom:8px;font-weight:700}
.ctxbar{height:18px;background:#1e2748;border-radius:9px;overflow:hidden}
.ctxfill{height:100%;width:0;background:linear-gradient(90deg,var(--green),var(--amber),var(--red));transition:width 2.5s ease}
.ctxl{font-size:16px;color:var(--muted);margin:6px 0 8px}
.pre{font-size:16px;color:var(--muted);margin-bottom:8px}
.pages{display:grid;grid-template-columns:repeat(auto-fill,minmax(58px,1fr));gap:4px}
.pages.dense{grid-template-columns:repeat(auto-fill,minmax(22px,1fr));gap:3px}
.mini{background:#f5f1e6;color:#333;border-radius:3px;padding:3px 4px;font-size:7px;line-height:1.15;height:30px;overflow:hidden;
  border:2px solid transparent;animation:drop .4s backwards;transition:all .6s}
.pages.dense .mini{padding:0;height:28px}
.mini b{display:block;font-size:8px}
.pages.reveal .mini{opacity:.2}
.pages.reveal .decoy{opacity:1;border-color:var(--red);background:#ff8fa3}
.pages.reveal .current{opacity:1;border-color:var(--green);background:#3ddc97;transform:scale(1.6);z-index:2;box-shadow:0 0 20px var(--green)}
.legend{display:none;margin-top:10px;font-size:18px;font-weight:700}
.pages.reveal + .legend{display:block}
.ret{background:var(--card);border-radius:12px;padding:9px 14px;margin:6px 0;opacity:0;animation:fade .5s forwards}
.ret.kept{border-left:6px solid var(--green)}
.ret.drop{border-left:6px solid var(--red)}
.ret.drop .rt span{text-decoration:line-through;color:var(--muted)}
.rt{display:flex;justify-content:space-between;gap:12px;font-size:17px;font-weight:700}
.rt b{color:var(--acc)}
.rv{font-size:14px;color:var(--muted);margin-top:3px}
.ret.drop .rv i{color:var(--red)}
.ret.kept .rv i{color:var(--green)}
.wait{color:var(--muted);font-size:26px}
.answer{font-size:34px;line-height:1.4;font-weight:600}
.acard{background:var(--card);border-radius:14px;padding:14px 18px;margin-bottom:12px}
.an{font-size:15px;color:var(--muted);letter-spacing:2px;text-transform:uppercase}
.at{font-size:24px;line-height:1.35;margin-top:4px}
.reading{color:var(--muted);animation:blink 1.2s infinite}
.timer{margin-top:16px;color:var(--muted);font-size:20px}
#jury{position:fixed;bottom:22px;left:48px;font-size:28px;font-weight:700}
#stamp{position:fixed;right:90px;top:44%;transform:rotate(-10deg) scale(3);opacity:0;pointer-events:none;border:8px solid;border-radius:18px;
  padding:16px 30px;background:#0b1020ee;max-width:660px;text-align:center;transition:all .35s cubic-bezier(.3,1.6,.5,1)}
#stamp.show{opacity:1;transform:rotate(-10deg) scale(1)}
#stamp.red{color:var(--red);border-color:var(--red)} #stamp.green{color:var(--green);border-color:var(--green)} #stamp.amber{color:var(--amber);border-color:var(--amber)}
.sb{font-size:72px;font-weight:900;letter-spacing:4px}
.ss{font-size:22px;color:var(--fg);margin-top:6px}
.hint{position:fixed;bottom:4px;right:12px;font-size:12px;color:#3a4266}
@keyframes blink{50%{opacity:.4}} @keyframes fade{to{opacity:1}} @keyframes drop{from{opacity:0;transform:translateY(-20px)}}
</style></head><body>
<div id="hdr"><span class="logo">⚖️ AI ON TRIAL</span><span id="ex"></span></div>
<div id="q"></div>
<div id="main">
  <div id="ev"><span class="lab">Evidence given to the AI</span><div id="evb"></div></div>
  <div id="ans"><span class="lab">The AI's answer</span><div id="ansb"></div></div>
</div>
<div id="jury"></div><div id="stamp"></div>
<div class="hint">1–4 exhibits · Space/→ ask · again: verdict · again: hide verdict</div>
<script>
const $=id=>document.getElementById(id);
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const fmt=n=>Number(n).toLocaleString('en-US');
const fmtSecs=s=>s<60?`${Math.round(s)} s`:`${Math.floor(s/60)} min ${Math.round(s%60)} s`;
const clean=s=>s.replace(/<think>[\s\S]*?(<\/think>|$)/g,'').trim();
const EX={A:'Exhibit A · No evidence',B:'Exhibit B · The right document',C:'Exhibit C · Everything we have',D:'Exhibit D · Smart search'};
let info=null, ex=null, phase='idle', answers=[], secs=0, ret=null;

async function init(){
  info=await (await fetch('/info')).json();
  $('q').innerHTML=`<span class="ql">The question</span>${esc(info.question)}`;
  select('A');
}
async function select(e){
  ex=e; phase='ready'; answers=[]; hideStamp(); $('jury').textContent='';
  $('ex').textContent=EX[e]+(e==='C'?` (${info.pages.length} pages)`:'');
  $('ansb').innerHTML='<div class="wait">Press Space to ask the AI</div>';
  const b=$('evb');
  if(e==='A') b.innerHTML='<div class="empty"><div style="font-size:90px">🫙</div>Nothing.<br>Just the question.</div>';
  if(e==='B') b.innerHTML=`<div class="paper"><h3>${esc(info.current[0].title)}</h3><div class="ver">${esc(info.current[0].version)}</div>`+
      info.current.map(d=>`<h4>${esc(d.section)}</h4><p>${esc(d.body)}</p>`).join('')+'</div>';
  if(e==='C'){
    const fill=info.tokens/info.ctx_max, dense=info.pages.length>120;
    b.innerHTML=`<div class="stats">${info.pages.length} pages · ${fmt(info.words)} words · one single message</div>
      <div class="ctxbar"><div class="ctxfill" id="ctxfill"></div></div>
      <div class="ctxl">Context window: ${fmt(info.tokens)} / ${fmt(info.ctx_max)} tokens (${Math.round(fill*100)}% full)</div>`+
      (info.read_secs?`<div class="pre">📖 Read in advance: ${fmtSecs(info.read_secs)}</div>`:'')+
      `<div class="pages ${dense?'dense':''}" id="pages">`+
      info.pages.map((p,i)=>`<div class="mini ${p.kind}" style="animation-delay:${Math.min(i*8,1600)}ms">${dense?'':`<b>${esc(p.title)}</b>`}</div>`).join('')+
      `</div><div class="legend">🟩 the right page (#${info.needle}) &nbsp; 🟥 ${info.decoys} look-alikes</div>`;
    setTimeout(()=>{const f=$('ctxfill'); if(f) f.style.width=(fill*100)+'%';},100);
  }
  if(e==='D'){
    b.innerHTML='<div class="wait">Searching by meaning…</div>';
    ret=await (await fetch('/retrieve')).json();
    b.innerHTML=`<div class="stats">Closest pages to the question (remember the galaxy?)</div>`+
      ret.items.map((it,k)=>`<div class="ret ${it.kept?'kept':'drop'}" style="animation-delay:${k*300}ms">
        <div class="rt"><span>${it.kept?'✅':'⛔'} ${esc(it.title)}</span><b>${Math.round(it.sim*100)}%</b></div>
        <div class="rv">${esc(it.version)}${it.section?' · '+esc(it.section):''} · <i>${esc(it.reason)}</i>${it.kept?'':' → ignored'}</div></div>`).join('')+
      `<div class="stats" style="margin-top:12px">Only current pages of RC-2045 go to the AI: ${ret.sent} instead of ${info.pages.length}.</div>`;
  }
}
async function stream(e,el,t0){
  const label=(e==='C'&&!info.preload)?`📖 Reading ${info.pages.length} pages…`:'💭 Thinking…';
  el.innerHTML=`<span class="reading">${label} <span class="sec">0</span> s</span>`;
  const iv=setInterval(()=>{const s=el.querySelector('.sec'); if(s) s.textContent=Math.floor((performance.now()-t0)/1000);},250);
  const r=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({exhibit:e})});
  const rd=r.body.getReader(), dec=new TextDecoder(); let out='';
  for(;;){ const {value,done}=await rd.read(); if(done) break; out+=dec.decode(value,{stream:true});
    const c=clean(out); if(c){ clearInterval(iv); el.textContent=c; } }
  clearInterval(iv); return clean(out);
}
async function ask(){
  if(phase!=='ready') return; phase='asking'; answers=[];
  const t0=performance.now();
  if(ex==='A'){
    $('ansb').innerHTML=[1,2,3].map(n=>`<div class="acard"><div class="an">Ask #${n}</div><div class="at" id="a${n}"></div></div>`).join('');
    for(let n=1;n<=3;n++) answers.push(await stream('A',$('a'+n),performance.now()));
  } else {
    $('ansb').innerHTML='<div class="answer" id="a1"></div><div class="timer" id="tm"></div>';
    answers.push(await stream(ex,$('a1'),t0));
  }
  secs=((performance.now()-t0)/1000).toFixed(1);
  if(ex!=='A') $('tm').textContent=`answered in ${secs} s`;
  phase='done'; $('jury').innerHTML='Jury, do you trust this answer? &nbsp;🟩 yes &nbsp;·&nbsp; 🟥 no';
}
function verdict(){
  if(ex==='A') return ['red','MADE UP','Three confident answers, three different numbers. RC-2045 does not exist. I made it up.'];
  const a=answers[0]||'', has=n=>new RegExp('(?<![\\d.,])'+n+'(?!\\d)').test(a);
  if(has(15)){
    if(ex==='B') return ['green','CORRECT','Right answer, with its source.'];
    if(ex==='C') return ['amber','CORRECT…',`…this time. ${info.pages.length} pages, ${info.decoys} look-alikes, ${Math.round(info.tokens/info.ctx_max*100)}% of its memory full. Would you bet a patient on it?`];
    return ['green','CORRECT',`Right answer and source, from ${ret?ret.sent:2} pages instead of ${info.pages.length}, in ${secs} s.`];
  }
  for(const w of info.wrongs) if(has(w.n))
    return ['red','WRONG',`It said ${w.n} minutes: that's from ${w.why}.`+(ex==='C'?` The right page was #${info.needle}, in the middle.`:'')];
  return ['red','WRONG','The right answer (15 minutes) was in the pages. It missed it.'];
}
function stamp(){
  if(phase!=='done') return; phase='stamped';
  const [c,big,small]=verdict();
  $('stamp').className='show '+c; $('stamp').innerHTML=`<div class="sb">${big}</div><div class="ss">${esc(small)}</div>`;
  if(ex==='C'&&$('pages')) $('pages').classList.add('reveal');
}
function hideStamp(){ $('stamp').className=''; }
document.addEventListener('keydown',e=>{
  const k=e.key.toLowerCase();
  if(k===' '||k==='arrowright'||k==='pagedown'){ e.preventDefault();
    if(phase==='ready') ask(); else if(phase==='done') stamp(); else if(phase==='stamped'){ hideStamp(); phase='seen'; } }
  else if(['1','2','3','4'].includes(k) && phase!=='asking') select('ABCD'[+k-1]);
});
init();
</script></body></html>"""

if __name__ == "__main__":
    app.run(port=5002, threaded=True)