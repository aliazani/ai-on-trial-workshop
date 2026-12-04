# 🤖 AI on Trial: a hands-on AI workshop that runs on your own laptop

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aliazani/ai-on-trial-workshop/blob/main/colab_workshop.ipynb)

> Built by **[RoutiGo B.V.](https://routigo.com)** for **InnovatietripNL**, presented live at RoutiGo in Maarssen on 4 December 2026.

This folder contains a live, interactive workshop about how AI really works.
Everything runs **on your own computer**. Once it is set up, you can even turn the Wi-Fi off.
No strong computer? Click the **Open in Colab** button above and run it in your browser instead (see Part 7).

| Round | What the audience sees | Opens at |
|---|---|---|
| 🌌 Round 1 · Inside the AI brain | A 3D "galaxy" where words with similar meaning sit close together | http://localhost:5001 |
| 🎯 Round 2 · Beat the Machine | The room tries to guess the next word, then the AI does | http://localhost:5000 |
| ⚖️ Round 3 · AI on Trial | The AI answers a question with no evidence, the right page, 200 pages, and a smart search | http://localhost:5002 |
| 🩸 Round 4 · The Planning Challenge | A chatbot plans a nurse's route, then a real optimizer does it properly | http://localhost:5003 |
| 🏁 Wrap-up · The Verdict | The closing slides, plus a printable one-page handout | http://localhost:5004 |
| 📊 Live proof monitor | Shows "OFFLINE", GPU and memory use while you present | http://localhost:5006 |

> You don't need to understand any of the code. This guide tells you exactly what to click and type.

---

## 🗺️ The whole journey at a glance

```mermaid
flowchart TD
    A[Start] --> B{Does your computer have<br/>enough memory?<br/>see Part 1}
    B -- Yes --> C[Part 2: Create a free<br/>Hugging Face account]
    B -- No / not sure --> G[Part 7: Click Open in Colab<br/>and run it in your browser]
    C --> D[Part 3: Install uv<br/>the helper tool]
    D --> E[Part 4: Prepare the project<br/>and download the AI models<br/>needs internet, once]
    E --> F[Part 5: Open the notebook<br/>and run it]
    F --> H[Present!<br/>Wi-Fi can be off]
    G --> H
```

---

## Part 1 · Is my computer strong enough? 🧠

AI models need a lot of memory. On a **Mac with Apple Silicon** (M1, M2, M3, M4…) the computer shares one pool of memory, called *unified memory*. On a **Windows/Linux PC** what matters is the memory on the **NVIDIA graphics card** (the GPU).

**How to check on a Mac:** click the  Apple menu (top-left) → **About This Mac** → look at **Memory** (for example "32 GB").

### How much memory each round needs (approximate)

| Round | AI model used | Memory needed |
|---|---|---|
| 🌌 Round 1 | all-MiniLM-L6-v2 (tiny) | less than 1 GB |
| 🎯 Round 2 | SmolLM3-3B-Base | about 6–7 GB |
| ⚖️ Round 3 | SmolLM3-3B, reading ~200 pages | about 11–13 GB |
| 🩸 Round 4 | Qwen3-4B-Instruct | about 8–9 GB |
| 🏁 Wrap-up + 📊 Monitor | none | almost nothing |
| **All rounds open at the same time** (how the notebook is set up) | | **about 26–30 GB** |

> 🤔 *Why two SmolLM3 models?* `SmolLM3-3B-Base` is the "raw" model that only predicts the next word (Round 2). `SmolLM3-3B` is the same model after extra training to chat and answer questions (Round 3). Same size, different jobs.

### What this means for you

```
 Mac with 48 GB or more    ✅  Everything at once, comfortably
 Mac with 32–36 GB         ✅  Everything at once, but close other apps
 Mac with 16–24 GB         ⚠️  Run one round at a time (see Part 6)
 Mac with 8 GB             ❌  Use Google Colab (Part 7)
 PC with NVIDIA GPU 16 GB+ ⚠️  One round at a time
 PC without NVIDIA GPU     ❌  Technically works, but far too slow. Use Google Colab
```

> 💡 **Don't have enough memory? That's completely fine.** Google Colab gives you a free computer with a graphics card in your web browser. Skip to **Part 7**.

---

## Part 2 · Create a free Hugging Face account 🤗

**Hugging Face** is like an "app store" for AI models. The workshop downloads its models from there.

### Step 2.1 · Sign up

1. Go to **https://huggingface.co/join**
2. Enter your e-mail address and choose a password → **Next**
3. Choose a username, fill in your name → tick the box to agree with the terms → **Create Account**
4. Open your e-mail and click the **confirmation link**

```
┌──────────────────────────────────────┐
│  🤗 Hugging Face                      │
│                                      │
│  Email     [ you@company.com     ]   │
│  Password  [ ••••••••••          ]   │
│                                      │
│           [   Next   ]               │
└──────────────────────────────────────┘
```

### Step 2.2 · Create an access token (a "key" for your computer)

1. Click your profile picture (top-right) → **Settings**
2. In the left menu click **Access Tokens**
3. Click **+ Create new token**
4. Token type: **Read**. Name: anything, e.g. `workshop-laptop`
5. Click **Create token** and **copy** it (it starts with `hf_`). Keep it private, like a password.

### Step 2.3 · Accepting the terms of a model

Some models on Hugging Face are **"gated"**: you must accept the maker's terms before you can download them. The models used in this workshop (SmolLM3, Qwen3, MiniLM) are open (Apache 2.0) and normally **do not** ask for this. But it's good to know how it works, in case you swap in another model:

1. Open the model's page, for example https://huggingface.co/HuggingFaceTB/SmolLM3-3B
2. If you see a box like *"You need to agree to share your contact information to access this model"*, fill it in and click **Agree and access repository**
3. If there is no such box, there is nothing to accept. ✅

```
┌─────────────────────────────────────────────────┐
│ 🔒 You need to agree to share your contact       │
│    information to access this model              │
│                                                  │
│    [ Agree and access repository ]   ← click     │
└─────────────────────────────────────────────────┘
```

---

## Part 3 · Install `uv` (the helper tool) 🛠️

`uv` is a small free program that installs Python and all the building blocks this project needs, in one go, without messing up the rest of your computer.

### Step 3.1 · Open the Terminal

- **Mac:** press `⌘ Command` + `Space`, type **Terminal**, press `Enter`
- **Windows:** click Start, type **PowerShell**, press `Enter`

You'll see a window with a line waiting for you to type. It might look like this:

```
~ ➜ █
```

- `~` means "you are in your home folder"
- The `➜` (or `$` or `%` or `>`) means "type here"
- You type a command and press **Enter**. You never type the `➜` itself.

### Step 3.2 · Install uv

Copy the line for your computer, paste it into the Terminal, press **Enter**.

**Mac / Linux:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows (PowerShell):**
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### Step 3.3 · Close the Terminal and open it again

This lets the Terminal "see" the newly installed tool. Then check it worked:

```bash
uv --version
```

You should see something like `uv 0.x.x`. ✅ If you see "command not found", close and reopen the Terminal once more.

---

## Part 4 · Prepare the project 📦

### Step 4.1 · Get the project and go into its folder

**Option A · Download ZIP (easiest):** on the GitHub page click the green **Code** button → **Download ZIP**, then double-click the ZIP to unzip it.

**Option B · With git:**

```bash
git clone https://github.com/aliazani/ai-on-trial-workshop.git
```

Now go into the folder. `cd` means "change directory", i.e. "go into this folder":

```bash
cd ai-on-trial-workshop
```

Your Terminal now looks like:

```
~/ai-on-trial-workshop ➜ █
```

> Downloaded the ZIP, or is the folder somewhere else (for example in Downloads, or called `ai-on-trial-workshop-main`)? Easiest way: type `cd ` (with a space), then **drag the folder from Finder/Explorer into the Terminal window** and press Enter. The path fills in by itself.

Check you are in the right place:

```bash
ls
```

You should see files like `workshop.ipynb`, `beat_the_machine.py`, `pyproject.toml`. ✅
(On Windows, use `dir` instead of `ls`.)

### Step 4.2 · Install everything (one command)

```bash
uv sync
```

This creates a private "toolbox" for the project, a folder called `.venv` (the *virtual environment*), and puts the right Python version and all packages in it. It downloads a few GB and can take **5–15 minutes**. Wait until you see your `➜` again.

```
  pyproject.toml ──(uv sync)──► .venv/  📦 Python + torch + transformers + flask + ...
  (the shopping list)            (the filled toolbox)
```

### Step 4.3 · (Optional) "Activate" the environment

Activating means: "from now on, use the toolbox of this project in this Terminal window". With `uv` you usually **don't need to**, because `uv run ...` uses the toolbox automatically. But if you want to:

**Mac / Linux:**
```bash
source .venv/bin/activate
```

**Windows:**
```powershell
.venv\Scripts\activate
```

Your line now starts with `(beat-the-machine)`, which means it's active:

```
(beat-the-machine) ~/ai-on-trial-workshop ➜ █
```

To switch it off again, type `deactivate`.

<details>
<summary>🔧 Can't use uv? Click here for the classic way (python + pip)</summary>

You need Python 3.12 or newer from https://www.python.org/downloads/. Then, in the project folder:

**Mac / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
pip install jupyterlab ipykernel ipywidgets
```

**Windows:**
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e .
pip install jupyterlab ipykernel ipywidgets
```

Everywhere this guide says `uv run something`, just type `something` instead (with the environment activated).
</details>

### Step 4.4 · Log in to Hugging Face

```bash
uv run hf auth login
```

Paste your `hf_...` token from Step 2.2 when asked (you won't see it while pasting, that's normal) and press Enter. If it asks about "git credential", answer `n`.

### Step 4.5 · Download the AI models (once, needs internet) ⬇️

**This step is important.** The notebook is set to **offline mode**, so it only uses models that are already on your computer. Download them now (about 15 GB in total, so use a good connection). The `--include` part makes sure you only download the files the workshop needs, not extra copies:

```bash
uv run hf download sentence-transformers/all-MiniLM-L6-v2 --include "model*.safetensors" "*.json" "*.txt" "tokenizer*"
uv run hf download HuggingFaceTB/SmolLM3-3B-Base --include "model*.safetensors" "*.json" "*.txt" "*.jinja" "tokenizer*"
uv run hf download HuggingFaceTB/SmolLM3-3B --include "model*.safetensors" "*.json" "*.txt" "*.jinja" "tokenizer*"
uv run hf download Qwen/Qwen3-4B-Instruct-2507 --include "model*.safetensors" "*.json" "*.txt" "*.jinja" "tokenizer*"
```

Each one shows a progress bar. You should see roughly **0.1 GB**, **6 GB**, **6 GB** and **8 GB**. When all four are done, you never need the internet again for this workshop. ✅

---

## Part 5 · Run the workshop notebook 📓

A **notebook** is a document made of small blocks of code, called **cells**. You run them one by one, from top to bottom, like following a recipe.

### Step 5.1 · Open JupyterLab

In the Terminal, inside the project folder:

```bash
uv run jupyter lab
```

Your web browser opens automatically. **Leave the Terminal window open** while you work; closing it stops everything.

### Step 5.2 · Open the notebook

In the left panel, double-click **`workshop.ipynb`**. If it asks for a "kernel", choose **Python 3 (ipykernel)**.

```
┌ JupyterLab ───────────────────────────────────────────────────┐
│ 📁 Files          │  workshop.ipynb                            │
│  workshop.ipynb ◄─┤  [1]: # using the downloaded models        │
│  beat_the_…py     │  [2]: # Cell 1  %run -n inside_the_brain.py│
│  ai_on_trial.py   │  [3]: threading.Thread(... port=5001 ...)  │
│  ...              │  [ ]: ...                                  │
└───────────────────┴────────────────────────────────────────────┘
```

### Step 5.3 · Run the cells, top to bottom

Click into the first cell and press **`Shift` + `Enter`**. That runs it and jumps to the next one. Keep pressing `Shift` + `Enter`.

- While a cell is working, you see `[*]` next to it. **Wait until it turns into a number** like `[4]` before continuing.
- Some cells take a while. That's normal.

| Cells | What happens | Time | Then open |
|---|---|---|---|
| first cell | Switches to offline mode | instant | — |
| "Cell 1" + next | Loads Round 1 (the galaxy). The very first time it builds the galaxy | 1–3 min first time | http://localhost:5001 |
| "Cell 2" + next | Loads Round 2 (Beat the Machine) | ~1 min | http://localhost:5000 |
| "Cell 3" + next | Loads Round 3 and **reads 200 pages in advance** | ~3–5 min | http://localhost:5002 |
| "Cell 4" + next | Loads Round 4 | ~1 min | http://localhost:5003 (table sheets: `/print`) |
| "Cell 5" + next | Wrap-up · The Verdict | instant | http://localhost:5004 (handout: `/takeaways`) |
| "Cell 6" + next | Live proof monitor | instant | http://localhost:5006 |

> 💡 Tip: run all cells **before** the audience arrives. Round 3 needs a few minutes to warm up.

### Step 5.4 · Present 🎤

Open each address in a new browser tab. Each page has a small grey hint in the bottom-right corner with its keyboard shortcuts. The most important ones:

| Round | Keys |
|---|---|
| 🌌 Round 1 | `Space` form the galaxy, then land a word · `G` add the room's word · `N` new island · `V` switch 2D/3D · drag to rotate, scroll to zoom |
| 🎯 Round 2 | `Space` start / next · `1`–`8` example sentences · `T` type your own · `G` rank the room's guess · `V` twin sentences · `D` / `C` dice · `R` / `M` add a point to Room / Machine |
| ⚖️ Round 3 | `1`–`4` choose the exhibit · `Space` ask · `Space` again for the verdict stamp |
| 🩸 Round 4 | `1`–`4` choose the step · `Space` next · `S` 2-minute timer · `T` enter a table's route · `5` chaos wheel · `E` the room adds a rule |
| 🏁 Wrap-up | `Space` next · `←` back · `B` "behind the scenes" |
| 📊 Monitor | `P` floating mini window (Chrome only) |

Now you can turn the Wi-Fi **off**: the monitor turns green and says **OFFLINE**. 🔌

### Step 5.5 · Stopping

In JupyterLab: menu **Kernel → Shut Down Kernel**. Then in the Terminal press `Ctrl` + `C` (twice if needed) and close the window.

---

## Part 6 · Not enough memory? Run one round at a time 🪶

Instead of the notebook, start just one round from the Terminal (inside the project folder):

```bash
uv run python inside_the_brain.py      # Round 1 → http://localhost:5001
uv run python beat_the_machine.py      # Round 2 → http://localhost:5000
uv run python ai_on_trial.py           # Round 3 → http://localhost:5002
uv run python planning_challenge.py    # Round 4 → http://localhost:5003
uv run python verdict.py               # Wrap-up → http://localhost:5004
uv run python monitor.py               # Monitor → http://localhost:5006 (Mac only)
```

When you're done with a round, press `Ctrl` + `C` to stop it and free the memory, then start the next one.

For a lighter Round 3 (a smaller pile of pages, so less memory and faster):

```bash
TARGET=0.5 uv run python ai_on_trial.py
```

---

## Part 7 · No strong computer? Use Google Colab (free, in your browser) ☁️

**Google Colab** is a free website from Google that lends you a computer with a graphics card. You only need a Google account. No installing, no Terminal, no Hugging Face account needed.

> ⚠️ Good to know about the free version:
> - The free graphics card (a "T4") has about **15 GB** of memory, so Rounds 2, 3 and 4 run **one at a time**. The notebook handles this for you.
> - Your session stops after a while of inactivity. Then just start again from step ①.
> - Colab needs internet, so the "Wi-Fi off" trick doesn't work there.
> - Paid Colab plans offer bigger graphics cards. With 35 GB or more, all rounds run at the same time.

### Step 7.1 · Open the notebook

Click this button:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aliazani/ai-on-trial-workshop/blob/main/colab_workshop.ipynb)

Sign in with your Google account if asked.

### Step 7.2 · Switch on the graphics card

Menu **Runtime → Change runtime type** → choose **T4 GPU** → **Save**

```
┌ Change runtime type ─────────────┐
│ Runtime type   [ Python 3   ▼ ]  │
│ Hardware       ( ) CPU           │
│                (●) T4 GPU   ◄──  │
│        [ Cancel ]   [ Save ]     │
└──────────────────────────────────┘
```

Check the top-right corner of Colab: next to the RAM/Disk bars it should say **T4**.

### Step 7.3 · Set everything up (once)

Click ▶ next to **① Set everything up**. If Colab warns *"This notebook was not authored by Google"*, click **Run anyway**.

It installs everything and downloads the four AI models (about 15 GB), with a progress bar for each:

```
✅ Graphics card: Tesla T4 (15 GB)
✅ Workshop files ready
   ✅ Installing done in 0:21
⬇️ [2/4] Downloading HuggingFaceTB/SmolLM3-3B-Base (6.2 GB)…
   ███████████░░░░░░░░░░░░░░░░░░░  37.4%   2.31/6.17 GB · 48 MB/s      0:48
...
🎉 Ready!
```

This takes **5–15 minutes** the first time. Wait until you see **🎉 Ready!**

### Step 7.4 · Open a round

```
 ① Set everything up  ──►  click ▶ on a round  ──►  progress bar  ──►  ✅ ready: open it
   (once, 5–15 min)         🌌 🎯 ⚖️ 🩸 🏁          (shows what it's doing)    new tab or right in the notebook
```

Click ▶ next to the round you want. You can open them in any order:

| Cell | Start-up time on a T4 |
|---|---|
| 🌌 Round 1 · Inside the AI brain | about 2–3 min the first time (it builds the galaxy), seconds after that |
| 🎯 Round 2 · Beat the Machine | about 1 min |
| ⚖️ Round 3 · AI on Trial | about 2–5 min (it reads 200 pages first) |
| 🩸 Round 4 · The Planning Challenge | about 1 min |
| 🏁 Wrap-up · The Verdict + printable handout | a few seconds |

While a round starts, a **progress bar** shows how far along it is and what it's doing ("loading the AI model", "arranging the galaxy", "reading 200 pages"…), so you know it's working:

```
⏳ Starting ⚖️ Round 3 · AI on Trial…
   ██████████████████░░░░░░░░░░░░  61.2%   reading 200 pages            1:42
```

When it's ready, you get **two ways** to use it:

1. **▶ Open … in a new tab**: a link that opens the round in its own browser tab. **Best for the projector**: press `F11` (Windows) or `⌃ Control` + `⌘ Command` + `F` (Mac) for full screen.
2. **Right in the notebook**: the round also appears inside the notebook, under the cell. **Click inside it once** so the keyboard shortcuts (like `Space`) work.

Round 4 and the Wrap-up also show a 🖨️ **print link** (the table sheets and the one-page handout).

> 🪶 On the free T4, opening Round 2, 3 or 4 automatically **closes the previous one of those three** to free the graphics card. Round 1 and the Wrap-up don't use the graphics card, so they can stay open the whole time.

### Step 7.5 · Done? Stop everything

Scroll to the last cell, **⏹️ Stop everything**, tick the **really_stop** box and click ▶. This closes all rounds.

> ❗ Don't use *Runtime → Run all*. Click the cells one by one.
> The live monitor (`monitor.py`) is made for Macs, so it isn't part of the Colab version.

---

## 🆘 Troubleshooting

| You see… | What it means | What to do |
|---|---|---|
| `command not found: uv` | The Terminal doesn't know uv yet | Close and reopen the Terminal (Part 3.3) |
| `offline mode is enabled` … `Cannot find` / model not found | The model isn't downloaded yet | Do Part 4.5 with internet on |
| `Address already in use` / `Port 5000 is in use` | That round is already running (maybe in another window) | Use the page that's already open, or **Kernel → Restart Kernel** and run the cells again |
| `out of memory`, or the Mac becomes very slow | Not enough memory for all rounds at once | Close other apps, or use Part 6 (one round at a time), or Part 7 (Colab) |
| Round 3 takes minutes before "Ready." | It is reading all 200 pages in advance | Normal. Wait for `Done in … s` |
| Round 1 (the galaxy) is slow the very first time | It builds the galaxy once and saves it | Normal (1–3 min). Next time it's instant |
| Page doesn't open | The cell isn't finished, or the address is wrong | Wait until `[*]` turns into a number, check the port in the table |
| Monitor shows `GPU: n/a` | Not on an Apple Silicon Mac | Harmless, the rest still works |
| Colab: "Please run step ① first" | Colab restarted and forgot everything | Click ▶ on step ① again (models already downloaded in this session go fast) |
| Colab: "No graphics card switched on" | The GPU isn't switched on, or the free GPU time is used up | Runtime → Change runtime type → T4 GPU → Save, then step ① again. Still a CPU? Try again later |
| Colab: the new-tab link shows **404** or "problem with this site" | Your browser blocks the login cookie Colab needs (common in Firefox) | Use the round **inside the notebook**, or open the notebook in **Chrome** |
| Colab: a round shows `❌ stopped with an error` | Something went wrong while loading | Read the last lines it prints; usually running step ① again fixes it |

---

## 📚 What's in this folder (for the curious)

| File | What it is |
|---|---|
| `workshop.ipynb` | The notebook that starts everything on your own computer, in order |
| `colab_workshop.ipynb` | The same workshop for Google Colab: one setup cell, then one cell per round |
| `inside_the_brain.py` | Round 1 · the galaxy of meaning |
| `beat_the_machine.py` | Round 2 · guess the next word |
| `ai_on_trial.py` | Round 3 · hallucination, the right source, the haystack, smart search |
| `planning_challenge.py` | Round 4 · chatbot vs. optimizer for a nurse's route |
| `verdict.py` | Wrap-up · closing slides and the printable handout |
| `monitor.py` | Live "offline + GPU + memory" proof dashboard (Mac) |
| `pyproject.toml` / `uv.lock` | The shopping list of building blocks (used by `uv sync`) |

All models and tools are open source (Apache 2.0 / MIT). When run on your own laptop, your data never leaves the room. 🔒

---

<sub>Made with ❤️ by RoutiGo B.V. for InnovatietripNL 2026.</sub>
