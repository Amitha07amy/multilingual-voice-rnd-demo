# Multilingual Voice AI Demo — Website Handbook

Welcome to the **Multilingual Voice Intelligence** demo website. This handbook explains **how to use every screen, button, and chart on the website** in plain, everyday language.

*(Looking for code, API endpoints, and folder architecture? Switch to **Technical Reference** in the Documentation tab.)*

---

## 1. What This Website Does

Whenever you talk to a voice assistant, three things happen in a split second:

1. **Listener (STT — Speech-to-Text):** Turns your spoken voice into written words.
2. **Brain (LLM — Large Language Model):** Understands what you asked (even when mixing languages like Tamil-English or Hindi-English) and writes the reply.
3. **Speaker (TTS — Text-to-Speech):** Reads the reply back to you in a natural voice.

This website lets you **test, listen to, and compare** 4 Listeners, 4 Brains, and 4 Speakers side-by-side on a clean white dashboard so you can see **which combination is fastest, most accurate, and most natural**.

---

## 2. The Left Sidebar (Setup & Status)

Before testing live voices, check the left sidebar:

### Attaching API Keys
- Expand **Attach / edit keys** and paste the API key(s) you want to test.
- Keys stay **only in your browser session** while the page is open — they are never saved to disk or shared.
- You do **not** need all 9 keys to use the website:
  - A **Smallest AI** key unlocks Smallest Pulse (STT), Smallest Electron (LLM), and Smallest Lightning v3.1 (TTS).
  - A **Deepgram** key unlocks both Deepgram STT and Deepgram TTS.
- Green dots (`●`) show which providers are ready; gray dots (`○`) mean no key is attached yet.

### Choosing What Data the Charts Show
Under **Analytics data source**, you can pick:
- **Auto (Live if present, else Demo):** Shows your real test results wherever you have run tests, and fills any untested sections with sample preview data so the charts are never blank.
- **Live logged data only:** Shows strictly the tests you ran yourself.
- **Illustrative demo preview:** Shows sample preview data across all charts for practicing or previewing the layout.

> Whenever sample preview data is on screen, a yellow **DEMO PREVIEW DATA** banner appears at the top so you never confuse sample numbers with real test results.

---

## 3. Website Tabs — Step-by-Step Guide

### Tab 1: Analytics
Your executive summary screen. Everything here updates automatically as you run live tests.

1. **Top 4 KPI Cards:**
   - **Fastest LLM:** Which AI brain responds in the fewest milliseconds.
   - **Highest Quality LLM:** Which AI brain scored highest (0–100) across the test scenarios.
   - **Lowest WER STT:** Which listener made the fewest word mistakes.
   - **Lowest TTFB TTS:** Which speaker starts talking the fastest.

2. **LLM Performance & Difference Analysis:**
   - **Performance Overview:** Two side-by-side bar charts comparing average speed (shorter = faster) and quality score (taller = better).
   - **Select baseline LLM:** Pick any model (for example, Sarvam 105B) as your benchmark. The **Difference Analysis** chart immediately shows how every other AI brain compares to it:
     - **Green bars** = better than your baseline (faster or higher score).
     - **Red bars** = slower or lower score than your baseline.
   - **Scenario x LLM Quality Matrix:** A color grid showing where each AI brain shines (dark blue = strong, yellow/red = weak).
   - **Multi-Dimension LLM Profile:** A spider/radar chart comparing all 4 AI brains across every skill plus speed.

3. **STT Comparison (Listeners):**
   - **Latency vs WER % Scatter Plot:** Each dot is a listener on a language. Look at the shaded green **bottom-left zone** — dots there are both fast and accurate.
   - **Word Error Rate by Language:** Grouped bars comparing English, Hindi-English, and Tamil-English accuracy side-by-side.

4. **TTS Comparison (Speakers):**
   - **TTFB vs Total Time:** Blue bars show how fast the voice *starts* speaking (**TTFB**); gray bars show how long the *entire* audio clip took to finish.
   - **Quality Rating vs Speed:** Top-right is best (natural voice + fast generation).

5. **End-to-End Voice Pipeline Waterfall:**
   - Adds together **Listening + Thinking + Speaking start time** to show the **fastest complete voice-agent combinations**. Use the slider to view the top 4 to 24 stacks.

---

### Tab 2: Live Voice Pipeline
Test the full conversation loop in one click:

1. **Provide your voice:** Click **Record voice utterance** to speak into your mic, upload an audio file (`.wav`, `.mp3`, `.m4a`, `.ogg`, `.webm`), or type a sentence directly to skip the microphone step.
2. **Choose your engines:** Pick 1 Listener (STT), select up to all 4 Brains (LLMs) to compare side-by-side, and pick 1 Speaker (TTS) for playback.
3. Click **Run Live Pipeline**.
4. **What you will see:**
   - The written transcript from the Listener and how long it took.
   - Up to 4 side-by-side answer cards showing how **every selected AI brain** responded to the *exact same* sentence, with speed and token count.
   - Playable audio players under each reply so you can hear how it sounds.
   - A stacked **Live Run Latency Breakdown** bar chart showing Listening + Thinking + Speaking time for each AI brain.

---

### Tab 3: STT Lab (Compare Listeners)
Compare how accurately all 4 Listeners hear the same audio clip:

1. Record or upload an audio clip.
2. *(Optional)* Paste the exact words spoken into **Reference transcript** so the website can grade accuracy automatically.
3. Pick the language label (for your charts) and API language hint (`multi`, `en`, `hi`, `ta`, etc.).
4. Select which STT providers and models to run, then click **Run STT Comparison**.
5. **Reading the results:**
   - **Latency:** Total time to transcribe (lower = faster).
   - **WER (Word Error Rate):** % of words wrong (0% = perfect).
   - **RTF (Real-Time Factor):** Speed compared to audio length (under `1.0x` means faster than real time).
   - **Color-coded word comparison** (shown when you enter a reference transcript):
     - Normal text = exact match.
     - Red strikethrough = word missed or replaced.
     - Yellow highlight = word substituted.
     - Green `+word` = extra word added.

---

### Tab 4: LLM Lab (Compare Brains)
Test the 4 AI brains in two modes:

- **Full Benchmark Suite (8 cases):**
  - Runs 8 standardized real-world voice scenarios (Tamil-English cab booking, Hindi-English food order, staying in Hindi across turns, ignoring `"hmm"` filler sounds vs confirming `"yeah"`, stopping on `"wait, stop"`, remembering context changes, and calling a weather tool).
  - Click **Run Selected Benchmark Suite** to see a live progress bar, summary charts, and a full results table.
- **Single Prompt Comparison:**
  - Type any system instruction and user message, choose the AI brains, and click **Compare LLMs on This Prompt** to see their replies and speeds side-by-side.

---

### Tab 5: TTS Lab (Compare Speakers)
Listen to all 4 voices reading the exact same sentence:

1. Enter any sentence in English, Hinglish, Tanglish, or an Indian language.
2. Choose the language tag and API locale (`en-IN`, `hi-IN`, `ta-IN`, etc.).
3. Optionally customize each voice name, then click **Synthesize & Compare**.
4. Play all 4 audio clips side-by-side, compare **TTFB** (time to first sound) and **chars/s** (generation speed), and rate naturalness from 1 to 5.

---

### Tab 6: Logs & Export
- Pick **LLM log**, **STT log**, **TTS log**, or **Pipeline log** to inspect every saved test row.
- Click **Download CSV** to open the data in Excel or Google Sheets.
- Click **Clear ...** if you want to wipe a log and start a fresh round of testing.

---

### Tab 7: Documentation
- Switch between this **Demo Website Handbook** and the **Technical Reference**.
- Use **Jump to section** or **Search documentation** to find any topic, or click **Download .md** to save a copy.

---

## 4. Quick Guide to the Providers on This Website

### Listeners (STT)
- **Smallest AI Pulse:** Ultra-fast REST transcription; `pulse` handles Indian & multilingual audio, `pulse-pro` is English-only.
- **Deepgram Nova-3 / Flux:** Very fast and accurate across English and multilingual audio (`nova-3` for uploaded clips, `flux-general-multi` for live streaming).
- **Speechmatics Melia 1:** Strong multilingual & code-switching recognition across 55+ languages (`multi` mode).
- **Gladia Solaria-3:** High-accuracy batch transcription. *Tip:* `solaria-3` is tuned for European/business languages (EN, FR, DE, ES, IT); switch the model dropdown to `solaria-1` for Tamil, Hindi, and Indic code-switching.

### Brains (LLMs)
- **Sarvam 105B:** Built specifically for Indian languages and code-mixed voice conversations; strong accuracy and fast responses.
- **Gnani Evon 3.5:** Fast Indian voice-agent LLM tuned for low-latency conversational replies.
- **Smallest Electron:** Ultra-low-latency conversational LLM (requires organization access enabled on your Smallest AI account).
- **Gemini Text:** Google's fast text model (`gemini-3.5-flash-lite`), great at concise replies and structured tool calling. *(Note: Gemini Live audio-to-audio is a separate track and not mixed into this text comparison.)*

### Speakers (TTS)
- **Cartesia Sonic 3.6:** Very low time-to-first-sound streaming voice (`auto` picks a matching voice automatically).
- **Smallest AI Lightning v3.1:** Fast voice synthesis tuned for Indian and English voices (`meher`, `aarav`, `ananya`, `kaitlyn`, etc.).
- **Google Cloud Chirp 3 HD:** Natural studio-quality voices across Indian and global locales (`en-IN`, `hi-IN`, `ta-IN`, etc.).
- **Deepgram Aura-2:** Fast, crisp conversational English voice synthesis.

---

## 5. Suggested 5-Minute Live Demo Flow

If you are presenting this website to a client or team:

1. **Start on Tab 1 (`Analytics`):** Show the 4 KPI cards, change the **Baseline LLM** dropdown to show the green/red **Difference Analysis** chart, and point out the **End-to-End Voice Pipeline Waterfall**.
2. **Switch to Tab 2 (`Live Voice Pipeline`):** Type or speak a mixed Tamil-English or Hindi-English request (e.g., `"Enakku office ku poganum, oru cab book pannunga please"`), click **Run Live Pipeline**, and let the audience watch all 4 AI brains reply side-by-side and hear the audio playback.
3. **Show Tab 3 (`STT Lab`) or Tab 5 (`TTS Lab`):** Play 2–3 voices back-to-back in **TTS Lab** to highlight voice naturalness and TTFB speed differences.
4. **Finish on Tab 6 (`Logs & Export`):** Show that every live test is automatically saved and ready to export to CSV.

---

## 6. Quick FAQ

- **Why do I see a yellow `DEMO PREVIEW DATA` banner?**
  At least one section (STT, LLM, or TTS) has no saved live runs yet, so sample preview data is shown to keep the charts populated. Run one test in that lab tab and the banner disappears for that section.
- **Why does Google Chirp 3 HD show the same number for TTFB and Total Time?**
  Unlike streaming TTS engines, Google's REST `synthesize` call returns the complete audio file in one JSON response, so first-byte time equals total time.
- **My microphone button isn't visible — how do I test audio?**
  Browser mic recording requires Streamlit 1.40+. You can always upload any `.wav`, `.mp3`, `.m4a`, `.ogg`, or `.webm` file right below it, or type a sentence directly in **Live Voice Pipeline**.
