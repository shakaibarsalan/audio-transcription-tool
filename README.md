# Audio Transcription & Quality Check

**Transcribe audio, video or a YouTube link on your own machine with Whisper, then check the transcript for profanity, filler words, sentiment and readability before you publish.**

![The Transcription tab after a run: detected language, full transcript and timestamped segments](docs/images/transcription.png)

## What it does

A Streamlit app with three tabs:

1. **Input.** Paste a YouTube URL, or upload audio or video. Audio can be MP3, WAV, M4A, FLAC, OGG, OPUS/OGA, AAC, WMA or AMR, so WhatsApp and Telegram voice notes upload as-is. Video can be MP4, AVI, MOV, MKV or WEBM.
2. **Transcription.** Whisper runs locally through `faster-whisper`. You get the detected language, the full text and timestamped segments. Downloads come as **TXT**, **SRT** subtitles or **JSON**.
3. **Quality Check.**
   - Text statistics.
   - A pass/fail verdict: it fails on any profanity, or when filler words go over 10% of all words.
   - One click runs the deeper analysis: sentiment, toxicity, named entities, TF-IDF keywords, an extractive summary, readability scores and top words.
   - With a Gemini API key, it also writes a two-line summary, lists words that risk demonetization with safer alternatives, and gives monetization tips.

The audio never leaves your machine. The only network calls are the one-time Whisper model download, YouTube downloads, and the optional Gemini request.

![Quality Check tab: text statistics, pass/fail verdict, sentiment, toxicity, named entities and TF-IDF keywords](docs/images/quality-check.png)

## How it works

```
YouTube URL ─▶ yt-dlp ─┐
Video file ──▶ FFmpeg ─┼─▶ audio ─▶ faster-whisper ─▶ text + segments ─▶ TXT / SRT / JSON
Audio file ────────────┘   (VAD filter, word timestamps,             │
                            language auto-detect)                    ▼
                                         ┌───────────────────────────┴───────────────────────────┐
                                  Quality check                                      NLP analysis
                          profanity · filler ratio · stats         TextBlob sentiment · spaCy NER · TF-IDF keywords
                                                                   extractive summary · Flesch / FK / Fog / SMOG
                                         └───────────────────────────┬───────────────────────────┘
                                                                     ▼
                                                     Gemini 2.5 Flash advice (optional)
```

| File | Role |
|---|---|
| [`app.py`](app.py) | Streamlit UI and the three tabs |
| [`audio_utils.py`](audio_utils.py) | Finds FFmpeg, extracts audio from video, downloads YouTube audio with yt-dlp |
| [`transcriber.py`](transcriber.py) | `faster-whisper` transcription, SRT building, the profanity and filler-word check |
| [`nlp_analysis.py`](nlp_analysis.py) | Sentiment, NER, keywords, summary, readability and POS tags; optional transformer models |
| [`model_manager.py`](model_manager.py) | Whisper model cache (`~/.cache/whisper-models`), download sizes, pre-download CLI |
| [`download_models.py`](download_models.py) | Pre-downloads several Whisper sizes at once |

Some design choices:
- **Model choice.** The sidebar offers six Whisper sizes, from `tiny` to `large-v3`. It tells you whether the chosen size is cached before you start, because the first run of a size is mostly download time.
- **Device and precision.** Device is `auto`, `cpu` or `cuda`. If the hardware can't run the chosen compute type, the app falls back from `float16` to `float32` instead of crashing.
- **Profanity matching.** Words must match on word boundaries, so `class` is never flagged for `ass`.

## Results

The screenshots above come from a real run on a Windows laptop, CPU only, with the `tiny` model. The input was a 51-second clip made with Windows' built-in text-to-speech, so no real person's voice is used.

| | Result |
|---|---|
| Language detected | English (probability 1.00) |
| Segments | 8, with start and end times |
| Accuracy | Matched the script except one name ("spaCy" came out as "Spacey") and British spelling ("demonetised") |
| Text stats | 113 words, 676 characters, 8 sentences |
| Quality check | Passed. 3 filler words, 2.7% of words |
| Sentiment | Positive (polarity 0.17, subjectivity 0.29) |
| Readability | Flesch 54.0, Flesch–Kincaid grade 9.2, Gunning Fog 12.4, SMOG 11.9 |
| Named entities | 5 found. *Lahore* and *University of Management and Technology* are correct. *Spacey* and *keyword extraction* were wrongly tagged as organizations by `en_core_web_sm` |

On one short transcript, TF-IDF keyword scores come out almost flat: each sentence counts as one document. The keywords get more useful on longer videos.

## Run it

You need **Python 3.10+** and **FFmpeg**. 8 GB of RAM is enough for the smaller models; use 16 GB or more for `medium` and `large`. A GPU is optional.

### 1. Install FFmpeg

**Windows.** This is the easiest route, with no PATH editing and no extra package manager:
```powershell
winget install Gyan.FFmpeg
```
Then **close the terminal and open a new one**, because PATH only refreshes in new windows.

No `winget`? Put the binary where the app already looks:

1. Download the *essentials* build from https://www.gyan.dev/ffmpeg/builds/
2. Unzip it so the file lands at exactly `C:\ffmpeg\bin\ffmpeg.exe`

`audio_utils.find_ffmpeg()` checks that path before it checks PATH, so this works on its own. `choco install ffmpeg` also works if you already use Chocolatey.

> **Check it worked:** the sidebar shows `✅ FFmpeg: <path>`. A full path ending in `ffmpeg.exe` means FFmpeg was found. The bare word `ffmpeg` means it wasn't, and video extraction will fail.

**macOS:** `brew install ffmpeg`. **Linux:** `sudo apt-get install ffmpeg`.

### 2. Install and start

```bash
git clone https://github.com/shakaibarsalan/audio-transcription-tool.git
cd audio-transcription-tool
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
streamlit run app.py
```

Then open http://localhost:8501.

### 3. Optional extras

- **Pre-download a model** so the first transcription doesn't stall: `python model_manager.py tiny`. Use `python download_models.py` to fetch several sizes.
- **Gemini advice.** Set `GEMINI_API_KEY` in the environment that starts Streamlit. The app reads the environment directly and doesn't load a `.env` file. [`.env.example`](.env.example) shows the variable name.
  ```powershell
  $env:GEMINI_API_KEY = "<your key>"; streamlit run app.py     # PowerShell
  ```
  ```bash
  GEMINI_API_KEY="<your key>" streamlit run app.py              # macOS/Linux
  ```
- **No GPU?** Pick `cpu` and `int8` in the sidebar for the fastest CPU runs.

## Tech stack

| Component | Technology |
|---|---|
| UI | Streamlit |
| Speech-to-text | faster-whisper (CTranslate2 build of OpenAI Whisper), PyAV |
| Media | FFmpeg, yt-dlp |
| NLP | TextBlob (sentiment), spaCy `en_core_web_sm` (NER, POS), scikit-learn (TF-IDF) |
| LLM | Google Gemini 2.5 Flash via `google-generativeai` (optional) |

It was built as the project for **Natural Language Processing (CS438)** in semester VII at the University of Management and Technology, Lahore.

## License

[MIT](LICENSE). Whisper models and spaCy models keep their own licenses. YouTube downloads are your responsibility under YouTube's terms.

## Author

**Muhammad Shakaib Arsalan**: [shakaib.vercel.app](https://shakaib.vercel.app) · [LinkedIn](https://www.linkedin.com/in/shakaib-arsalan)
