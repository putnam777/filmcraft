# Transcripts and text-based editing

FilmCraft's Text panel ▸ **Transcript** tab shows the dialogue of the open sequence as text. Select
words to mark In/Out, then extract or lift them; remove filler words and long pauses in one step;
turn the transcript into captions. Every action is an engine command (`transcript.*`), so the CLI,
the control channel and MCP agents can do the same.

## Model

- A **transcript** belongs to a media item (`Project::transcripts`, saved in the `.fcproj` since
  schema v9). It lists **words** with media-time bounds (`Tick`s), an optional speaker index and a
  confidence, plus the speaker names and the language. Because the times are media time, the
  transcript stays valid however the clip is trimmed, moved, sped up or reused.
- The **sequence transcript** is derived, never stored (`filmcraft_edit::transcript::sequence_words`):
  audio tracks are read top first; a word is heard through the first enabled clip whose range
  covers the word's midpoint (duplicates of the same dialogue on lower tracks read once); disabled,
  reversed and frame-hold clips contribute nothing. A clip of a subclip reads the transcript of the
  subclip's media item; the clip's source range, which counts in that media's time, picks the
  words, so words outside it don't show. Transcribing or importing a transcript for a subclip
  stores it on its media item, so every subclip of that media shares it.
- Speaker names come from the clip transcripts, so renaming "Speaker 1" in every transcript renames
  it across the sequence.
- **Re-use across projects.** With Settings ▸ Media Analysis & Transcription ▸ Cache analysis
  results for re-use set to **In the Media Cache** (the default), `transcript.generate` also keeps
  what the recogniser returned in `<media cache>/Transcripts/`, one JSON file per result, and looks
  there before transcribing. Importing the same file into another project on this computer (from
  any folder) then brings its transcript in without running the recogniser; the result lists those
  items in `cached`. An entry is reused only for the same file (its size and content fingerprint,
  read from the file when transcribing, as relinking uses), the same item duration, the same model,
  the same requested language (auto-detect is its own key) and the same speaker labelling and
  speaker limit. The cache is used only when the file's identity matches the item's record. The
  record is updated when the file is imported or linked, and when a file that changes while the
  project is open is refreshed (Settings ▸ Media ▸ Automatically refresh growing files, or
  `media.refreshChanged`). A file that changed while the project was closed is therefore not
  cached until it is relinked (a refresh alone does not update the record, since it only notices
  changes made while the project is open), and items from projects older than identity records
  are not cached. Only a transcript of the file's own audio is stored: not one made when proxies
  are on and the item has a proxy attached (the proxy's audio may differ from the original), nor
  one of the offline slate's silence (the file was missing or unreadable when the project opened
  it, even if it is back now), nor one read while the browser was still loading the file. A
  recording that is silent is still stored. A damaged, unreadable, incomplete or oversized entry
  is a miss; it is replaced when the new transcript may be stored and the write succeeds. A
  transcript too large to read back is not written, and the project keeps it. The folder is part
  of the media cache, so Media Cache ▸ Delete… and the automatic deletion policy remove its
  entries. **In the project** keeps transcripts in the `.fcproj` only: nothing is read
  from or written to the cache. Transcripts brought with `transcript.set` and later edits (renamed
  speakers) are not cached; the cache holds the recogniser's results.

## Commands

| Command | What it does |
|---|---|
| `transcript.generate` | Transcribe media items (`items`, else the Project selection, else the media of the sequence's audio clips). Params: `model` (default `whisper-base`), `language` (`auto` = detect), `diarize`, `maxSpeakers`. One undo step. The result lists each item's word count, speakers, language and model (`items`), the items without audio (`skipped`) and the items whose transcript came from the media cache (`cached`). With `background: true` it returns at once with the `job` id: the audio is decoded and recognised on a worker thread (`jobs.list` shows the progress, `jobs.cancel` stops it without changing anything) and the transcripts are applied in one undo step when it finishes. The Text panel's Transcribe button and Transcribe Sequence run in the background. |
| `transcript.set` | Store a transcript you bring (JSON: `language`, `speakers`, `words` with `text`/`start`/`end`/`speaker`); it is sorted and made well formed. Pass it as `transcript`, or give the `path` of a JSON file holding it (a transcript object, or `{"transcript": {...}}`): how an agent hands over a whole recording's words, which are too large for one command message. |
| `transcript.delete` | Remove transcripts. |
| `transcript.inspect` | The sequence transcript: words (index, text, sequence times, speaker, clip), paragraphs, speakers, the word at the playhead. |
| `transcript.search` | Word-index ranges matching a phrase (case and punctuation ignored; the last word may be a prefix). |
| `transcript.select` | Mark In/Out around words `from..=to` (frame-snapped outward) and move the playhead there. |
| `transcript.extract` / `transcript.lift` | Extract (ripple) or lift the words' frames on the targeted tracks. |
| `transcript.renameSpeaker` | Rename a speaker by name (every transcript) or by index in one `item`. |
| `transcript.removeFillers` | Ripple-delete filler words (`fillers`, default um/uh/erm/…; phrases such as "you know" allowed). |
| `transcript.removePauses` | Ripple-delete pauses longer than `minSeconds`, keeping `keepSeconds` of air on both sides. |
| `transcript.createCaptions` | Lay the words out as captions on a new caption track (`maxChars`, `lines`, `minSeconds`, `maxSeconds`, `gapFrames`). |
| `transcript.models` / `transcript.downloadModel` | List the speech models (size, licence, installed) / download one. |

## Speech recognition

Recognition goes through the `Transcriber` trait (`crates/speech`). The built-in recogniser is
OpenAI's Whisper, run in pure Rust on [candle](https://github.com/huggingface/candle) on the CPU,
with timestamp decoding, language detection and word times from cross-attention alignment (see the
`filmcraft_speech::whisper` module docs). The alignment makes words contiguous (each word ends where
the next starts) and places a start that follows a pause late, so the word bounds are then measured
against the audio (`filmcraft_speech::vad`): a pause of 0.2 s or more inside a word's span ends
the word and starts the next one after the pause, and silence at the edges is trimmed. That is
what `transcript.removePauses` and the extract / lift cuts see. Speakers are labelled by
clustering per-chunk MFCC statistics (`filmcraft_speech::diarize`); no model is involved.

### Parakeet (fast)

Where the build has the `parakeet` feature and runs on macOS (Apple silicon) or Linux x86-64,
the default model is **Parakeet TDT 0.6B v3** (`parakeet-tdt-0.6b-v3`; NVIDIA, CC BY 4.0; English
and 24 more European languages; `filmcraft_speech::parakeet`). It encodes a stretch of audio in
one pass instead of writing the text a token at a time, so it runs many times faster than Whisper
on the CPU: a 62-minute two-person call took 6.6 minutes on two cloud CPU cores (9.5x real time),
and agreed with Zoom's own transcript on 92.7 % of its words (fillers aside), against 90.1 % for
sherpa-onnx's reference pipeline on the same model.

- It runs on [ONNX Runtime](https://onnxruntime.ai) through `ort` with `load-dynamic`: nothing
  native is linked at build time. The runtime library is downloaded with the model.
- The model is sherpa-onnx's int8 ONNX export (GitHub release archive). Download: about 530 MB
  (the model archive and ONNX Runtime 1.29.0 from Microsoft's GitHub releases); each archive and
  each unpacked file is checked against its pinned SHA-256 (`models::Archive`), and the archives
  are deleted after unpacking. ONNX Runtime 1.23 decodes the ends of segments of this export into
  nonsense, so 1.29 is pinned; Microsoft publishes no 1.29 build for Intel Macs, so Parakeet is
  not offered there.
- The audio is cut into 10–25 s pieces at the quietest point, silent pieces are skipped, and
  each piece gets NeMo's preprocessing (pre-emphasis, 512-point FFT of 25 ms Hann windows every
  10 ms, 128 Slaney mel bands, log, per-band normalisation) before the encoder; words come from
  TDT greedy decoding (80 ms frames) and are trimmed against the audio like Whisper's.
- The Text panel's Transcribe button and Transcribe Sequence download a missing model inside the
  background job (its first step, with progress), so the first transcription needs no command.
  `transcript.downloadModel` still downloads ahead of time.
- Credit: the weights are NVIDIA's (CC BY 4.0, <https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3>);
  the export is by the sherpa-onnx project (Apache-2.0). The model folder keeps the export's
  README and ONNX Runtime's MIT licence (`ONNXRUNTIME-LICENSE.txt`).

### Speaker labelling

**Zoom recordings.** When a Zoom transcript sits beside the recording (`GMT…_Recording.transcript.vtt`
next to `GMT…_Recording_1280x720.mp4`, `GMT…_Recording.m4a` or `GMT…_Recording_separate1.m4a`),
Transcribe takes the speakers from it (`filmcraft_speech::zoom`): every word gets the speaker of the
Zoom line it falls in, with the participants' names. Zoom knows who spoke from each participant's
own connection, so this is more reliable than telling voices apart (97–99 % of the words on the
recordings measured). The file is used only if 80 % of the words fall in or near its lines (a
transcript of another recording is ignored), and only with speaker labelling on.

**Everything else** is labelled by voice (`filmcraft_speech::diarize`), "Speaker 1", "Speaker 2"…:

1. Chunks with at least 1 s of speech are clustered by their voice statistics with average
   linkage (built with the nearest-neighbour chain algorithm, so hours with thousands of turns
   take seconds), cut by distance only.
2. Clusters under 20 s of speech (and 5 % of it) are folded into the nearest.
3. Clusters that are not a voice of their own are dissolved, weakest first, their chunks going to
   the nearest remaining speaker: a split-off of one speaker (the same voice in another mood:
   silhouette under 0.12) and a scattered mix of quick exchanges ("yeah", "right?": under 10 % of
   the speech, with under half of its chunks next to another of its own).
4. Clusters beyond `maxSpeakers` (default 16) are merged, closest mean voices first.
5. Chunks shorter than 1 s join the speaker whose chunks they are closest to.

Measured against Zoom's speaker names on five recordings: three two-person calls of 30–80 minutes
came out as exactly two speakers with 95.2–97.5 % of the words attributed correctly (before these
steps: up to 9 speakers and 84 %); an 11-person, 2 h 15 min session: 93.1 %, with quiet speakers
whose voices are close to another's merged into it. Speakers can be renamed in the Text panel.

These are **optional features**, off by default and never built for the web:

- `whisper` (on `filmcraft-speech`, `filmcraft-engine`, and the `filmcraft` / `filmcraft-cli`
  apps, where it also enables downloads and, in the apps, Parakeet): candle inference.
- `parakeet` (on `filmcraft-speech` and `filmcraft-engine`): Parakeet with ONNX Runtime.
- `download` (`speech-download` on the engine): HTTPS downloads with rustls + RustCrypto and the
  operating system's certificate verifier.

Without `whisper`, and with no recogniser installed, `transcript.generate` and Transcribe Sequence
are disabled, with "speech-to-text is not available in this build" as the reason (`describe`,
`command_list {"enabled_only": true}` and the menus show it); with Automatically transcribe clips
on with the all-imported scope, `file.import` reports the same reason as a `transcription: …`
entry in its `errors`.

The default sequence-only scope waits until enabled audio is placed in a sequence (including
Source Insert/Overwrite, timeline placement, paste and sequence expansion). It transcribes the
underlying media once, preserving any existing transcript, and includes the new transcript in
the placement's undo step. Undo/Redo and opening or recovering a project do not run recognition.
If recognition fails, the clips stay placed and a warning appears in the Events panel and a toast.

Without `speech-download`, `transcript.downloadModel` is disabled the same way. Transcripts can
still be imported with `transcript.set` and edited with every other command. Hosts and tests can
install any recogniser in `Session::transcriber`, which enables transcription in any build.

### Models

Weights are **never** bundled or committed. They are downloaded on request into
`<data dir>/models/<id>/` (see `filmcraft_engine::autosave::default_data_dir`), each file pinned to a
revision of OpenAI's Hugging Face repositories and checked against its SHA-256:

| Id | Languages | Licence |
|---|---|---|
| `whisper-tiny` | multilingual | MIT (OpenAI); HF conversion Apache-2.0 |
| `whisper-base` (default) | multilingual | MIT (OpenAI); HF conversion Apache-2.0 |
| `whisper-small` | multilingual | MIT (OpenAI); HF conversion Apache-2.0 |

### Testing

Unit and engine tests use a fake `Transcriber` (`FixedTranscriber`), so CI needs no model. The
end-to-end test `crates/speech/tests/whisper_model.rs` (feature `whisper`) runs only when weights are
in `target/models/<id>/` (or `$FILMCRAFT_MODELS_DIR`) and speech samples (mono 16 kHz f32 with a
reference `.txt`) are in `target/fixtures/speech/`; it reports the word error rate and otherwise
prints SKIPPED. Measured on 2026-10-01: `whisper-tiny`, English, 12.2 % WER over 797 words of
the local speech samples (LibriSpeech read speech and dialogue clips) (about 9.5 minutes for the run in a release build on an
Apple-silicon laptop CPU).

## Limits

- Only the Text panel's Transcribe button and Transcribe Sequence run in the background; transcribing on import or on placing a clip (Settings ▸ Media Analysis & Transcription ▸ Automatically transcribe clips) still runs inside the command.
- The transcript cache recognises a file by its size and a fingerprint of its first and last MiB
  (the identity relinking uses), not a hash of every byte. A file rewritten in the middle without
  changing its size, length or ends would reuse the old transcript; delete the media cache (or
  choose In the project) to transcribe it again. A cached entry is at most 64 MiB.
- Word bounds are only moved across pauses. A start that the alignment places late inside
  continuous speech (no pause of 0.2 s between the two words) stays where it is, so the word
  before it can hold the beginning of the next one: the audio level gives no boundary to move it
  to. Words that the alignment places a whole sentence away are not moved back either.
