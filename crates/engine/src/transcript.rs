//! Text-based editing commands (`transcript.*`): the Text panel ▸ Transcript tab.
//!
//! Transcripts belong to media items (`Project::transcripts`, media time); the sequence transcript
//! is derived from them ([`filmcraft_edit::transcript::sequence_words`]). Words of the sequence
//! transcript are addressed by index (`from`, `to`, inclusive), as `transcript.inspect` lists them.
//!
//! Speech recognition goes through a [`Transcriber`]: [`Session::transcriber`] when a host or a
//! test installed one, else the Whisper model named by `model` from `<data dir>/models` (needs the
//! engine feature `whisper`; without it `transcript.generate` fails with a clear error, and agents
//! can still bring their own transcript with `transcript.set`).
//!
//! With Settings ▸ Media Analysis & Transcription ▸ Cache analysis results for re-use set to
//! "In the Media Cache", recogniser results are kept in the media cache and reused for the same
//! file, model and options in any project ([`crate::transcript_cache`]); the result lists those
//! items in `cached`.

use std::collections::{BTreeSet, HashSet};
use std::sync::Arc;

use serde_json::{Value, json};

use filmcraft_edit as edit;
use filmcraft_edit::transcript::{self as tx, CaptionRules, SeqWord};
use filmcraft_project::{CaptionFormat, CaptionTrack, ClipId, ItemId, ItemKind, Project, TrackId, Transcript};
use filmcraft_speech::{Options, SpeechError, Transcriber};
use filmcraft_time::{TICKS_PER_SECOND, Tick, TimeRange};

use crate::commands::{CommandSpec, always, bad, bool_p, f64_p, has_seq, str_p, u64_p};
use crate::{EngineError, Result, Session};

type Run = fn(&mut Session, &Value) -> Result<Value>;
type Enabled = fn(&Session) -> std::result::Result<(), String>;

fn spec(id: &'static str, label: &'static str, menu: &'static [&'static str], params: &'static str, enabled: Enabled, run: Run, journal: bool) -> CommandSpec {
    CommandSpec { id, label, menu, shortcut: None, params, enabled, run, journal, named: crate::commands::NamedKeys::NONE }
}

/// Where downloaded speech models live (`<data dir>/models`).
pub fn models_dir() -> Option<std::path::PathBuf> {
    crate::autosave::default_data_dir().map(|d| d.join("models"))
}

/// Whether this build can transcribe with Whisper (feature `whisper`).
pub fn speech_available() -> bool {
    filmcraft_speech::available()
}

/// The words of the active sequence's transcript. Clips of a subclip read the transcript of the
/// subclip's media item, where `transcript.generate` and `transcript.set` store it.
pub fn sequence_words(s: &Session) -> Vec<SeqWord> {
    match s.active_sequence() {
        Some(q) => tx::sequence_words(q, &s.project.transcripts, |item| media_item(s, item)),
        None => Vec::new(),
    }
}

fn has_transcript(s: &Session) -> std::result::Result<(), String> {
    has_seq(s)?;
    if sequence_words(s).is_empty() { Err("the sequence has no transcript (Transcribe first)".into()) } else { Ok(()) }
}

fn has_transcripts(s: &Session) -> std::result::Result<(), String> {
    if s.project.transcripts.is_empty() { Err("there are no transcripts".into()) } else { Ok(()) }
}

/// Why speech-to-text can't run in this build (no installed transcriber, built without `whisper`).
pub(crate) const NO_SPEECH: &str =
    "speech-to-text is not available in this build (built without the `whisper` feature); import a transcript with transcript.set instead";

/// `transcript.generate` can run: a host installed a transcriber or the build has speech-to-text
/// (#97: it reported enabled and then always failed).
pub(crate) fn can_transcribe(s: &Session) -> std::result::Result<(), String> {
    if s.transcriber.is_some() || speech_available() { Ok(()) } else { Err(NO_SPEECH.into()) }
}

/// `transcript.downloadModel` can run: built with `speech-download` (#98).
fn can_download(_: &Session) -> std::result::Result<(), String> {
    if cfg!(feature = "speech-download") {
        Ok(())
    } else {
        Err("model downloads are not available in this build (built without the `speech-download` feature)".into())
    }
}

/// The media item behind a project item (subclips resolve to their parent).
fn media_item(s: &Session, item: ItemId) -> Option<ItemId> {
    s.project.resolve_media(item).map(|(root, _, _)| root)
}

fn ids_p(p: &Value, k: &str) -> Option<Vec<ItemId>> {
    p.get(k).and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_u64).map(ItemId).collect())
}

/// Items to transcribe: `items` / `item`, else the Project panel selection, else the media of the
/// active sequence's enabled audio clips. Subclips resolve to their media; duplicates are removed.
fn targets(s: &Session, p: &Value) -> Vec<ItemId> {
    let mut raw = ids_p(p, "items").or_else(|| u64_p(p, "item").map(|i| vec![ItemId(i)])).unwrap_or_default();
    if raw.is_empty() {
        raw = s.state.project_selection.clone();
    }
    if raw.is_empty()
        && let Some(q) = s.active_sequence()
    {
        raw = q.audio_tracks.iter().flat_map(|t| t.items.iter()).filter(|it| it.enabled).map(|it| it.item).collect();
    }
    let mut out = Vec::new();
    for i in raw {
        if let Some(m) = media_item(s, i)
            && !out.contains(&m)
        {
            out.push(m);
        }
    }
    out
}

/// Mono 16 kHz audio of a media item (None: no audio).
/// An item's audio for the recogniser, and whether it was decoded from the file itself.
struct ItemAudio {
    samples: Vec<f32>,
    /// Not a stand-in: neither the offline slate's silence (the file was missing, unreadable or
    /// made offline when the pool opened it, and the pool keeps that source until the item is
    /// refreshed) nor a read the host deferred while it was still fetching the file's bytes (the
    /// web build). Decided from where the audio came from, never from the samples, so a recording
    /// that is silent is still the file's own audio.
    from_file: bool,
}

/// Seconds of audio per read while decoding a recording for the recogniser.
const DECODE_CHUNK_SECONDS: u64 = 60;

/// Mono 16 kHz audio of a media item: `Ok(None)` when it has no audio, `Err` when reading failed.
///
/// Read in short chunks, each mixed down to mono as it arrives: one read of the whole recording is
/// a planar buffer of channels x length, which for stereo over about 70 minutes exceeds the audio
/// buffer limit, and the failed read was reported as "none of the clips has audio" (as for sync,
/// #3554). Chunked, only the mono result grows with the length (about 3.8 MB per minute).
fn decode_audio(s: &Session, item: ItemId, dur: Tick) -> std::result::Result<Option<Vec<f32>>, String> {
    let Some(src) = s.source(item) else { return Ok(None) };
    decode_source(&*src, dur, &mut |_| true)
}

/// Why [`decode_source`] stopped early when its progress callback asked it to.
const STOPPED: &str = "stopped";

/// [`decode_audio`] for a source already opened (a background job holds the source, not the
/// session). `progress` gets the fraction decoded after each chunk; returning false stops the
/// read with `Err(STOPPED)`.
fn decode_source(src: &dyn filmcraft_media::MediaSource, dur: Tick, progress: &mut dyn FnMut(f32) -> bool) -> std::result::Result<Option<Vec<f32>>, String> {
    if !src.info().has_audio() {
        return Ok(None);
    }
    let sr = filmcraft_speech::SAMPLE_RATE;
    let len = dur.to_units_floor(sr as i64).max(0) as usize;
    let chunk = crate::sync::read_chunk_frames(src.info().audio(), sr, DECODE_CHUNK_SECONDS);
    let mut mono: Vec<f32> = Vec::with_capacity(len);
    let mut done = 0usize;
    while done < len {
        let n = chunk.min(len - done);
        let buf = src.audio(done as i64, n, sr).map_err(|e| e.to_string())?;
        let part = filmcraft_speech::downmix(&buf.channels);
        let short = part.len() < n;
        mono.extend(part);
        if short {
            // the media ended inside this chunk: keep later samples from shifting earlier
            break;
        }
        done += n;
        if !progress(done as f32 / len.max(1) as f32) {
            return Err(STOPPED.into());
        }
    }
    Ok(Some(mono))
}

fn item_audio(s: &Session, item: ItemId) -> std::result::Result<Option<ItemAudio>, String> {
    let dur = match s.project.item(item).map(|i| &i.kind) {
        Some(ItemKind::Media(m)) => m.duration(),
        _ => return Ok(None),
    };
    // A deferral flagged before this read is not this read's; keep it for whoever set it.
    let earlier = filmcraft_media::pending::take();
    let audio = decode_audio(s, item, dur);
    let deferred = filmcraft_media::pending::take();
    if earlier || deferred {
        filmcraft_media::pending::mark();
    }
    let Some(samples) = audio? else { return Ok(None) };
    Ok(Some(ItemAudio { samples, from_file: !deferred && s.media.offline_status(item).is_none() }))
}

fn speech_err(e: SpeechError) -> EngineError {
    EngineError::Other(e.to_string())
}

/// The id of the model `transcript.generate` uses: the installed transcriber's, else the named
/// catalogue model (checked, not loaded).
fn model_id(s: &Session, p: &Value) -> Result<String> {
    if let Some(t) = &s.transcriber {
        return Ok(t.id());
    }
    // Settings ▸ Media Analysis & Transcription ▸ Speech model
    let model = str_p(p, "model").unwrap_or(&s.prefs.media_analysis.whisper_model);
    if filmcraft_speech::models::find(model).is_none() {
        return Err(speech_err(SpeechError::UnknownModel(model.into())));
    }
    Ok(model.to_string())
}

/// The transcriber for `model` (from [`model_id`]): the installed one, else the catalogue model.
fn transcriber(s: &Session, model: &str) -> Result<Arc<dyn Transcriber>> {
    if let Some(t) = &s.transcriber {
        return Ok(t.clone());
    }
    if !filmcraft_speech::available() {
        return Err(EngineError::Other(NO_SPEECH.into()));
    }
    let dir = models_dir().ok_or_else(|| EngineError::Other("no data directory for speech models".into()))?;
    filmcraft_speech::load(&dir, model).map_err(speech_err)
}

/// The media cache folder transcripts are kept in, when Settings ▸ Media Analysis &
/// Transcription ▸ Cache analysis results for re-use is "In the Media Cache" (None: "In the
/// project", or no media cache in this session).
fn transcript_cache(s: &Session) -> Option<std::path::PathBuf> {
    (s.prefs.media_analysis.cache_results == "mediaCache").then(|| s.media_cache_dir()).flatten()
}

/// The identity of `item`'s file as it is now, if it is the one recorded on the item. The record
/// is made when the file is imported, linked or reopened after a change (`media_watch`), when the
/// media pool opens the source the audio is decoded from; a file that changed since then would be
/// transcribed from the source of the old file. None also for items without a readable file
/// (generators, offline or missing media) and items from older projects, which have no record.
fn current_identity(s: &Session, item: ItemId) -> Option<filmcraft_project::MediaIdentity> {
    let ItemKind::Media(m) = &s.project.item(item)?.kind else { return None };
    let filmcraft_project::MediaRef::File { path } = &m.media else { return None };
    if m.offline {
        return None;
    }
    let file = s.media.follow(path).ok()?;
    let identity = crate::relink::identity_of(&*s.services, &file).ok()?;
    (m.identity == Some(identity)).then_some(identity)
}

/// Whether the active audio source can use the original file's transcript cache. An attached
/// proxy can have different audio, so neither reuse nor populate that cache while proxies are on.
fn may_use_cache(s: &Session, item: ItemId) -> bool {
    !(s.media.use_proxies() && s.project.item(item).and_then(|it| it.as_media()).is_some_and(|m| m.proxy.is_some()))
}

/// What a cached transcript of `item` must match: the file's identity ([`current_identity`]), the
/// item's duration, the model and the options.
fn cache_key(s: &Session, item: ItemId, model: &str, opts: &Options) -> Option<crate::transcript_cache::Key> {
    let identity = current_identity(s, item)?;
    let ItemKind::Media(m) = &s.project.item(item)?.kind else { return None };
    Some(crate::transcript_cache::Key {
        identity,
        duration: m.duration().0,
        // a transcript whose speakers an older speaker labelling found is not reused
        model: if opts.diarize { format!("{model}+speakers-v{}", filmcraft_speech::diarize::VERSION) } else { model.to_string() },
        language: opts.language.clone(),
        diarize: opts.diarize,
        max_speakers: if opts.diarize { opts.max_speakers } else { 0 },
    })
}

fn generate(s: &mut Session, p: &Value) -> Result<Value> {
    let items = targets(s, p);
    if items.is_empty() {
        return Err(bad("transcript.generate", "nothing to transcribe (pass `items`, select clips, or open a sequence with audio)"));
    }
    let model = model_id(s, p)?;
    // Settings ▸ Media Analysis & Transcription: language (or auto-detect) and speaker labelling
    let ma = &s.prefs.media_analysis;
    let default_language = if ma.language_auto_detect { None } else { Some(ma.default_language.clone()) };
    let opts = Options {
        language: match str_p(p, "language") {
            Some(l) => Some(l).filter(|l| !l.is_empty() && *l != "auto").map(str::to_string),
            None => default_language,
        },
        diarize: bool_p(p, "diarize").unwrap_or(ma.speaker_labeling != "off"),
        max_speakers: u64_p(p, "maxSpeakers").map(|n| n.clamp(1, 32) as usize).unwrap_or(Options::default().max_speakers),
    };
    let cache = transcript_cache(s);
    // `background`: a job on a worker thread (the status bar shows its progress and can stop it);
    // the transcripts are applied by [`poll`] when it finishes. The web build has no threads.
    if bool_p(p, "background").unwrap_or(false) && !cfg!(target_arch = "wasm32") {
        return generate_in_background(s, items, model, opts, cache);
    }
    // Loaded at the first item the cache doesn't have, so reusing never loads the model.
    let mut t: Option<Arc<dyn Transcriber>> = None;
    let mut done: Vec<(ItemId, Transcript)> = Vec::new();
    let mut skipped = Vec::new();
    let mut cached = Vec::new();
    let mut read_errors: Vec<String> = Vec::new();
    for item in items {
        let key = cache.as_ref().filter(|_| may_use_cache(s, item)).and_then(|_| cache_key(s, item, &model, &opts));
        if let (Some(dir), Some(key)) = (&cache, &key)
            && let Some(tr) = crate::transcript_cache::load(dir, key)
        {
            cached.push(item.0);
            done.push((item, tr));
            continue;
        }
        // The recogniser is loaded before the audio is decoded, so a model that fails to load
        // fails before a long recording is read.
        if !s.source(item).is_some_and(|src| src.info().has_audio()) {
            skipped.push(item.0);
            continue;
        }
        let rec = match &t {
            Some(t) => t.clone(),
            None => t.insert(transcriber(s, &model)?).clone(),
        };
        let audio = match item_audio(s, item) {
            Ok(Some(audio)) => audio,
            Ok(None) => {
                skipped.push(item.0);
                continue;
            }
            Err(e) => {
                log::warn!("could not read the audio of item {} to transcribe it: {e}", item.0);
                read_errors.push(e);
                skipped.push(item.0);
                continue;
            }
        };
        let mut tr = rec.transcribe(&audio.samples, &opts, &mut |_, _| true).map_err(speech_err)?;
        tr.normalize();
        // Stored only if the audio came from the file itself, and the file still is what the key
        // says after decoding (a cheap guard: the fingerprint covers the size and both ends, not
        // every byte).
        if let (Some(dir), Some(key)) = (&cache, &key)
            && audio.from_file
            && current_identity(s, item) == Some(key.identity)
            && let Err(e) = crate::transcript_cache::store(dir, key, &tr)
        {
            // The transcript is still used; only the next project has to transcribe it again.
            log::warn!("could not cache the transcript of item {}: {e}", item.0);
        }
        done.push((item, tr));
    }
    if done.is_empty() {
        // A clip whose audio could not be read is not a clip without audio: say why.
        if let Some(e) = read_errors.first() {
            return Err(EngineError::Other(format!("could not read the audio to transcribe: {e}")));
        }
        return Err(EngineError::Other("none of the clips has audio to transcribe".into()));
    }
    if opts.diarize {
        zoom_names(s, &mut done);
    }
    let report: Vec<Value> = done.iter().map(|(i, t)| report_item(*i, t)).collect();
    apply(s, done)?;
    Ok(json!({"items": report, "skipped": skipped, "cached": cached}))
}

// ---------------------------------------------------------------------------------------------
// Transcribing in the background
// ---------------------------------------------------------------------------------------------

/// One item a background transcription decodes and recognises.
struct Work {
    item: ItemId,
    name: String,
    src: filmcraft_media::SharedSource,
    dur: Tick,
    /// Whether the source is the file itself, not the offline slate (see [`ItemAudio::from_file`]).
    from_file: bool,
    /// Where to cache the transcript (checked again against the file when it is applied).
    key: Option<crate::transcript_cache::Key>,
}

/// A transcript a background job made, with what [`poll`] needs to cache it.
pub struct Made {
    item: ItemId,
    transcript: Transcript,
    from_file: bool,
    key: Option<crate::transcript_cache::Key>,
}

/// What a finished background transcription found.
#[derive(Default)]
pub struct Outcome {
    made: Vec<Made>,
    /// Items without audio, and items whose audio could not be read.
    skipped: Vec<u64>,
    read_errors: Vec<String>,
}

/// A running background transcription; applied by [`poll`] when it finishes.
pub struct PendingTranscription {
    pub job: u64,
    /// Transcripts found in the transcript cache when the job started.
    cached: Vec<(ItemId, Transcript)>,
    outcome: Arc<std::sync::Mutex<Option<Outcome>>>,
    /// `Session::document_epoch` when the job started: ids mean something else in another project.
    epoch: u64,
    /// Speakers are labelled (Zoom names are used where a Zoom transcript is beside the file).
    diarize: bool,
}

fn lock<T>(m: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The background transcription that is running, if any (the Text panel shows its progress).
pub fn running_job(s: &Session) -> Option<&crate::Job> {
    use std::sync::atomic::Ordering;
    s.transcript_jobs.iter().find_map(|pj| s.jobs.iter().find(|j| j.id == pj.job)).filter(|j| !j.progress.finished.load(Ordering::Relaxed))
}

/// Progress units per item (the job's `total` is items x this).
const UNITS: u64 = 10_000;
/// Share of an item's progress that decoding its audio takes; recognition takes the rest.
const DECODE_SHARE: f32 = 0.1;

fn generate_in_background(s: &mut Session, items: Vec<ItemId>, model: String, opts: Options, cache: Option<std::path::PathBuf>) -> Result<Value> {
    let diarize = opts.diarize;
    if running_job(s).is_some() {
        return Err(EngineError::Other("a transcription is already running (see the progress in the status bar)".into()));
    }
    let mut cached: Vec<(ItemId, Transcript)> = Vec::new();
    let mut work: Vec<Work> = Vec::new();
    let mut skipped: Vec<u64> = Vec::new();
    for item in items {
        let key = cache.as_ref().filter(|_| may_use_cache(s, item)).and_then(|_| cache_key(s, item, &model, &opts));
        if let (Some(dir), Some(key)) = (&cache, &key)
            && let Some(tr) = crate::transcript_cache::load(dir, key)
        {
            cached.push((item, tr));
            continue;
        }
        let dur = match s.project.item(item).map(|i| &i.kind) {
            Some(ItemKind::Media(m)) => m.duration(),
            _ => {
                skipped.push(item.0);
                continue;
            }
        };
        let Some(src) = s.source(item).filter(|src| src.info().has_audio()) else {
            skipped.push(item.0);
            continue;
        };
        let name = s.project.item(item).map(|i| i.name.clone()).unwrap_or_default();
        let from_file = s.media.offline_status(item).is_none();
        work.push(Work { item, name, src, dur, from_file, key });
    }
    if work.is_empty() {
        // everything came from the cache (or nothing has audio): no job needed
        if cached.is_empty() {
            return Err(EngineError::Other("none of the clips has audio to transcribe".into()));
        }
        if diarize {
            zoom_names(s, &mut cached);
        }
        let report: Vec<Value> = cached.iter().map(|(i, t)| report_item(*i, t)).collect();
        let ids: Vec<u64> = cached.iter().map(|(i, _)| i.0).collect();
        apply(s, cached)?;
        return Ok(json!({"items": report, "skipped": skipped, "cached": ids}));
    }
    // The model is checked here, so an unknown model fails now; it is loaded on the worker (a
    // large model takes a while to read), and a model not yet on disk is downloaded there first
    // (once; the job shows the download's progress), where this build can download.
    let mut download: Option<u64> = None;
    let load: Box<dyn FnOnce(&mut dyn FnMut(f32, String) -> bool) -> std::result::Result<Arc<dyn Transcriber>, String> + Send> = match &s.transcriber {
        Some(t) => {
            let t = t.clone();
            Box::new(move |_| Ok(t))
        }
        None => {
            if !filmcraft_speech::available() {
                return Err(EngineError::Other(NO_SPEECH.into()));
            }
            let dir = models_dir().ok_or_else(|| EngineError::Other("no data directory for speech models".into()))?;
            let m = filmcraft_speech::models::find(&model).ok_or_else(|| speech_err(SpeechError::UnknownModel(model.clone())))?;
            if !filmcraft_speech::models::installed(&dir, m) {
                if !cfg!(feature = "speech-download") {
                    return Err(speech_err(SpeechError::NotInstalled(model.clone())));
                }
                download = Some(filmcraft_speech::models::missing_bytes(&dir, m));
            }
            let model = model.clone();
            Box::new(move |progress: &mut dyn FnMut(f32, String) -> bool| {
                // Download it if missing; a model that follows upstream also moves to the newest
                // commit here (offline, the installed files are used).
                #[cfg(feature = "speech-download")]
                let replaced = {
                    let fresh = !filmcraft_speech::models::installed(&dir, m);
                    filmcraft_speech::models::update(&dir, m, &mut |done, total, _| {
                        let f = done as f32 / total.max(1) as f32;
                        let what = if fresh { "Downloading the speech model (once)" } else { "Updating the speech model" };
                        progress(f, format!("{what}: {} of {} MB", done / 1_000_000, total / 1_000_000))
                    })
                    .map_err(|e| match e {
                        SpeechError::Cancelled => STOPPED.to_string(),
                        e => format!("downloading {}: {e}", m.id),
                    })?
                };
                #[cfg(not(feature = "speech-download"))]
                let (replaced, _) = (false, &m);
                progress(1.0, "Loading the speech model".into());
                match filmcraft_speech::load(&dir, &model) {
                    Ok(t) => {
                        if replaced {
                            filmcraft_speech::models::keep_update(&dir, m).map_err(|e| e.to_string())?;
                        }
                        Ok(t)
                    }
                    // The new upstream commit does not load here: go back to the files it replaced
                    // (or, for a first download, to the pinned files) and load those.
                    #[cfg(feature = "speech-download")]
                    Err(new) if replaced => {
                        filmcraft_speech::models::undo_update(&dir, m).map_err(|e| e.to_string())?;
                        if !filmcraft_speech::models::installed(&dir, m) {
                            filmcraft_speech::models::download(&dir, m, &mut |done, total, _| {
                                progress(
                                    done as f32 / total.max(1) as f32,
                                    format!("Downloading the speech model (once): {} of {} MB", done / 1_000_000, total / 1_000_000),
                                )
                            })
                            .map_err(|e| format!("the newest {} did not load ({new}); downloading the earlier one: {e}", m.id))?;
                        }
                        filmcraft_speech::load(&dir, &model).map_err(|e| format!("the newest {} did not load ({new}), nor the earlier one: {e}", m.id))
                    }
                    Err(e) => Err(e.to_string()),
                }
            })
        }
    };
    let id = s.jobs.iter().map(|j| j.id).max().unwrap_or(0) + 1;
    let label = match work.as_slice() {
        [w] => format!("Transcribing {}", w.name),
        _ => format!("Transcribing {} clips", work.len()),
    };
    let job = crate::Job { id, label, progress: Default::default(), result: Default::default() };
    // a download is one more step of the job's progress, before the clips
    let first = u64::from(download.is_some());
    job.progress.total.store((first + work.len() as u64) * UNITS, std::sync::atomic::Ordering::Relaxed);
    *lock(&job.progress.status) = match download {
        Some(b) => format!("Downloading the speech model (once, {} MB)", b / 1_000_000),
        None => "Loading the speech model".into(),
    };
    let outcome: Arc<std::sync::Mutex<Option<Outcome>>> = Arc::default();
    let n_work = work.len();
    let (prog, res, out) = (job.progress.clone(), job.result.clone(), outcome.clone());
    let run = move || {
        use std::sync::atomic::Ordering;
        let t0 = web_time::Instant::now();
        let mut found = Outcome { skipped, ..Default::default() };
        let set = |k: usize, frac: f32, status: String| {
            let units = (first + k as u64) * UNITS + (frac.clamp(0.0, 1.0) * UNITS as f32) as u64;
            prog.done.store(units, Ordering::Relaxed);
            *lock(&prog.status) = status;
            !prog.cancel.load(Ordering::Relaxed)
        };
        let err: Option<String> = (|| {
            let rec = load(&mut |f, msg| {
                let units = (f.clamp(0.0, 1.0) * (first * UNITS) as f32) as u64;
                prog.done.store(units, Ordering::Relaxed);
                *lock(&prog.status) = msg;
                !prog.cancel.load(Ordering::Relaxed)
            })?;
            for (k, w) in work.iter().enumerate() {
                let who = if n_work == 1 { String::new() } else { format!("{}: ", w.name) };
                let audio = decode_source(&*w.src, w.dur, &mut |f| set(k, f * DECODE_SHARE, format!("{who}reading the audio {:.0}%", f * 100.0)));
                let samples = match audio {
                    Ok(Some(a)) => a,
                    Ok(None) => {
                        found.skipped.push(w.item.0);
                        continue;
                    }
                    Err(e) if e == STOPPED => return Err(STOPPED.into()),
                    Err(e) => {
                        log::warn!("could not read the audio of item {} to transcribe it: {e}", w.item.0);
                        found.read_errors.push(format!("{}: {e}", w.name));
                        found.skipped.push(w.item.0);
                        continue;
                    }
                };
                let mut cb = |f: f32, msg: &str| set(k, DECODE_SHARE + f * (1.0 - DECODE_SHARE), format!("{who}{msg}"));
                let mut tr = match rec.transcribe(&samples, &opts, &mut cb) {
                    Ok(t) => t,
                    Err(SpeechError::Cancelled) => return Err(STOPPED.into()),
                    Err(e) => return Err(format!("{}: {e}", w.name)),
                };
                tr.normalize();
                found.made.push(Made { item: w.item, transcript: tr, from_file: w.from_file, key: w.key.clone() });
            }
            Ok::<(), String>(())
        })()
        .err();
        let secs = t0.elapsed().as_secs_f64();
        let words: usize = found.made.iter().map(|m| m.transcript.words.len()).sum();
        *lock(&prog.status) = match &err {
            Some(e) if e == STOPPED => "Stopped: nothing was changed".into(),
            Some(e) => e.clone(),
            None => format!("Transcribed {words} words ({secs:.0}s)"),
        };
        let r = match err {
            Some(e) => {
                *lock(&prog.error) = Some(e.clone());
                Err(e)
            }
            None => {
                *lock(&out) = Some(found);
                Ok(filmcraft_export::Report { path: String::new(), seconds: secs, ..Default::default() })
            }
        };
        *lock(&res) = Some(r);
        prog.finished.store(true, Ordering::Relaxed);
    };
    let run = crate::export_tools::guard_job(job.progress.clone(), job.result.clone(), run);
    let cached_ids: Vec<u64> = cached.iter().map(|(i, _)| i.0).collect();
    s.jobs.push(job);
    s.transcript_jobs.push(PendingTranscription { job: id, cached, outcome, epoch: s.document_epoch, diarize });
    std::thread::Builder::new().name("filmcraft-transcribe".into()).spawn(run).map_err(|e| EngineError::Other(e.to_string()))?;
    Ok(json!({"job": id, "background": true, "items": n_work, "cached": cached_ids}))
}

/// Largest Zoom transcript read (a day of talk is a few MB).
const MAX_ZOOM_VTT_BYTES: u64 = 64 * 1024 * 1024;

/// The Zoom transcript beside `item`'s file, if there is one: Zoom saves a recording as
/// `GMT…_Recording_1280x720.mp4` / `GMT…_Recording.m4a` / `GMT…_Recording_separate1.m4a` and its
/// audio transcript as `GMT…_Recording.transcript.vtt`.
fn zoom_transcript(s: &Session, item: ItemId) -> Option<String> {
    let ItemKind::Media(m) = &s.project.item(item)?.kind else { return None };
    let filmcraft_project::MediaRef::File { path } = &m.media else { return None };
    let file = s.media.follow(path).ok()?;
    let p = std::path::Path::new(&file);
    let stem = p.file_stem()?.to_str()?;
    // drop Zoom's `_<width>x<height>` / `_separate<n>` suffix
    let base = match stem.rsplit_once('_') {
        Some((head, tail))
            if tail.strip_prefix("separate").is_some_and(|n| n.chars().all(|c| c.is_ascii_digit()))
                || tail.split_once('x').is_some_and(|(w, h)| !w.is_empty() && !h.is_empty() && w.chars().chain(h.chars()).all(|c| c.is_ascii_digit())) =>
        {
            head
        }
        _ => stem,
    };
    let vtt = p.with_file_name(format!("{base}.transcript.vtt"));
    let bytes = s.services.read_file_bounded(&vtt.to_string_lossy(), MAX_ZOOM_VTT_BYTES).ok()?;
    String::from_utf8(bytes).ok()
}

/// Speakers from a Zoom transcript beside the file, for the transcripts that have one: Zoom's
/// names and turns replace the voice-based labels (see `filmcraft_speech::zoom`).
fn zoom_names(s: &Session, done: &mut [(ItemId, Transcript)]) {
    for (item, t) in done.iter_mut() {
        let Some(vtt) = zoom_transcript(s, *item) else { continue };
        if filmcraft_speech::zoom::label(t, &vtt).is_some() && !t.source.contains("Zoom") {
            t.source = format!("{} + Zoom speaker names", t.source);
        }
    }
}

fn report_item(i: ItemId, t: &Transcript) -> Value {
    json!({"item": i.0, "words": t.words.len(), "speakers": t.speakers.len(), "language": t.language, "source": t.source})
}

/// Attach transcripts to their items in one undo step ("Transcribe").
fn apply(s: &mut Session, done: Vec<(ItemId, Transcript)>) -> Result<()> {
    s.edit("Transcribe", move |pr, _| {
        for (i, t) in done {
            pr.transcripts.insert(i, Arc::new(t));
        }
        Ok(())
    })
}

/// Apply finished background transcriptions (one undo step each) and drop finished or stopped
/// ones. Called once per UI frame from [`Session::poll_persistence`].
pub fn poll(s: &mut Session) {
    use std::sync::atomic::Ordering;
    let mut i = 0;
    while i < s.transcript_jobs.len() {
        let job = s.jobs.iter().find(|j| j.id == s.transcript_jobs[i].job);
        let finished = job.is_none_or(|j| j.progress.finished.load(Ordering::Relaxed));
        let cancelled = job.is_some_and(|j| j.progress.cancel.load(Ordering::Relaxed));
        let failed = job.and_then(|j| lock(&j.result).as_ref().and_then(|r| r.as_ref().err().cloned()));
        if !finished {
            i += 1;
            continue;
        }
        let pj = s.transcript_jobs.remove(i);
        if cancelled {
            continue;
        }
        if let Some(e) = failed {
            s.error_toast("transcript.generate", format!("Transcription failed: {e}"));
            continue;
        }
        let Some(outcome) = lock(&pj.outcome).take() else { continue };
        if pj.epoch != s.document_epoch {
            s.error_toast("transcript.generate", "Transcription: the project was replaced; nothing was changed");
            continue;
        }
        let cache = transcript_cache(s);
        let mut done = pj.cached;
        for m in outcome.made {
            // cached only if the audio came from the file itself and the file is still the one
            // the key describes
            if let (Some(dir), Some(key)) = (&cache, &m.key)
                && m.from_file
                && current_identity(s, m.item) == Some(key.identity)
                && let Err(e) = crate::transcript_cache::store(dir, key, &m.transcript)
            {
                log::warn!("could not cache the transcript of item {}: {e}", m.item.0);
            }
            done.push((m.item, m.transcript));
        }
        if pj.diarize {
            zoom_names(s, &mut done);
        }
        // an item deleted while the job ran gets no transcript
        done.retain(|(item, _)| s.project.item(*item).is_some());
        if done.is_empty() {
            let msg = match outcome.read_errors.first() {
                Some(e) => format!("Transcription: could not read the audio: {e}"),
                None => "Transcription: none of the clips has audio to transcribe".into(),
            };
            s.error_toast("transcript.generate", msg);
            continue;
        }
        let words: usize = done.iter().map(|(_, t)| t.words.len()).sum();
        let n = done.len();
        match apply(s, done) {
            Ok(()) => {
                s.toast(format!("Transcribed {words} words{}", if n == 1 { String::new() } else { format!(" in {n} clips") }));
                for e in &outcome.read_errors {
                    s.error_toast("transcript.generate", format!("Transcription skipped {e}"));
                }
            }
            Err(e) => s.error_toast("transcript.generate", format!("Transcription: {e}")),
        }
    }
}

/// Enabled audio placements, including media inside nested sequences, without recursive walks.
fn audio_placements(project: &Project) -> impl Iterator<Item = (ItemId, ClipId, ItemId)> + '_ {
    project.sequences().filter_map(|item| item.as_sequence().map(|q| (item.id, q))).flat_map(|(sequence, q)| {
        q.audio_tracks.iter().flat_map(|track| &track.items).filter(|clip| clip.enabled).map(move |clip| (sequence, clip.id, clip.item))
    })
}

/// Transcribe newly placed audio once per underlying media item. This runs after the outermost
/// editing command so every placement route shares the same scope, including paste and expansion.
pub(crate) fn auto_transcribe_sequence_clips(s: &mut Session, before: &Project) -> Result<()> {
    let old: HashSet<_> = audio_placements(before).collect();
    let items: BTreeSet<_> = audio_placements(&s.project)
        .filter(|placement| !old.contains(placement))
        .filter_map(|(_, _, item)| s.project.resolve_media(item))
        .filter(|(root, media, _)| media.info.has_audio() && !s.project.transcripts.contains_key(root))
        .map(|(root, _, _)| root.0)
        .collect();
    if items.is_empty() {
        return Ok(());
    }
    // Fold the transcript into the placement's undo step. Preserve the whole history, including
    // its bounded oldest entry and merge key; generate's own edit must not consume another slot.
    let history = s.history.clone();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| generate(s, &json!({"items": items}))))
        .unwrap_or_else(|_| Err(EngineError::Other("internal error during automatic transcription (see the crash log); the clips were placed".into())));
    s.history = history;
    result.map(|_| ())
}

/// Largest transcript file `transcript.set` reads (a day of speech is a few tens of MB).
const MAX_TRANSCRIPT_FILE_BYTES: u64 = 256 * 1024 * 1024;

/// The transcript in the JSON file at `path`: a transcript object, or `{"transcript": {...}}` (the
/// parameters of `transcript.set`, as a script would hold them). An agent hands over a long
/// transcript this way, since a whole recording's words are too large for one command message.
fn transcript_file(s: &Session, path: &str) -> Result<Value> {
    let bytes = s.services.read_file_bounded(path, MAX_TRANSCRIPT_FILE_BYTES).map_err(|e| bad("transcript.set", format!("{path}: {e}")))?;
    let mut v: Value = serde_json::from_slice(&bytes).map_err(|e| bad("transcript.set", format!("{path}: {e}")))?;
    Ok(match v.get_mut("transcript") {
        Some(t) if t.is_object() => t.take(),
        _ => v,
    })
}

fn set(s: &mut Session, p: &Value) -> Result<Value> {
    let item = u64_p(p, "item").map(ItemId).ok_or_else(|| bad("transcript.set", "`item` is required"))?;
    let item = media_item(s, item).ok_or_else(|| bad("transcript.set", "no such media item"))?;
    let v = match (p.get("transcript"), str_p(p, "path")) {
        (Some(v), None) => v.clone(),
        (None, Some(path)) => transcript_file(s, path)?,
        (Some(_), Some(_)) => return Err(bad("transcript.set", "pass `transcript` or `path`, not both")),
        (None, None) => return Err(bad("transcript.set", "`transcript` (or `path` of a transcript file) is required")),
    };
    let mut t: Transcript = serde_json::from_value(v).map_err(|e| bad("transcript.set", e.to_string()))?;
    if t.source.is_empty() {
        t.source = "imported".into();
    }
    t.normalize();
    t.check().map_err(|e| bad("transcript.set", e))?;
    let n = t.words.len();
    s.edit("Set Transcript", move |pr, _| {
        pr.transcripts.insert(item, Arc::new(t));
        Ok(())
    })?;
    Ok(json!({"item": item.0, "words": n}))
}

fn delete(s: &mut Session, p: &Value) -> Result<Value> {
    let items: Vec<ItemId> = match ids_p(p, "items").or_else(|| u64_p(p, "item").map(|i| vec![ItemId(i)])) {
        Some(v) => v.into_iter().filter_map(|i| media_item(s, i)).collect(),
        None => s.project.transcripts.keys().copied().collect(),
    };
    let n = items.iter().filter(|i| s.project.transcripts.contains_key(i)).count();
    if n == 0 {
        return Err(EngineError::Other("no transcript to delete".into()));
    }
    s.edit("Delete Transcript", move |pr, _| {
        for i in items {
            pr.transcripts.remove(&i);
        }
        Ok(())
    })?;
    Ok(json!({"deleted": n}))
}

fn word_json(i: usize, w: &SeqWord) -> Value {
    json!({"i": i, "text": w.text, "start": w.start.0, "end": w.end.0, "speaker": w.speaker, "clip": w.clip.0, "item": w.item.0, "confidence": w.confidence})
}

fn inspect(s: &mut Session, p: &Value) -> Result<Value> {
    let words = sequence_words(s);
    let gap = Tick::from_seconds_f64(f64_p(p, "paragraphGapSeconds").unwrap_or(1.5));
    let paras: Vec<Value> = tx::paragraphs(&words, gap)
        .into_iter()
        .map(|r| {
            let text = words[r.clone()].iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" ");
            json!({"from": r.start, "to": r.end - 1, "speaker": words[r.start].speaker, "start": words[r.start].start.0, "end": words[r.end - 1].end.0, "text": text})
        })
        .collect();
    let speakers: Vec<String> = {
        let mut v: Vec<String> = Vec::new();
        for w in &words {
            if let Some(n) = &w.speaker
                && !v.contains(n)
            {
                v.push(n.clone());
            }
        }
        v
    };
    let current = tx::word_at(&words, s.playhead());
    Ok(json!({
        "words": words.iter().enumerate().map(|(i, w)| word_json(i, w)).collect::<Vec<_>>(),
        "paragraphs": paras,
        "speakers": speakers,
        "current": current,
        "items": s.project.transcripts.iter().map(|(i, t)| json!({"item": i.0, "words": t.words.len(), "language": t.language, "source": t.source, "speakers": t.speakers.iter().map(|k| &k.name).collect::<Vec<_>>()})).collect::<Vec<_>>(),
    }))
}

fn search(s: &mut Session, p: &Value) -> Result<Value> {
    let q = str_p(p, "query").ok_or_else(|| bad("transcript.search", "`query` is required"))?;
    let words = sequence_words(s);
    let hits: Vec<Value> = tx::search(&words, q)
        .into_iter()
        .map(|r| json!({"from": r.start, "to": r.end - 1, "start": words[r.start].start.0, "end": words[r.end - 1].end.0}))
        .collect();
    Ok(json!({"matches": hits}))
}

/// Timeline range of the words `from..=to` (frame-snapped outward).
fn range_p(s: &Session, p: &Value, cmd: &str) -> Result<TimeRange> {
    let words = sequence_words(s);
    let from = u64_p(p, "from").ok_or_else(|| bad(cmd, "`from` (word index) is required"))? as usize;
    let to = u64_p(p, "to").map(|n| n as usize).unwrap_or(from);
    tx::word_range(&words, from, to, s.sequence_rate()).ok_or_else(|| bad(cmd, format!("word index out of range (the transcript has {} words)", words.len())))
}

fn range_json(r: TimeRange) -> Value {
    json!({"start": r.start.0, "end": r.end().0})
}

fn select(s: &mut Session, p: &Value) -> Result<Value> {
    let r = range_p(s, p, "transcript.select")?;
    let fd = s.sequence_rate().frame_duration();
    s.edit_sequence("Mark Transcript Selection", |q, _, _| {
        q.mark_in = Some(r.start);
        q.mark_out = Some(r.end() - fd);
        Ok(())
    })?;
    s.set_playhead(r.start);
    Ok(range_json(r))
}

fn extract_or_lift(s: &mut Session, p: &Value, extract: bool) -> Result<Value> {
    let cmd = if extract { "transcript.extract" } else { "transcript.lift" };
    let r = range_p(s, p, cmd)?;
    let tg = s.targeting().targeted;
    s.edit_sequence(if extract { "Extract Text" } else { "Lift Text" }, |q, ctx, _| {
        if extract {
            edit::extract(q, &tg, r, ctx);
        } else {
            edit::lift(q, &tg, r, ctx);
        }
        q.mark_in = None;
        q.mark_out = None;
        Ok(())
    })?;
    s.set_playhead(r.start);
    Ok(range_json(r))
}

fn rename_speaker(s: &mut Session, p: &Value) -> Result<Value> {
    let name = str_p(p, "name").map(str::trim).filter(|n| !n.is_empty()).ok_or_else(|| bad("transcript.renameSpeaker", "`name` is required"))?.to_string();
    let item = u64_p(p, "item").map(ItemId).and_then(|i| media_item(s, i));
    // `speaker`: the current name (every transcript), or an index (needs `item`)
    let (old_name, index) = match p.get("speaker") {
        Some(Value::String(n)) => (Some(n.clone()), None),
        Some(v) if v.is_u64() => (None, v.as_u64().map(|n| n as usize)),
        _ => return Err(bad("transcript.renameSpeaker", "`speaker` (name, or index with `item`) is required")),
    };
    if index.is_some() && item.is_none() {
        return Err(bad("transcript.renameSpeaker", "a speaker index needs `item`"));
    }
    let mut n = 0;
    let mut next = s.project.transcripts.clone();
    for (i, t) in next.iter_mut() {
        if item.is_some_and(|x| x != *i) {
            continue;
        }
        let tt = Arc::make_mut(t);
        for (k, sp) in tt.speakers.iter_mut().enumerate() {
            if old_name.as_ref().is_some_and(|o| *o == sp.name) || index == Some(k) {
                sp.name = name.clone();
                n += 1;
            }
        }
    }
    if n == 0 {
        return Err(EngineError::Other("no such speaker".into()));
    }
    s.edit("Rename Speaker", move |pr, _| {
        pr.transcripts = next;
        Ok(())
    })?;
    Ok(json!({"renamed": n}))
}

fn remove_ranges(s: &mut Session, label: &str, ranges: Vec<TimeRange>) -> Result<Value> {
    let n = ranges.len();
    if n == 0 {
        return Ok(json!({"removed": 0, "ticks": 0}));
    }
    let total = s.edit_sequence(label, |q, ctx, _| Ok(tx::ripple_delete_ranges(q, ranges, ctx)))?;
    Ok(json!({"removed": n, "ticks": total.0, "seconds": total.0 as f64 / TICKS_PER_SECOND as f64}))
}

fn remove_pauses(s: &mut Session, p: &Value) -> Result<Value> {
    let words = sequence_words(s);
    let min = Tick::from_seconds_f64(f64_p(p, "minSeconds").unwrap_or(1.0));
    let keep = Tick::from_seconds_f64(f64_p(p, "keepSeconds").unwrap_or(0.15));
    let ranges = tx::find_pauses(&words, min, keep, s.sequence_rate());
    remove_ranges(s, "Remove Pauses", ranges)
}

fn remove_fillers(s: &mut Session, p: &Value) -> Result<Value> {
    let words = sequence_words(s);
    let fillers: Vec<String> = match p.get("fillers").and_then(Value::as_array) {
        Some(a) => a.iter().filter_map(Value::as_str).map(str::to_string).collect(),
        None => tx::DEFAULT_FILLERS.iter().map(|f| f.to_string()).collect(),
    };
    let hits = tx::find_fillers(&words, &fillers);
    let ranges = tx::filler_ranges(&words, &hits, s.sequence_rate());
    remove_ranges(s, "Remove Filler Words", ranges)
}

fn create_captions(s: &mut Session, p: &Value) -> Result<Value> {
    let words = sequence_words(s);
    let d = CaptionRules::default();
    let rules = CaptionRules {
        max_chars: u64_p(p, "maxChars").map(|n| n as usize).unwrap_or(d.max_chars),
        lines: u64_p(p, "lines").map(|n| n as usize).unwrap_or(d.lines),
        min_duration: f64_p(p, "minSeconds").map(Tick::from_seconds_f64).unwrap_or(d.min_duration),
        max_duration: f64_p(p, "maxSeconds").map(Tick::from_seconds_f64).unwrap_or(d.max_duration),
        gap_frames: p.get("gapFrames").and_then(Value::as_i64).unwrap_or(d.gap_frames),
        break_pause: d.break_pause,
    };
    let blocks = tx::caption_blocks(&words, &rules, s.sequence_rate());
    let format = str_p(p, "format").and_then(CaptionFormat::from_name).unwrap_or_default();
    let name = str_p(p, "name").unwrap_or("Transcript").to_string();
    let n = blocks.len();
    let tid = s.edit_sequence("Create Captions", |q, ctx, st| {
        let tid = TrackId(ctx.alloc());
        let mut t = CaptionTrack::new(tid, name, format);
        t.captions = tx::blocks_to_captions(&blocks, ctx);
        q.caption_tracks.insert(0, t);
        st.caption_selection.clear();
        Ok(tid)
    })?;
    Ok(json!({"track": tid.0, "captions": n}))
}

fn models(_: &mut Session, _: &Value) -> Result<Value> {
    let dir = models_dir();
    Ok(json!({
        "available": filmcraft_speech::available(),
        "default": filmcraft_speech::models::DEFAULT_MODEL,
        "dir": dir.as_ref().map(|d| d.to_string_lossy().to_string()),
        "models": filmcraft_speech::models::catalogue().iter().map(|m| json!({
            "id": m.id, "name": m.name, "multilingual": m.multilingual, "description": m.description,
            "license": m.license, "source": m.source, "size": m.size(),
            "installed": dir.as_ref().is_some_and(|d| filmcraft_speech::models::installed(d, m)),
            "followsUpstream": m.follow.is_some(),
            "revision": dir.as_ref().and_then(|d| filmcraft_speech::models::installed_commit(d, m)),
        })).collect::<Vec<_>>(),
    }))
}

/// Download a catalogue model into `<data dir>/models` (feature `speech-download`). Hosts show
/// the size, source and licence (`transcript.models`) and ask before running this.
fn download_model(_: &mut Session, p: &Value) -> Result<Value> {
    let id = str_p(p, "model").unwrap_or(filmcraft_speech::models::DEFAULT_MODEL);
    let m = filmcraft_speech::models::find(id).ok_or_else(|| speech_err(SpeechError::UnknownModel(id.into())))?;
    let dir = models_dir().ok_or_else(|| EngineError::Other("no data directory for speech models".into()))?;
    #[cfg(feature = "speech-download")]
    {
        // For a model that follows upstream this installs its newest commit; the next
        // transcription loads it and keeps it, or goes back to the earlier files.
        filmcraft_speech::models::update(&dir, m, &mut |_, _, _| true).map_err(speech_err)?;
        Ok(json!({
            "model": m.id,
            "dir": filmcraft_speech::models::model_dir(&dir, m).to_string_lossy(),
            "revision": filmcraft_speech::models::installed_commit(&dir, m),
        }))
    }
    #[cfg(not(feature = "speech-download"))]
    {
        let _ = (m, dir);
        Err(EngineError::Other("model downloads are not available in this build (built without the `speech-download` feature)".into()))
    }
}

pub fn commands() -> Vec<CommandSpec> {
    vec![
        spec(
            "transcript.generate",
            "Transcribe…",
            &["Sequence", "Transcript"],
            r#"{"items":[id]?,"model":"whisper-base"?,"language":"en|auto"?,"diarize":bool?,"maxSpeakers":n?,"background":bool?}"#,
            can_transcribe,
            generate,
            true,
        ),
        spec(
            "transcript.set",
            "Import Transcript",
            &[],
            r#"{"item":id,"transcript":{"language":str,"speakers":[{"name":str}],"words":[{"text":str,"start":tick,"end":tick,"speaker":n?}]}?,"path":"transcript.json"?}"#,
            always,
            set,
            true,
        ),
        spec("transcript.delete", "Delete Transcript", &["Sequence", "Transcript"], r#"{"items":[id]?}"#, has_transcripts, delete, true),
        spec("transcript.inspect", "Inspect Transcript", &[], r#"{"paragraphGapSeconds":f?}"#, always, inspect, false),
        spec("transcript.search", "Search Transcript", &[], r#"{"query":str}"#, always, search, false),
        spec("transcript.models", "List Speech Models", &[], "{}", always, models, false),
        spec("transcript.downloadModel", "Download Speech Model", &[], r#"{"model":"whisper-base"?}"#, can_download, download_model, true),
        spec("transcript.select", "Mark Selected Text", &[], r#"{"from":word,"to":word?}"#, has_transcript, select, true),
        spec("transcript.extract", "Extract Selected Text", &[], r#"{"from":word,"to":word?}"#, has_transcript, |s, p| extract_or_lift(s, p, true), true),
        spec("transcript.lift", "Lift Selected Text", &[], r#"{"from":word,"to":word?}"#, has_transcript, |s, p| extract_or_lift(s, p, false), true),
        spec(
            "transcript.renameSpeaker",
            "Rename Speaker…",
            &[],
            r#"{"speaker":"Speaker 1"|index,"name":str,"item":id?}"#,
            has_transcripts,
            rename_speaker,
            true,
        ),
        spec(
            "transcript.removePauses",
            "Remove Pauses",
            &["Sequence", "Transcript"],
            r#"{"minSeconds":f?,"keepSeconds":f?}"#,
            has_transcript,
            remove_pauses,
            true,
        ),
        spec("transcript.removeFillers", "Remove Filler Words", &["Sequence", "Transcript"], r#"{"fillers":[str]?}"#, has_transcript, remove_fillers, true),
        spec(
            "transcript.createCaptions",
            "Create Captions from Transcript…",
            &["Sequence", "Transcript"],
            r#"{"maxChars":n?,"lines":1|2?,"minSeconds":f?,"maxSeconds":f?,"gapFrames":n?,"format":str?,"name":str?}"#,
            has_transcript,
            create_captions,
            true,
        ),
    ]
}
