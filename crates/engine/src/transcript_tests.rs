use std::sync::Arc;

use serde_json::json;

use crate::Session;
use filmcraft_project::{ItemId, Transcript, Word};
use filmcraft_speech::FixedTranscriber;
use filmcraft_time::Tick;

/// The demo project with a fake transcriber whose transcript fits the first A1 clip's media:
/// "Hello um world." (Speaker 1), a 1.2 s pause, "Second speaker here." (Speaker 2).
fn session() -> (Session, ItemId, Tick) {
    let mut s = Session::default();
    s.execute("file.openDemoProject", json!({})).unwrap();
    let q = s.active_sequence().unwrap();
    let a = &q.audio_tracks[0].items[0];
    let (item, sin) = (a.item, a.source_in);
    let sec = |x: f64| sin + Tick::from_seconds_f64(x);
    let mut t = Transcript { language: "en".into(), ..Default::default() };
    for (text, a, b, sp) in
        [("Hello", 0.2, 0.5, 0), ("um", 0.6, 0.9, 0), ("world.", 1.0, 1.4, 0), ("Second", 2.6, 3.0, 1), ("speaker", 3.0, 3.5, 1), ("here.", 3.5, 4.0, 1)]
    {
        let mut w = Word::new(text, sec(a), sec(b));
        w.speaker = Some(sp);
        t.words.push(w);
    }
    t.normalize();
    s.transcriber = Some(Arc::new(FixedTranscriber { transcript: t, id: "fixed".into() }));
    let start = a_start(&s);
    (s, item, start)
}

fn a_start(s: &Session) -> Tick {
    s.active_sequence().unwrap().audio_tracks[0].items[0].start
}

fn words(s: &mut Session) -> Vec<String> {
    let r = s.execute("transcript.inspect", json!({})).unwrap();
    r["words"].as_array().unwrap().iter().map(|w| w["text"].as_str().unwrap().to_string()).collect()
}

#[test]
fn generate_inspect_search_and_rename() {
    let (mut s, item, start) = session();
    assert!(s.execute("transcript.select", json!({"from": 0})).is_err(), "disabled before transcribing");
    let r = s.execute("transcript.generate", json!({"items": [item.0]})).unwrap();
    assert_eq!(r["items"][0]["words"], 6, "{r}");
    assert_eq!(r["items"][0]["source"], "fixed");
    assert_eq!(s.project.transcripts[&item].words.len(), 6);

    let r = s.execute("transcript.inspect", json!({})).unwrap();
    assert_eq!(words(&mut s), ["Hello", "um", "world.", "Second", "speaker", "here."]);
    assert_eq!(r["words"][0]["start"].as_i64().unwrap(), (start + Tick::from_seconds_f64(0.2)).0, "mapped to sequence time");
    assert_eq!(r["paragraphs"].as_array().unwrap().len(), 2, "speaker change splits paragraphs: {}", r["paragraphs"]);
    assert_eq!(r["speakers"], json!(["Speaker 1", "Speaker 2"]));

    let r = s.execute("transcript.search", json!({"query": "second spea"})).unwrap();
    assert_eq!(r["matches"], json!([{"from": 3, "to": 4, "start": r["matches"][0]["start"], "end": r["matches"][0]["end"]}]));

    s.execute("transcript.renameSpeaker", json!({"speaker": "Speaker 2", "name": "Ann"})).unwrap();
    let r = s.execute("transcript.inspect", json!({})).unwrap();
    assert_eq!(r["words"][3]["speaker"], "Ann");
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(s.project.transcripts[&item].speakers[1].name, "Speaker 2");
    s.execute("transcript.renameSpeaker", json!({"speaker": 0, "item": item.0, "name": "Bo"})).unwrap();
    assert_eq!(s.project.transcripts[&item].speakers[0].name, "Bo");
    assert!(s.execute("transcript.renameSpeaker", json!({"speaker": "Nobody", "name": "X"})).is_err());

    // transcribing is one undo step
    s.execute("edit.undo", json!({})).unwrap();
    s.execute("edit.undo", json!({})).unwrap();
    assert!(s.project.transcripts.is_empty());
}

#[test]
fn select_extract_and_lift_by_words() {
    let (mut s, item, _) = session();
    s.execute("transcript.generate", json!({"items": [item.0]})).unwrap();
    let rate = s.sequence_rate();
    let before = s.active_sequence().unwrap().duration();

    let r = s.execute("transcript.select", json!({"from": 3, "to": 5})).unwrap();
    let (a, b) = (Tick(r["start"].as_i64().unwrap()), Tick(r["end"].as_i64().unwrap()));
    let q = s.active_sequence().unwrap();
    assert_eq!(q.mark_in, Some(a));
    assert_eq!(q.mark_out, Some(b - rate.frame_duration()), "Out is the last frame inside");
    assert_eq!(rate.snap(a), a, "frame aligned");
    assert_eq!(s.playhead(), a);

    // Extract "um": the sequence gets shorter by the word's frames and the word is gone
    let r = s.execute("transcript.extract", json!({"from": 1})).unwrap();
    let cut = Tick(r["end"].as_i64().unwrap()) - Tick(r["start"].as_i64().unwrap());
    assert!(cut > Tick::ZERO);
    assert_eq!(s.active_sequence().unwrap().duration(), before - cut);
    assert!(!words(&mut s).contains(&"um".to_string()), "{:?}", words(&mut s));
    s.active_sequence().unwrap().check().unwrap();
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(s.active_sequence().unwrap().duration(), before);

    // Lift leaves a gap: same duration, word gone
    s.execute("transcript.lift", json!({"from": 1, "to": 1})).unwrap();
    assert_eq!(s.active_sequence().unwrap().duration(), before);
    assert_eq!(words(&mut s), ["Hello", "world.", "Second", "speaker", "here."]);
    assert!(s.execute("transcript.extract", json!({"from": 99})).is_err());
}

#[test]
fn remove_fillers_pauses_and_create_captions() {
    let (mut s, item, _) = session();
    s.execute("transcript.generate", json!({"items": [item.0]})).unwrap();
    let before = s.active_sequence().unwrap().duration();
    let r = s.execute("transcript.removeFillers", json!({})).unwrap();
    assert_eq!(r["removed"], 1, "{r}");
    assert!(!words(&mut s).contains(&"um".to_string()));
    let r = s.execute("transcript.removePauses", json!({"minSeconds": 1.0, "keepSeconds": 0.1})).unwrap();
    assert_eq!(r["removed"], 1, "{r}");
    let after = s.active_sequence().unwrap().duration();
    assert!(after < before - Tick::from_seconds_f64(1.0), "the pause and the filler are gone");
    assert_eq!(words(&mut s).len(), 5);
    s.active_sequence().unwrap().check().unwrap();

    let r = s.execute("transcript.createCaptions", json!({"maxChars": 32})).unwrap();
    assert_eq!(r["captions"], 2, "one caption per speaker: {r}");
    let q = s.active_sequence().unwrap();
    let tr = &q.caption_tracks[0];
    assert_eq!(tr.captions[0].text, "Hello world.");
    assert_eq!(tr.captions[1].speaker.as_deref(), Some("Speaker 2"));
    q.check().unwrap();
}

#[test]
fn set_delete_and_models() {
    let (mut s, item, _) = session();
    let t = json!({"language": "en", "words": [
        {"text": "b", "start": 2000, "end": 3000, "speaker": 1},
        {"text": "a", "start": 0, "end": 1000},
    ]});
    let r = s.execute("transcript.set", json!({"item": item.0, "transcript": t})).unwrap();
    assert_eq!(r["words"], 2);
    let tr = &s.project.transcripts[&item];
    assert_eq!(tr.words[0].text, "a", "normalized: sorted");
    assert_eq!(tr.speakers.len(), 2, "missing speaker labels added");
    assert_eq!(tr.source, "imported");
    assert!(s.execute("transcript.set", json!({"item": 999_999, "transcript": {}})).is_err());
    assert!(s.execute("transcript.set", json!({"item": item.0, "transcript": {"words": 3}})).is_err());

    // survives save/load
    let bytes = filmcraft_format::encode(&s.project, true);
    let back = filmcraft_format::decode(&bytes).unwrap();
    assert_eq!(back.project.transcripts[&item].words.len(), 2);

    s.execute("transcript.delete", json!({"items": [item.0]})).unwrap();
    assert!(s.project.transcripts.is_empty());
    assert!(s.execute("transcript.delete", json!({})).is_err());

    let m = s.execute("transcript.models", json!({})).unwrap();
    assert_eq!(m["available"], filmcraft_speech::available());
    assert!(m["models"].as_array().unwrap().iter().any(|x| x["id"] == "whisper-base"));
}

#[test]
fn generate_without_a_transcriber() {
    let (mut s, item, _) = session();
    s.transcriber = None;
    let e = s.execute("transcript.generate", json!({"items": [item.0], "model": "nope"})).unwrap_err().to_string();
    // a build without speech-to-text says that first: the command is disabled (#97)
    let why = if filmcraft_speech::available() { "unknown speech model" } else { "not available in this build" };
    assert!(e.contains(why), "{e}");
    if !filmcraft_speech::available() {
        assert!(!s.is_enabled("sequence.transcribe"), "Transcribe Sequence follows transcript.generate");
        let e = s.execute("transcript.generate", json!({"items": [item.0]})).unwrap_err().to_string();
        assert!(e.contains("whisper") && e.contains("not available"), "{e}");
        #[cfg(not(feature = "speech-download"))]
        assert!(s.execute("transcript.downloadModel", json!({})).unwrap_err().to_string().contains("not available"));
    }
    // defaults to the media of the open sequence's audio clips
    s.transcriber = Some(Arc::new(FixedTranscriber { transcript: Transcript::default(), id: "empty".into() }));
    assert!(s.is_enabled("sequence.transcribe"), "an installed recogniser enables Transcribe Sequence");
    let r = s.execute("transcript.generate", json!({})).unwrap();
    assert!(r["items"].as_array().unwrap().len() >= 2, "{r}");
}

/// Transcribing a long stereo recording works: the audio is read in chunks, so a stereo source
/// longer than the audio buffer limit allows in one read (about 23 minutes at 48 kHz) is no longer
/// reported as "none of the clips has audio to transcribe", and all of it reaches the recogniser.
#[test]
fn transcribe_a_long_stereo_recording() {
    let Some(ffmpeg) = filmcraft_testkit::ffmpeg_or_skip("long stereo transcription") else { return };
    let dir = filmcraft_testkit::fixtures_dir("transcript");
    // 25 minutes of stereo pink noise at 48 kHz (AAC, small)
    let long = filmcraft_testkit::fixtures::generate(&dir.join("long_stereo.m4a"), |tmp| {
        let t = tmp.to_string_lossy();
        std::process::Command::new(&ffmpeg)
            .args(["-v", "error", "-y", "-f", "lavfi", "-i", "anoisesrc=d=1500:c=pink:r=48000:a=0.35:s=11,aformat=channel_layouts=stereo"])
            .args(["-c:a", "aac", "-b:a", "32k", "-f", "mp4", &t])
            .status()
            .is_ok_and(|s| s.success())
    });
    // ffmpeg is there (the skip above): a fixture that cannot be generated is a failure, not a pass
    let Some(long) = long else { panic!("ffmpeg could not generate the long stereo fixture") };
    let mut s = Session::default();
    let r = s.execute("file.import", json!({"paths": [long.to_string_lossy()]})).unwrap();
    let item = ItemId(r["items"][0].as_u64().unwrap());
    // a word near the start and one near the end: FixedTranscriber keeps only words inside the
    // audio it was given, so the last word proves the whole recording was decoded
    let sec = Tick::from_seconds_f64;
    let mut t = Transcript { language: "en".into(), ..Default::default() };
    t.words.push(Word::new("first", sec(1.0), sec(1.5)));
    t.words.push(Word::new("last", sec(1495.0), sec(1495.5)));
    t.normalize();
    s.transcriber = Some(Arc::new(FixedTranscriber { transcript: t, id: "fixed".into() }));
    let r = s.execute("transcript.generate", json!({"items": [item.0]})).unwrap();
    assert_eq!(r["items"][0]["words"], 2, "{r}");
    let words: Vec<_> = s.project.transcripts[&item].words.iter().map(|w| w.text.clone()).collect();
    assert_eq!(words, ["first", "last"]);
}

/// Run [`crate::transcript::poll`] until the background job `job` has finished and been applied.
fn wait_for(s: &mut Session, job: u64) {
    let t0 = std::time::Instant::now();
    loop {
        let finished = s.jobs.iter().find(|j| j.id == job).is_none_or(|j| j.progress.finished.load(std::sync::atomic::Ordering::Relaxed));
        if finished {
            crate::transcript::poll(s);
            return;
        }
        assert!(t0.elapsed() < std::time::Duration::from_secs(30), "the background transcription did not finish");
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

/// `background: true` returns at once with a job; the transcript is applied (one undo step) when
/// the job finishes, and the job reports its progress until then.
#[test]
fn generate_in_the_background_applies_when_finished() {
    let (mut s, item, _) = session();
    let r = s.execute("transcript.generate", json!({"items": [item.0], "background": true})).unwrap();
    assert_eq!(r["background"], true, "{r}");
    let job = r["job"].as_u64().unwrap();
    assert!(s.jobs.iter().any(|j| j.id == job && j.label.starts_with("Transcribing")));
    wait_for(&mut s, job);
    assert!(crate::transcript::running_job(&s).is_none());
    assert!(s.transcript_jobs.is_empty(), "applied and dropped");
    assert_eq!(words(&mut s), ["Hello", "um", "world.", "Second", "speaker", "here."]);
    let j = s.jobs.iter().find(|j| j.id == job).unwrap();
    assert_eq!(j.progress.fraction(), 1.0);
    assert!(lock_status(j).starts_with("Transcribed 6 words"), "{}", lock_status(j));
    // one undo step takes it away again
    s.execute("edit.undo", json!({})).unwrap();
    assert!(!s.project.transcripts.contains_key(&item));
}

fn lock_status(j: &crate::Job) -> String {
    j.progress.status.lock().unwrap().clone()
}

/// A recogniser that runs until it is told to stop (or 20 s pass), for stopping a job mid-way.
struct UntilStopped;

impl filmcraft_speech::Transcriber for UntilStopped {
    fn id(&self) -> String {
        "until-stopped".into()
    }
    fn transcribe(
        &self,
        _: &[f32],
        _: &filmcraft_speech::Options,
        progress: filmcraft_speech::ProgressFn,
    ) -> Result<Transcript, filmcraft_speech::SpeechError> {
        let t0 = std::time::Instant::now();
        while t0.elapsed() < std::time::Duration::from_secs(20) {
            if !progress(0.5, "Transcribing 50%") {
                return Err(filmcraft_speech::SpeechError::Cancelled);
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        Ok(Transcript { language: "en".into(), words: vec![Word::new("late", Tick::ZERO, Tick::from_seconds_f64(0.5))], ..Default::default() })
    }
}

/// Stopping a background transcription (`jobs.cancel`) changes nothing, and a second one can't
/// start while one is running.
#[test]
fn a_stopped_background_transcription_changes_nothing() {
    let (mut s, item, _) = session();
    s.transcriber = Some(Arc::new(UntilStopped));
    let job = s.execute("transcript.generate", json!({"items": [item.0], "background": true})).unwrap()["job"].as_u64().unwrap();
    // wait until the recogniser is running (the progress passes the decoding share)
    let t0 = std::time::Instant::now();
    while s.jobs.iter().find(|j| j.id == job).unwrap().progress.fraction() < 0.5 {
        assert!(t0.elapsed() < std::time::Duration::from_secs(20), "the job never reached the recogniser");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(crate::transcript::running_job(&s).is_some());
    let again = s.execute("transcript.generate", json!({"background": true}));
    assert!(again.unwrap_err().to_string().contains("already running"));
    let revision = s.revision;
    s.execute("jobs.cancel", json!({"job": job})).unwrap();
    wait_for(&mut s, job);
    assert!(!s.project.transcripts.contains_key(&item), "nothing was applied");
    assert_eq!(s.revision, revision, "no undo step");
    assert!(s.transcript_jobs.is_empty());
    assert_eq!(lock_status(s.jobs.iter().find(|j| j.id == job).unwrap()), "Stopped: nothing was changed");
}

/// Transcribe Sequence passes `background` through to `transcript.generate`.
#[test]
fn transcribe_sequence_in_the_background() {
    let (mut s, item, _) = session();
    let r = s.execute("sequence.transcribe", json!({"background": true})).unwrap();
    let job = r["job"].as_u64().unwrap();
    wait_for(&mut s, job);
    assert!(s.project.transcripts.contains_key(&item));
}

/// `transcript.set` reads a transcript file by `path` (a bare transcript or `{"transcript": …}`),
/// refuses both forms at once, and reports a missing file.
#[test]
fn set_reads_a_transcript_file() {
    let (mut s, item, _) = session();
    let dir = tempfile::tempdir().unwrap();
    let sec = |x: f64| Tick::from_seconds_f64(x).0;
    let t = json!({"language": "en", "speakers": [{"name": "Josh"}, {"name": "Brendan"}], "words": [
        {"text": "Hey", "start": sec(0.2), "end": sec(0.5), "speaker": 1},
        {"text": "Josh.", "start": sec(0.5), "end": sec(0.9), "speaker": 1},
        {"text": "Hi.", "start": sec(1.2), "end": sec(1.5), "speaker": 0}]});
    let bare = dir.path().join("bare.json");
    std::fs::write(&bare, t.to_string()).unwrap();
    let r = s.execute("transcript.set", json!({"item": item.0, "path": bare.to_string_lossy()})).unwrap();
    assert_eq!(r["words"], 3);
    let got = &s.project.transcripts[&item];
    assert_eq!(got.speakers.iter().map(|x| x.name.as_str()).collect::<Vec<_>>(), ["Josh", "Brendan"]);
    assert_eq!(got.words[0].speaker, Some(1));
    // the parameters of transcript.set, as a file
    let wrapped = dir.path().join("wrapped.json");
    std::fs::write(&wrapped, json!({"item": item.0, "transcript": t}).to_string()).unwrap();
    assert_eq!(s.execute("transcript.set", json!({"item": item.0, "path": wrapped.to_string_lossy()})).unwrap()["words"], 3);
    let both = s.execute("transcript.set", json!({"item": item.0, "path": bare.to_string_lossy(), "transcript": t}));
    assert!(both.unwrap_err().to_string().contains("not both"));
    let missing = s.execute("transcript.set", json!({"item": item.0, "path": dir.path().join("nope.json").to_string_lossy()}));
    assert!(missing.unwrap_err().to_string().contains("nope.json"));
}

/// A Zoom transcript beside the recording (`GMT…_Recording.transcript.vtt` next to
/// `GMT…_Recording_separate1.wav`) names the speakers, in the background job as in the command;
/// without one the voice-based labels stay.
#[test]
fn zoom_transcript_beside_the_recording_names_the_speakers() {
    let dir = tempfile::tempdir().unwrap();
    let media = dir.path().join("GMT20990101-000000_Recording_separate1.wav");
    std::fs::write(&media, filmcraft_media::wav::write_wav16(&vec![0.1; 16_000 * 6], 1, 16_000)).unwrap();
    let sec = Tick::from_seconds_f64;
    let fixed = || {
        let mut t = Transcript { language: "en".into(), ..Default::default() };
        for (text, a, b) in [("Hey", 0.2, 0.5), ("man.", 0.5, 0.9), ("Hey", 1.6, 1.9), ("Josh.", 1.9, 2.3), ("Good.", 3.6, 4.0)] {
            t.words.push(Word::new(text, sec(a), sec(b)));
        }
        t
    };
    let run = |background: bool| -> Transcript {
        let mut s = Session::default();
        let r = s.execute("file.import", json!({"paths": [media.to_string_lossy()]})).unwrap();
        let item = ItemId(r["items"][0].as_u64().unwrap());
        s.transcriber = Some(Arc::new(FixedTranscriber { transcript: fixed(), id: "fixed".into() }));
        let r = s.execute("transcript.generate", json!({"items": [item.0], "background": background})).unwrap();
        if background {
            wait_for(&mut s, r["job"].as_u64().unwrap());
        }
        (*s.project.transcripts[&item]).clone()
    };
    // no Zoom transcript: the recogniser's own labels (none here)
    assert!(run(false).speakers.iter().all(|sp| !sp.name.contains("Josh")));
    std::fs::write(
        dir.path().join("GMT20990101-000000_Recording.transcript.vtt"),
        "WEBVTT\n\n1\n00:00:00.100 --> 00:00:01.000\nJosh Putnam: Hey man.\n\n2\n00:00:01.500 --> 00:00:02.400\nBrendan: Hey Josh.\n\n3\n00:00:03.500 --> 00:00:04.100\nJosh Putnam: Good.\n",
    )
    .unwrap();
    for background in [false, true] {
        let t = run(background);
        let names: Vec<&str> = t.speakers.iter().map(|sp| sp.name.as_str()).collect();
        assert_eq!(names, ["Josh Putnam", "Brendan"], "background {background}");
        let who: Vec<u32> = t.words.iter().map(|w| w.speaker.unwrap()).collect();
        assert_eq!(who, [0, 0, 1, 1, 0]);
        assert!(t.source.ends_with("+ Zoom speaker names"), "{}", t.source);
    }
}
