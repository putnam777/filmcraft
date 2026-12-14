//! Run speaker labelling on a recording whose words are already known, for measuring it.
//!
//! `cargo run --release -p filmcraft-speech --example diarize_eval -- AUDIO.f32 TRANSCRIPT.json OUT.json [MAX_SPEAKERS]`
//!
//! AUDIO.f32: mono 16 kHz little-endian f32 samples (`ffmpeg -i in -f f32le -ac 1 -ar 16000 out.f32`).
//! TRANSCRIPT.json: a FilmCraft transcript (`transcript.set`'s `transcript`), in the audio's time.
//! OUT.json: the speaker index of every word, then the number of speakers and the seconds it took.

use filmcraft_project::Transcript;
use filmcraft_speech::diarize::{Params, diarize};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: diarize_eval AUDIO.f32 TRANSCRIPT.json OUT.json [MAX_SPEAKERS]");
        std::process::exit(2);
    }
    let bytes = std::fs::read(&args[1]).expect("audio");
    let audio: Vec<f32> = bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let mut t: Transcript = serde_json::from_slice(&std::fs::read(&args[2]).expect("transcript")).expect("transcript json");
    let mut p = Params::default();
    if let Some(n) = args.get(4) {
        p.max_speakers = n.parse().expect("max speakers");
    }
    if let Ok(v) = std::env::var("DIARIZE_THRESHOLD") {
        p.threshold = v.parse().expect("threshold");
    }
    if let Ok(v) = std::env::var("DIARIZE_SIL") {
        p.min_silhouette = v.parse().expect("silhouette");
    }
    if let Ok(v) = std::env::var("DIARIZE_RUNS") {
        p.min_runs = v.parse().expect("runs");
    }
    if let Ok(v) = std::env::var("DIARIZE_CORE") {
        p.core_seconds = v.parse().expect("core seconds");
    }
    let t0 = std::time::Instant::now();
    let n = diarize(&audio, &mut t, &p);
    let secs = t0.elapsed().as_secs_f64();
    let speakers: Vec<u32> = t.words.iter().map(|w| w.speaker.unwrap_or(0)).collect();
    let out = serde_json::json!({"speakers": speakers, "count": n, "seconds": secs});
    std::fs::write(&args[3], out.to_string()).expect("write");
    eprintln!("{n} speakers in {secs:.1}s");
}
