//! Download Parakeet as FilmCraft does and transcribe a recording with it.
//!
//! `cargo run --release -p filmcraft-speech --features parakeet,download --example parakeet -- MODELS_DIR [AUDIO.f32 OUT.json [SECONDS]]`
//!
//! MODELS_DIR: where models live (`<dir>/parakeet-tdt-0.6b-v3/`); downloaded and checked first if
//! missing. AUDIO.f32: mono 16 kHz little-endian f32 samples. OUT.json: the transcript.

use filmcraft_speech::{Options, models};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let Some(dir) = args.get(1).map(std::path::PathBuf::from) else {
        eprintln!("usage: parakeet MODELS_DIR [AUDIO.f32 OUT.json [SECONDS]]");
        std::process::exit(2);
    };
    let m = models::find(models::PARAKEET).expect("Parakeet is not offered on this platform");
    if !models::installed(&dir, m) {
        eprintln!("downloading {} ({} MB)", m.id, models::missing_bytes(&dir, m) / 1_000_000);
        let t0 = std::time::Instant::now();
        let mut last = 0u64;
        models::download(&dir, m, &mut |done, total, name| {
            if done / 50_000_000 != last {
                last = done / 50_000_000;
                eprintln!("  {name}: {} / {} MB", done / 1_000_000, total / 1_000_000);
            }
            true
        })
        .expect("download");
        eprintln!("downloaded and unpacked in {:.0}s; installed: {}", t0.elapsed().as_secs_f64(), models::installed(&dir, m));
    }
    let (Some(audio), Some(out)) = (args.get(2), args.get(3)) else { return };
    let bytes = std::fs::read(audio).expect("audio");
    let mut samples: Vec<f32> = bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    if let Some(s) = args.get(4) {
        samples.truncate((s.parse::<f64>().expect("seconds") * 16_000.0) as usize);
    }
    let t0 = std::time::Instant::now();
    let t = filmcraft_speech::load(&dir, m.id).expect("load");
    eprintln!("loaded in {:.1}s", t0.elapsed().as_secs_f64());
    let t1 = std::time::Instant::now();
    let opts = Options { diarize: std::env::var_os("NO_DIARIZE").is_none(), max_speakers: 16, ..Default::default() };
    let tr = t
        .transcribe(&samples, &opts, &mut |f, msg| {
            if ((f * 100.0) as u32).is_multiple_of(10) {
                eprint!("\r{msg}        ");
            }
            true
        })
        .expect("transcribe");
    let secs = t1.elapsed().as_secs_f64();
    eprintln!(
        "\n{} words, {} speakers in {secs:.1}s for {:.0}s of audio (x{:.1})",
        tr.words.len(),
        tr.speakers.len(),
        samples.len() as f64 / 16_000.0,
        samples.len() as f64 / 16_000.0 / secs
    );
    std::fs::write(out, serde_json::to_string(&tr).expect("json")).expect("write");
}
