//! Parakeet TDT speech recognition (feature `parakeet`): NVIDIA's parakeet-tdt-0.6b-v3 (CC BY 4.0;
//! English and 24 more European languages), as exported to ONNX by the sherpa-onnx project, run
//! with ONNX Runtime loaded at run time from the model folder (`ort`'s `load-dynamic`; nothing is
//! linked at build time).
//!
//! Unlike Whisper, which writes its text one token at a time, Parakeet encodes a stretch of audio
//! in one pass and a small transducer reads the words off it, so it transcribes many times faster
//! than real time on a laptop CPU.
//!
//! The pipeline, written from the model's published recipe (NeMo's preprocessing and TDT greedy
//! decoding):
//!
//! 1. **Segments.** The recording is cut into pieces of 10–25 s at the quietest point (10 ms
//!    frame energy, smoothed over 0.3 s), and pieces with no sound in them are skipped.
//! 2. **Features.** Per piece: pre-emphasis 0.97; 512-point FFT of 25 ms Hann windows every 10 ms
//!    (centred, zero-padded); power spectrum through 128 Slaney mel filters (0–8 kHz); natural log
//!    with a 2⁻²⁴ guard; each mel band normalised to zero mean and unit variance over the piece.
//! 3. **Encoder.** The ONNX encoder turns the features into one 1024-value vector per 80 ms.
//! 4. **TDT greedy decoding.** From a blank start, the joiner scores every word piece (and blank)
//!    and how many 80 ms frames to move on (0–4); a word piece feeds the LSTM prediction network.
//! 5. **Words.** Word pieces starting with `▁` begin a word; a word starts at its first piece's
//!    frame and ends after its last piece's duration. [`crate::vad::tighten_words`] then trims
//!    silence at the edges, and [`crate::diarize`] labels the speakers.

use std::path::Path;
use std::sync::{Mutex, OnceLock};

use filmcraft_project::{Transcript, Word};
use ort::session::Session;
use ort::value::Tensor;

use crate::{Options, ProgressFn, SAMPLE_RATE, SpeechError, Transcriber, seconds_tick};

/// The model's files in its folder.
pub const ENCODER: &str = "encoder.int8.onnx";
pub const DECODER: &str = "decoder.int8.onnx";
pub const JOINER: &str = "joiner.int8.onnx";
pub const TOKENS: &str = "tokens.txt";
/// ONNX Runtime's library in the model folder, as the platform names it.
#[cfg(target_os = "macos")]
pub const RUNTIME: &str = "libonnxruntime.dylib";
#[cfg(target_os = "linux")]
pub const RUNTIME: &str = "libonnxruntime.so";
#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub const RUNTIME: &str = "onnxruntime.dll";

const HOP: usize = 160;
const WIN: usize = 400;
const N_FFT: usize = 512;
const N_MELS: usize = 128;
/// Seconds per encoder frame (8 x 10 ms).
const FRAME_SECONDS: f64 = 0.08;
/// LSTM state size of the prediction network (2 layers).
const PRED_HIDDEN: usize = 640;
/// Word pieces emitted at one frame at most before moving on.
const MAX_TOKENS_PER_FRAME: usize = 5;
/// Segment length bounds, seconds.
const MIN_SEGMENT: f64 = 10.0;
const MAX_SEGMENT: f64 = 25.0;

fn merr(e: impl std::fmt::Display) -> SpeechError {
    SpeechError::Model(e.to_string())
}

/// The f32 output `name` of a session run (an error, not a panic, if the model lacks it).
fn output<'a>(out: &'a ort::session::SessionOutputs<'_>, name: &str) -> Result<&'a [f32], SpeechError> {
    let v = out.get(name).ok_or_else(|| SpeechError::Model(format!("the model has no output `{name}`")))?;
    Ok(v.try_extract_tensor::<f32>().map_err(merr)?.1)
}

// ---------------------------------------------------------------------------------------------
// Features
// ---------------------------------------------------------------------------------------------

fn hz_to_mel(f: f64) -> f64 {
    // Slaney: linear below 1 kHz, logarithmic above
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = 6.4f64.ln() / 27.0;
    if f >= min_log_hz { min_log_mel + (f / min_log_hz).ln() / logstep } else { f / f_sp }
}

fn mel_to_hz(m: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = 6.4f64.ln() / 27.0;
    if m >= min_log_mel { min_log_hz * (logstep * (m - min_log_mel)).exp() } else { f_sp * m }
}

/// Slaney-normalised mel filters, `N_MELS` rows of `N_FFT / 2 + 1` weights (librosa's
/// `filters.mel(sr=16000, n_fft=512, n_mels=128, fmin=0, fmax=8000, norm="slaney")`).
pub fn mel_filters() -> Vec<f32> {
    let bins = N_FFT / 2 + 1;
    let (lo, hi) = (hz_to_mel(0.0), hz_to_mel(SAMPLE_RATE as f64 / 2.0));
    let pts: Vec<f64> = (0..N_MELS + 2).map(|i| mel_to_hz(lo + (hi - lo) * i as f64 / (N_MELS + 1) as f64)).collect();
    let mut w = vec![0f32; N_MELS * bins];
    for m in 0..N_MELS {
        let enorm = 2.0 / (pts[m + 2] - pts[m]);
        for k in 0..bins {
            let f = k as f64 * SAMPLE_RATE as f64 / N_FFT as f64;
            let lower = (f - pts[m]) / (pts[m + 1] - pts[m]);
            let upper = (pts[m + 2] - f) / (pts[m + 2] - pts[m + 1]);
            w[m * bins + k] = (lower.min(upper).max(0.0) * enorm) as f32;
        }
    }
    w
}

/// In-place radix-2 FFT of `re`/`im` (length a power of two).
fn fft(re: &mut [f32], im: &mut [f32], cos: &[f32], sin: &[f32]) {
    let n = re.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let step = n / len;
        for start in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let (wr, wi) = (cos[k * step], -sin[k * step]);
                let (a, b) = (start + k, start + k + len / 2);
                let (xr, xi) = (re[b] * wr - im[b] * wi, re[b] * wi + im[b] * wr);
                re[b] = re[a] - xr;
                im[b] = im[a] - xi;
                re[a] += xr;
                im[a] += xi;
            }
        }
        len <<= 1;
    }
}

/// Normalised log-mel features of `audio` (mono 16 kHz): `N_MELS` rows of `frames` values
/// (row-major, the encoder's `[1, 128, T]` layout), and `frames`.
pub fn features(audio: &[f32]) -> (Vec<f32>, usize) {
    let filters = mel_filters();
    let bins = N_FFT / 2 + 1;
    // pre-emphasis, then centre padding (zeros)
    let pad = N_FFT / 2;
    let mut y = vec![0f32; audio.len() + 2 * pad];
    for (i, &x) in audio.iter().enumerate() {
        y[pad + i] = if i == 0 { x } else { x - 0.97 * audio[i - 1] };
    }
    let window: Vec<f32> = {
        let mut w = vec![0f32; N_FFT];
        let off = (N_FFT - WIN) / 2;
        for i in 0..WIN {
            // symmetric Hann (torch.hann_window(periodic=False))
            w[off + i] = 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / (WIN - 1) as f32).cos();
        }
        w
    };
    let frames = audio.len() / HOP + 1;
    let cos: Vec<f32> = (0..N_FFT / 2).map(|k| (2.0 * std::f32::consts::PI * k as f32 / N_FFT as f32).cos()).collect();
    let sin: Vec<f32> = (0..N_FFT / 2).map(|k| (2.0 * std::f32::consts::PI * k as f32 / N_FFT as f32).sin()).collect();
    let guard = 2f32.powi(-24);
    let mut out = vec![0f32; N_MELS * frames];
    let (mut re, mut im, mut pw) = (vec![0f32; N_FFT], vec![0f32; N_FFT], vec![0f32; bins]);
    for t in 0..frames {
        let s = t * HOP;
        for i in 0..N_FFT {
            re[i] = y.get(s + i).copied().unwrap_or(0.0) * window[i];
            im[i] = 0.0;
        }
        fft(&mut re, &mut im, &cos, &sin);
        for k in 0..bins {
            pw[k] = re[k] * re[k] + im[k] * im[k];
        }
        for m in 0..N_MELS {
            let row = &filters[m * bins..(m + 1) * bins];
            let e: f32 = row.iter().zip(&pw).map(|(a, b)| a * b).sum();
            out[m * frames + t] = (e + guard).ln();
        }
    }
    // per-feature normalisation (NeMo's `per_feature`: unbiased standard deviation, + 1e-5)
    for m in 0..N_MELS {
        let row = &mut out[m * frames..(m + 1) * frames];
        let mean = row.iter().map(|&v| v as f64).sum::<f64>() / frames as f64;
        let var = row.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / (frames.max(2) - 1) as f64;
        let inv = 1.0 / (var.sqrt() + 1e-5);
        for v in row.iter_mut() {
            *v = ((*v as f64 - mean) * inv) as f32;
        }
    }
    (out, frames)
}

// ---------------------------------------------------------------------------------------------
// Segments
// ---------------------------------------------------------------------------------------------

/// Sample ranges to transcribe: pieces of `MIN_SEGMENT`..`MAX_SEGMENT` seconds cut at the quietest
/// point, without the pieces that have no sound in them.
pub fn segments(audio: &[f32]) -> Vec<std::ops::Range<usize>> {
    let n = audio.len() / HOP;
    if n == 0 {
        return if audio.is_empty() { Vec::new() } else { std::iter::once(0..audio.len()).collect() };
    }
    let db: Vec<f32> = (0..n)
        .map(|i| {
            let f = &audio[i * HOP..(i + 1) * HOP];
            10.0 * (f.iter().map(|x| x * x).sum::<f32>() / HOP as f32 + 1e-12).log10()
        })
        .collect();
    // smoothed over 0.3 s (centred moving average)
    let k = 30usize;
    let mut prefix = vec![0f64; n + 1];
    for i in 0..n {
        prefix[i + 1] = prefix[i] + db[i] as f64;
    }
    let smooth: Vec<f32> = (0..n)
        .map(|i| {
            let (a, b) = (i.saturating_sub(k / 2), (i + k / 2).min(n));
            ((prefix[b] - prefix[a]) / (b - a).max(1) as f64) as f32
        })
        .collect();
    let mut sorted = db.clone();
    sorted.sort_by(f32::total_cmp);
    let loud = sorted[((sorted.len() - 1) as f32 * 0.95) as usize];
    let frames_per_s = SAMPLE_RATE as f64 / HOP as f64;
    let (min_f, max_f) = ((MIN_SEGMENT * frames_per_s) as usize, (MAX_SEGMENT * frames_per_s) as usize);
    let mut out = Vec::new();
    let mut a = 0usize;
    while a < n {
        let b = if n - a <= max_f {
            n
        } else {
            let (lo, hi) = (a + min_f, a + max_f);
            (lo..hi).min_by(|&x, &y| smooth[x].total_cmp(&smooth[y])).unwrap_or(hi)
        };
        if db[a..b].iter().any(|&d| d > loud - 45.0) {
            let end = if b == n { audio.len() } else { b * HOP };
            out.push(a * HOP..end);
        }
        a = b;
    }
    out
}

// ---------------------------------------------------------------------------------------------
// TDT greedy decoding
// ---------------------------------------------------------------------------------------------

/// The two networks the decoder steps through (the ONNX sessions, or a stand-in in tests).
pub trait Steps {
    /// Joiner scores at encoder frame `t` for the current prediction: `vocab` token logits (the
    /// last is blank) followed by the duration logits.
    fn joiner(&mut self, t: usize) -> Result<Vec<f32>, SpeechError>;
    /// Feed `token` to the prediction network.
    fn predict(&mut self, token: usize) -> Result<(), SpeechError>;
}

/// A decoded word piece: token, encoder frame, frames it lasts (the duration head's choice).
pub type Piece = (usize, usize, usize);

fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best
}

/// TDT greedy search over `frames` encoder frames (`vocab` tokens, blank last). The prediction
/// network must already have been fed the blank start token.
pub fn tdt_greedy(steps: &mut dyn Steps, frames: usize, vocab: usize) -> Result<Vec<Piece>, SpeechError> {
    let blank = vocab - 1;
    let mut out = Vec::new();
    let mut t = 0usize;
    let mut this_frame = 0usize;
    while t < frames {
        let logits = steps.joiner(t)?;
        if logits.len() <= vocab {
            return Err(SpeechError::Model(format!("joiner gave {} scores for {vocab} tokens", logits.len())));
        }
        let y = argmax(&logits[..vocab]);
        let mut skip = argmax(&logits[vocab..]);
        if y != blank {
            out.push((y, t, skip));
            steps.predict(y)?;
            this_frame += 1;
        }
        if skip > 0 {
            this_frame = 0;
        }
        if this_frame >= MAX_TOKENS_PER_FRAME || (y == blank && skip == 0) {
            this_frame = 0;
            skip = 1;
        }
        t += skip;
    }
    Ok(out)
}

/// Words from word pieces (`▁` starts a word), times in seconds from `offset`.
pub fn words(tokens: &[String], pieces: &[Piece], offset: f64) -> Vec<(String, f64, f64)> {
    let mut out: Vec<(String, f64, f64)> = Vec::new();
    for &(y, t, d) in pieces {
        let Some(piece) = tokens.get(y) else { continue };
        let start = offset + t as f64 * FRAME_SECONDS;
        let end = start + d.max(1) as f64 * FRAME_SECONDS;
        match piece.strip_prefix('\u{2581}') {
            Some(rest) => {
                if !rest.is_empty() {
                    out.push((rest.to_string(), start, end));
                }
            }
            None => match out.last_mut() {
                Some(w) => {
                    w.0.push_str(piece);
                    w.2 = end;
                }
                None => out.push((piece.clone(), start, end)),
            },
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------
// ONNX Runtime
// ---------------------------------------------------------------------------------------------

/// ONNX Runtime, loaded once per process from the first model folder that asks for it.
fn environment(dir: &Path) -> Result<&'static ort::environment::Environment, SpeechError> {
    static ENV: OnceLock<Result<ort::environment::Environment, String>> = OnceLock::new();
    ENV.get_or_init(|| {
        let lib = dir.join(RUNTIME);
        ort::init_from(&lib)
            .map_err(|e| format!("could not load ONNX Runtime from {}: {e}", lib.display()))?
            .with_name("filmcraft-speech")
            .build()
            .map_err(|e| e.to_string())
    })
    .as_ref()
    .map_err(|e| SpeechError::Model(e.clone()))
}

fn session(env: &ort::environment::Environment, path: &Path) -> Result<Session, SpeechError> {
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(1, 8);
    Session::builder(env)
        .map_err(merr)?
        .with_intra_threads(threads)
        .map_err(merr)?
        .commit_from_file(path)
        .map_err(|e| SpeechError::Model(format!("{}: {e}", path.display())))
}

/// The ONNX sessions of one transcription, and the prediction network's state.
struct Run<'a> {
    m: &'a mut Sessions,
    enc: Vec<f32>,
    frames: usize,
    pred: Vec<f32>,
    h: Vec<f32>,
    c: Vec<f32>,
}

struct Sessions {
    encoder: Session,
    decoder: Session,
    joiner: Session,
}

impl Run<'_> {
    fn predict_token(&mut self, token: usize) -> Result<(), SpeechError> {
        let inputs = ort::inputs![
            "targets" => Tensor::from_array(([1usize, 1], vec![token as i32])).map_err(merr)?,
            "target_length" => Tensor::from_array(([1usize], vec![1i32])).map_err(merr)?,
            "states.1" => Tensor::from_array(([2usize, 1, PRED_HIDDEN], self.h.clone())).map_err(merr)?,
            "onnx::Slice_3" => Tensor::from_array(([2usize, 1, PRED_HIDDEN], self.c.clone())).map_err(merr)?,
        ];
        let out = self.m.decoder.run(inputs).map_err(merr)?;
        self.pred = output(&out, "outputs")?.to_vec();
        self.h = output(&out, "states")?.to_vec();
        self.c = output(&out, "162")?.to_vec();
        Ok(())
    }
}

impl Steps for Run<'_> {
    fn joiner(&mut self, t: usize) -> Result<Vec<f32>, SpeechError> {
        // encoder output is [1, 1024, frames]: the column at t
        let dim = self.enc.len() / self.frames.max(1);
        let col: Vec<f32> = (0..dim).map(|d| self.enc[d * self.frames + t]).collect();
        let inputs = ort::inputs![
            "encoder_outputs" => Tensor::from_array(([1usize, dim, 1], col)).map_err(merr)?,
            "decoder_outputs" => Tensor::from_array(([1usize, PRED_HIDDEN, 1], self.pred.clone())).map_err(merr)?,
        ];
        let out = self.m.joiner.run(inputs).map_err(merr)?;
        Ok(output(&out, "outputs")?.to_vec())
    }
    fn predict(&mut self, token: usize) -> Result<(), SpeechError> {
        self.predict_token(token)
    }
}

/// Parakeet TDT, loaded from its model folder.
pub struct Parakeet {
    id: String,
    sessions: Mutex<Sessions>,
    tokens: Vec<String>,
}

impl Parakeet {
    pub fn load(dir: &Path, id: &str) -> Result<Self, SpeechError> {
        let env = environment(dir)?;
        let tokens: Vec<String> = std::fs::read_to_string(dir.join(TOKENS))?
            .lines()
            .filter(|l| !l.is_empty())
            .map(|l| l.rsplit_once(' ').map_or(l, |(piece, _)| piece).to_string())
            .collect();
        if tokens.last().map(String::as_str) != Some("<blk>") {
            return Err(SpeechError::Model(format!("{TOKENS}: the blank token <blk> is not last")));
        }
        let sessions =
            Sessions { encoder: session(env, &dir.join(ENCODER))?, decoder: session(env, &dir.join(DECODER))?, joiner: session(env, &dir.join(JOINER))? };
        Ok(Self { id: id.to_string(), sessions: Mutex::new(sessions), tokens })
    }

    /// Word pieces of one segment of audio.
    fn recognise(&self, m: &mut Sessions, audio: &[f32]) -> Result<Vec<Piece>, SpeechError> {
        let (feats, t) = features(audio);
        let inputs = ort::inputs![
            "audio_signal" => Tensor::from_array(([1usize, N_MELS, t], feats)).map_err(merr)?,
            "length" => Tensor::from_array(([1usize], vec![t as i64])).map_err(merr)?,
        ];
        let (enc, frames) = {
            let out = m.encoder.run(inputs).map_err(merr)?;
            let enc = out.get("outputs").ok_or_else(|| SpeechError::Model("the encoder has no output `outputs`".into()))?;
            let (shape, data) = enc.try_extract_tensor::<f32>().map_err(merr)?;
            let lens = out.get("encoded_lengths").ok_or_else(|| SpeechError::Model("the encoder has no output `encoded_lengths`".into()))?;
            let (_, lens) = lens.try_extract_tensor::<i64>().map_err(merr)?;
            let cols = shape.get(2).copied().unwrap_or(0).max(0) as usize;
            let frames = (lens.first().copied().unwrap_or(0).max(0) as usize).min(cols);
            (data.to_vec(), (frames, cols))
        };
        let (frames, cols) = frames;
        let mut run = Run { m, enc, frames: cols, pred: Vec::new(), h: vec![0.0; 2 * PRED_HIDDEN], c: vec![0.0; 2 * PRED_HIDDEN] };
        let vocab = self.tokens.len();
        run.predict_token(vocab - 1)?;
        tdt_greedy(&mut run, frames, vocab)
    }
}

impl Transcriber for Parakeet {
    fn id(&self) -> String {
        self.id.clone()
    }

    fn transcribe(&self, audio: &[f32], opts: &Options, progress: ProgressFn) -> Result<Transcript, SpeechError> {
        let mut m = self.sessions.lock().unwrap_or_else(|e| e.into_inner());
        if !progress(0.0, "Finding speech") {
            return Err(SpeechError::Cancelled);
        }
        let segs = segments(audio);
        let total = audio.len().max(1) as f32;
        let mut words: Vec<Word> = Vec::new();
        for r in segs {
            let frac = r.start as f32 / total;
            if !progress(frac * 0.95, &format!("Transcribing {:.0}%", frac * 100.0)) {
                return Err(SpeechError::Cancelled);
            }
            let pieces = self.recognise(&mut m, &audio[r.clone()])?;
            let offset = r.start as f64 / SAMPLE_RATE as f64;
            let limit = r.end as f64 / SAMPLE_RATE as f64;
            for (text, a, b) in self::words(&self.tokens, &pieces, offset) {
                let b = b.min(limit).max(a);
                words.push(Word::new(text, seconds_tick(a), seconds_tick(b)));
            }
        }
        let language = opts.language.clone().filter(|l| !l.is_empty() && l != "auto").unwrap_or_else(|| "und".into());
        let mut t = Transcript { language, source: self.id.clone(), speakers: Vec::new(), words };
        t.normalize();
        crate::vad::tighten_words(audio, &mut t.words);
        if opts.diarize && !t.words.is_empty() {
            if !progress(0.96, "Labelling speakers") {
                return Err(SpeechError::Cancelled);
            }
            let p = crate::diarize::Params { max_speakers: opts.max_speakers, ..Default::default() };
            crate::diarize::diarize(audio, &mut t, &p);
        }
        progress(1.0, "Done");
        Ok(t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The mel filters match librosa's `filters.mel(sr=16000, n_fft=512, n_mels=128, fmin=0,
    /// fmax=8000, norm="slaney")` (values printed by librosa 1.0).
    #[test]
    fn mel_filters_match_librosa() {
        let w = mel_filters();
        let bins = N_FFT / 2 + 1;
        for &(m, k, want) in LIBROSA_SPOTS {
            let got = w[m * bins + k];
            assert!((got - want).abs() <= 1e-6 + want.abs() * 1e-4, "filter {m} bin {k}: {got} vs {want}");
        }
        for m in 0..N_MELS {
            assert!(w[m * bins..(m + 1) * bins].iter().any(|&x| x > 0.0), "filter {m} is empty");
        }
    }

    /// (filter, FFT bin, librosa's weight)
    const LIBROSA_SPOTS: &[(usize, usize, f32)] = &include!("parakeet_librosa_spots.in");

    #[test]
    fn fft_matches_a_direct_dft() {
        let n = 16;
        let x: Vec<f32> = (0..n).map(|i| ((i * 7 % 5) as f32 - 2.0) * 0.3).collect();
        let cos: Vec<f32> = (0..n / 2).map(|k| (2.0 * std::f32::consts::PI * k as f32 / n as f32).cos()).collect();
        let sin: Vec<f32> = (0..n / 2).map(|k| (2.0 * std::f32::consts::PI * k as f32 / n as f32).sin()).collect();
        let (mut re, mut im) = (x.clone(), vec![0f32; n]);
        fft(&mut re, &mut im, &cos, &sin);
        for k in 0..n {
            let (mut r, mut i) = (0f32, 0f32);
            for (j, &v) in x.iter().enumerate() {
                let a = -2.0 * std::f32::consts::PI * (k * j) as f32 / n as f32;
                r += v * a.cos();
                i += v * a.sin();
            }
            assert!((re[k] - r).abs() < 1e-4 && (im[k] - i).abs() < 1e-4, "bin {k}");
        }
    }

    #[test]
    fn features_are_normalised_per_band() {
        let audio: Vec<f32> = (0..16_000).map(|i| (i as f32 * 0.07).sin() * 0.3 + ((i * 31 % 17) as f32 - 8.0) * 0.01).collect();
        let (f, t) = features(&audio);
        assert_eq!(t, 16_000 / HOP + 1);
        assert_eq!(f.len(), N_MELS * t);
        for m in [0, 40, 127] {
            let row = &f[m * t..(m + 1) * t];
            let mean = row.iter().sum::<f32>() / t as f32;
            assert!(mean.abs() < 1e-3, "band {m} mean {mean}");
        }
    }

    #[test]
    fn segments_cut_at_pauses_and_skip_silence() {
        // 12 s tone, 2 s silence, 12 s tone, 30 s silence, 3 s tone
        let tone = |s: f32| (0..(s * 16_000.0) as usize).map(|i| (i as f32 * 0.05).sin() * 0.4).collect::<Vec<f32>>();
        let quiet = |s: f32| vec![0f32; (s * 16_000.0) as usize];
        let mut a = tone(12.0);
        a.extend(quiet(2.0));
        a.extend(tone(12.0));
        a.extend(quiet(30.0));
        a.extend(tone(3.0));
        let segs = segments(&a);
        let secs: Vec<(f32, f32)> = segs.iter().map(|r| (r.start as f32 / 16_000.0, r.end as f32 / 16_000.0)).collect();
        // the first cut falls in the 2 s pause; the long silence is not transcribed; the end is kept
        assert!(secs[0].0 == 0.0 && (12.0..=14.0).contains(&secs[0].1), "{secs:?}");
        assert!(secs.iter().all(|&(a, b)| b - a <= MAX_SEGMENT as f32 + 0.01), "{secs:?}");
        assert_eq!(secs.last().map(|s| s.1), Some(a.len() as f32 / 16_000.0), "{secs:?}");
        let covered: f32 = secs.iter().map(|&(a, b)| b - a).sum();
        assert!(covered < 50.0, "silence skipped: {secs:?}");
    }

    /// A stand-in network: a script of (token, duration) answers per frame.
    struct Script {
        vocab: usize,
        answers: std::collections::HashMap<usize, Vec<(usize, usize)>>,
        asked: std::collections::HashMap<usize, usize>,
        fed: Vec<usize>,
    }

    impl Steps for Script {
        fn joiner(&mut self, t: usize) -> Result<Vec<f32>, SpeechError> {
            let n = self.asked.entry(t).or_insert(0);
            let (tok, dur) = self.answers.get(&t).and_then(|a| a.get(*n)).copied().unwrap_or((self.vocab - 1, 1));
            *n += 1;
            let mut v = vec![0f32; self.vocab + 5];
            v[tok] = 10.0;
            v[self.vocab + dur] = 10.0;
            Ok(v)
        }
        fn predict(&mut self, token: usize) -> Result<(), SpeechError> {
            self.fed.push(token);
            Ok(())
        }
    }

    #[test]
    fn tdt_greedy_follows_durations_and_caps_tokens_per_frame() {
        let vocab = 10;
        let mut s = Script { vocab, answers: Default::default(), asked: Default::default(), fed: Vec::new() };
        // frame 0: token 3, stay (duration 0), then token 4 moving on by 2
        s.answers.insert(0, vec![(3, 0), (4, 2)]);
        // frame 2: blank with duration 0 (moves on by 1 anyway)
        s.answers.insert(2, vec![(9, 0)]);
        // frame 3: token 5 forever with duration 0: capped at MAX_TOKENS_PER_FRAME
        s.answers.insert(3, vec![(5, 0); 20]);
        let out = tdt_greedy(&mut s, 6, vocab).unwrap();
        let toks: Vec<(usize, usize)> = out.iter().map(|p| (p.0, p.1)).collect();
        let mut want = vec![(3, 0), (4, 0)];
        want.extend(std::iter::repeat_n((5, 3), MAX_TOKENS_PER_FRAME));
        assert_eq!(toks, want);
        assert_eq!(s.fed.len(), want.len());
    }

    #[test]
    fn words_join_pieces() {
        let tokens: Vec<String> = ["<unk>", "\u{2581}Hel", "lo", "\u{2581}world", ".", "<blk>"].iter().map(|s| s.to_string()).collect();
        let w = words(&tokens, &[(1, 0, 1), (2, 1, 2), (3, 5, 3), (4, 8, 1)], 10.0);
        assert_eq!(w.iter().map(|x| x.0.as_str()).collect::<Vec<_>>(), ["Hello", "world."]);
        assert!((w[0].1 - 10.0).abs() < 1e-9 && (w[0].2 - (10.0 + 0.08 + 0.16)).abs() < 1e-9);
        assert!((w[1].1 - 10.4).abs() < 1e-9 && (w[1].2 - 10.72).abs() < 1e-9);
    }
}
