//! Speaker labelling ("who spoke when") without a model.
//!
//! A classical, openly documented method (MFCC statistics + agglomerative clustering, as in the
//! speaker-clustering literature, e.g. Reynolds & Torres-Carrasquillo 2005; no code or data from
//! any implementation is used):
//!
//! 1. The transcript's words are grouped into **chunks**: a new chunk starts at a pause of at least
//!    [`Params::chunk_gap`] or when the chunk reaches [`Params::max_chunk`]; chunks shorter than
//!    [`Params::min_chunk`] are joined to the previous one.
//! 2. Each chunk gets a voice vector: 40-band log-mel energies → DCT → MFCC 1–19 over the chunk's
//!    voiced frames (within 30 dB of its loudest), then the mean and standard deviation of each
//!    coefficient (38 values), each scaled by that coefficient's spread over all voiced frames of
//!    the file.
//! 3. Average-linkage agglomerative clustering with RMS distance merges the closest clusters
//!    until the closest pair is farther apart than [`Params::threshold`]. The hierarchy is built with the nearest-neighbour chain algorithm
//!    (Murtagh 1983; exact for average linkage, quadratic time), so recordings of hours with
//!    thousands of turns are clustered in seconds. Clusters holding less than 5 % of the speech
//!    and under [`MIN_SPEAKER_SECONDS`] of it are folded into their nearest neighbour: in a long
//!    recording someone who speaks for a minute is a speaker, not noise. Only then are clusters
//!    beyond `max_speakers` merged (closest mean voices first).
//! 4. Speakers are numbered in order of first appearance ("Speaker 1", "Speaker 2"…).
//!
//! It works for interviews and dialogue with distinct voices and clean turns; overlapping speech,
//! very similar voices or music beds confuse it. Labels are editable in the Text panel (rename a
//! speaker, or assign words to a speaker by hand), which is the fallback when it gets them wrong.

use filmcraft_project::{Speaker, Transcript};
use filmcraft_time::Tick;

use crate::{SAMPLE_RATE, TICKS_PER_SAMPLE};

/// Version of the speaker labelling, part of the transcript cache key: raise it when the labels
/// it gives change, so cached transcripts are labelled again.
pub const VERSION: u32 = 2;

/// Tunables (defaults chosen on LibriSpeech test-clean dialogues; see `docs/transcripts.md`).
#[derive(Clone, Debug, PartialEq)]
pub struct Params {
    pub chunk_gap: Tick,
    pub min_chunk: Tick,
    pub max_chunk: Tick,
    pub threshold: f32,
    pub max_speakers: usize,
    /// Chunks with less voiced speech than this (seconds) are not clustered: their voice vector is
    /// too noisy (a "yeah", a laugh). They join the speaker whose chunks they are closest to.
    pub core_seconds: f32,
    /// Clusters whose chunks are, on average, hardly closer to each other than to another
    /// cluster (silhouette below this) are a split-off of another speaker (the same voice in
    /// another mood or on another microphone): their chunks go to the nearest other cluster.
    /// 0 = off.
    pub min_silhouette: f32,
    /// Clusters whose chunks rarely follow one another (share of chunks with a neighbour in time
    /// from the same cluster below this) are scattered quick exchanges of several people ("yeah",
    /// "right?"), not a speaker taking turns: dissolved like split-offs. 0 = off.
    pub min_runs: f32,
}

impl Default for Params {
    fn default() -> Self {
        let ms = |m: i64| Tick(m * TICKS_PER_SAMPLE * SAMPLE_RATE as i64 / 1000);
        Self {
            chunk_gap: ms(250),
            min_chunk: ms(700),
            max_chunk: ms(4000),
            threshold: 0.4,
            max_speakers: 16,
            core_seconds: 1.0,
            min_silhouette: 0.12,
            min_runs: 0.5,
        }
    }
}

const N_MELS: usize = 40;
const N_MFCC: usize = 20;
const FRAME_TICKS: i64 = TICKS_PER_SAMPLE * crate::mel::HOP as i64;
/// Chunks clustered at most: the distances between them take n(n-1)/2 floats (8000: 128 MB). A
/// recording with more turns is cut into longer chunks until it fits.
const MAX_CLUSTER_CHUNKS: usize = 8000;
/// A cluster with less voiced speech than this (and under 5 % of all) is folded into its nearest
/// neighbour rather than called a speaker.
pub const MIN_SPEAKER_SECONDS: f32 = 20.0;
/// Largest share of the speech a cluster dissolved for being scattered may hold (scattered mixes
/// of quick exchanges held 3-5 %).
const MAX_SCATTERED_SHARE: f32 = 0.1;
/// Clusters the distance cut may leave at most before small ones are folded away.
const MAX_CLUSTERS: usize = 1024;

/// Word index ranges of the chunks.
pub fn chunks(t: &Transcript, p: &Params) -> Vec<std::ops::Range<usize>> {
    let w = &t.words;
    let mut out: Vec<std::ops::Range<usize>> = Vec::new();
    let mut a = 0;
    for i in 1..=w.len() {
        if i == w.len() || w[i].start - w[i - 1].end >= p.chunk_gap || w[i].end - w[a].start > p.max_chunk {
            if a < i {
                out.push(a..i);
            }
            a = i;
        }
    }
    // join short chunks to the previous one
    let mut merged: Vec<std::ops::Range<usize>> = Vec::new();
    for c in out {
        let dur = w[c.end - 1].end - w[c.start].start;
        match merged.last_mut() {
            Some(l) if dur < p.min_chunk => l.end = c.end,
            _ => merged.push(c),
        }
    }
    // a short first chunk joins the next
    if merged.len() > 1 && w[merged[0].end - 1].end - w[0].start < p.min_chunk {
        let first = merged.remove(0);
        merged[0].start = first.start;
    }
    merged
}

fn mfcc_frames(audio: &[f32]) -> (usize, Vec<f32>, Vec<f32>) {
    let (frames, mel) = crate::mel::mel_energies(audio, N_MELS);
    // per frame: log energies (dB-ish) and the DCT-II of the log mel
    let mut energy = vec![0f32; frames];
    let mut mfcc = vec![0f32; frames * N_MFCC];
    let dct: Vec<f32> = (0..N_MFCC * N_MELS)
        .map(|i| {
            let (k, m) = (i / N_MELS, i % N_MELS);
            (std::f32::consts::PI * k as f32 * (m as f32 + 0.5) / N_MELS as f32).cos()
        })
        .collect();
    let mut lm = [0f32; N_MELS];
    for f in 0..frames {
        let mut e = 0f32;
        for m in 0..N_MELS {
            let v = mel[m * frames + f];
            e += v;
            lm[m] = (v + 1e-10).ln();
        }
        energy[f] = 10.0 * (e + 1e-10).log10();
        for k in 0..N_MFCC {
            mfcc[f * N_MFCC + k] = (0..N_MELS).map(|m| dct[k * N_MELS + m] * lm[m]).sum();
        }
    }
    (frames, energy, mfcc)
}

fn rms_distance(a: &[f32], b: &[f32]) -> f32 {
    (a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f32>() / a.len().max(1) as f32).sqrt()
}

/// Index of the pair (i, j), i < j, in a condensed n x n distance matrix.
fn pair(n: usize, i: usize, j: usize) -> usize {
    let (i, j) = if i < j { (i, j) } else { (j, i) };
    i * n - i * (i + 1) / 2 + (j - i - 1)
}

/// The average-linkage hierarchy of `vecs` (RMS distance): every merge as (a member of one
/// cluster, a member of the other, the distance between them), closest first. Built with the
/// nearest-neighbour chain algorithm, which finds the same merges as merging the closest pair
/// each time (average linkage is reducible) in O(n²) time and n(n-1)/2 floats.
fn average_linkage(vecs: &[Vec<f32>]) -> Vec<(usize, usize, f32)> {
    use rayon::prelude::*;
    let n = vecs.len();
    if n < 2 {
        return Vec::new();
    }
    let mut d = vec![0f32; n * (n - 1) / 2];
    // row i holds the pairs (i, i+1..n): fill the rows in parallel
    let mut rows: Vec<&mut [f32]> = Vec::with_capacity(n);
    let mut rest: &mut [f32] = &mut d;
    for i in 0..n {
        let (row, tail) = rest.split_at_mut(n - 1 - i);
        rows.push(row);
        rest = tail;
    }
    rows.into_par_iter().enumerate().for_each(|(i, row)| {
        for (k, v) in row.iter_mut().enumerate() {
            *v = rms_distance(&vecs[i], &vecs[i + 1 + k]);
        }
    });
    let mut size = vec![1f32; n];
    let mut active = vec![true; n];
    let mut merges = Vec::with_capacity(n - 1);
    let mut chain: Vec<usize> = Vec::new();
    let mut remaining = n;
    while remaining > 1 {
        if chain.is_empty() {
            chain.push(active.iter().position(|&a| a).unwrap_or(0));
        }
        let (x, y, dxy) = loop {
            let x = *chain.last().unwrap_or(&0);
            let prev = (chain.len() > 1).then(|| chain[chain.len() - 2]);
            // the nearest active cluster; the previous link of the chain wins ties, so the chain
            // ends at a reciprocal pair
            let (mut y, mut best) = match prev {
                Some(p) => (p, d[pair(n, x, p)]),
                None => (usize::MAX, f32::INFINITY),
            };
            for k in 0..n {
                if k != x && active[k] {
                    let v = d[pair(n, x, k)];
                    if v < best {
                        best = v;
                        y = k;
                    }
                }
            }
            if Some(y) == prev {
                break (x, y, best);
            }
            chain.push(y);
        };
        chain.truncate(chain.len() - 2);
        // merge x into y: the average distance to every other cluster, weighted by size
        let (sx, sy) = (size[x], size[y]);
        for k in 0..n {
            if k != x && k != y && active[k] {
                let v = (sx * d[pair(n, x, k)] + sy * d[pair(n, y, k)]) / (sx + sy);
                d[pair(n, y, k)] = v;
            }
        }
        size[y] = sx + sy;
        active[x] = false;
        remaining -= 1;
        merges.push((x, y, dxy));
    }
    // the chain finds merges out of order: replay them closest first (average linkage has no
    // inversions, so this is the order of merging the closest pair each time)
    merges.sort_by(|a, b| a.2.total_cmp(&b.2));
    merges
}

/// Average RMS distance between the chunks `a` and `b`.
fn link_of(vecs: &[Vec<f32>], a: &[usize], b: &[usize]) -> f32 {
    let mut s = 0f32;
    for &i in a {
        for &j in b {
            s += rms_distance(&vecs[i], &vecs[j]);
        }
    }
    s / (a.len() * b.len()).max(1) as f32
}

/// Dissolve the clusters that are not a voice of their own (see [`Params::min_silhouette`] and
/// [`Params::min_runs`]), weakest first: their chunks go to the nearest remaining cluster.
fn dissolve_weak(clusters: &mut Vec<Vec<usize>>, vecs: &[Vec<f32>], weight: &[f32], p: &Params) {
    let link = |a: &[usize], b: &[usize]| link_of(vecs, a, b);
    // dissolve clusters that are not a voice of their own, least distinct first (measured on
    // the recordings with Zoom's speaker names: split-offs scored 0.09-0.11, real speakers 0.13
    // and up; scattered mixes had 14-22 % of their chunks in runs, real speakers 75 % and up)
    if p.min_silhouette <= 0.0 && p.min_runs <= 0.0 {
        return;
    }
    {
        let silhouette = |clusters: &Vec<Vec<usize>>, c: usize| -> f32 {
            let (mut sum, mut wsum) = (0f32, 0f32);
            for &i in &clusters[c] {
                let own: Vec<usize> = clusters[c].iter().copied().filter(|&j| j != i).collect();
                if own.is_empty() {
                    continue;
                }
                let a = link(&[i], &own);
                let b = (0..clusters.len()).filter(|&o| o != c).map(|o| link(&[i], &clusters[o])).fold(f32::INFINITY, f32::min);
                let si = if a.max(b) > 0.0 { (b - a) / a.max(b) } else { 0.0 };
                sum += si * weight[i].max(1.0);
                wsum += weight[i].max(1.0);
            }
            if wsum > 0.0 { sum / wsum } else { 0.0 }
        };
        while clusters.len() > 1 {
            let scores: Vec<f32> = (0..clusters.len()).map(|c| silhouette(clusters, c)).collect();
            let runs = |c: usize| -> f32 {
                let member: std::collections::HashSet<usize> = clusters[c].iter().copied().collect();
                let with = clusters[c].iter().filter(|&&i| (i > 0 && member.contains(&(i - 1))) || member.contains(&(i + 1))).count();
                with as f32 / clusters[c].len().max(1) as f32
            };
            // the runs rule only for small clusters: in quick dialogue where every turn is a
            // single chunk, real speakers have no runs either
            let total: f32 = weight.iter().sum::<f32>().max(1.0);
            let share = |c: usize| clusters[c].iter().map(|&i| weight[i]).sum::<f32>() / total;
            let weak = |c: usize| scores[c] < p.min_silhouette || (share(c) < MAX_SCATTERED_SHARE && runs(c) < p.min_runs);
            let Some(worst) = (0..clusters.len()).filter(|&c| weak(c)).min_by(|&a, &b| scores[a].total_cmp(&scores[b])) else { break };
            let gone = clusters.remove(worst);
            let snapshot = clusters.clone();
            for i in gone {
                let near = (0..snapshot.len()).min_by(|&a, &b| link(&[i], &snapshot[a]).total_cmp(&link(&[i], &snapshot[b]))).unwrap_or(0);
                clusters[near].push(i);
            }
        }
    }
}

/// Label the speakers of `t` from `audio` (mono 16 kHz, the transcript's time base). Replaces
/// `t.speakers` and every word's speaker; returns the number of speakers found.
pub fn diarize(audio: &[f32], t: &mut Transcript, p: &Params) -> usize {
    if t.words.is_empty() {
        return 0;
    }
    // more turns than can be clustered: join short chunks over a longer span until they fit
    let mut cp = p.clone();
    let mut ch = chunks(t, &cp);
    for _ in 0..24 {
        if ch.len() <= MAX_CLUSTER_CHUNKS {
            break;
        }
        cp.min_chunk = Tick(cp.min_chunk.0.saturating_mul(2));
        cp.max_chunk = Tick(cp.max_chunk.0.saturating_mul(2));
        ch = chunks(t, &cp);
    }
    let one = |t: &mut Transcript| {
        t.speakers = vec![Speaker { name: "Speaker 1".into() }];
        for w in &mut t.words {
            w.speaker = Some(0);
        }
        1
    };
    if ch.len() < 2 {
        return one(t);
    }
    if ch.len() > MAX_CLUSTER_CHUNKS {
        return one(t);
    }
    let (frames, energy, mfcc) = mfcc_frames(audio);
    // chunk vectors: mean and std of MFCC 1..N over voiced frames
    let dim = 2 * (N_MFCC - 1);
    let mut vecs: Vec<Vec<f32>> = Vec::new();
    let mut weight: Vec<f32> = Vec::new();
    for c in &ch {
        let a = ((t.words[c.start].start.0 / FRAME_TICKS).max(0) as usize).min(frames);
        let b = ((t.words[c.end - 1].end.0 / FRAME_TICKS).max(0) as usize).min(frames).max(a);
        let peak = energy[a..b].iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let voiced: Vec<usize> = (a..b).filter(|&f| energy[f] > peak - 30.0).collect();
        let mut v = vec![0f32; dim];
        if !voiced.is_empty() {
            let n = voiced.len() as f32;
            for k in 1..N_MFCC {
                let mean = voiced.iter().map(|&f| mfcc[f * N_MFCC + k]).sum::<f32>() / n;
                let var = voiced.iter().map(|&f| (mfcc[f * N_MFCC + k] - mean).powi(2)).sum::<f32>() / n;
                v[k - 1] = mean;
                v[N_MFCC - 1 + k - 1] = var.sqrt();
            }
        }
        vecs.push(v);
        weight.push(voiced.len() as f32);
    }
    // scale each dimension by its spread over all voiced frames of the file (an absolute yardstick:
    // one voice stays close to itself however many chunks there are)
    let all: Vec<usize> = {
        let peak = energy.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        (0..frames).filter(|&f| energy[f] > peak - 40.0).collect()
    };
    let nf = all.len().max(1) as f32;
    for k in 1..N_MFCC {
        let mean = all.iter().map(|&f| mfcc[f * N_MFCC + k]).sum::<f32>() / nf;
        let sd = (all.iter().map(|&f| (mfcc[f * N_MFCC + k] - mean).powi(2)).sum::<f32>() / nf).sqrt().max(1e-6);
        for v in &mut vecs {
            v[k - 1] = (v[k - 1] - mean) / sd;
            v[N_MFCC - 1 + k - 1] /= sd;
        }
    }
    // average-linkage agglomerative clustering, cut where the closest clusters are farther apart
    // than the threshold (or at `max_speakers`)
    let n = vecs.len();
    // cluster the chunks with enough speech to know the voice by ("core"); the rest join later
    let core_frames = p.core_seconds * SAMPLE_RATE as f32 / crate::mel::HOP as f32;
    let mut core: Vec<usize> = (0..n).filter(|&i| weight[i] >= core_frames).collect();
    if core.len() < 2 {
        core = (0..n).collect();
    }
    let core_vecs: Vec<Vec<f32>> = core.iter().map(|&i| vecs[i].clone()).collect();
    let merges: Vec<(usize, usize, f32)> = average_linkage(&core_vecs).into_iter().map(|(a, b, d)| (core[a], core[b], d)).collect();
    let mut parent: Vec<usize> = (0..n).collect();
    fn root(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    let max_speakers = p.max_speakers.max(1);
    // cut by distance alone: capping the count here would merge real speakers while stray sounds
    // (coughs, laughter, crosstalk) hold clusters of their own, which are folded away below
    let mut count = core.len();
    for &(a, b, d) in &merges {
        if count <= 1 || (d > p.threshold && count <= MAX_CLUSTERS) {
            break;
        }
        let (ra, rb) = (root(&mut parent, a), root(&mut parent, b));
        if ra != rb {
            parent[ra] = rb;
            count -= 1;
        }
    }
    let mut clusters: Vec<Vec<usize>> = Vec::new();
    let mut slot = std::collections::HashMap::new();
    for &i in &core {
        let r = root(&mut parent, i);
        let k = *slot.entry(r).or_insert_with(|| {
            clusters.push(Vec::new());
            clusters.len() - 1
        });
        clusters[k].push(i);
    }
    let link = |a: &[usize], b: &[usize]| -> f32 {
        let mut s = 0f32;
        for &i in a {
            for &j in b {
                s += rms_distance(&vecs[i], &vecs[j]);
            }
        }
        s / (a.len() * b.len()).max(1) as f32
    };
    // fold clusters with < 5 % of the voiced frames and under MIN_SPEAKER_SECONDS of them into
    // their nearest neighbour, smallest first
    let total: f32 = weight.iter().sum::<f32>().max(1.0);
    let min_frames = MIN_SPEAKER_SECONDS * SAMPLE_RATE as f32 / crate::mel::HOP as f32;
    loop {
        if clusters.len() <= 1 {
            break;
        }
        let w = |c: &Vec<usize>| c.iter().map(|&i| weight[i]).sum::<f32>();
        let small = (0..clusters.len())
            .filter(|&c| w(&clusters[c]) < 0.05 * total && w(&clusters[c]) < min_frames)
            .min_by(|&a, &b| w(&clusters[a]).total_cmp(&w(&clusters[b])));
        let Some(si) = small else { break };
        let s = clusters.remove(si);
        let near = (0..clusters.len()).min_by(|&a, &b| link(&s, &clusters[a]).total_cmp(&link(&s, &clusters[b]))).unwrap_or(0);
        clusters[near].extend(s);
    }
    // then hold to `max_speakers`: merge the two clusters with the closest mean voice
    while clusters.len() > max_speakers {
        let mean = |c: &Vec<usize>| -> Vec<f32> {
            let w: f32 = c.iter().map(|&i| weight[i].max(1.0)).sum();
            (0..dim).map(|k| c.iter().map(|&i| vecs[i][k] * weight[i].max(1.0)).sum::<f32>() / w).collect()
        };
        let means: Vec<Vec<f32>> = clusters.iter().map(mean).collect();
        let mut best = (f32::INFINITY, 0, 1);
        for i in 0..clusters.len() {
            for j in i + 1..clusters.len() {
                let d = rms_distance(&means[i], &means[j]);
                if d < best.0 {
                    best = (d, i, j);
                }
            }
        }
        let b = clusters.remove(best.2);
        clusters[best.1].extend(b);
    }
    // the chunks left out join the cluster they are closest to (average distance to its chunks)
    let in_core: std::collections::HashSet<usize> = core.iter().copied().collect();
    let rest: Vec<usize> = (0..n).filter(|i| !in_core.contains(i)).collect();
    if !rest.is_empty() && !clusters.is_empty() {
        let snapshot = clusters.clone();
        for i in rest {
            let near = (0..snapshot.len()).min_by(|&a, &b| link(&[i], &snapshot[a]).total_cmp(&link(&[i], &snapshot[b]))).unwrap_or(0);
            clusters[near].push(i);
        }
    }
    dissolve_weak(&mut clusters, &vecs, &weight, p);
    if clusters.len() == 1 {
        return one(t);
    }
    // number speakers by first appearance
    let mut label = vec![0usize; n];
    for (ci, c) in clusters.iter().enumerate() {
        for &i in c {
            label[i] = ci;
        }
    }
    let mut order: Vec<usize> = Vec::new();
    for &l in &label {
        if !order.contains(&l) {
            order.push(l);
        }
    }
    for (k, c) in ch.iter().enumerate() {
        let sp = order.iter().position(|&o| o == label[k]).unwrap_or(0) as u32;
        for w in &mut t.words[c.clone()] {
            w.speaker = Some(sp);
        }
    }
    t.speakers = (0..order.len()).map(|i| Speaker { name: format!("Speaker {}", i + 1) }).collect();
    order.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::seconds_tick;
    use filmcraft_project::Word;

    /// A synthetic "voice": a pulse train at `f0` through two resonances (formants), with a slow
    /// syllable envelope.
    fn voice(f0: f32, formants: [(f32, f32); 2], secs: f32, seed: u32) -> Vec<f32> {
        let n = (secs * 16_000.0) as usize;
        let mut out = vec![0f32; n];
        let mut phase = 0f32;
        let mut st = [[0f32; 2]; 2];
        let mut rng = seed;
        for (i, o) in out.iter_mut().enumerate() {
            let t = i as f32 / 16_000.0;
            let jitter = 1.0 + 0.03 * (2.0 * std::f32::consts::PI * 5.0 * t).sin();
            phase += f0 * jitter / 16_000.0;
            let mut x = if phase >= 1.0 {
                phase -= 1.0;
                1.0
            } else {
                0.0
            };
            rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            x += ((rng >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.02;
            let mut y = 0f32;
            for (k, (fc, bw)) in formants.iter().enumerate() {
                let r = (-std::f32::consts::PI * bw / 16_000.0).exp();
                let a1 = 2.0 * r * (2.0 * std::f32::consts::PI * fc / 16_000.0).cos();
                let a2 = -r * r;
                let v = x + a1 * st[k][0] + a2 * st[k][1];
                st[k][1] = st[k][0];
                st[k][0] = v;
                y += v;
            }
            let env = (std::f32::consts::PI * (t * 4.0).fract()).sin().max(0.0);
            *o = y * env * 0.05;
        }
        out
    }

    #[test]
    fn two_synthetic_voices_are_told_apart() {
        let a = |s| voice(110.0, [(600.0, 90.0), (1100.0, 120.0)], 2.0, s);
        let b = |s| voice(230.0, [(400.0, 80.0), (2600.0, 150.0)], 2.0, s);
        let silence = vec![0f32; 8000];
        let turns = [true, false, true, true, false, false, true, false];
        let mut audio = Vec::new();
        let mut words = Vec::new();
        for (k, &is_a) in turns.iter().enumerate() {
            let t0 = audio.len() as f64 / 16_000.0;
            audio.extend(if is_a { a(k as u32) } else { b(k as u32) });
            // four 0.5 s "words" per turn
            for w in 0..4 {
                let s = t0 + w as f64 * 0.5;
                words.push(Word::new(format!("w{k}.{w}"), seconds_tick(s), seconds_tick(s + 0.45)));
            }
            audio.extend(&silence);
        }
        let mut t = Transcript { words, ..Default::default() };
        let n = diarize(&audio, &mut t, &Params::default());
        assert_eq!(n, 2);
        for (k, &is_a) in turns.iter().enumerate() {
            let want = if is_a { 0 } else { 1 };
            for w in &t.words[k * 4..k * 4 + 4] {
                assert_eq!(w.speaker, Some(want), "turn {k}");
            }
        }
        assert_eq!(t.speakers[1].name, "Speaker 2");
        t.check().unwrap();
    }

    #[test]
    fn one_voice_is_one_speaker() {
        let audio = voice(140.0, [(500.0, 90.0), (1500.0, 120.0)], 12.0, 1);
        let words = (0..20).map(|i| Word::new("x", seconds_tick(i as f64 * 0.6), seconds_tick(i as f64 * 0.6 + 0.4))).collect();
        let mut t = Transcript { words, ..Default::default() };
        assert_eq!(diarize(&audio, &mut t, &Params::default()), 1);
        assert!(t.words.iter().all(|w| w.speaker == Some(0)));
    }

    #[test]
    fn chunks_split_at_pauses_and_join_short_ones() {
        let w = |a: f64, b: f64| Word::new("x", seconds_tick(a), seconds_tick(b));
        let t = Transcript { words: vec![w(0.0, 0.5), w(0.5, 1.0), w(2.0, 2.2), w(3.0, 3.6), w(3.6, 4.4)], ..Default::default() };
        assert_eq!(chunks(&t, &Params::default()), vec![0..3, 3..5]);
    }

    /// Three voices with room for two: the two closest voices share a speaker, the third keeps its
    /// own.
    #[test]
    fn max_speakers_merges_the_closest_voices() {
        let a = |s| voice(110.0, [(600.0, 90.0), (1100.0, 120.0)], 2.0, s);
        let a2 = |s| voice(118.0, [(620.0, 90.0), (1150.0, 120.0)], 2.0, s);
        let b = |s| voice(230.0, [(400.0, 80.0), (2600.0, 150.0)], 2.0, s);
        let silence = vec![0f32; 8000];
        let turns = [0, 2, 1, 0, 2, 1, 0, 2, 1];
        let mut audio = Vec::new();
        let mut words = Vec::new();
        for (k, &v) in turns.iter().enumerate() {
            let t0 = audio.len() as f64 / 16_000.0;
            audio.extend(match v {
                0 => a(k as u32),
                1 => a2(k as u32),
                _ => b(k as u32),
            });
            for w in 0..4 {
                let s = t0 + w as f64 * 0.5;
                words.push(Word::new(format!("w{k}.{w}"), seconds_tick(s), seconds_tick(s + 0.45)));
            }
            audio.extend(&silence);
        }
        let mut t = Transcript { words, ..Default::default() };
        let n = diarize(&audio, &mut t, &Params { max_speakers: 2, ..Params::default() });
        assert_eq!(n, 2);
        let sp = |k: usize| t.words[k * 4].speaker;
        // the two low voices together, the high one apart
        assert_eq!(sp(0), sp(2));
        assert_ne!(sp(0), sp(1));
        for (k, &v) in turns.iter().enumerate() {
            assert_eq!(sp(k), if v == 2 { sp(1) } else { sp(0) }, "turn {k}");
        }
    }

    /// More turns than can be clustered are joined into longer chunks instead (no work beyond the
    /// cap, and no failure).
    #[test]
    fn excessive_turns_fall_back_without_clustering() {
        let words = (0..=MAX_CLUSTER_CHUNKS).map(|i| Word::new("x", seconds_tick(i as f64 * 2.0), seconds_tick(i as f64 * 2.0 + 1.0))).collect();
        let mut t = Transcript { words, ..Default::default() };
        assert_eq!(diarize(&[], &mut t, &Params::default()), 1);
        assert!(t.words.iter().all(|word| word.speaker == Some(0)));
    }
}
