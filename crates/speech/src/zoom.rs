//! Speaker names from a Zoom transcript (`*.transcript.vtt`, the "Audio transcript" of a Zoom
//! recording): each cue reads `Name: text`. Zoom knows who spoke because every participant is on
//! their own connection, which is more reliable than telling voices apart, and it knows their
//! names. [`label`] gives every word of a transcript the speaker of the Zoom cue it falls in.

use filmcraft_project::{Speaker, Transcript};
use filmcraft_time::TICKS_PER_SECOND;

/// A word this far (seconds) from every cue takes the previous word's speaker.
const NEAR: f64 = 3.0;
/// Share of the words that must fall in or near a cue for the file to be taken as this
/// recording's transcript.
const MIN_MATCH: f64 = 0.8;

/// One cue: start and end in seconds, speaker name.
#[derive(Clone, Debug, PartialEq)]
pub struct Cue {
    pub start: f64,
    pub end: f64,
    pub name: String,
}

fn seconds(s: &str) -> Option<f64> {
    // hh:mm:ss.mmm or mm:ss.mmm
    let parts: Vec<&str> = s.trim().split(':').collect();
    let (h, m, sec) = match parts.as_slice() {
        [h, m, s] => (h.parse::<f64>().ok()?, m.parse::<f64>().ok()?, s.replace(',', ".").parse::<f64>().ok()?),
        [m, s] => (0.0, m.parse::<f64>().ok()?, s.replace(',', ".").parse::<f64>().ok()?),
        _ => return None,
    };
    Some(h * 3600.0 + m * 60.0 + sec)
}

/// The cues of a WebVTT file that name their speaker (`Name: text`), in time order.
pub fn cues(vtt: &str) -> Vec<Cue> {
    let mut out = Vec::new();
    let text = vtt.replace("\r\n", "\n");
    for block in text.split("\n\n") {
        let lines: Vec<&str> = block.lines().collect();
        let Some(k) = lines.iter().position(|l| l.contains("-->")) else { continue };
        let mut times = lines[k].split("-->");
        let (Some(a), Some(b)) = (times.next().and_then(seconds), times.next().and_then(|t| seconds(t.split_whitespace().next().unwrap_or("")))) else {
            continue;
        };
        let body = lines[k + 1..].join(" ");
        let Some((name, _)) = body.split_once(": ") else { continue };
        let name = name.trim();
        // a speaker label, not a sentence with a colon in it
        if name.is_empty() || name.chars().count() > 60 || name.split_whitespace().count() > 6 {
            continue;
        }
        out.push(Cue { start: a, end: b.max(a), name: name.to_string() });
    }
    out.sort_by(|x, y| x.start.total_cmp(&y.start));
    out
}

/// Label the words of `t` (times in the recording's media time) with the speakers of `vtt`.
/// Returns the number of speakers, or None (and leaves `t` as it was) when the file names no
/// speakers or fewer than 80 % of the words fall in or near its cues (not this recording's).
pub fn label(t: &mut Transcript, vtt: &str) -> Option<usize> {
    let cues = cues(vtt);
    if cues.is_empty() || t.words.is_empty() {
        return None;
    }
    let starts: Vec<f64> = cues.iter().map(|c| c.start).collect();
    let at = |s: f64| -> (usize, f64) {
        let i = starts.partition_point(|&x| x <= s);
        let mut best = (0usize, f64::INFINITY);
        for j in [i.saturating_sub(1), i] {
            if let Some(c) = cues.get(j) {
                let d = if c.start <= s && s <= c.end { 0.0 } else { (s - c.start).abs().min((s - c.end).abs()) };
                if d < best.1 {
                    best = (j, d);
                }
            }
        }
        best
    };
    let mut names: Vec<String> = Vec::new();
    let mut labels: Vec<Option<usize>> = Vec::with_capacity(t.words.len());
    let mut matched = 0usize;
    for w in &t.words {
        let mid = (w.start.0 + w.end.0) as f64 / 2.0 / TICKS_PER_SECOND as f64;
        let (j, d) = at(mid);
        if d <= NEAR {
            matched += 1;
            let name = &cues[j].name;
            let k = names.iter().position(|n| n == name).unwrap_or_else(|| {
                names.push(name.clone());
                names.len() - 1
            });
            labels.push(Some(k));
        } else {
            labels.push(None);
        }
    }
    if (matched as f64) < MIN_MATCH * t.words.len() as f64 {
        return None;
    }
    // words far from every cue keep the speaker before them (the first ones, the one after)
    let first = labels.iter().flatten().next().copied().unwrap_or(0);
    let mut prev = first;
    for (w, l) in t.words.iter_mut().zip(labels) {
        let k = l.unwrap_or(prev);
        w.speaker = Some(k as u32);
        prev = k;
    }
    t.speakers = names.into_iter().map(|name| Speaker { name }).collect();
    Some(t.speakers.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::seconds_tick;
    use filmcraft_project::Word;

    const VTT: &str = "WEBVTT\n\n1\n00:00:01.000 --> 00:00:02.500\nJosh Putnam: Hey, man.\n\n2\n00:00:02.800 --> 00:00:04.000\nBrendan: Hey, Josh. How you doing?\n\n3\n00:00:04.200 --> 00:00:06.000\nJosh Putnam: Good: thanks.\n";

    fn words(times: &[(f64, f64)]) -> Transcript {
        let words = times.iter().enumerate().map(|(i, &(a, b))| Word::new(format!("w{i}"), seconds_tick(a), seconds_tick(b))).collect();
        Transcript { words, ..Default::default() }
    }

    #[test]
    fn cues_read_names_and_times() {
        let c = cues(VTT);
        assert_eq!(c.len(), 3);
        assert_eq!(c[1], Cue { start: 2.8, end: 4.0, name: "Brendan".into() });
        // "Good: thanks." keeps its speaker, not "Good"
        assert_eq!(c[2].name, "Josh Putnam");
    }

    #[test]
    fn words_take_the_speaker_of_their_cue() {
        let mut t = words(&[(1.1, 1.5), (1.6, 2.2), (2.9, 3.2), (3.3, 3.9), (4.3, 4.8), (5.0, 5.5)]);
        assert_eq!(label(&mut t, VTT), Some(2));
        let names: Vec<&str> = t.speakers.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, ["Josh Putnam", "Brendan"]);
        let sp: Vec<u32> = t.words.iter().map(|w| w.speaker.unwrap()).collect();
        assert_eq!(sp, [0, 0, 1, 1, 0, 0]);
    }

    #[test]
    fn another_recordings_transcript_is_not_used() {
        // the words are an hour later than every cue
        let mut t = words(&[(3601.0, 3601.5), (3602.0, 3602.5), (3603.0, 3603.5)]);
        t.words[0].speaker = Some(7);
        assert_eq!(label(&mut t, VTT), None);
        assert_eq!(t.words[0].speaker, Some(7), "left as it was");
        assert_eq!(label(&mut words(&[(1.0, 1.2)]), "WEBVTT\n\n1\n00:00:01.000 --> 00:00:02.000\nno speaker here\n"), None);
    }
}
