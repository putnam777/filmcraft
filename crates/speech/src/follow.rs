//! Models that follow the newest commit of a Hugging Face repository at run time (Parakeet).
//!
//! The catalogue still pins one commit's files ([`crate::models::ModelInfo::files`]): they are
//! the fallback when the Hugging Face API cannot be reached and no newer commit is installed.
//! Otherwise the app asks the API for the newest commit of [`Follow::branch`]. Its answer gives
//! each file's size and hash: the SHA-256 for files kept in Git LFS, the Git blob id for small
//! files. Files that changed are downloaded from that commit (a commit never changes), each is
//! checked against those hashes, and only then are they swapped in, together with
//! `snapshot.json`, which records the commit and hashes. The files they replace stay as
//! `<name>.prev`, listed in `update.json`, until the new model has loaded: then
//! [`keep`] deletes them, or [`undo`] puts them back.

use std::path::Path;

use serde::{Deserialize, Serialize};
use sha1::Digest as _;

use crate::SpeechError;

/// A model whose files follow the newest commit of a Hugging Face branch.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Follow {
    /// The Hugging Face repository, `owner/name`.
    pub repo: &'static str,
    /// The branch whose newest commit is used.
    pub branch: &'static str,
    /// The commit the catalogue's own files are pinned to.
    pub pinned: &'static str,
}

/// The hash Hugging Face publishes for a file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileHash {
    /// SHA-256 of the contents (files kept in Git LFS).
    Sha256(String),
    /// The Git blob id: SHA-1 of `blob <size>\0` and the contents (small files).
    GitBlob(String),
}

/// One file of a [`Snapshot`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotFile {
    pub name: String,
    pub size: u64,
    pub hash: FileHash,
}

/// The files of a model at one commit.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Snapshot {
    pub commit: String,
    pub files: Vec<SnapshotFile>,
}

/// The snapshot in use, in the model folder.
pub const SNAPSHOT: &str = "snapshot.json";
/// An update swapped in but not yet kept or undone, in the model folder.
const PENDING: &str = "update.json";
const PREV: &str = ".prev";
/// The commit of the last update that was undone, in the model folder: it is not tried again.
const REJECTED: &str = "rejected-commit";

/// What [`PENDING`] records: each swapped-in file, and whether a `<name>.prev` holds the file
/// it replaced.
#[derive(Debug, Default, Serialize, Deserialize)]
struct Pending {
    files: Vec<(String, bool)>,
}

/// The Hugging Face API address that answers with the newest commit of `f` and its files.
pub fn api_url(f: &Follow) -> String {
    format!("https://huggingface.co/api/models/{}/revision/{}?blobs=true", f.repo, f.branch)
}

/// Where file `name` of `commit` downloads from.
pub fn file_url(f: &Follow, commit: &str, name: &str) -> String {
    format!("https://huggingface.co/{}/resolve/{commit}/{name}", f.repo)
}

fn is_hex(s: &str, len: usize) -> bool {
    s.len() == len && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// The snapshot of the files `names` in an answer from [`api_url`].
pub fn parse(json: &str, names: &[&str]) -> Result<Snapshot, SpeechError> {
    #[derive(Deserialize)]
    struct Answer {
        sha: String,
        siblings: Vec<Sibling>,
    }
    #[derive(Deserialize)]
    struct Sibling {
        rfilename: String,
        #[serde(rename = "blobId")]
        blob_id: Option<String>,
        size: Option<u64>,
        lfs: Option<Lfs>,
    }
    #[derive(Deserialize)]
    struct Lfs {
        sha256: String,
        size: u64,
    }
    let bad = |what: String| SpeechError::Download(format!("Hugging Face API: {what}"));
    let answer: Answer = serde_json::from_str(json).map_err(|e| bad(e.to_string()))?;
    if !is_hex(&answer.sha, 40) {
        return Err(bad(format!("not a commit id: {:?}", answer.sha)));
    }
    let mut files = Vec::with_capacity(names.len());
    for &name in names {
        if !crate::models::valid_name(name) {
            return Err(bad(format!("invalid file name {name:?}")));
        }
        let s = answer.siblings.iter().find(|s| s.rfilename == name).ok_or_else(|| bad(format!("commit {} has no {name}", answer.sha)))?;
        let (size, hash) = match (&s.lfs, &s.blob_id, s.size) {
            (Some(lfs), _, _) if is_hex(&lfs.sha256, 64) => (lfs.size, FileHash::Sha256(lfs.sha256.to_ascii_lowercase())),
            (None, Some(blob), Some(size)) if is_hex(blob, 40) => (size, FileHash::GitBlob(blob.to_ascii_lowercase())),
            _ => return Err(bad(format!("no usable hash for {name}"))),
        };
        files.push(SnapshotFile { name: name.into(), size, hash });
    }
    Ok(Snapshot { commit: answer.sha.to_ascii_lowercase(), files })
}

/// Hashes contents the way a [`FileHash`] names them.
enum Hasher {
    Sha256(sha2::Sha256),
    GitBlob(sha1::Sha1),
}

impl Hasher {
    fn new(hash: &FileHash, size: u64) -> Self {
        match hash {
            FileHash::Sha256(_) => Hasher::Sha256(sha2::Sha256::new()),
            FileHash::GitBlob(_) => {
                let mut h = sha1::Sha1::new();
                h.update(format!("blob {size}\0").as_bytes());
                Hasher::GitBlob(h)
            }
        }
    }

    fn update(&mut self, bytes: &[u8]) {
        match self {
            Hasher::Sha256(h) => h.update(bytes),
            Hasher::GitBlob(h) => h.update(bytes),
        }
    }

    /// Whether the contents hashed so far are the ones `hash` names.
    fn matches(self, hash: &FileHash) -> bool {
        let got: String = match self {
            Hasher::Sha256(h) => h.finalize().iter().map(|b| format!("{b:02x}")).collect(),
            Hasher::GitBlob(h) => h.finalize().iter().map(|b| format!("{b:02x}")).collect(),
        };
        match hash {
            FileHash::Sha256(want) | FileHash::GitBlob(want) => got.eq_ignore_ascii_case(want),
        }
    }
}

/// The file at `path` has the size and hash `f` records.
pub fn matches(path: &Path, f: &SnapshotFile) -> bool {
    if !std::fs::metadata(path).is_ok_and(|m| m.is_file() && m.len() == f.size) {
        return false;
    }
    let Ok(mut input) = std::fs::File::open(path) else { return false };
    let mut hasher = Hasher::new(&f.hash, f.size);
    let mut buf = vec![0u8; 1 << 20];
    loop {
        match std::io::Read::read(&mut input, &mut buf) {
            Ok(0) => break,
            Ok(n) => hasher.update(&buf[..n]),
            Err(_) => return false,
        }
    }
    hasher.matches(&f.hash)
}

/// The snapshot recorded in `dir`, if any.
pub fn read(dir: &Path) -> Option<Snapshot> {
    serde_json::from_slice(&std::fs::read(dir.join(SNAPSHOT)).ok()?).ok()
}

/// The snapshot in `dir` when it covers every file of `names` and each file matches it.
pub fn installed(dir: &Path, names: &[&str]) -> Option<Snapshot> {
    let snap = read(dir)?;
    let all = names.iter().all(|&n| snap.files.iter().any(|f| f.name == n && crate::models::valid_name(n) && matches(&dir.join(n), f)));
    all.then_some(snap)
}

/// `commit` was installed once and did not load ([`undo`]).
pub fn rejected(dir: &Path, commit: &str) -> bool {
    std::fs::read_to_string(dir.join(REJECTED)).is_ok_and(|c| c.trim() == commit)
}

/// An update is swapped in and waits for [`keep`] or [`undo`].
pub fn pending(dir: &Path) -> bool {
    dir.join(PENDING).is_file()
}

/// The newest commit of `f` and the hashes of its files `names`, from the Hugging Face API.
#[cfg(feature = "download")]
pub fn latest(f: &Follow, names: &[&str]) -> Result<Snapshot, SpeechError> {
    let url = api_url(f);
    let resp = crate::models::agent().get(&url).call().map_err(|e| SpeechError::Download(format!("{url}: {e}")))?;
    let json = resp.into_body().read_to_string().map_err(|e| SpeechError::Download(format!("{url}: {e}")))?;
    parse(&json, names)
}

/// Make `dir` hold `snap`. Files that already match stay; the others download from `snap`'s
/// commit into `<name>.part` and are checked against its hashes. Only when all of them are here
/// are they swapped in, with the file each replaces kept as `<name>.prev`. Returns whether
/// files were replaced: then call [`keep`] once the model loads, or [`undo`].
#[cfg(feature = "download")]
pub fn install(dir: &Path, f: &Follow, snap: &Snapshot, progress: crate::models::DownloadProgress) -> Result<bool, SpeechError> {
    use std::io::{Read, Write};
    if let Some(bad) = snap.files.iter().find(|s| !crate::models::valid_name(&s.name)) {
        return Err(SpeechError::Download(format!("invalid model artifact name: {:?}", bad.name)));
    }
    std::fs::create_dir_all(dir)?;
    let todo: Vec<&SnapshotFile> = snap.files.iter().filter(|s| !matches(&dir.join(&s.name), s)).collect();
    if todo.is_empty() {
        if read(dir).as_ref() != Some(snap) {
            write_json(&dir.join(SNAPSHOT), snap)?;
        }
        return Ok(false);
    }
    let total: u64 = todo.iter().map(|s| s.size).sum();
    let agent = crate::models::agent();
    let mut done = 0u64;
    let parts = |todo: &[&SnapshotFile]| {
        for s in todo {
            let _ = std::fs::remove_file(dir.join(format!("{}.part", s.name)));
        }
    };
    for s in &todo {
        let url = file_url(f, &snap.commit, &s.name);
        let part = dir.join(format!("{}.part", s.name));
        let fail = |e: String| {
            parts(&todo);
            SpeechError::Download(e)
        };
        let resp = agent.get(&url).call().map_err(|e| fail(format!("{url}: {e}")))?;
        let mut body = resp.into_body();
        let mut reader = body.as_reader();
        let mut out = std::io::BufWriter::new(std::fs::File::create(&part)?);
        let mut hasher = Hasher::new(&s.hash, s.size);
        let mut buf = vec![0u8; 1 << 20];
        let mut got = 0u64;
        loop {
            let n = reader.read(&mut buf).map_err(|e| fail(format!("{}: {e}", s.name)))?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
            out.write_all(&buf[..n])?;
            got += n as u64;
            if !progress(done + got, total, &s.name) {
                drop(out);
                parts(&todo);
                return Err(SpeechError::Cancelled);
            }
        }
        out.flush()?;
        drop(out);
        if got != s.size || !hasher.matches(&s.hash) {
            return Err(fail(format!("{}: commit {} does not match the size and hash Hugging Face lists ({got} of {} bytes)", s.name, snap.commit, s.size)));
        }
        done += s.size;
    }
    // everything is downloaded and checked
    let names: Vec<&str> = todo.iter().map(|s| s.name.as_str()).collect();
    swap(dir, &names, snap)?;
    Ok(true)
}

/// Swap the checked `<name>.part` of each of `names` into place with `snap` as the snapshot:
/// the files they replace become `<name>.prev`, listed in `update.json` for [`keep`] or [`undo`].
#[cfg(any(feature = "download", test))]
fn swap(dir: &Path, names: &[&str], snap: &Snapshot) -> Result<(), SpeechError> {
    let mut record = Pending::default();
    for &name in names.iter().chain(&[SNAPSHOT]) {
        let dest = dir.join(name);
        let had = dest.is_file();
        if had {
            std::fs::rename(&dest, dir.join(format!("{name}{PREV}")))?;
        }
        record.files.push((name.to_string(), had));
    }
    write_json(&dir.join(PENDING), &record)?;
    for name in names {
        std::fs::rename(dir.join(format!("{name}.part")), dir.join(name))?;
    }
    write_json(&dir.join(SNAPSHOT), snap)?;
    Ok(())
}

#[cfg(any(feature = "download", test))]
fn write_json(path: &Path, value: &impl Serialize) -> Result<(), SpeechError> {
    let json = serde_json::to_vec_pretty(value).map_err(|e| SpeechError::Io(e.to_string()))?;
    let part = path.with_extension("json.part");
    std::fs::write(&part, json)?;
    std::fs::rename(&part, path)?;
    Ok(())
}

fn read_pending(dir: &Path) -> Option<Pending> {
    serde_json::from_slice(&std::fs::read(dir.join(PENDING)).ok()?).ok()
}

/// Keep a pending update: delete the files it replaced.
pub fn keep(dir: &Path) -> Result<(), SpeechError> {
    let Some(p) = read_pending(dir) else { return Ok(()) };
    for (name, had) in &p.files {
        if *had && crate::models::valid_name(name) {
            let _ = std::fs::remove_file(dir.join(format!("{name}{PREV}")));
        }
    }
    std::fs::remove_file(dir.join(PENDING))?;
    Ok(())
}

/// Undo a pending update: put back the files it replaced and delete the ones it added. Its
/// commit is remembered, so [`rejected`] skips it until upstream publishes a newer one.
pub fn undo(dir: &Path) -> Result<(), SpeechError> {
    let Some(p) = read_pending(dir) else { return Ok(()) };
    if let Some(snap) = read(dir) {
        std::fs::write(dir.join(REJECTED), &snap.commit)?;
    }
    for (name, had) in &p.files {
        if !crate::models::valid_name(name) {
            continue;
        }
        let dest = dir.join(name);
        if *had {
            std::fs::rename(dir.join(format!("{name}{PREV}")), &dest)?;
        } else {
            let _ = std::fs::remove_file(&dest);
        }
    }
    std::fs::remove_file(dir.join(PENDING))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const ANSWER: &str = r#"{
        "sha": "47AE16FFE8296C615B38407145D645ADF5F9E8C0",
        "siblings": [
            {"rfilename": "tokens.txt", "blobId": "ce013625030ba8dba906f756967f9e9ca394464a", "size": 6},
            {"rfilename": "model.onnx", "blobId": "d8dd4b01b0c49a1a28e2443d2649e98246a67eaa", "size": 3,
             "lfs": {"sha256": "BA7816BF8F01CFEA414140DE5DAE2223B00361A396177A9CB410FF61F20015AD", "size": 3}}
        ]
    }"#;

    fn snap() -> Snapshot {
        parse(ANSWER, &["model.onnx", "tokens.txt"]).unwrap()
    }

    #[test]
    fn large_files_check_sha256_and_small_files_their_git_blob() {
        let s = snap();
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("model.onnx"), b"abc").unwrap();
        std::fs::write(dir.path().join("tokens.txt"), b"hello\n").unwrap();
        assert!(s.files.iter().all(|f| matches(&dir.path().join(&f.name), f)));
        // same length, other contents
        std::fs::write(dir.path().join("model.onnx"), b"abd").unwrap();
        std::fs::write(dir.path().join("tokens.txt"), b"hellO\n").unwrap();
        assert!(s.files.iter().all(|f| !matches(&dir.path().join(&f.name), f)));
    }

    #[test]
    fn answers_without_a_commit_or_a_file_are_refused() {
        assert!(parse(&ANSWER.replace("47AE16FFE8296C615B38407145D645ADF5F9E8C0", "main"), &["tokens.txt"]).is_err());
        assert!(parse(ANSWER, &["missing.onnx"]).is_err());
        assert!(parse(ANSWER, &["../tokens.txt"]).is_err());
    }

    /// Model folder with the files of an earlier version, and the new files downloaded as `.part`.
    fn staged() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("model.onnx"), b"old").unwrap();
        std::fs::write(dir.path().join("model.onnx.part"), b"abc").unwrap();
        std::fs::write(dir.path().join("tokens.txt.part"), b"hello\n").unwrap();
        swap(dir.path(), &["model.onnx", "tokens.txt"], &snap()).unwrap();
        dir
    }

    #[test]
    fn a_kept_update_is_installed_and_tidied() {
        let dir = staged();
        let d = dir.path();
        assert!(pending(d) && installed(d, &["model.onnx", "tokens.txt"]).is_some());
        keep(d).unwrap();
        assert!(!pending(d) && installed(d, &["model.onnx", "tokens.txt"]).is_some());
        assert!(!d.join("model.onnx.prev").exists());
    }

    #[test]
    fn an_undone_update_restores_the_earlier_files_and_is_not_tried_again() {
        let dir = staged();
        let d = dir.path();
        undo(d).unwrap();
        assert!(!pending(d));
        assert_eq!(std::fs::read(d.join("model.onnx")).unwrap(), b"old");
        // added by the update, so removed with it; no snapshot is left to claim the old files
        assert!(!d.join("tokens.txt").exists() && read(d).is_none());
        assert!(rejected(d, &snap().commit) && !rejected(d, "ed5d745623472f97cfc2e6c2916ee248798fc5a8"));
    }
}
