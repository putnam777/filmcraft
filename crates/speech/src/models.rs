//! The speech model catalogue and the model store.
//!
//! Models are downloaded on first use, after the user confirms (the dialog shows the size, the
//! source URL and the licence), into `<data dir>/models/<id>/`. They are never bundled with
//! FilmCraft or committed to the repository. Every file is pinned to a Hugging Face revision of
//! OpenAI's own repositories and checked against its SHA-256 before it is used.
//!
//! A model can also come as pinned archives (ONNX Runtime, for Parakeet, from a versioned GitHub
//! release): each archive is checked against its SHA-256, the files the model needs are unpacked
//! and each checked against its own SHA-256, and the archive is deleted.
//!
//! Parakeet's own files follow the newest commit of sherpa-onnx's Hugging Face repository at run
//! time, checked against the hashes Hugging Face lists for that commit; the pinned files are the
//! fallback when it cannot be reached ([`crate::follow`]).
//!
//! Licence: OpenAI released the Whisper code and model weights under the MIT licence
//! (<https://github.com/openai/whisper/blob/main/LICENSE>); the safetensors conversions OpenAI
//! publishes at `huggingface.co/openai/whisper-*` are labelled Apache-2.0. Both are permissive.

use std::path::{Path, PathBuf};

use serde::Serialize;
use sha2::Digest;

use crate::follow::{self, Follow};

/// One file of a model.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct ModelFile {
    pub name: &'static str,
    pub url: &'static str,
    pub sha256: &'static str,
    pub size: u64,
}

/// One file unpacked from an [`Archive`]: its path inside the archive, the name it gets in the
/// model folder, and its pinned SHA-256 and size.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Member {
    pub path: &'static str,
    pub name: &'static str,
    pub sha256: &'static str,
    pub size: u64,
}

/// How an [`Archive`] is compressed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Compression {
    Bzip2,
    Gzip,
}

/// A pinned archive of a model, of which only `members` are kept.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Archive {
    pub file: ModelFile,
    pub compression: Compression,
    pub members: &'static [Member],
}

/// The recogniser a model runs on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Engine {
    Whisper,
    Parakeet,
}

/// A downloadable speech model.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct ModelInfo {
    pub id: &'static str,
    pub name: &'static str,
    /// Recognises languages other than English (and detects the language).
    pub multilingual: bool,
    pub description: &'static str,
    pub license: &'static str,
    pub license_url: &'static str,
    pub author: &'static str,
    /// Human-readable source page.
    pub source: &'static str,
    pub files: &'static [ModelFile],
    pub archives: &'static [Archive],
    pub engine: Engine,
    /// Follow the newest commit of a Hugging Face repository at run time; `files` pin the
    /// fallback (see [`crate::follow`]).
    pub follow: Option<Follow>,
}

impl ModelInfo {
    /// Bytes to download.
    pub fn size(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum::<u64>() + self.archives.iter().map(|a| a.file.size).sum::<u64>()
    }
}

const LICENSE: &str = "MIT (OpenAI Whisper weights); Hugging Face conversion: Apache-2.0";
const LICENSE_URL: &str = "https://github.com/openai/whisper/blob/main/LICENSE";
const AUTHOR: &str = "OpenAI";

macro_rules! hf {
    ($repo:literal, $rev:literal, $name:literal, $sha:literal, $size:expr) => {
        ModelFile { name: $name, url: concat!("https://huggingface.co/openai/", $repo, "/resolve/", $rev, "/", $name), sha256: $sha, size: $size }
    };
}

const TOKENIZER_MULTI: &str = "27fc476bfe7f17299480be2273fc0608e4d5a99aba2ab5dec5374b4482d1a566";

static CATALOGUE: &[ModelInfo] = &[
    ModelInfo {
        id: "whisper-tiny",
        name: "Whisper tiny (multilingual)",
        multilingual: true,
        description: "39 M parameters. Fastest; fine for clear speech, rough on noisy audio.",
        license: LICENSE,
        license_url: LICENSE_URL,
        author: AUTHOR,
        source: "https://huggingface.co/openai/whisper-tiny",
        files: &[
            hf!(
                "whisper-tiny",
                "169d4a4341b33bc18d8881c4b69c2e104e1cc0af",
                "config.json",
                "ffdccec4f3211f4c63310f2b7098f309fe70f3952cedc5e4d11e43f5b2379b98",
                1983
            ),
            hf!(
                "whisper-tiny",
                "169d4a4341b33bc18d8881c4b69c2e104e1cc0af",
                "generation_config.json",
                "a5d5325911f16e74001a72fa13d6e208eee51548f994646de1f4b4cc8b35b512",
                3747
            ),
            hf!(
                "whisper-tiny",
                "169d4a4341b33bc18d8881c4b69c2e104e1cc0af",
                "tokenizer.json",
                "27fc476bfe7f17299480be2273fc0608e4d5a99aba2ab5dec5374b4482d1a566",
                2480466
            ),
            hf!(
                "whisper-tiny",
                "169d4a4341b33bc18d8881c4b69c2e104e1cc0af",
                "model.safetensors",
                "7ebd0e69e78190ffe1438491fa05cc1f5c1aa3a4c4db3bc1723adbb551ea2395",
                151061672
            ),
        ],
        archives: &[],
        engine: Engine::Whisper,
        follow: None,
    },
    ModelInfo {
        id: "whisper-base",
        name: "Whisper base (multilingual)",
        multilingual: true,
        description: "74 M parameters. The default: a good balance of speed and accuracy.",
        license: LICENSE,
        license_url: LICENSE_URL,
        author: AUTHOR,
        source: "https://huggingface.co/openai/whisper-base",
        files: &[
            hf!(
                "whisper-base",
                "e37978b90ca9030d5170a5c07aadb050351a65bb",
                "config.json",
                "a153c53883a6799b6f056b4a8d1a515c9926d03994682ba88a7616618d7da0c1",
                1983
            ),
            hf!(
                "whisper-base",
                "e37978b90ca9030d5170a5c07aadb050351a65bb",
                "generation_config.json",
                "444b3f636d2fff89dd9ecf549e2a085b61f7ff0fa0246d4628bac6a3b8cc9ba4",
                3807
            ),
            hf!(
                "whisper-base",
                "e37978b90ca9030d5170a5c07aadb050351a65bb",
                "tokenizer.json",
                "27fc476bfe7f17299480be2273fc0608e4d5a99aba2ab5dec5374b4482d1a566",
                2480466
            ),
            hf!(
                "whisper-base",
                "e37978b90ca9030d5170a5c07aadb050351a65bb",
                "model.safetensors",
                "07cadb9f25677c8d50df603e66a98fbd842cce45047139baeb16e6219a1e807b",
                290403936
            ),
        ],
        archives: &[],
        engine: Engine::Whisper,
        follow: None,
    },
    ModelInfo {
        id: "whisper-small",
        name: "Whisper small (multilingual)",
        multilingual: true,
        description: "244 M parameters. Most accurate here; about 4× slower than base.",
        license: LICENSE,
        license_url: LICENSE_URL,
        author: AUTHOR,
        source: "https://huggingface.co/openai/whisper-small",
        files: &[
            hf!(
                "whisper-small",
                "973afd24965f72e36ca33b3055d56a652f456b4d",
                "config.json",
                "e6a2b489da1b5aed65a8eb8d1e7466fa867ad5643a8bc138ba708bd56b2875c4",
                1967
            ),
            hf!(
                "whisper-small",
                "973afd24965f72e36ca33b3055d56a652f456b4d",
                "generation_config.json",
                "71565b8ef50d0bf7a1193ed4bbed195b94e70c18894d81bba2f1233dcec3ab53",
                3868
            ),
            hf!(
                "whisper-small",
                "973afd24965f72e36ca33b3055d56a652f456b4d",
                "tokenizer.json",
                "27fc476bfe7f17299480be2273fc0608e4d5a99aba2ab5dec5374b4482d1a566",
                2480466
            ),
            hf!(
                "whisper-small",
                "973afd24965f72e36ca33b3055d56a652f456b4d",
                "model.safetensors",
                "1d7734884874f1a1513ed9aa760a4f8e97aaa02fd6d93a3a85d27b2ae9ca596b",
                966995080
            ),
        ],
        archives: &[],
        engine: Engine::Whisper,
        follow: None,
    },
];

/// Whether this build runs Parakeet here: the `parakeet` feature, on a platform ONNX Runtime is
/// pinned for (macOS on Apple silicon, Linux x86-64; Microsoft publishes no 1.29 build for Intel Macs).
pub const PARAKEET_PLATFORM: bool =
    cfg!(all(feature = "parakeet", any(all(target_os = "macos", target_arch = "aarch64"), all(target_os = "linux", target_arch = "x86_64"))));

/// The id of the Parakeet model.
pub const PARAKEET: &str = "parakeet-tdt-0.6b-v3";

/// The default model: Parakeet where this build runs it (much faster), else Whisper base.
pub const DEFAULT_MODEL: &str = if PARAKEET_PLATFORM { PARAKEET } else { "whisper-base" };

const PARAKEET_LICENSE: &str = "CC BY 4.0 (NVIDIA parakeet-tdt-0.6b-v3 weights; ONNX export by sherpa-onnx, Apache-2.0); ONNX Runtime: MIT";

macro_rules! gh {
    ($path:literal, $name:literal, $sha:literal, $size:expr) => {
        ModelFile { name: $name, url: concat!("https://github.com/", $path), sha256: $sha, size: $size }
    };
}

/// ONNX Runtime 1.29.0 for this platform (Microsoft's release archives on GitHub). 1.29 or later:
/// with 1.23 this int8 export decodes the ends of segments into nonsense ("higher higher hig").
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
const ONNX_RUNTIME: Archive = Archive {
    file: gh!(
        "microsoft/onnxruntime/releases/download/v1.29.0/onnxruntime-osx-arm64-1.29.0.tgz",
        "onnxruntime.tgz",
        "d0706fc34f315d8c88639d0a8c81f2e09e815f282cabed3493c06a054352cf92",
        41578864
    ),
    compression: Compression::Gzip,
    members: &[
        Member {
            path: "./onnxruntime-osx-arm64-1.29.0/lib/libonnxruntime.1.29.0.dylib",
            name: "libonnxruntime.dylib",
            sha256: "68f6e54e695583adc371aef610ec4abb1ffaa3df656582922de7690f7e2000eb",
            size: 43184400,
        },
        Member {
            path: "./onnxruntime-osx-arm64-1.29.0/LICENSE",
            name: "ONNXRUNTIME-LICENSE.txt",
            sha256: "2f07c72751aed99790b8a4869cf2311df85a860b22ded05fa22803587a48922c",
            size: 1073,
        },
    ],
};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const ONNX_RUNTIME: Archive = Archive {
    file: gh!(
        "microsoft/onnxruntime/releases/download/v1.29.0/onnxruntime-linux-x64-1.29.0.tgz",
        "onnxruntime.tgz",
        "c3fddc4f139a045b0c4902c57410f0694f1c2fdf9b6939fbe38b1aeae7cd14ba",
        11082880
    ),
    compression: Compression::Gzip,
    members: &[
        Member {
            path: "onnxruntime-linux-x64-1.29.0/lib/libonnxruntime.so.1.29.0",
            name: "libonnxruntime.so",
            sha256: "5715f06d8992ca8eeeddcce43df3a7d38f97d537052126f558e912cb312460ca",
            size: 28497752,
        },
        Member {
            path: "onnxruntime-linux-x64-1.29.0/LICENSE",
            name: "ONNXRUNTIME-LICENSE.txt",
            sha256: "2f07c72751aed99790b8a4869cf2311df85a860b22ded05fa22803587a48922c",
            size: 1073,
        },
    ],
};

/// One file of sherpa-onnx's ONNX export of parakeet-tdt-0.6b-v3 (int8), from its Hugging Face
/// repository at a fixed commit. A commit never changes; sherpa-onnx's GitHub release asset
/// (`releases/download/asr-models/…`) is re-uploaded under the same name, which broke its pin.
macro_rules! parakeet_file {
    ($name:literal, $sha:literal, $size:expr) => {
        ModelFile {
            name: $name,
            url: concat!(
                "https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/resolve/",
                "ed5d745623472f97cfc2e6c2916ee248798fc5a8/",
                $name
            ),
            sha256: $sha,
            size: $size,
        }
    };
}

/// parakeet-tdt-0.6b-v3 (int8) as exported to ONNX by sherpa-onnx. Same names and hashes as the
/// files the earlier release archive unpacked, so installs made from it stay installed.
const PARAKEET_FILES: &[ModelFile] = &[
    parakeet_file!("encoder.int8.onnx", "1afbe69c1ffdabee94755f42e4daf1d93549131a3da11356bda84fcef0f2c479", 652282294),
    parakeet_file!("decoder.int8.onnx", "0222a86147299d4dee90edf95b6d13827edb42ad8b7c9cf0b2582f030937c0b5", 11845274),
    parakeet_file!("joiner.int8.onnx", "cbd02f3696e9944970111fb439d9c3fd365a80374565f13f2b9c7007d253fc98", 6355277),
    parakeet_file!("tokens.txt", "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d", 93939),
    parakeet_file!("README.md", "701a3375e3fe77308d280c673d34146162d2f1602b44f97d99086e3f537a1119", 4905),
];

#[cfg(any(all(target_os = "macos", target_arch = "aarch64"), all(target_os = "linux", target_arch = "x86_64")))]
const PARAKEET_ARCHIVES: &[Archive] = &[ONNX_RUNTIME];
#[cfg(not(any(all(target_os = "macos", target_arch = "aarch64"), all(target_os = "linux", target_arch = "x86_64"))))]
const PARAKEET_ARCHIVES: &[Archive] = &[];

const PARAKEET_INFO: ModelInfo = ModelInfo {
    id: PARAKEET,
    name: "Parakeet TDT 0.6B v3 (fast; English + 24 European languages)",
    multilingual: true,
    description: "600 M parameters. Many times faster than Whisper on the CPU, with word times; \
        English and 24 European languages (no language detection result).",
    license: PARAKEET_LICENSE,
    license_url: "https://creativecommons.org/licenses/by/4.0/",
    author: "NVIDIA (weights); sherpa-onnx (ONNX export); Microsoft (ONNX Runtime)",
    source: "https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3",
    files: PARAKEET_FILES,
    archives: PARAKEET_ARCHIVES,
    engine: Engine::Parakeet,
    // New exports reach users at run time (see `crate::follow`); `files` above are the fallback.
    follow: Some(Follow { repo: "csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8", branch: "main", pinned: "ed5d745623472f97cfc2e6c2916ee248798fc5a8" }),
};

/// Every model this build offers: the Whisper models, and Parakeet where this build runs it.
pub fn catalogue() -> &'static [ModelInfo] {
    static ALL: std::sync::OnceLock<Vec<ModelInfo>> = std::sync::OnceLock::new();
    ALL.get_or_init(|| {
        let mut v = CATALOGUE.to_vec();
        if PARAKEET_PLATFORM {
            v.insert(0, PARAKEET_INFO);
        }
        v
    })
}

pub fn find(id: &str) -> Option<&'static ModelInfo> {
    catalogue().iter().find(|m| m.id == id)
}

/// Where model `m` lives under `models_dir`.
pub fn model_dir(models_dir: &Path, m: &ModelInfo) -> PathBuf {
    models_dir.join(m.id)
}

pub(crate) fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && !name.contains(['/', '\\'])
        && !matches!(name, "." | "..")
        && Path::new(name).components().count() == 1
        && Path::new(name).file_name().is_some_and(|part| part == name)
}

fn valid_file(path: &Path, file: &ModelFile) -> bool {
    valid_artifact(path, file.name, file.sha256, file.size)
}

fn valid_artifact(path: &Path, name: &str, sha256: &str, size: u64) -> bool {
    if !valid_name(name) || !std::fs::metadata(path).is_ok_and(|metadata| metadata.is_file() && metadata.len() == size) {
        return false;
    }
    let Ok(mut input) = std::fs::File::open(path) else { return false };
    let mut hasher = sha2::Sha256::new();
    if std::io::copy(&mut input, &mut hasher).is_err() {
        return false;
    }
    format!("{:x}", hasher.finalize()).eq_ignore_ascii_case(sha256)
}

/// Every file `archive` unpacks is in `dir` and matches its pinned size and SHA-256.
fn archive_installed(dir: &Path, archive: &Archive) -> bool {
    archive.members.iter().all(|m| valid_artifact(&dir.join(m.name), m.name, m.sha256, m.size))
}

fn file_names(m: &ModelInfo) -> Vec<&'static str> {
    m.files.iter().map(|f| f.name).collect()
}

/// `m` follows upstream and `dir` holds a snapshot that covers its files and matches them.
fn snapshot_installed(dir: &Path, m: &ModelInfo) -> bool {
    m.follow.is_some() && follow::installed(dir, &file_names(m)).is_some()
}

/// All files present and matching their pinned size and SHA-256, or, for a model that follows
/// upstream, the size and hash of the commit recorded in its `snapshot.json`.
pub fn installed(models_dir: &Path, m: &ModelInfo) -> bool {
    let d = model_dir(models_dir, m);
    (m.files.iter().all(|f| valid_file(&d.join(f.name), f)) || snapshot_installed(&d, m)) && m.archives.iter().all(|a| archive_installed(&d, a))
}

/// Bytes still to download for `m` (files already present are skipped).
pub fn missing_bytes(models_dir: &Path, m: &ModelInfo) -> u64 {
    let d = model_dir(models_dir, m);
    let files = if snapshot_installed(&d, m) { 0 } else { m.files.iter().filter(|f| !valid_file(&d.join(f.name), f)).map(|f| f.size).sum::<u64>() };
    files + m.archives.iter().filter(|a| !archive_installed(&d, a)).map(|a| a.file.size).sum::<u64>()
}

/// The commit of the files installed for a model that follows upstream: the one its snapshot
/// records, or the pinned one when the catalogue's own files are installed.
pub fn installed_commit(models_dir: &Path, m: &ModelInfo) -> Option<String> {
    let f = m.follow?;
    let d = model_dir(models_dir, m);
    if let Some(snap) = follow::installed(&d, &file_names(m)) {
        return Some(snap.commit);
    }
    m.files.iter().all(|file| valid_file(&d.join(file.name), file)).then(|| f.pinned.to_string())
}

/// Get `m` ready to load: for a model that follows upstream, move it to the newest commit when
/// the Hugging Face API answers (when it does not, the installed files are used, or the pinned
/// ones are downloaded); then download whatever else is missing. Returns whether files were
/// replaced: load the model, then call [`keep_update`] if it loads or [`undo_update`] if not.
/// An update that was swapped in but never settled is returned again without a new check.
#[cfg(feature = "download")]
pub fn update(models_dir: &Path, m: &ModelInfo, progress: DownloadProgress) -> Result<bool, crate::SpeechError> {
    let dir = model_dir(models_dir, m);
    let mut replaced = false;
    if let Some(f) = m.follow {
        if follow::pending(&dir) {
            return Ok(true);
        }
        if let Ok(snap) = follow::latest(&f, &file_names(m))
            && !follow::rejected(&dir, &snap.commit)
        {
            replaced = follow::install(&dir, &f, &snap, &mut *progress)?;
        }
    }
    if !installed(models_dir, m) {
        download(models_dir, m, progress)?;
    }
    Ok(replaced)
}

/// The model loaded after [`update`] replaced files: delete the files it replaced.
pub fn keep_update(models_dir: &Path, m: &ModelInfo) -> Result<(), crate::SpeechError> {
    follow::keep(&model_dir(models_dir, m))
}

/// The model did not load after [`update`] replaced files: put back the files it replaced.
pub fn undo_update(models_dir: &Path, m: &ModelInfo) -> Result<(), crate::SpeechError> {
    follow::undo(&model_dir(models_dir, m))
}

/// The tokenizer shared by the multilingual models has one checksum.
pub fn shared_tokenizer_sha() -> &'static str {
    TOKENIZER_MULTI
}

/// Download progress: `(bytes done, bytes total, file)`; return false to cancel.
#[cfg(feature = "download")]
pub type DownloadProgress<'a> = &'a mut dyn FnMut(u64, u64, &str) -> bool;

/// Download the missing files of `m` into `models_dir/<id>/`: each file streams into `<name>.part`,
/// its SHA-256 is checked, then it is renamed into place. A wrong checksum deletes the part file
/// and fails. Pure Rust TLS (rustls + RustCrypto) with the operating system's certificate
/// verifier.
#[cfg(feature = "download")]
pub fn download(models_dir: &Path, m: &ModelInfo, progress: DownloadProgress) -> Result<(), crate::SpeechError> {
    let dir = model_dir(models_dir, m);
    download_files(&dir, m.files, progress)?;
    // archives: the bytes of the ones still to unpack count towards one total
    let todo: Vec<&Archive> = m.archives.iter().filter(|a| !archive_installed(&dir, a)).collect();
    let total: u64 = todo.iter().map(|a| a.file.size).sum();
    let mut done = 0u64;
    for a in todo {
        let size = a.file.size;
        download_files(&dir, std::slice::from_ref(&a.file), &mut |got, _, name| progress(done + got, total, name))?;
        let archive = dir.join(a.file.name);
        let unpacked = unpack(&archive, a, &dir);
        let _ = std::fs::remove_file(&archive);
        unpacked?;
        done += size;
    }
    Ok(())
}

/// Unpack the `members` of `archive` (already checked) into `dir`, each through `<name>.part`,
/// checked against its SHA-256 and size, then renamed into place. Other entries are skipped.
#[cfg(feature = "download")]
fn unpack(path: &Path, archive: &Archive, dir: &Path) -> Result<(), crate::SpeechError> {
    use crate::SpeechError;
    use std::io::{Read, Write};
    let file = std::io::BufReader::new(std::fs::File::open(path)?);
    let reader: Box<dyn Read> = match archive.compression {
        Compression::Bzip2 => Box::new(bzip2::read::BzDecoder::new(file)),
        Compression::Gzip => Box::new(flate2::read::GzDecoder::new(file)),
    };
    let mut tar = tar::Archive::new(reader);
    let mut found = 0usize;
    for entry in tar.entries().map_err(|e| SpeechError::Download(format!("{}: {e}", archive.file.name)))? {
        let mut entry = entry.map_err(|e| SpeechError::Download(format!("{}: {e}", archive.file.name)))?;
        let inner = entry.path().map_err(|e| SpeechError::Download(e.to_string()))?.to_string_lossy().into_owned();
        let Some(m) = archive.members.iter().find(|m| m.path == inner || m.path.trim_start_matches("./") == inner.trim_start_matches("./")) else { continue };
        if !valid_name(m.name) {
            return Err(SpeechError::Download(format!("invalid model artifact name: {:?}", m.name)));
        }
        let part = dir.join(format!("{}.part", m.name));
        let mut out = std::io::BufWriter::new(std::fs::File::create(&part)?);
        let mut hasher = sha2::Sha256::new();
        let mut buf = vec![0u8; 1 << 20];
        let mut got = 0u64;
        loop {
            let n = entry.read(&mut buf).map_err(|e| SpeechError::Download(format!("{}: {e}", m.name)))?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
            out.write_all(&buf[..n])?;
            got += n as u64;
        }
        out.flush()?;
        drop(out);
        let sha: String = hasher.finalize().iter().map(|b| format!("{b:02x}")).collect();
        if sha != m.sha256 || got != m.size {
            let _ = std::fs::remove_file(&part);
            return Err(SpeechError::Download(format!("{}: checksum mismatch (got {sha}, {got} bytes; expected {}, {} bytes)", m.name, m.sha256, m.size)));
        }
        std::fs::rename(&part, dir.join(m.name))?;
        found += 1;
    }
    if found < archive.members.len() {
        return Err(SpeechError::Download(format!(
            "{}: {} of {} files were not in the archive",
            archive.file.name,
            archive.members.len() - found,
            archive.members.len()
        )));
    }
    Ok(())
}

/// [`download`] for any pinned file list (the neural voices use it too): missing files of
/// `files` go into `dir`, each verified against its SHA-256 and size before it is renamed into
/// place.
#[cfg(feature = "download")]
pub fn download_files(dir: &Path, files: &[ModelFile], progress: DownloadProgress) -> Result<(), crate::SpeechError> {
    use crate::SpeechError;
    use std::io::{Read, Write};
    if let Some(file) = files.iter().find(|file| !valid_name(file.name)) {
        return Err(SpeechError::Download(format!("invalid model artifact name: {:?}", file.name)));
    }
    std::fs::create_dir_all(dir)?;
    let total: u64 = files.iter().filter(|f| !valid_file(&dir.join(f.name), f)).map(|f| f.size).sum();
    let agent = agent();
    let mut done = 0u64;
    for f in files {
        let dest = dir.join(f.name);
        if valid_file(&dest, f) {
            continue;
        }
        let part = dir.join(format!("{}.part", f.name));
        let resp = agent.get(f.url).call().map_err(|e| SpeechError::Download(format!("{}: {e}", f.url)))?;
        let mut body = resp.into_body();
        let mut reader = body.as_reader();
        let mut out = std::io::BufWriter::new(std::fs::File::create(&part)?);
        let mut hasher = sha2::Sha256::new();
        let mut buf = vec![0u8; 1 << 20];
        let mut got = 0u64;
        loop {
            let n = reader.read(&mut buf).map_err(|e| SpeechError::Download(format!("{}: {e}", f.name)))?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
            out.write_all(&buf[..n])?;
            got += n as u64;
            if !progress(done + got, total, f.name) {
                drop(out);
                let _ = std::fs::remove_file(&part);
                return Err(SpeechError::Cancelled);
            }
        }
        out.flush()?;
        drop(out);
        let sha: String = hasher.finalize().iter().map(|b| format!("{b:02x}")).collect();
        if sha != f.sha256 || got != f.size {
            let _ = std::fs::remove_file(&part);
            return Err(SpeechError::Download(format!("{}: checksum mismatch (got {sha}, {got} bytes; expected {}, {} bytes)", f.name, f.sha256, f.size)));
        }
        std::fs::rename(&part, &dest)?;
        done += f.size;
    }
    Ok(())
}

#[cfg(feature = "download")]
pub(crate) fn agent() -> ureq::Agent {
    let provider = std::sync::Arc::new(rustls_rustcrypto::provider());
    ureq::Agent::config_builder()
        .tls_config(
            ureq::tls::TlsConfig::builder()
                .provider(ureq::tls::TlsProvider::Rustls)
                .root_certs(ureq::tls::RootCerts::PlatformVerifier)
                .unversioned_rustls_crypto_provider(provider)
                .build(),
        )
        .timeout_connect(Some(std::time::Duration::from_secs(30)))
        .build()
        .into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalogue_is_pinned_and_checksummed() {
        assert!(find(DEFAULT_MODEL).is_some());
        for m in catalogue() {
            assert!(m.size() > 100_000_000, "{}", m.id);
            for a in m.archives {
                assert!(a.file.url.starts_with("https://github.com/"), "{}", a.file.url);
                // A versioned release (`…/releases/download/v1.2.3/…`): a project re-uploads
                // assets under a rolling tag such as `asr-models`, which breaks the pinned hash.
                assert!(a.file.url.contains("/releases/download/v"), "not a versioned release: {}", a.file.url);
                assert_eq!(a.file.sha256.len(), 64);
                for mem in a.members {
                    assert!(valid_name(mem.name) && mem.sha256.len() == 64 && mem.size > 0, "{}", mem.name);
                }
            }
            for f in m.files {
                assert!(f.url.starts_with("https://huggingface.co/"), "{}", f.url);
                // Resolved at a full commit id, never a branch such as `main` that can move.
                let rev = f.url.split("/resolve/").nth(1).and_then(|rest| rest.split('/').next()).unwrap_or("");
                assert!(rev.len() == 40 && rev.bytes().all(|b| b.is_ascii_hexdigit()), "not pinned to a commit: {}", f.url);
                assert!(f.url.ends_with(f.name));
                assert_eq!(f.sha256.len(), 64);
                assert!(f.sha256.bytes().all(|b| b.is_ascii_hexdigit()));
                if f.name == "tokenizer.json" {
                    assert_eq!(f.sha256, shared_tokenizer_sha());
                }
                // the fallback files of a model that follows upstream are its pinned commit's
                if let Some(follow) = m.follow {
                    assert_eq!(rev, follow.pinned, "{}", f.url);
                    assert_eq!(f.url, crate::follow::file_url(&follow, follow.pinned, f.name));
                }
            }
        }
    }

    #[test]
    fn a_matching_snapshot_counts_as_installed() {
        static FILES: &[ModelFile] =
            &[ModelFile { name: "tiny.bin", url: "", sha256: "0000000000000000000000000000000000000000000000000000000000000000", size: 3 }];
        let model = ModelInfo {
            id: "follow-test",
            name: "",
            multilingual: false,
            description: "",
            license: "",
            license_url: "",
            author: "",
            source: "",
            files: FILES,
            archives: &[],
            engine: Engine::Parakeet,
            follow: Some(Follow { repo: "owner/name", branch: "main", pinned: "0000000000000000000000000000000000000000" }),
        };
        let root = tempfile::tempdir().unwrap();
        let dir = model_dir(root.path(), &model);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("tiny.bin"), b"abc").unwrap();
        assert!(!installed(root.path(), &model), "pinned hash does not match and there is no snapshot");
        let snap = crate::follow::Snapshot {
            commit: "47ae16ffe8296c615b38407145d645adf5f9e8c0".into(),
            files: vec![crate::follow::SnapshotFile {
                name: "tiny.bin".into(),
                size: 3,
                hash: crate::follow::FileHash::Sha256("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad".into()),
            }],
        };
        std::fs::write(dir.join(crate::follow::SNAPSHOT), serde_json::to_vec(&snap).unwrap()).unwrap();
        assert!(installed(root.path(), &model));
        assert_eq!(missing_bytes(root.path(), &model), 0);
        assert_eq!(installed_commit(root.path(), &model).as_deref(), Some(snap.commit.as_str()));
        std::fs::write(dir.join("tiny.bin"), b"abd").unwrap();
        assert!(!installed(root.path(), &model), "same length, other contents");
    }

    #[test]
    fn installed_checks_sizes() {
        let dir = std::env::temp_dir().join(format!("filmcraft-speech-models-{}", std::process::id()));
        let m = find("whisper-tiny").unwrap();
        assert!(!installed(&dir, m));
        assert_eq!(missing_bytes(&dir, m), m.size());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn artifact_names_stay_inside_the_model_directory() {
        for name in ["../escape", "/tmp/escape", r"..\escape", r"C:\escape", "", ".", ".."] {
            assert!(!valid_name(name), "accepted {name:?}");
        }
        assert!(valid_name("model.safetensors"));
    }

    #[test]
    fn same_length_corruption_is_not_installed() {
        static FILES: &[ModelFile] = &[ModelFile {
            name: "tiny.bin",
            url: "https://example.invalid/tiny.bin",
            sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            size: 3,
        }];
        let model = ModelInfo {
            id: "integrity-test",
            name: "integrity test",
            multilingual: false,
            description: "",
            license: "",
            license_url: "",
            author: "",
            source: "",
            files: FILES,
            archives: &[],
            engine: Engine::Whisper,
            follow: None,
        };
        let root = tempfile::tempdir().unwrap();
        let directory = model_dir(root.path(), &model);
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(directory.join("tiny.bin"), b"bad").unwrap();
        assert!(!installed(root.path(), &model));
        assert_eq!(missing_bytes(root.path(), &model), 3);
        std::fs::write(directory.join("tiny.bin"), b"abc").unwrap();
        assert!(installed(root.path(), &model));
    }
}
