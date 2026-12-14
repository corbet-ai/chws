// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! The model store: where model files live, how they are fetched, how they are
//! verified.
//!
//! A model is a [`Pack`]: a list of files, each with the SHA-256 and size it
//! must have, and the official place they come from (a pinned revision). The
//! [`Store`] is a cache directory; a pack lives in `<root>/<pack id>/`.
//! Nothing is fetched unless the application calls [`Store::fetch`] (its
//! consent, never an implicit step of a build or an open); afterwards
//! everything works offline. A file that is present with the right size counts
//! as present; a fetch is hashed while it is written and only then moved into
//! place, so a failed or interrupted transfer never leaves a file that looks
//! complete. Every transfer writes its own partial file, so threads and
//! processes that fetch the same pack at the same time do not disturb each
//! other: each file is placed by an atomic rename of verified bytes, and of
//! several identical renames the last simply replaces the others.
//!
//! The transport is a [`Source`]. With the `download` feature [`HttpSource`]
//! is one; tests use a local one and need no network.

use sha2::{Digest, Sha256};
use std::fmt;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Numbers the partial files of this process, so that two transfers of one
/// file never write the same path.
static PARTS: AtomicU64 = AtomicU64::new(0);

/// One file of a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileSpec {
    /// Name inside the pack's directory.
    pub name: &'static str,
    /// Path appended to the pack's base URL.
    pub url_path: &'static str,
    /// Lower-case hex SHA-256.
    pub sha256: &'static str,
    pub size: u64,
}

/// A model in the form a library loads it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pack {
    /// Directory name in the store, relative to the store root. `"."` puts the
    /// files directly in the root (a cache that is itself the model directory).
    pub id: &'static str,
    /// Where the files come from: an official, pinned revision (`https://`).
    pub base_url: &'static str,
    pub files: &'static [FileSpec],
    /// SPDX identifier of the weights.
    pub licence: &'static str,
}

/// What can go wrong with model files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StoreError {
    /// The pack is not (completely) in the store and nothing was fetched.
    NotCached(String),
    /// A transfer failed, or its bytes were not the declared ones.
    Download(String),
    /// A file on disk is not the declared one.
    Verify(String),
}

impl fmt::Display for StoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StoreError::NotCached(s) => write!(f, "not cached: {s}"),
            StoreError::Download(s) => write!(f, "download failed: {s}"),
            StoreError::Verify(s) => write!(f, "verification failed: {s}"),
        }
    }
}

impl std::error::Error for StoreError {}

/// Where bytes come from. `url` is the full address of one file.
pub trait Source {
    fn open(&self, url: &str) -> Result<Box<dyn Read>, String>;
}

/// HTTPS through `ureq` and rustls.
#[cfg(feature = "download")]
pub struct HttpSource;

#[cfg(feature = "download")]
impl Source for HttpSource {
    fn open(&self, url: &str) -> Result<Box<dyn Read>, String> {
        if !url.starts_with("https://") {
            return Err("only https:// sources are fetched".into());
        }
        let resp = ureq::get(url).call().map_err(|e| e.to_string())?;
        Ok(Box::new(resp.into_body().into_reader()))
    }
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

impl Pack {
    /// Total bytes on disk.
    pub fn size(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum()
    }

    /// The address of one file.
    pub fn url(&self, f: &FileSpec) -> String {
        format!("{}/{}", self.base_url.trim_end_matches('/'), f.url_path)
    }

    /// Whether the declaration itself is sound: an `https://` source, file
    /// names that stay inside the pack directory, 64-digit checksums.
    pub fn check_declaration(&self) -> Result<(), String> {
        if !self.base_url.starts_with("https://") {
            return Err(format!("{}: base_url must be https://", self.id));
        }
        if self.id.is_empty() || self.id.contains("..") || self.id.starts_with('/') {
            return Err(format!("{}: pack id must be a relative path", self.id));
        }
        for f in self.files {
            if f.name.is_empty() || f.name.contains("..") || f.name.starts_with('/') {
                return Err(format!("{}/{}: file name leaves the pack", self.id, f.name));
            }
            if f.sha256.len() != 64
                || !f
                    .sha256
                    .bytes()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
            {
                return Err(format!(
                    "{}/{}: sha256 must be 64 lower-case hex digits",
                    self.id, f.name
                ));
            }
        }
        Ok(())
    }
}

/// The same calls given the cache directory, for libraries that keep a
/// [`Pack`] in a static and a directory in their options. Each is
/// `Store::at(cache)` and the method of the same name. The `_in` suffix keeps
/// them apart from extension traits that libraries already wrote.
impl Pack {
    /// The directory of this pack under `cache`.
    pub fn dir_in(&self, cache: &Path) -> PathBuf {
        Store::at(cache).dir(self)
    }

    /// Whether every file is present with its size.
    pub fn is_cached_in(&self, cache: &Path) -> bool {
        Store::at(cache).is_cached(self)
    }

    /// The directory of a complete pack, or [`StoreError::NotCached`].
    pub fn locate_in(&self, cache: &Path) -> Result<PathBuf, StoreError> {
        Store::at(cache).locate(self)
    }

    /// Hash every file of a complete pack on disk.
    pub fn verify_in(&self, cache: &Path) -> Result<(), StoreError> {
        Store::at(cache).verify(self)
    }

    /// Fetch what is missing over HTTPS: the one call that uses the network.
    #[cfg(feature = "download")]
    pub fn fetch_in(&self, cache: &Path) -> Result<PathBuf, StoreError> {
        Store::at(cache).fetch(self)
    }
}

/// A cache directory of model packs.
#[derive(Debug, Clone)]
pub struct Store {
    root: PathBuf,
}

impl Store {
    pub fn at(root: impl Into<PathBuf>) -> Store {
        Store { root: root.into() }
    }

    /// The directory an application keeps its models in: the first of
    /// `env_names` that is set (an explicit location), else
    /// `$XDG_CACHE_HOME/<app>`, else `~/.cache/<app>`, else `.<app>-cache`.
    pub fn for_app(app: &str, env_names: &[&str]) -> Store {
        for n in env_names {
            if let Some(p) = std::env::var_os(n).filter(|p| !p.is_empty()) {
                return Store::at(p);
            }
        }
        if let Some(p) = std::env::var_os("XDG_CACHE_HOME").filter(|p| !p.is_empty()) {
            return Store::at(PathBuf::from(p).join(app));
        }
        match std::env::var_os("HOME").filter(|p| !p.is_empty()) {
            Some(h) => Store::at(PathBuf::from(h).join(".cache").join(app)),
            None => Store::at(format!(".{app}-cache")),
        }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// The directory of a pack, present or not.
    pub fn dir(&self, pack: &Pack) -> PathBuf {
        self.root.join(pack.id)
    }

    /// The path of one file of a pack, present or not.
    pub fn path(&self, pack: &Pack, file: &str) -> PathBuf {
        self.dir(pack).join(file)
    }

    /// Whether every file is present with its size.
    pub fn is_cached(&self, pack: &Pack) -> bool {
        let d = self.dir(pack);
        pack.files.iter().all(|f| {
            std::fs::metadata(d.join(f.name)).is_ok_and(|m| m.is_file() && m.len() == f.size)
        })
    }

    /// The directory of a complete pack, or [`StoreError::NotCached`]. Creates
    /// nothing and never touches the network.
    pub fn locate(&self, pack: &Pack) -> Result<PathBuf, StoreError> {
        if self.is_cached(pack) {
            Ok(self.dir(pack))
        } else {
            Err(StoreError::NotCached(format!(
                "{} ({:.1} MiB) is not in {}; fetch it first",
                pack.id,
                pack.size() as f64 / 1048576.0,
                self.root.display()
            )))
        }
    }

    /// Fetch what is missing from `source`, check every file against its
    /// size and checksum while it is written, and put it into place. Returns
    /// the pack directory. Files already present with the right size are not
    /// fetched again.
    pub fn fetch_from(&self, pack: &Pack, source: &dyn Source) -> Result<PathBuf, StoreError> {
        let dl = |s: String| StoreError::Download(s);
        pack.check_declaration().map_err(dl)?;
        // The root first: a pack id of "." is the root itself, and
        // `create_dir_all("<root>/.")` fails when `<root>` does not exist.
        std::fs::create_dir_all(&self.root)
            .map_err(|e| dl(format!("{}: {e}", self.root.display())))?;
        let dir = self.dir(pack);
        std::fs::create_dir_all(&dir).map_err(|e| dl(format!("{}: {e}", dir.display())))?;
        for f in pack.files {
            let target = dir.join(f.name);
            if std::fs::metadata(&target).is_ok_and(|m| m.is_file() && m.len() == f.size) {
                continue;
            }
            let url = pack.url(f);
            // A path of its own for every transfer. With one shared
            // `<name>.part`, a second fetcher of the same file (another test
            // thread, another process) truncated the first one's bytes and
            // then failed its rename, because the first had already moved the
            // file into place. The leftover of a killed process is a `*.part`
            // file that nothing reads and that may be deleted.
            let part = dir.join(format!(
                "{}.{}.{}.part",
                f.name,
                std::process::id(),
                PARTS.fetch_add(1, Ordering::Relaxed)
            ));
            if let Some(parent) = part.parent() {
                std::fs::create_dir_all(parent).map_err(|e| dl(e.to_string()))?;
            }
            let result = (|| -> Result<(), String> {
                let mut body = source.open(&url).map_err(|e| format!("{url}: {e}"))?;
                let mut out =
                    std::fs::File::create(&part).map_err(|e| format!("{}: {e}", part.display()))?;
                let mut hasher = Sha256::new();
                let mut buf = vec![0u8; 1 << 16];
                let mut total = 0u64;
                loop {
                    let n = body.read(&mut buf).map_err(|e| format!("{url}: {e}"))?;
                    if n == 0 {
                        break;
                    }
                    total += n as u64;
                    if total > f.size {
                        return Err(format!("{url}: more than the declared {} bytes", f.size));
                    }
                    hasher.update(&buf[..n]);
                    out.write_all(&buf[..n]).map_err(|e| e.to_string())?;
                }
                out.flush().map_err(|e| e.to_string())?;
                drop(out);
                let got = hex(&hasher.finalize());
                if got != f.sha256 || total != f.size {
                    return Err(format!(
                        "{url}: checksum mismatch (got {got}, {total} bytes; want {}, {} bytes)",
                        f.sha256, f.size
                    ));
                }
                std::fs::rename(&part, &target).map_err(|e| e.to_string())
            })();
            if let Err(e) = result {
                let _ = std::fs::remove_file(&part);
                return Err(dl(e));
            }
        }
        Ok(dir)
    }

    /// [`Store::fetch_from`] over HTTPS: the official source, on an explicit
    /// call.
    #[cfg(feature = "download")]
    pub fn fetch(&self, pack: &Pack) -> Result<PathBuf, StoreError> {
        self.fetch_from(pack, &HttpSource)
    }

    /// Hash every file of a complete pack on disk, streaming, and compare.
    pub fn verify(&self, pack: &Pack) -> Result<(), StoreError> {
        let dir = self.locate(pack)?;
        for f in pack.files {
            let mut r = std::fs::File::open(dir.join(f.name))
                .map_err(|e| StoreError::Verify(format!("{}: {e}", f.name)))?;
            let mut hasher = Sha256::new();
            let mut buf = vec![0u8; 1 << 16];
            loop {
                let n = r
                    .read(&mut buf)
                    .map_err(|e| StoreError::Verify(format!("{}: {e}", f.name)))?;
                if n == 0 {
                    break;
                }
                hasher.update(&buf[..n]);
            }
            let got = hex(&hasher.finalize());
            if got != f.sha256 {
                return Err(StoreError::Verify(format!(
                    "{}: checksum {got}, want {}",
                    f.name, f.sha256
                )));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    // sha256("abc")
    const ABC: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";

    static FILES: [FileSpec; 2] = [
        FileSpec {
            name: "a.bin",
            url_path: "a.bin",
            sha256: ABC,
            size: 3,
        },
        FileSpec {
            name: "sub/b.bin",
            url_path: "x/b.bin",
            sha256: "",
            size: 2,
        },
    ];
    static PACK: Pack = Pack {
        id: "t/p",
        base_url: "https://example.invalid/m/rev1",
        files: &FILES,
        licence: "MIT",
    };

    fn tmp(n: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("chws-store-{n}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// Every `*.part` file below `dir`, however deep.
    fn partial_files(dir: &Path) -> Vec<PathBuf> {
        let mut found = Vec::new();
        for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let p = e.path();
            if p.is_dir() {
                found.extend(partial_files(&p));
            } else if p.extension().is_some_and(|x| x == "part") {
                found.push(p);
            }
        }
        found
    }

    /// Serves fixed bodies by URL and counts the requests.
    struct Local {
        bodies: HashMap<String, Vec<u8>>,
        asked: std::cell::RefCell<Vec<String>>,
    }
    impl Source for Local {
        fn open(&self, url: &str) -> Result<Box<dyn Read>, String> {
            self.asked.borrow_mut().push(url.to_string());
            self.bodies
                .get(url)
                .map(|b| Box::new(std::io::Cursor::new(b.clone())) as Box<dyn Read>)
                .ok_or_else(|| "404".to_string())
        }
    }

    fn pack_with_real_hashes() -> (Pack, Local) {
        // Leak a declaration built at run time: the hashes are computed from
        // the bodies so the test does not depend on typed-in constants.
        let sum =
            |b: &[u8]| -> &'static str { Box::leak(hex(&Sha256::digest(b)).into_boxed_str()) };
        let files: &'static [FileSpec] = Box::leak(Box::new([
            FileSpec {
                name: "a.bin",
                url_path: "a.bin",
                sha256: sum(b"abc"),
                size: 3,
            },
            FileSpec {
                name: "sub/b.bin",
                url_path: "x/b.bin",
                sha256: sum(b"zz"),
                size: 2,
            },
        ]));
        let pack = Pack {
            id: "t/p",
            base_url: "https://example.invalid/m/rev1",
            files,
            licence: "MIT",
        };
        let mut bodies = HashMap::new();
        bodies.insert(
            "https://example.invalid/m/rev1/a.bin".to_string(),
            b"abc".to_vec(),
        );
        bodies.insert(
            "https://example.invalid/m/rev1/x/b.bin".to_string(),
            b"zz".to_vec(),
        );
        (
            pack,
            Local {
                bodies,
                asked: Default::default(),
            },
        )
    }

    #[test]
    fn the_known_digests_are_right() {
        assert_eq!(hex(&Sha256::digest(b"abc")), ABC);
    }

    #[test]
    fn a_missing_pack_is_reported_never_fetched() {
        let s = Store::at(tmp("missing"));
        assert!(!s.is_cached(&PACK));
        let e = s.locate(&PACK).unwrap_err();
        assert!(matches!(e, StoreError::NotCached(_)), "{e}");
        assert!(e.to_string().contains("fetch it first"));
        assert!(!s.dir(&PACK).exists(), "locating creates nothing");
        assert_eq!(PACK.size(), 5);
    }

    #[test]
    fn fetch_verifies_places_and_then_works_offline() {
        let (pack, src) = pack_with_real_hashes();
        let s = Store::at(tmp("fetch"));
        let dir = s.fetch_from(&pack, &src).unwrap();
        assert_eq!(dir, s.dir(&pack));
        assert_eq!(std::fs::read(s.path(&pack, "a.bin")).unwrap(), b"abc");
        assert_eq!(std::fs::read(s.path(&pack, "sub/b.bin")).unwrap(), b"zz");
        assert!(s.is_cached(&pack));
        s.verify(&pack).unwrap();
        assert_eq!(src.asked.borrow().len(), 2);
        // A second fetch asks for nothing: everything is present.
        s.fetch_from(&pack, &src).unwrap();
        assert_eq!(src.asked.borrow().len(), 2);
        // And no .part file is left behind.
        assert_eq!(partial_files(&s.dir(&pack)), Vec::<PathBuf>::new());
    }

    #[test]
    fn a_wrong_body_is_refused_and_leaves_nothing() {
        let (pack, mut src) = pack_with_real_hashes();
        src.bodies.insert(
            "https://example.invalid/m/rev1/a.bin".into(),
            b"abd".to_vec(),
        );
        let s = Store::at(tmp("wrong"));
        let e = s.fetch_from(&pack, &src).unwrap_err();
        assert!(matches!(e, StoreError::Download(_)));
        assert!(e.to_string().contains("checksum mismatch"), "{e}");
        assert!(!s.path(&pack, "a.bin").exists());
        assert_eq!(partial_files(&s.dir(&pack)), Vec::<PathBuf>::new());
        assert!(!s.is_cached(&pack));
    }

    #[test]
    fn an_overlong_body_is_cut_off() {
        let (pack, mut src) = pack_with_real_hashes();
        src.bodies.insert(
            "https://example.invalid/m/rev1/a.bin".into(),
            vec![b'a'; 1 << 20],
        );
        let s = Store::at(tmp("long"));
        let e = s.fetch_from(&pack, &src).unwrap_err();
        assert!(
            e.to_string().contains("more than the declared 3 bytes"),
            "{e}"
        );
        assert_eq!(partial_files(&s.dir(&pack)), Vec::<PathBuf>::new());
    }

    #[test]
    fn a_failed_transfer_leaves_no_partial_file() {
        let (pack, mut src) = pack_with_real_hashes();
        src.bodies.remove("https://example.invalid/m/rev1/x/b.bin");
        let s = Store::at(tmp("fail"));
        let e = s.fetch_from(&pack, &src).unwrap_err();
        assert!(e.to_string().contains("404"), "{e}");
        // The first file arrived whole and stays; the second never existed.
        assert!(s.path(&pack, "a.bin").exists());
        assert!(!s.path(&pack, "sub/b.bin").exists());
        assert_eq!(partial_files(&s.dir(&pack)), Vec::<PathBuf>::new());
        assert!(!s.is_cached(&pack));
    }

    /// Serves one body and holds every reader at the end of its stream until
    /// all of them have got there, so that every fetcher of the file is fully
    /// written and about to move it into place at the same moment.
    struct AtTheEnd {
        body: Vec<u8>,
        gate: std::sync::Arc<std::sync::Barrier>,
    }
    struct Held {
        data: std::io::Cursor<Vec<u8>>,
        gate: std::sync::Arc<std::sync::Barrier>,
        waited: bool,
    }
    impl Read for Held {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let n = self.data.read(buf)?;
            if n == 0 && !self.waited {
                self.waited = true;
                self.gate.wait();
            }
            Ok(n)
        }
    }
    impl Source for AtTheEnd {
        fn open(&self, _url: &str) -> Result<Box<dyn Read>, String> {
            Ok(Box::new(Held {
                data: std::io::Cursor::new(self.body.clone()),
                gate: self.gate.clone(),
                waited: false,
            }))
        }
    }

    #[test]
    fn fetchers_of_one_pack_at_the_same_time_all_succeed() {
        // Test threads, or two processes, that fetch the same missing pack
        // together: each must end with the file in place, whoever places it.
        static ONE: [FileSpec; 1] = [FileSpec {
            name: "a.bin",
            url_path: "a.bin",
            sha256: ABC,
            size: 3,
        }];
        let pack = Pack {
            id: "t/one",
            base_url: "https://example.invalid/m/rev1",
            files: &ONE,
            licence: "MIT",
        };
        const FETCHERS: usize = 4;
        let src = AtTheEnd {
            body: b"abc".to_vec(),
            gate: std::sync::Arc::new(std::sync::Barrier::new(FETCHERS)),
        };
        let s = Store::at(tmp("together"));
        std::thread::scope(|scope| {
            let all: Vec<_> = (0..FETCHERS)
                .map(|_| scope.spawn(|| s.fetch_from(&pack, &src)))
                .collect();
            for one in all {
                one.join().unwrap().unwrap();
            }
        });
        assert!(s.is_cached(&pack));
        s.verify(&pack).unwrap();
        assert_eq!(std::fs::read(s.path(&pack, "a.bin")).unwrap(), b"abc");
        assert_eq!(partial_files(&s.dir(&pack)), Vec::<PathBuf>::new());
    }

    #[test]
    fn a_truncated_file_does_not_count_and_a_flipped_byte_fails_verify() {
        let (pack, src) = pack_with_real_hashes();
        let s = Store::at(tmp("trunc"));
        s.fetch_from(&pack, &src).unwrap();
        std::fs::write(s.path(&pack, "a.bin"), b"ab").unwrap();
        assert!(!s.is_cached(&pack));
        std::fs::write(s.path(&pack, "a.bin"), b"abd").unwrap();
        assert!(s.is_cached(&pack), "the size is the cheap test");
        let e = s.verify(&pack).unwrap_err();
        assert!(matches!(e, StoreError::Verify(_)), "{e}");
        // A fetch repairs a file of the wrong size, not one of the right size:
        // `verify` is how a library finds those.
    }

    #[test]
    fn declarations_are_checked() {
        assert!(PACK.check_declaration().is_err(), "empty checksum");
        let (pack, _) = pack_with_real_hashes();
        pack.check_declaration().unwrap();
        let http = Pack {
            base_url: "http://example.invalid",
            ..pack
        };
        assert!(http.check_declaration().unwrap_err().contains("https"));
        static ESCAPE: [FileSpec; 1] = [FileSpec {
            name: "../x",
            url_path: "x",
            sha256: ABC,
            size: 1,
        }];
        let esc = Pack {
            files: &ESCAPE,
            ..pack
        };
        assert!(
            esc.check_declaration()
                .unwrap_err()
                .contains("leaves the pack")
        );
        let s = Store::at(tmp("decl"));
        let (_, src) = pack_with_real_hashes();
        assert!(s.fetch_from(&esc, &src).is_err());
        assert!(
            src.asked.borrow().is_empty(),
            "a bad declaration fetches nothing"
        );
    }

    #[test]
    fn the_store_directory_follows_the_environment_rules() {
        // Not touching the process environment (tests run in parallel): the
        // explicit form is the only one checked here.
        let s = Store::at("/x/y");
        assert_eq!(s.dir(&PACK), PathBuf::from("/x/y/t/p"));
        assert_eq!(s.path(&PACK, "a.bin"), PathBuf::from("/x/y/t/p/a.bin"));
        let d = Store::for_app("chws-test-app", &["CHWS_TEST_UNSET_VARIABLE"]);
        assert!(d.root().ends_with("chws-test-app") || d.root().ends_with(".chws-test-app-cache"));
    }

    #[test]
    fn a_pack_answers_for_a_cache_directory_like_the_store() {
        let (pack, src) = pack_with_real_hashes();
        let c = tmp("packin");
        assert!(!pack.is_cached_in(&c));
        assert!(matches!(pack.locate_in(&c), Err(StoreError::NotCached(_))));
        Store::at(&c).fetch_from(&pack, &src).unwrap();
        assert!(pack.is_cached_in(&c));
        assert_eq!(pack.locate_in(&c).unwrap(), pack.dir_in(&c));
        assert_eq!(pack.dir_in(&c), Store::at(&c).dir(&pack));
        pack.verify_in(&c).unwrap();
    }

    #[test]
    fn a_pack_with_the_id_dot_lives_in_the_store_root_which_is_created() {
        let (mut pack, src) = pack_with_real_hashes();
        pack.id = ".";
        pack.check_declaration().unwrap();
        let root = tmp("dot").join("not/yet/there");
        let s = Store::at(&root);
        assert!(!root.exists());
        assert!(!s.is_cached(&pack));
        let dir = s.fetch_from(&pack, &src).unwrap();
        assert_eq!(std::fs::read(root.join("a.bin")).unwrap(), b"abc");
        assert_eq!(std::fs::read(root.join("sub/b.bin")).unwrap(), b"zz");
        assert!(s.is_cached(&pack));
        assert_eq!(s.locate(&pack).unwrap(), dir);
        assert_eq!(s.path(&pack, "a.bin"), root.join("./a.bin"));
        s.verify(&pack).unwrap();
        assert!(pack.is_cached_in(&root));
    }
}
