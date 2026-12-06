//! Experimental TinyLFU admission for next-run graphics pipeline retention.
//! One observation per requested pipeline per title frame. The BLAKE3 key supplies
//! four independent indices. Counters age to let a new scene replace older ones.
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

const MAGIC: &[u8; 8] = b"LARPTLF1";

struct Policy {
    capacity: usize,
    sketch: Vec<u8>,
    since_age: usize,
    tick: u64,
    residents: HashMap<u128, u64>,
    by_age: BTreeMap<u64, u128>,
}

impl Policy {
    fn new(capacity: usize) -> Self {
        // Four byte-counter rows, 64 KiB in total at the default budget.
        let width = capacity
            .saturating_mul(4)
            .clamp(64, 65536)
            .next_power_of_two();
        Self {
            capacity,
            sketch: vec![0; 4 * width],
            since_age: 0,
            tick: 0,
            residents: HashMap::new(),
            by_age: BTreeMap::new(),
        }
    }

    fn indices(&self, key: u128) -> [usize; 4] {
        let width = self.sketch.len() / 4;
        std::array::from_fn(|row| row * width + (((key >> (32 * row)) as usize) & (width - 1)))
    }

    fn estimate(&self, key: u128) -> u8 {
        self.indices(key)
            .map(|i| self.sketch[i])
            .into_iter()
            .min()
            .unwrap_or(0)
    }

    fn touch(&mut self, key: u128) {
        self.tick += 1;
        if let Some(old) = self.residents.insert(key, self.tick) {
            self.by_age.remove(&old);
        }
        self.by_age.insert(self.tick, key);
    }

    fn observe(&mut self, key: u128) {
        self.since_age += 1;
        if self.since_age >= self.capacity.saturating_mul(10) {
            for counter in &mut self.sketch {
                *counter >>= 1;
            }
            self.since_age = 0;
        }
        for index in self.indices(key) {
            self.sketch[index] = self.sketch[index].saturating_add(1);
        }
        if self.residents.len() == self.capacity && !self.residents.contains_key(&key) {
            let Some((&age, &victim)) = self.by_age.first_key_value() else {
                return;
            };
            if self.estimate(key) <= self.estimate(victim) {
                return;
            }
            self.residents.remove(&victim);
            self.by_age.remove(&age);
        }
        self.touch(key);
    }

    // Version, budget, observations since aging, then fixed-size counters and
    // resident keys oldest first. Check the digest before trusting any of them.
    fn payload(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(24 + self.sketch.len() + 16 * self.by_age.len());
        bytes.extend(MAGIC);
        bytes.extend((self.capacity as u64).to_le_bytes());
        bytes.extend((self.since_age as u64).to_le_bytes());
        bytes.extend(&self.sketch);
        for key in self.by_age.values() {
            bytes.extend(key.to_le_bytes());
        }
        bytes
    }

    fn restore(capacity: usize, bytes: &[u8]) -> Option<Self> {
        let mut policy = Self::new(capacity);
        let (payload, digest) = bytes.split_at_checked(bytes.len().checked_sub(32)?)?;
        let (header, data) = payload.split_at_checked(24)?;
        if &header[..8] != MAGIC
            || header[8..16] != (capacity as u64).to_le_bytes()
            || blake3::hash(payload).as_bytes() != digest
        {
            return None;
        }
        policy.since_age =
            usize::try_from(u64::from_le_bytes(header[16..24].try_into().ok()?)).ok()?;
        let (sketch, keys) = data.split_at_checked(policy.sketch.len())?;
        if policy.since_age >= capacity.saturating_mul(10)
            || keys.len() % 16 != 0
            || keys.len() / 16 > capacity
        {
            return None;
        }
        policy.sketch.copy_from_slice(sketch);
        for bytes in keys.chunks_exact(16) {
            let key = u128::from_le_bytes(bytes.try_into().ok()?);
            if policy.residents.contains_key(&key) {
                return None;
            }
            policy.touch(key);
        }
        Some(policy)
    }
}

struct History {
    path: PathBuf,
    writer: Option<File>,
    earlier: HashSet<u128>,
    policy: Mutex<Policy>,
    dirty: AtomicBool,
    saving: Mutex<()>,
}

impl History {
    fn open(dir: &Path, capacity: usize) -> Self {
        let path = dir.join(format!("tinylfu-v1-{capacity}.bin"));
        let writer = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(path.with_extension("lock"))
            .ok()
            .filter(|f| f.try_lock().is_ok());
        let policy = std::fs::read(&path)
            .ok()
            .and_then(|bytes| Policy::restore(capacity, &bytes))
            .unwrap_or_else(|| Policy::new(capacity));
        let earlier: HashSet<_> = policy.residents.keys().copied().collect();
        tracing::info!(keys = earlier.len(), at_most = capacity, recording = writer.is_some(), path = %path.display(),
            "pipelines: TinyLFU selection for menu prewarming");
        Self {
            path,
            writer,
            earlier,
            policy: Mutex::new(policy),
            dirty: AtomicBool::new(false),
            saving: Mutex::new(()),
        }
    }

    fn note(&self, key: u128) {
        if self.writer.is_some() {
            let mut policy = self.policy.lock().unwrap_or_else(|e| e.into_inner());
            policy.observe(key);
            self.dirty.store(true, Relaxed);
        }
    }

    fn save(&self) -> io::Result<()> {
        let _saving = self.saving.lock().unwrap_or_else(|e| e.into_inner());
        let mut bytes = {
            let policy = self.policy.lock().unwrap_or_else(|e| e.into_inner());
            if !self.dirty.swap(false, Relaxed) {
                return Ok(());
            }
            policy.payload()
        };
        bytes.extend(*blake3::hash(&bytes).as_bytes());
        let tmp = self
            .path
            .with_extension(format!("{}.tmp", std::process::id()));
        let result = std::fs::write(&tmp, bytes).and_then(|()| std::fs::rename(&tmp, &self.path));
        if result.is_err() {
            self.dirty.store(true, Relaxed);
            let _ = std::fs::remove_file(tmp);
        }
        result
    }
}

static HISTORY: OnceLock<History> = OnceLock::new();

pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        super::used::on()
            && std::env::var("LARP_KEEP_USED_POLICY")
                .is_ok_and(|v| v.trim().eq_ignore_ascii_case("tinylfu"))
    })
}

fn history() -> Option<&'static History> {
    if let Some(history) = HISTORY.get() {
        return Some(history);
    }
    let dir = super::blobs::scoped()?;
    Some(HISTORY.get_or_init(|| History::open(&dir, super::used::max())))
}

pub(super) fn wanted(key: &str) -> bool {
    u128::from_str_radix(key, 16)
        .ok()
        .zip(history())
        .is_some_and(|(key, h)| h.earlier.contains(&key))
}

pub(super) fn note(key: &str) {
    if let Some(h) = history()
        && let Ok(key) = u128::from_str_radix(key, 16)
    {
        h.note(key);
    }
}

pub(super) fn dirty() -> bool {
    HISTORY.get().is_some_and(|h| h.dirty.load(Relaxed))
}

pub(super) fn save() {
    if let Some(h) = HISTORY.get()
        && let Err(error) = h.save()
    {
        tracing::warn!(%error, "could not save TinyLFU pipeline history");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn key(i: u32) -> u128 {
        let hash = blake3::hash(&i.to_le_bytes());
        u128::from_le_bytes(hash.as_bytes()[..16].try_into().unwrap())
    }

    fn encoded(policy: &Policy) -> Vec<u8> {
        let mut bytes = policy.payload();
        bytes.extend(*blake3::hash(&bytes).as_bytes());
        bytes
    }

    #[test]
    fn compares_next_launch_selection_on_scan_and_scene_change() {
        for capacity in [64, 4096] {
            compare_trace(capacity);
        }
    }

    fn compare_trace(capacity: usize) {
        let count = capacity as u32;
        let mut policy = Policy::new(capacity);
        let mut first_requests = String::new();
        let mut seen = HashSet::new();
        for index in (0..count)
            .cycle()
            .take(capacity * 12)
            .chain(count..5 * count)
        {
            let pipeline = key(index);
            policy.observe(pipeline);
            if seen.insert(pipeline) {
                use std::fmt::Write;
                writeln!(first_requests, "{pipeline:032x}").unwrap();
            }
        }
        let recent: HashSet<_> = super::super::used::recent(&first_requests, capacity)
            .into_iter()
            .map(|s| u128::from_str_radix(s, 16).unwrap())
            .collect();
        let restored = Policy::restore(capacity, &encoded(&policy)).unwrap();
        let hits = |ids: std::ops::Range<u32>| {
            ids.map(key).fold((0, 0), |(a, b), k| {
                (
                    a + usize::from(recent.contains(&k)),
                    b + usize::from(restored.residents.contains_key(&k)),
                )
            })
        };
        let revisit = hits(0..count);
        let change = hits(4 * count..5 * count);
        eprintln!(
            "Matched budget {capacity}; first-use hits at next launch: hot revisit {revisit:?}, new scene {change:?} (CNF, TinyLFU)"
        );
        assert_eq!(revisit.0, 0);
        assert!(revisit.1 >= capacity * 9 / 10);
        assert_eq!(change.0, capacity);
        assert!(change.1 <= capacity / 10);
        for id in (4 * count..5 * count).cycle().take(capacity * 60) {
            policy.observe(key(id));
        }
        assert!(
            (4 * count..5 * count)
                .filter(|&i| policy.residents.contains_key(&key(i)))
                .count()
                >= capacity * 9 / 10
        );
        assert_eq!(policy.residents.len(), capacity);
    }

    #[test]
    fn checkpoint_restores_learning_and_rejects_bad_snapshots() {
        let mut p = Policy::new(2);
        for i in [3, 5, 3, 3, 3, 7] {
            p.observe(key(i));
        }
        let bytes = encoded(&p);
        let mut loaded = Policy::restore(2, &bytes).unwrap();
        for i in (0..16).cycle().take(120) {
            p.observe(key(i));
            loaded.observe(key(i));
        }
        assert_eq!(p.payload(), loaded.payload());
        assert!(Policy::restore(3, &bytes).is_none());
        for len in [0, 23, bytes.len() - 1] {
            assert!(Policy::restore(2, &bytes[..len]).is_none());
        }
        let mut damaged = bytes;
        damaged[25] ^= 1;
        assert!(Policy::restore(2, &damaged).is_none());
    }

    #[test]
    #[ignore = "requires a native Windows D3D12 adapter with enhanced barriers"]
    fn native_history_survives_restart() {
        const NAME: &str = "pipeline::tiny::tests::native_history_survives_restart";
        const PHASE: &str = "LARP_TEST_DRAW_HISTORY_PHASE";
        const FOLDER: &str = "LARP_TEST_DRAW_HISTORY_DIR";
        let wanted_key = "0123456789abcdef0123456789abcdef";
        if let Ok(phase) = std::env::var(PHASE) {
            super::super::blobs::use_pipeline_cache(std::env::var_os(FOLDER).unwrap().into());
            let scoped = super::super::blobs::scoped().expect("native history directory");
            assert!(scoped.is_dir());
            assert_eq!(super::super::used::wanted(wanted_key), phase == "read");
            if phase == "train" {
                if on() {
                    note(wanted_key);
                    save();
                } else {
                    super::super::used::note(wanted_key);
                }
            }
            return;
        }

        let dir = std::env::temp_dir().join(format!("larp-native-history-{}", std::process::id()));
        for policy in ["recent", "tinylfu"] {
            for phase in ["train", "read"] {
                let status = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--ignored", "--exact", NAME])
                    .env("LARP_KEEP_USED", "1")
                    .env("LARP_KEEP_USED_POLICY", policy)
                    .env(PHASE, phase)
                    .env(FOLDER, &dir)
                    .status()
                    .unwrap();
                assert!(status.success(), "{policy} {phase}");
            }
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_checkpoint_only_changes_the_next_launch_selection() {
        let dir = std::env::temp_dir().join(format!("larp-tinylfu-history-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let h = History::open(&dir, 1);
        for _ in 0..5 {
            h.note(key(2));
        }
        h.note(key(3));
        h.save().unwrap();
        assert!(h.earlier.is_empty());
        let observer = History::open(&dir, 1);
        assert!(observer.writer.is_none());
        assert_eq!(observer.earlier, HashSet::from([key(2)]));
        observer.note(key(3));
        assert!(!observer.dirty.load(Relaxed));
        drop((observer, h));
        let next = History::open(&dir, 1);
        assert!(next.writer.is_some());
        assert!(next.earlier.contains(&key(2)));
        drop(next);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
