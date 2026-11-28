//! Decoded wavelet coefficients, shared by every open iSyntax slide.
//!
//! Decoding a tile needs the coefficients of the tiles around it and the
//! reconstructed images of their parents, up to the coarsest scale, so
//! neighbouring tiles and the levels below share most of their work. This
//! process-wide cache keeps it: decoded codeblocks and reconstructed tile
//! images, bounded in bytes (the least recently used go first). Each entry
//! is computed once even when several threads ask for it at the same time:
//! the others wait for the first. No lock is held while computing.

use crate::{Error, Result};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::{Arc, LazyLock, OnceLock};

/// What an entry holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Kind {
    /// A tile's decoded high-pass codeblocks (3 colours × 3 bands).
    High,
    /// A coarsest-scale tile's decoded LL codeblocks (3 colours).
    Low,
    /// A tile's reconstructed image (3 colours), the LL band of its
    /// children.
    Image,
}

/// An entry: a slide (an id per open slide), what, and which tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Key {
    pub slide: u64,
    pub kind: Kind,
    pub scale: u32,
    pub x: u32,
    pub y: u32,
}

pub(crate) type Coefficients = Arc<Vec<i16>>;

/// A failed computation, kept for the threads that waited for it.
#[derive(Debug, Clone)]
struct Failure {
    /// Set for I/O errors, which may go away (eov retries the tile).
    io: Option<std::io::ErrorKind>,
    message: String,
}

impl Failure {
    fn new(error: Error) -> Self {
        match error {
            Error::Io(io) => Self {
                io: Some(io.kind()),
                message: io.to_string(),
            },
            Error::InvalidFormat(message) => Self { io: None, message },
            other => Self {
                io: None,
                message: other.to_string(),
            },
        }
    }

    fn error(&self) -> Error {
        match self.io {
            Some(kind) => Error::Io(std::io::Error::new(kind, self.message.clone())),
            None => Error::InvalidFormat(self.message.clone()),
        }
    }
}

type Cell = Arc<OnceLock<std::result::Result<Coefficients, Failure>>>;

enum Slot {
    Ready { value: Coefficients, used: u64 },
    Pending(Cell),
}

#[derive(Default)]
struct Inner {
    slots: HashMap<Key, Slot>,
    bytes: usize,
    clock: u64,
}

/// Bytes an entry occupies.
fn size_of(value: &Coefficients) -> usize {
    value.len() * std::mem::size_of::<i16>() + 64
}

/// Smallest capacity of the cache, whatever eov's cache settings are: a
/// view of a level and the tiles around it need most of this.
const MIN_CAPACITY: usize = 256 << 20;

pub(crate) struct CoefficientCache {
    inner: Mutex<Inner>,
    /// Bytes, or (`None`) as large as eov's cache of decoded tiles, at
    /// least [`MIN_CAPACITY`].
    capacity: Option<usize>,
}

impl CoefficientCache {
    pub(crate) fn new(capacity: Option<usize>) -> Self {
        Self {
            inner: Mutex::new(Inner::default()),
            capacity,
        }
    }

    /// The capacity now (eov's cache settings can change while it runs).
    fn capacity(&self) -> usize {
        self.capacity.unwrap_or_else(|| {
            crate::ome_tiff::cache::capacity_for(crate::wsi::openslide_cache_capacity())
                .max(MIN_CAPACITY)
        })
    }

    /// The entry `key`, from the cache or computed by `compute` (by this
    /// thread, or by another that is computing it already).
    pub(crate) fn get_or_compute(
        &self,
        key: Key,
        compute: impl FnOnce() -> Result<Vec<i16>>,
    ) -> Result<Coefficients> {
        // Read before locking: it locks eov's cache settings.
        let capacity = self.capacity();
        let cell = {
            let mut inner = self.inner.lock();
            inner.clock += 1;
            let now = inner.clock;
            match inner.slots.get_mut(&key) {
                Some(Slot::Ready { value, used }) => {
                    *used = now;
                    return Ok(Arc::clone(value));
                }
                Some(Slot::Pending(cell)) => Arc::clone(cell),
                None => {
                    let cell = Cell::default();
                    inner.slots.insert(key, Slot::Pending(Arc::clone(&cell)));
                    cell
                }
            }
        };
        let result = cell.get_or_init(|| compute().map(Arc::new).map_err(Failure::new));
        let mut inner = self.inner.lock();
        let current = matches!(
            inner.slots.get(&key),
            Some(Slot::Pending(pending)) if Arc::ptr_eq(pending, &cell)
        );
        match result {
            Ok(value) => {
                if current {
                    inner.clock += 1;
                    let used = inner.clock;
                    inner.bytes += size_of(value);
                    inner.slots.insert(
                        key,
                        Slot::Ready {
                            value: Arc::clone(value),
                            used,
                        },
                    );
                    Self::evict(&mut inner, capacity);
                }
                Ok(Arc::clone(value))
            }
            Err(failure) => {
                // Not kept: the next read tries again.
                if current {
                    inner.slots.remove(&key);
                }
                Err(failure.error())
            }
        }
    }

    /// Drops the least recently used entries down to 7/8 of the capacity,
    /// once the cache is over it.
    fn evict(inner: &mut Inner, capacity: usize) {
        if inner.bytes <= capacity {
            return;
        }
        let mut by_age: Vec<(u64, Key)> = inner
            .slots
            .iter()
            .filter_map(|(key, slot)| match slot {
                Slot::Ready { used, .. } => Some((*used, *key)),
                Slot::Pending(_) => None,
            })
            .collect();
        by_age.sort_unstable_by_key(|(used, _)| *used);
        let target = capacity - capacity / 8;
        for (_, key) in by_age {
            if inner.bytes <= target {
                break;
            }
            if let Some(Slot::Ready { value, .. }) = inner.slots.remove(&key) {
                inner.bytes -= size_of(&value);
            }
        }
    }

    /// Drops every entry of `slide` (when it closes).
    pub(crate) fn remove_slide(&self, slide: u64) {
        let mut inner = self.inner.lock();
        let Inner { slots, bytes, .. } = &mut *inner;
        slots.retain(|key, slot| {
            let keep = key.slide != slide;
            if !keep && let Slot::Ready { value, .. } = slot {
                *bytes -= size_of(value);
            }
            keep
        });
    }

    #[cfg(test)]
    pub(crate) fn bytes(&self) -> usize {
        self.inner.lock().bytes
    }
}

/// The cache of every iSyntax slide, as large as eov's cache of decoded
/// tiles (at least [`MIN_CAPACITY`]).
pub(crate) static COEFFICIENTS: LazyLock<CoefficientCache> =
    LazyLock::new(|| CoefficientCache::new(None));

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn key(slide: u64, x: u32) -> Key {
        Key {
            slide,
            kind: Kind::Image,
            scale: 0,
            x,
            y: 0,
        }
    }

    #[test]
    fn computes_once_evicts_and_forgets_failures() {
        let cache = CoefficientCache::new(Some(10 * (1000 * 2 + 64)));
        let computed = AtomicUsize::new(0);
        let compute = || {
            computed.fetch_add(1, Ordering::Relaxed);
            Ok(vec![7i16; 1000])
        };
        // Many threads at once: one computes.
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    let value = cache.get_or_compute(key(1, 0), compute).unwrap();
                    assert_eq!(value[999], 7);
                });
            }
        });
        assert_eq!(computed.load(Ordering::Relaxed), 1);
        // Beyond the capacity the oldest go.
        for x in 1..20 {
            cache.get_or_compute(key(1, x), compute).unwrap();
        }
        assert!(cache.bytes() <= 10 * (1000 * 2 + 64));
        let before = computed.load(Ordering::Relaxed);
        cache.get_or_compute(key(1, 0), compute).unwrap();
        assert_eq!(computed.load(Ordering::Relaxed), before + 1, "evicted");
        // A failure is reported and not kept.
        let failed = cache.get_or_compute(key(1, 99), || {
            Err(Error::InvalidFormat("damaged codeblock".into()))
        });
        assert!(failed.unwrap_err().to_string().contains("damaged"));
        assert_eq!(cache.get_or_compute(key(1, 99), compute).unwrap()[0], 7);
        // Closing a slide drops its entries.
        cache.get_or_compute(key(2, 0), compute).unwrap();
        cache.remove_slide(1);
        assert_eq!(cache.bytes(), 1000 * 2 + 64);
    }
}
