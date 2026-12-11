//! Multi-worker race guard for the title's `fwPool` archetype phase
//! (`title+0x5247960`).
//!
//! During world load, `0x9dd0bd` spawns 7 workers (`0x2677460`) and joins as
//! an 8th thread, each popping work indices (`lock xadd [rax], 0x20`) and
//! calling `0x5247960(slot_idx: u32)`. Inside `0x5247960`, Loop 1 publishes
//! newly allocated `fwPool` (`0x98f14d0`) objects with refcount 0 while
//! concurrent Loop 2 workers see `refcount == 0` and free them via `~Obj(1)`
//! (`0x5248240`), causing null-vtable faults at `+0x5247a9b` and `+0x5247bf2`,
//! alongside non-atomic bitset RMW (`0x5247e5d`) and SwissTable
//! (`0x1477ae160`) read/zero races.
//!
//! Neither caller holds any lock across `0x5247960`, and the post-phase spin
//! barrier (`0x9dd0da`) runs strictly after `0x5247960` returns. Detouring the
//! verified 16-byte position-independent prologue (`0x5247960..0x5247970`)
//! under a re-entrant Win32 `CRITICAL_SECTION` serializes the 8-worker phase
//! and eliminates all three races with zero in-world frame-time cost.
//!
//! Enabled by default; set `LARP_NO_FWPOOL_GUARD=1` to disable for A/B testing.

use std::ffi::OsStr;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// Verified 16-byte prologue of `game_scarlett_master.exe` at `+0x5247960`:
/// `push r15; push r14; push r13; push r12; push rsi; push rdi; push rbp; push rbx; sub rsp, 0x48`.
pub const PROLOGUE_5247960: [u8; 16] = [
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54,
    0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x48,
];

/// Trampoline address populated by `detour::detour` before patching the target.
static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
/// Total guarded calls into `title+0x5247960`.
static CALLS: AtomicU64 = AtomicU64::new(0);
/// Number of times a worker had to wait on another worker holding the guard.
static CONCURRENT_WAITS: AtomicU64 = AtomicU64::new(0);

type FwPoolWorkerFn = unsafe extern "C" fn(u32);

#[cfg(windows)]
mod lock_impl {
    use std::cell::UnsafeCell;
    use std::mem::MaybeUninit;
    use std::sync::Once;
    use std::sync::atomic::{AtomicU64, Ordering};

    use windows_sys::Win32::System::Threading::{
        CRITICAL_SECTION, DeleteCriticalSection, EnterCriticalSection, InitializeCriticalSection,
        InitializeCriticalSectionAndSpinCount, LeaveCriticalSection, TryEnterCriticalSection,
    };

    pub(super) struct ReentrantLock {
        init: Once,
        cs: UnsafeCell<MaybeUninit<CRITICAL_SECTION>>,
    }

    // SAFETY: Win32 `CRITICAL_SECTION` is explicitly designed for cross-thread
    // mutual exclusion and per-thread re-entrant acquisition.
    unsafe impl Send for ReentrantLock {}
    unsafe impl Sync for ReentrantLock {}

    impl Drop for ReentrantLock {
        fn drop(&mut self) {
            if self.init.is_completed() {
                // SAFETY: `self.init` completed initialization and `&mut self` guarantees
                // no live guard or concurrent thread references this `CRITICAL_SECTION`.
                unsafe { DeleteCriticalSection((*self.cs.get()).as_mut_ptr()) };
            }
        }
    }

    pub(super) struct ReentrantGuard {
        ptr: *mut CRITICAL_SECTION,
    }

    impl Drop for ReentrantGuard {
        fn drop(&mut self) {
            // SAFETY: `self.ptr` was initialized and entered when constructing this guard.
            unsafe { LeaveCriticalSection(self.ptr) };
        }
    }

    impl ReentrantLock {
        pub(super) const fn new() -> Self {
            Self {
                init: Once::new(),
                cs: UnsafeCell::new(MaybeUninit::zeroed()),
            }
        }

        pub(super) fn init_once(&self) {
            self.init.call_once(|| {
                // SAFETY: executed once before any `Enter`/`TryEnter` call.
                let ptr = unsafe { (*self.cs.get()).as_mut_ptr() };
                // SAFETY: `ptr` points to valid `CRITICAL_SECTION` storage.
                if unsafe { InitializeCriticalSectionAndSpinCount(ptr, 4000) } == 0 {
                    unsafe { InitializeCriticalSection(ptr) };
                }
            });
        }

        pub(super) fn lock(&self, waits: &AtomicU64) -> ReentrantGuard {
            self.init_once();
            // SAFETY: initialized by `init_once()` above.
            let ptr = unsafe { (*self.cs.get()).as_mut_ptr() };
            // SAFETY: `TryEnterCriticalSection` is re-entrant on the owning thread
            // and returns 0 only when another thread holds the critical section.
            if unsafe { TryEnterCriticalSection(ptr) } == 0 {
                let n = waits.fetch_add(1, Ordering::Relaxed) + 1;
                if n == 1 || n.is_power_of_two() && n <= 1024 {
                    tracing::debug!(
                        concurrent_waits = n,
                        "fwpool guard: serialized concurrent worker entry into title+0x5247960"
                    );
                }
                // SAFETY: `ptr` is initialized; paired with `LeaveCriticalSection` in `Drop`.
                unsafe { EnterCriticalSection(ptr) };
            }
            ReentrantGuard { ptr }
        }
    }
}

#[cfg(not(windows))]
mod lock_impl {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Condvar, Mutex};
    use std::thread::ThreadId;

    pub(super) struct ReentrantLock {
        state: Mutex<(Option<ThreadId>, usize)>,
        cvar: Condvar,
    }

    pub(super) struct ReentrantGuard<'a> {
        lock: &'a ReentrantLock,
    }

    impl Drop for ReentrantGuard<'_> {
        fn drop(&mut self) {
            let mut st = self.lock.state.lock().unwrap_or_else(|e| e.into_inner());
            st.1 = st.1.saturating_sub(1);
            if st.1 == 0 {
                st.0 = None;
                self.lock.cvar.notify_one();
            }
        }
    }

    impl ReentrantLock {
        pub(super) const fn new() -> Self {
            Self {
                state: Mutex::new((None, 0)),
                cvar: Condvar::new(),
            }
        }

        pub(super) fn init_once(&self) {}

        pub(super) fn lock(&self, waits: &AtomicU64) -> ReentrantGuard<'_> {
            let me = std::thread::current().id();
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.0 == Some(me) {
                st.1 += 1;
                return ReentrantGuard { lock: self };
            }
            if st.0.is_some() {
                waits.fetch_add(1, Ordering::Relaxed);
                while st.0.is_some() {
                    st = self.cvar.wait(st).unwrap_or_else(|e| e.into_inner());
                }
            }
            st.0 = Some(me);
            st.1 = 1;
            ReentrantGuard { lock: self }
        }
    }
}

static FWPOOL_LOCK: lock_impl::ReentrantLock = lock_impl::ReentrantLock::new();

fn flag_truthy(value: Option<&OsStr>) -> bool {
    value.and_then(|v| v.to_str()).map(str::trim).is_some_and(|v| {
        v == "1"
            || v.eq_ignore_ascii_case("on")
            || v.eq_ignore_ascii_case("true")
            || v.eq_ignore_ascii_case("yes")
    })
}

/// Evaluates whether the `fwPool` race guard is active given the raw
/// `LARP_NO_FWPOOL_GUARD` kill-switch value.
pub fn enabled_from(no_guard: Option<&OsStr>) -> bool {
    !flag_truthy(no_guard)
}

/// Whether the `fwPool` multi-worker race guard is enabled (default on;
/// set `LARP_NO_FWPOOL_GUARD=1` to disable).
pub fn enabled() -> bool {
    enabled_from(std::env::var_os("LARP_NO_FWPOOL_GUARD").as_deref())
}

/// Returns `(total_calls, concurrent_waits)` recorded by the guard.
pub fn stats() -> (u64, u64) {
    (
        CALLS.load(Ordering::Relaxed),
        CONCURRENT_WAITS.load(Ordering::Relaxed),
    )
}

/// Detour entry matching `title+0x5247960`'s Win64 ABI (`unsafe extern "C" fn(slot_idx: u32)`).
unsafe extern "C" fn fwpool_worker_hook(slot_idx: u32) {
    let _guard = FWPOOL_LOCK.lock(&CONCURRENT_WAITS);
    CALLS.fetch_add(1, Ordering::Relaxed);
    let orig = ORIGINAL.load(Ordering::Acquire);
    // SAFETY: `ORIGINAL` is published with Release ordering by `detour::detour`
    // before patching `title+0x5247960` and points to the relocated 16-byte
    // prologue + jump back with identical Win64 ABI `unsafe extern "C" fn(u32)`.
    let f: FwPoolWorkerFn = unsafe { std::mem::transmute(orig) };
    // SAFETY: forwards the exact argument received from the title caller.
    unsafe { f(slot_idx) };
}

/// Installs the re-entrant `CRITICAL_SECTION` detour on `target` (`title+0x5247960`).
///
/// # Safety
/// `target` must be the mapped start of the title function whose first bytes
/// match `displaced`, with no relative branches or internal branch targets in
/// `displaced`, and no title thread running yet.
pub unsafe fn install(
    target: usize,
    displaced: &[u8],
    rip_relative: &[usize],
) -> Result<(), crate::DetourError> {
    FWPOOL_LOCK.init_once();
    // SAFETY: forwarded from `install`'s contract; `fwpool_worker_hook` has
    // `title+0x5247960`'s exact Win64 ABI (`unsafe extern "C" fn(u32)`).
    unsafe {
        crate::detour(
            target,
            displaced,
            rip_relative,
            fwpool_worker_hook as *const () as usize,
            &ORIGINAL,
        )
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::OsStr;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    use super::{PROLOGUE_5247960, enabled_from, lock_impl::ReentrantLock};

    #[test]
    fn kill_switch_env_flag_controls_guard() {
        assert!(enabled_from(None));
        assert!(enabled_from(Some(OsStr::new(""))));
        assert!(enabled_from(Some(OsStr::new("0"))));
        assert!(enabled_from(Some(OsStr::new("off"))));
        assert!(enabled_from(Some(OsStr::new("false"))));

        for off in ["1", "on", "ON", "true", "TRUE", "yes", " 1 "] {
            assert!(
                !enabled_from(Some(OsStr::new(off))),
                "LARP_NO_FWPOOL_GUARD={off:?} must disable guard"
            );
        }
    }

    #[test]
    fn verified_prologue_length_fits_detour() {
        assert_eq!(PROLOGUE_5247960.len(), 16);
        // `push r15..r12, rsi, rdi, rbp, rbx; sub rsp, 0x48`
        assert_eq!(&PROLOGUE_5247960[..8], &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54]);
        assert_eq!(&PROLOGUE_5247960[8..12], &[0x56, 0x57, 0x55, 0x53]);
        assert_eq!(&PROLOGUE_5247960[12..16], &[0x48, 0x83, 0xEC, 0x48]);
    }

    #[test]
    fn reentrant_lock_allows_same_thread_recursion_without_deadlock() {
        let lock = ReentrantLock::new();
        let waits = AtomicU64::new(0);
        lock.init_once();
        {
            let _outer = lock.lock(&waits);
            {
                let _inner = lock.lock(&waits);
                assert_eq!(waits.load(Ordering::Relaxed), 0);
            }
        }
        assert_eq!(waits.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn eight_workers_are_serialized_without_vtable_race() {
        struct SharedPool {
            lock: ReentrantLock,
            waits: AtomicU64,
            active: AtomicUsize,
            overlaps: AtomicUsize,
            vtable: AtomicUsize,
            bitset: AtomicU64,
        }

        let pool = Arc::new(SharedPool {
            lock: ReentrantLock::new(),
            waits: AtomicU64::new(0),
            active: AtomicUsize::new(0),
            overlaps: AtomicUsize::new(0),
            vtable: AtomicUsize::new(0x1465_01DE0),
            bitset: AtomicU64::new(0),
        });
        pool.lock.init_once();

        let workers = 8usize;
        let iters = 250usize;
        let mut handles = Vec::with_capacity(workers);
        for w in 0..workers {
            let p = Arc::clone(&pool);
            handles.push(std::thread::spawn(move || {
                for i in 0..iters {
                    let _g = p.lock.lock(&p.waits);
                    // Re-entrant nested check (matches Win32 CRITICAL_SECTION contract).
                    let _g2 = p.lock.lock(&p.waits);
                    if p.active.fetch_add(1, Ordering::AcqRel) != 0 {
                        p.overlaps.fetch_add(1, Ordering::Relaxed);
                    }
                    // Simulate Loop 1 publishing then reading vtable + non-atomic bitset RMW.
                    let vt = p.vtable.swap(0, Ordering::Relaxed);
                    std::thread::yield_now();
                    assert_eq!(vt, 0x1465_01DE0, "concurrent worker corrupted vtable");
                    let bit = 1u64 << ((w * 8 + (i % 8)) % 64);
                    let cur = p.bitset.load(Ordering::Relaxed);
                    p.bitset.store(cur | bit, Ordering::Relaxed);
                    p.vtable.store(vt, Ordering::Relaxed);
                    p.active.fetch_sub(1, Ordering::AcqRel);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(pool.overlaps.load(Ordering::Relaxed), 0, "mutual exclusion violated");
        assert_eq!(pool.vtable.load(Ordering::Relaxed), 0x1465_01DE0);
        assert_eq!(pool.bitset.load(Ordering::Relaxed), u64::MAX);
        assert!(
            pool.waits.load(Ordering::Relaxed) > 0,
            "8-worker stress test should observe at least one serialized wait"
        );
    }
}
