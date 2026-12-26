//! Zero-Dependency Work-Stealing Executor & Typed Actor Runtime in Rust (`std` only).
//!
//! Architecture:
//! 1. Lock-Free Chase-Lev Work-Stealing Deque (`Worker` / `Stealer`)
//!    - Power-of-two `CircularBuffer<T>` with dynamic doubling growth
//!    - Retired-buffer retention in `DequeInner` so concurrent thieves never dereference freed memory
//!    - Acquire/Release/SeqCst memory ordering following Le et al. (PPoPP 2013)
//! 2. Multi-Threaded M:N Work-Stealing Scheduler (`Executor`)
//!    - Per-worker Chase-Lev deques, global injector queue, and XorShift64 randomized stealing
//!    - Thread-local worker registration for zero-contention LIFO local spawns and cooperative `join`
//!    - Atomic runtime telemetry (`ExecutorStats`: tasks executed, local pops, injector pops, steals)
//!    - Epoch-counter parking/unparking and clean graceful shutdown
//! 3. Typed Actor Runtime (`ActorSystem`, `ActorRef<M>`, `ActorContext<M>`)
//!    - Dmitry Vyukov lock-free intrusive MPSC mailbox with optional bounded capacity backpressure
//!    - Atomic 4-state scheduling state machine guaranteeing mutual exclusion on actor state
//!    - Asynchronous `send` / `try_send`, request-reply `ask` (oneshot channel with drop-detection)
//!    - Panic-catching supervision (`catch_unwind`), dead-letter tracking, and `SystemStats` telemetry

use std::any::Any;
use std::cell::{Cell, UnsafeCell};
use std::collections::VecDeque;
use std::fmt;
use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::panic::{self, AssertUnwindSafe};
use std::ptr;
use std::sync::atomic::{
    fence, AtomicBool, AtomicIsize, AtomicPtr, AtomicU64, AtomicU8, AtomicUsize, Ordering,
};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

// Lock-Free Chase-Lev Work-Stealing Deque

#[derive(Debug, PartialEq, Eq)]
pub enum Steal<T> {
    Empty,
    Retry,
    Success(T),
}

/// Power-of-two circular buffer backing a Chase-Lev deque.
///
/// Elements are stored as `UnsafeCell<MaybeUninit<T>>` so that:
/// - Slots can be mutated through shared references during lock-free owner/thief access.
/// - Dropping a retired buffer does not double-drop elements that were copied to a newer
///   buffer or already popped/stolen.
struct CircularBuffer<T> {
    slots: Box<[UnsafeCell<MaybeUninit<T>>]>,
    mask: usize,
}

impl<T> CircularBuffer<T> {
    fn new(cap: usize) -> Self {
        assert!(
            cap.is_power_of_two() && cap >= 2,
            "CircularBuffer capacity must be a power of two >= 2"
        );
        let mut v = Vec::with_capacity(cap);
        for _ in 0..cap {
            v.push(UnsafeCell::new(MaybeUninit::uninit()));
        }
        Self {
            slots: v.into_boxed_slice(),
            mask: cap - 1,
        }
    }

    #[inline]
    fn cap(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    fn slot_ptr(&self, idx: isize) -> *mut MaybeUninit<T> {
        let i = (idx as usize) & self.mask;
        // SAFETY: `i` is masked with `self.mask = cap - 1` where `cap` is a power of two,
        // so `i < self.slots.len()` always holds.
        unsafe { self.slots.get_unchecked(i).get() }
    }

    /// Writes `val` into the slot at logical index `idx`.
    ///
    /// # Safety
    /// Caller must be the sole owner thread and `idx` must not currently be readable
    /// by any thief (i.e., `idx == bottom` prior to advancing `bottom`).
    #[inline]
    unsafe fn write(&self, idx: isize, val: T) {
        // SAFETY: Exclusive write access at `bottom` is upheld by the caller.
        unsafe {
            ptr::write(self.slot_ptr(idx), MaybeUninit::new(val));
        }
    }

    /// Performs a bitwise copy of the `MaybeUninit<T>` at logical index `idx`.
    ///
    /// Leaving the result as `MaybeUninit<T>` ensures speculative reads by thieves
    /// that subsequently lose the `CAS(top, t, t+1)` race never run `Drop` on
    /// unowned or stale bytes.
    ///
    /// # Safety
    /// Caller must ensure `self` remains allocated for the duration of the read
    /// and only calls `.assume_init()` after proving exclusive ownership of `idx`.
    #[inline]
    unsafe fn read_uninit(&self, idx: isize) -> MaybeUninit<T> {
        // SAFETY: Buffer lifetime is guaranteed by `DequeInner` retirement retention.
        unsafe { ptr::read(self.slot_ptr(idx)) }
    }

    /// Drops the initialized element at logical index `idx` in place.
    ///
    /// # Safety
    /// Must only be called when no concurrent threads access the buffer (e.g. in `Drop`)
    /// and `idx` must hold a live, initialized `T`.
    #[inline]
    unsafe fn drop_in_place(&self, idx: isize) {
        // SAFETY: Caller guarantees exclusive access and initialized slot.
        unsafe {
            (*self.slot_ptr(idx)).assume_init_drop();
        }
    }

    /// Allocates a new buffer of twice the capacity and copies `[top, bottom)`.
    ///
    /// # Safety
    /// Caller must be the sole owner thread; `top..bottom` must be initialized
    /// in `self` (modulo concurrent thieves reading those same slots without mutating them).
    unsafe fn grow(&self, top: isize, bottom: isize) -> *mut CircularBuffer<T> {
        let new_cap = self.cap().checked_mul(2).expect("deque capacity overflow");
        let new_buf = Box::new(CircularBuffer::new(new_cap));
        let mut i = top;
        while i != bottom {
            // SAFETY: Reading `self` at `i` is read-only; concurrent thieves also only read.
            // Writing into `new_buf` is exclusive to the owner because `new_buf` is not published yet.
            unsafe {
                let raw = self.read_uninit(i);
                ptr::write(new_buf.slot_ptr(i), raw);
            }
            i = i.wrapping_add(1);
        }
        Box::into_raw(new_buf)
    }
}

struct DequeInner<T> {
    /// Index of the oldest element; incremented by thieves (and owner on last-element pop).
    top: AtomicIsize,
    /// Index of the next push slot; modified exclusively by the owner thread.
    bottom: AtomicIsize,
    /// Pointer to the active `CircularBuffer<T>`. Updated only by the owner on resize.
    buffer: AtomicPtr<CircularBuffer<T>>,
    /// Old buffers retained until `DequeInner` is dropped (when all `Worker` and `Stealer`
    /// handles are gone). Because capacity doubles each resize, at most O(log N) buffers
    /// are ever retired, guaranteeing lock-free thieves can never observe use-after-free.
    retired: Mutex<Vec<*mut CircularBuffer<T>>>,
}

// SAFETY: `DequeInner<T>` synchronizes ownership transfer of `T` via atomic `top`/`bottom`
// indices and Acquire/Release/SeqCst fences, so it is safe to share across threads when `T: Send`.
unsafe impl<T: Send> Send for DequeInner<T> {}
unsafe impl<T: Send> Sync for DequeInner<T> {}

impl<T> Drop for DequeInner<T> {
    fn drop(&mut self) {
        let t = self.top.load(Ordering::Relaxed);
        let b = self.bottom.load(Ordering::Relaxed);
        let buf_ptr = self.buffer.load(Ordering::Relaxed);

        // SAFETY: `&mut self` guarantees no `Worker` or `Stealer` remains alive.
        unsafe {
            let buf = &*buf_ptr;
            let mut i = t;
            while i != b {
                buf.drop_in_place(i);
                i = i.wrapping_add(1);
            }
            drop(Box::from_raw(buf_ptr));

            let retired = self.retired.get_mut().unwrap();
            for old_ptr in retired.drain(..) {
                // Retired buffers hold only `MaybeUninit<T>`, so dropping the Box
                // frees backing storage without double-dropping any `T`.
                drop(Box::from_raw(old_ptr));
            }
        }
    }
}

/// Owner handle to a Chase-Lev work-stealing deque (LIFO `push` / `pop`).
///
/// `!Sync` by design: only the single owning thread may call `push` and `pop`.
pub struct Worker<T> {
    inner: Arc<DequeInner<T>>,
    _not_sync: PhantomData<Cell<()>>,
}

/// Cloneable thief handle to a Chase-Lev work-stealing deque (FIFO `steal`).
pub struct Stealer<T> {
    inner: Arc<DequeInner<T>>,
}

impl<T> Clone for Stealer<T> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

/// Creates a new Chase-Lev work-stealing deque with the specified initial power-of-two capacity.
pub fn new_deque<T: Send>(initial_capacity: usize) -> (Worker<T>, Stealer<T>) {
    let cap = initial_capacity.max(2).next_power_of_two();
    let buf = Box::into_raw(Box::new(CircularBuffer::new(cap)));
    let inner = Arc::new(DequeInner {
        top: AtomicIsize::new(0),
        bottom: AtomicIsize::new(0),
        buffer: AtomicPtr::new(buf),
        retired: Mutex::new(Vec::new()),
    });
    (
        Worker {
            inner: Arc::clone(&inner),
            _not_sync: PhantomData,
        },
        Stealer { inner },
    )
}

impl<T: Send> Worker<T> {
    /// Pushes an element onto the bottom (owner's LIFO end) of the deque.
    pub fn push(&self, item: T) {
        let b = self.inner.bottom.load(Ordering::Relaxed);
        // Acquire synchronizes with thieves' SeqCst/Release CAS updates to `top`.
        let t = self.inner.top.load(Ordering::Acquire);
        let mut buf_ptr = self.inner.buffer.load(Ordering::Relaxed);

        // SAFETY: `buf_ptr` is owned by `self.inner` and only the owner thread mutates `buffer`.
        let cap = unsafe { (*buf_ptr).cap() } as isize;
        if b.wrapping_sub(t) >= cap {
            // SAFETY: Owner is exclusive writer; elements in `[t, b)` are live or being
            // read-only copied by concurrent thieves.
            let new_buf = unsafe { (*buf_ptr).grow(t, b) };
            // Release publishes the initialized contents of `new_buf` before any thief
            // can load `new_buf` via `buffer.load(Ordering::Acquire)`.
            self.inner.buffer.store(new_buf, Ordering::Release);
            // Retain the old buffer until `DequeInner::drop` so in-flight thieves never UAF.
            self.inner.retired.lock().unwrap().push(buf_ptr);
            buf_ptr = new_buf;
        }

        // SAFETY: `b` is strictly >= `top` and `< top + cap`, so `slot(b)` is unoccupied
        // and invisible to thieves until `bottom` is incremented with Release ordering.
        unsafe {
            (*buf_ptr).write(b, item);
        }

        // Release ensures the slot write and any prior buffer swap happen-before thieves
        // observe the updated `bottom` via `bottom.load(Ordering::Acquire)`.
        self.inner
            .bottom
            .store(b.wrapping_add(1), Ordering::Release);
    }

    /// Pops an element from the bottom (owner's LIFO end) of the deque.
    pub fn pop(&self) -> Option<T> {
        let b = self.inner.bottom.load(Ordering::Relaxed).wrapping_sub(1);
        let buf_ptr = self.inner.buffer.load(Ordering::Relaxed);
        self.inner.bottom.store(b, Ordering::Relaxed);

        // SeqCst fence establishes a total order between our decrement of `bottom` and
        // our subsequent load of `top`, paired with the thief's SeqCst fence between
        // its load of `top` and its load of `bottom`. This prevents both owner and thief
        // from missing each other's updates when only 1 item remains (Dekker-style ordering).
        fence(Ordering::SeqCst);

        let t = self.inner.top.load(Ordering::Relaxed);
        let size = b.wrapping_sub(t);

        if size < 0 {
            // Deque was empty; restore `bottom` back to `t` (= b + 1).
            self.inner
                .bottom
                .store(b.wrapping_add(1), Ordering::Relaxed);
            return None;
        }

        // SAFETY: `size >= 0` implies slot `b` was initialized by a prior owner `push`.
        let val = unsafe { (*buf_ptr).read_uninit(b) };

        if size > 0 {
            // At least one element remains below `b`, so no thief can claim `b`.
            // SAFETY: Owner has exclusive ownership of slot `b`.
            return Some(unsafe { val.assume_init() });
        }

        // `size == 0`: this is the last element; race against thieves with a SeqCst CAS on `top`.
        let won = self
            .inner
            .top
            .compare_exchange(
                t,
                t.wrapping_add(1),
                Ordering::SeqCst,
                Ordering::Relaxed,
            )
            .is_ok();

        // Restore `bottom` to `t + 1` (= `b + 1`), leaving the deque empty regardless of winner.
        self.inner
            .bottom
            .store(b.wrapping_add(1), Ordering::Relaxed);

        if won {
            // SAFETY: CAS succeeded, granting this owner thread exclusive ownership of `val`.
            Some(unsafe { val.assume_init() })
        } else {
            // A thief won the last element; `val` remains `MaybeUninit` and is not dropped.
            None
        }
    }

    /// Creates a new `Stealer` handle pointing to this deque.
    pub fn stealer(&self) -> Stealer<T> {
        Stealer {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<T: Send> Stealer<T> {
    /// Attempts to steal the oldest element from the top (FIFO end) of the deque.
    pub fn steal(&self) -> Steal<T> {
        // Acquire synchronizes with prior SeqCst CAS updates to `top`.
        let t = self.inner.top.load(Ordering::Acquire);

        // SeqCst fence pairs with `Worker::pop`'s SeqCst fence so either the owner sees
        // our CAS or we see the owner's decremented `bottom`.
        fence(Ordering::SeqCst);

        // Acquire synchronizes with `Worker::push`'s Release store to `bottom`, ensuring
        // both the element write and any preceding `buffer` growth store are visible.
        let b = self.inner.bottom.load(Ordering::Acquire);

        if b.wrapping_sub(t) <= 0 {
            return Steal::Empty;
        }

        // Acquire synchronizes with `Worker::push`'s Release store when publishing a grown buffer.
        let buf_ptr = self.inner.buffer.load(Ordering::Acquire);

        // Speculatively read slot `t` BEFORE advancing `top` (once `top` advances, the owner
        // could wrap around and overwrite slot `t`).
        // SAFETY: `buf_ptr` stays valid for the lifetime of `self.inner` (retirement retention),
        // and we do not assume initialization until `CAS(top, t, t+1)` succeeds.
        let val = unsafe { (*buf_ptr).read_uninit(t) };

        if self
            .inner
            .top
            .compare_exchange(
                t,
                t.wrapping_add(1),
                Ordering::SeqCst,
                Ordering::Relaxed,
            )
            .is_ok()
        {
            // SAFETY: CAS succeeded, transferring exclusive ownership of slot `t` to this thief.
            // Because `b > t` was observed via Acquire after the owner's Release store to `bottom`,
            // slot `t` is guaranteed to hold a properly initialized `T`.
            Steal::Success(unsafe { val.assume_init() })
        } else {
            // Lost the race to another thief or the owner; discard speculative `MaybeUninit<T>`.
            Steal::Retry
        }
    }
}

// Multi-Threaded M:N Work-Stealing Executor

type Task = Box<dyn FnOnce() + Send + 'static>;

/// Snapshot of work-stealing executor telemetry counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExecutorStats {
    pub tasks_executed: u64,
    pub local_pops: u64,
    pub injector_pops: u64,
    pub tasks_stolen: u64,
}

struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }
}

/// Global injector queue with an atomic length fast-path so workers avoid locking when empty.
struct Injector {
    queue: Mutex<VecDeque<Task>>,
    len: AtomicUsize,
}

impl Injector {
    fn new() -> Self {
        Self {
            queue: Mutex::new(VecDeque::new()),
            len: AtomicUsize::new(0),
        }
    }

    fn push(&self, task: Task) {
        let mut q = self.queue.lock().unwrap();
        q.push_back(task);
        self.len.fetch_add(1, Ordering::Release);
    }

    fn pop(&self) -> Option<Task> {
        if self.len.load(Ordering::Acquire) == 0 {
            return None;
        }
        let mut q = self.queue.lock().unwrap();
        let item = q.pop_front();
        if item.is_some() {
            self.len.fetch_sub(1, Ordering::Release);
        }
        item
    }

    fn is_empty(&self) -> bool {
        self.len.load(Ordering::Acquire) == 0
    }
}

struct ParkState {
    mutex: Mutex<u64>,
    cvar: Condvar,
    parked: AtomicUsize,
}

impl ParkState {
    fn new() -> Self {
        Self {
            mutex: Mutex::new(0),
            cvar: Condvar::new(),
            parked: AtomicUsize::new(0),
        }
    }

    #[inline]
    fn unpark_one(&self) {
        if self.parked.load(Ordering::Acquire) > 0 {
            let mut epoch = self.mutex.lock().unwrap();
            *epoch = epoch.wrapping_add(1);
            self.cvar.notify_one();
        }
    }

    fn unpark_all(&self) {
        let mut epoch = self.mutex.lock().unwrap();
        *epoch = epoch.wrapping_add(1);
        self.cvar.notify_all();
    }
}

static NEXT_EXECUTOR_ID: AtomicU64 = AtomicU64::new(1);

struct ExecutorShared {
    id: u64,
    num_workers: usize,
    injector: Injector,
    stealers: Vec<Stealer<Task>>,
    park: ParkState,
    shutdown: AtomicBool,
    pending_tasks: AtomicUsize,
    idle_cvar: Condvar,
    idle_mutex: Mutex<()>,
    tasks_executed: AtomicU64,
    local_pops: AtomicU64,
    injector_pops: AtomicU64,
    tasks_stolen: AtomicU64,
}

impl ExecutorShared {
    fn notify_task_done(&self) {
        if self.pending_tasks.fetch_sub(1, Ordering::AcqRel) == 1 {
            let _guard = self.idle_mutex.lock().unwrap();
            self.idle_cvar.notify_all();
        }
    }

    #[inline]
    fn run_task(&self, task: Task) {
        self.tasks_executed.fetch_add(1, Ordering::Relaxed);
        task();
    }
}

struct LocalWorker {
    executor_id: u64,
    worker_id: usize,
    deque: Worker<Task>,
    rng: XorShift64,
    ticks: u32,
    shared: Arc<ExecutorShared>,
}

impl LocalWorker {
    fn find_task(&mut self) -> Option<Task> {
        self.ticks = self.ticks.wrapping_add(1);

        // Periodically poll the global injector (every 61 ticks) to prevent starvation.
        if self.ticks % 61 == 0 {
            if let Some(t) = self.shared.injector.pop() {
                self.shared.injector_pops.fetch_add(1, Ordering::Relaxed);
                return Some(t);
            }
        }

        if let Some(t) = self.deque.pop() {
            self.shared.local_pops.fetch_add(1, Ordering::Relaxed);
            return Some(t);
        }

        if let Some(t) = self.shared.injector.pop() {
            self.shared.injector_pops.fetch_add(1, Ordering::Relaxed);
            return Some(t);
        }

        let n = self.shared.num_workers;
        if n > 1 {
            let start = (self.rng.next_u64() as usize) % n;
            for offset in 0..n {
                let victim = (start + offset) % n;
                if victim == self.worker_id {
                    continue;
                }
                loop {
                    match self.shared.stealers[victim].steal() {
                        Steal::Success(t) => {
                            self.shared.tasks_stolen.fetch_add(1, Ordering::Relaxed);
                            return Some(t);
                        }
                        Steal::Empty => break,
                        Steal::Retry => std::hint::spin_loop(),
                    }
                }
            }
        }

        None
    }
}

thread_local! {
    static CURRENT_WORKER: Cell<*mut LocalWorker> = const { Cell::new(ptr::null_mut()) };
}

/// Multi-threaded M:N work-stealing task scheduler.
pub struct Executor {
    shared: Arc<ExecutorShared>,
    handles: Mutex<Vec<JoinHandle<()>>>,
}

impl Executor {
    pub fn new(num_workers: usize) -> Arc<Self> {
        let num_workers = num_workers.max(1);
        let mut workers = Vec::with_capacity(num_workers);
        let mut stealers = Vec::with_capacity(num_workers);

        for _ in 0..num_workers {
            let (w, s) = new_deque(256);
            workers.push(w);
            stealers.push(s);
        }

        let shared = Arc::new(ExecutorShared {
            id: NEXT_EXECUTOR_ID.fetch_add(1, Ordering::Relaxed),
            num_workers,
            injector: Injector::new(),
            stealers,
            park: ParkState::new(),
            shutdown: AtomicBool::new(false),
            pending_tasks: AtomicUsize::new(0),
            idle_cvar: Condvar::new(),
            idle_mutex: Mutex::new(()),
            tasks_executed: AtomicU64::new(0),
            local_pops: AtomicU64::new(0),
            injector_pops: AtomicU64::new(0),
            tasks_stolen: AtomicU64::new(0),
        });

        let mut handles = Vec::with_capacity(num_workers);
        for (worker_id, deque) in workers.into_iter().enumerate() {
            let shared_clone = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name(format!("ws-worker-{}", worker_id))
                .spawn(move || {
                    worker_loop(worker_id, deque, shared_clone);
                })
                .expect("failed to spawn worker thread");
            handles.push(handle);
        }

        Arc::new(Self {
            shared,
            handles: Mutex::new(handles),
        })
    }

    pub fn num_workers(&self) -> usize {
        self.shared.num_workers
    }

    pub fn stats(&self) -> ExecutorStats {
        ExecutorStats {
            tasks_executed: self.shared.tasks_executed.load(Ordering::Relaxed),
            local_pops: self.shared.local_pops.load(Ordering::Relaxed),
            injector_pops: self.shared.injector_pops.load(Ordering::Relaxed),
            tasks_stolen: self.shared.tasks_stolen.load(Ordering::Relaxed),
        }
    }

    /// Internal spawn helper that pushes onto the local Chase-Lev deque if invoked
    /// from a worker thread belonging to this executor, or onto the global injector otherwise.
    fn spawn_boxed(&self, task: Task) {
        let mut task_opt = Some(task);
        CURRENT_WORKER.with(|cell| {
            let ptr = cell.get();
            if !ptr.is_null() {
                // SAFETY: `ptr` is valid for the duration of `worker_loop` on this thread.
                let local = unsafe { &*ptr };
                if local.executor_id == self.shared.id {
                    if let Some(t) = task_opt.take() {
                        local.deque.push(t);
                    }
                }
            }
        });

        if let Some(t) = task_opt {
            self.shared.injector.push(t);
        }
        self.shared.park.unpark_one();
    }

    /// Spawns a task onto the executor.
    ///
    /// If invoked from a worker thread belonging to this executor, pushes directly onto
    /// the thread-local Chase-Lev deque for cache locality and zero lock contention.
    /// Otherwise pushes to the global injector queue.
    pub fn spawn<F>(&self, f: F)
    where
        F: FnOnce() + Send + 'static,
    {
        let shared = Arc::clone(&self.shared);
        shared.pending_tasks.fetch_add(1, Ordering::AcqRel);
        let task: Task = Box::new(move || {
            f();
            shared.notify_task_done();
        });
        self.spawn_boxed(task);
    }

    /// Fork-join primitive (`Rayon`-style) supporting arbitrarily deep divide-and-conquer
    /// parallelism without deadlocking worker threads.
    ///
    /// Pushes `oper_b` onto the local Chase-Lev deque (making it stealable by idle peers),
    /// executes `oper_a` inline, and then either executes `oper_b` inline (if un-stolen)
    /// or cooperatively runs other stolen tasks while waiting for `oper_b` to finish.
    pub fn join<A, B, RA, RB>(&self, oper_a: A, oper_b: B) -> (RA, RB)
    where
        A: FnOnce() -> RA + Send,
        B: FnOnce() -> RB + Send,
        RA: Send,
        RB: Send,
    {
        let on_this_executor = CURRENT_WORKER.with(|cell| {
            let ptr = cell.get();
            // SAFETY: Thread-local pointer valid during `worker_loop`.
            !ptr.is_null() && unsafe { (*ptr).executor_id == self.shared.id }
        });

        if !on_this_executor {
            struct ExternalFrame<A, B, RA, RB> {
                oper_a: UnsafeCell<Option<A>>,
                oper_b: UnsafeCell<Option<B>>,
                result: UnsafeCell<Option<(RA, RB)>>,
                done: Mutex<bool>,
                cvar: Condvar,
            }

            unsafe fn run_external<A, B, RA, RB>(
                frame_addr: usize,
                exec_shared: &Arc<ExecutorShared>,
            ) where
                A: FnOnce() -> RA + Send,
                B: FnOnce() -> RB + Send,
                RA: Send,
                RB: Send,
            {
                // SAFETY: Calling thread blocks on `frame.cvar` until `done == true`.
                unsafe {
                    let frame = &*(frame_addr as *const ExternalFrame<A, B, RA, RB>);
                    let a = (*frame.oper_a.get()).take().unwrap();
                    let b = (*frame.oper_b.get()).take().unwrap();
                    let res = join_inner(exec_shared, a, b);
                    *frame.result.get() = Some(res);
                    let mut done = frame.done.lock().unwrap();
                    *done = true;
                    frame.cvar.notify_one();
                }
            }

            let frame = ExternalFrame {
                oper_a: UnsafeCell::new(Some(oper_a)),
                oper_b: UnsafeCell::new(Some(oper_b)),
                result: UnsafeCell::new(None),
                done: Mutex::new(false),
                cvar: Condvar::new(),
            };
            let frame_addr = (&frame as *const ExternalFrame<A, B, RA, RB>) as usize;
            let runner: unsafe fn(usize, &Arc<ExecutorShared>) = run_external::<A, B, RA, RB>;
            let exec_shared = Arc::clone(&self.shared);
            let shared_done = Arc::clone(&self.shared);
            shared_done.pending_tasks.fetch_add(1, Ordering::AcqRel);

            self.spawn_boxed(Box::new(move || {
                // SAFETY: `frame` lives on caller's stack until `frame.done == true`.
                unsafe { runner(frame_addr, &exec_shared) };
                shared_done.notify_task_done();
            }));

            let mut done = frame.done.lock().unwrap();
            while !*done {
                done = frame.cvar.wait(done).unwrap();
            }
            drop(done);
            // SAFETY: Worker finished writing `frame.result` before setting `done = true`.
            return unsafe { (*frame.result.get()).take().unwrap() };
        }

        join_inner(&self.shared, oper_a, oper_b)
    }

    /// Blocks until all currently queued and running tasks have completed.
    pub fn wait_idle(&self) {
        let mut guard = self.shared.idle_mutex.lock().unwrap();
        while self.shared.pending_tasks.load(Ordering::Acquire) > 0 {
            guard = self.shared.idle_cvar.wait(guard).unwrap();
        }
    }

    /// Gracefully shuts down the executor after draining all pending tasks.
    pub fn shutdown(&self) {
        self.wait_idle();
        self.shared.shutdown.store(true, Ordering::Release);
        self.shared.park.unpark_all();
        let mut handles = self.handles.lock().unwrap();
        for h in handles.drain(..) {
            let _ = h.join();
        }
    }
}

impl Drop for Executor {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn join_inner<A, B, RA, RB>(shared: &Arc<ExecutorShared>, oper_a: A, oper_b: B) -> (RA, RB)
where
    A: FnOnce() -> RA + Send,
    B: FnOnce() -> RB + Send,
    RA: Send,
    RB: Send,
{
    const PENDING: u8 = 0;
    const CLAIMED: u8 = 1;
    const DONE: u8 = 2;

    // Heap-allocated `LatchHeader` ensures that if the owner claims `oper_b` locally
    // and returns, a thief that later pops `task_b` only reads `header.state` (sees
    // `DONE`) and NEVER touches the returned stack frame `StackSlots`. Conversely, if
    // the thief wins `CAS(PENDING -> CLAIMED)`, the owner waits until `state == DONE`,
    // keeping `StackSlots` alive on the stack for the entire execution of `oper_b`.
    struct LatchHeader {
        state: AtomicU8,
    }

    struct StackSlots<B, RB> {
        func: UnsafeCell<Option<B>>,
        result: UnsafeCell<Option<RB>>,
    }

    unsafe fn run_thief<B, RB>(slots_addr: usize)
    where
        B: FnOnce() -> RB + Send,
        RB: Send,
    {
        // SAFETY: Invoked only by the thief that won `CAS(PENDING -> CLAIMED)`;
        // owner will not return until `header.state == DONE`.
        unsafe {
            let s = &*(slots_addr as *const StackSlots<B, RB>);
            let f = (*s.func.get()).take().unwrap();
            let r = f();
            *s.result.get() = Some(r);
        }
    }

    let header = Arc::new(LatchHeader {
        state: AtomicU8::new(PENDING),
    });
    let slots = StackSlots {
        func: UnsafeCell::new(Some(oper_b)),
        result: UnsafeCell::new(None),
    };

    let header_thief = Arc::clone(&header);
    let slots_addr = (&slots as *const StackSlots<B, RB>) as usize;
    let runner: unsafe fn(usize) = run_thief::<B, RB>;

    let task_b: Task = Box::new(move || {
        if header_thief
            .state
            .compare_exchange(PENDING, CLAIMED, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            // SAFETY: We won `PENDING -> CLAIMED`; owner waits for `DONE` before returning.
            unsafe { runner(slots_addr) };
            header_thief.state.store(DONE, Ordering::Release);
        }
    });

    // Push `task_b` to our local Chase-Lev deque so idle peers can steal it.
    CURRENT_WORKER.with(|cell| {
        let ptr = cell.get();
        // SAFETY: Valid for the duration of `worker_loop` on this thread.
        let local = unsafe { &*ptr };
        local.deque.push(task_b);
    });
    shared.park.unpark_one();

    // Run `oper_a` directly on this worker.
    let res_a = oper_a();

    // Try to claim `oper_b` locally if no thief has started it yet.
    if header
        .state
        .compare_exchange(PENDING, CLAIMED, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
    {
        // SAFETY: We won `PENDING -> CLAIMED`, so no thief will ever dereference `slots`.
        let f = unsafe { (*slots.func.get()).take().unwrap() };
        let res_b = f();
        header.state.store(DONE, Ordering::Release);
        return (res_a, res_b);
    }

    while header.state.load(Ordering::Acquire) != DONE {
        let helped = CURRENT_WORKER.with(|cell| {
            let ptr = cell.get();
            // SAFETY: Exclusive to this thread during `worker_loop`.
            let local = unsafe { &mut *ptr };
            if let Some(t) = local.find_task() {
                shared.run_task(t);
                true
            } else {
                false
            }
        });
        if !helped {
            std::hint::spin_loop();
        }
    }

    // SAFETY: `state == DONE` observed with Acquire synchronizes-with the thief's Release
    // store after writing `*slots.result.get()`.
    let res_b = unsafe { (*slots.result.get()).take().unwrap() };
    (res_a, res_b)
}

fn worker_loop(worker_id: usize, deque: Worker<Task>, shared: Arc<ExecutorShared>) {
    let seed = (worker_id as u64 + 1)
        .wrapping_mul(0x517C_C1B7_2722_0A95)
        ^ shared.id.wrapping_mul(0x9E37_79B9_7F4A_7C15);

    let mut local = LocalWorker {
        executor_id: shared.id,
        worker_id,
        deque,
        rng: XorShift64::new(seed),
        ticks: 0,
        shared: Arc::clone(&shared),
    };

    struct ClearGuard;
    impl Drop for ClearGuard {
        fn drop(&mut self) {
            CURRENT_WORKER.with(|c| c.set(ptr::null_mut()));
        }
    }

    CURRENT_WORKER.with(|c| c.set(&mut local as *mut LocalWorker));
    let _guard = ClearGuard;

    let mut idle_spins: u32 = 0;

    loop {
        if let Some(task) = local.find_task() {
            idle_spins = 0;
            shared.run_task(task);
            continue;
        }

        if shared.shutdown.load(Ordering::Acquire) && shared.injector.is_empty() {
            let mut any_left = false;
            for (i, s) in shared.stealers.iter().enumerate() {
                if i == worker_id {
                    continue;
                }
                match s.steal() {
                    Steal::Success(t) => {
                        shared.tasks_stolen.fetch_add(1, Ordering::Relaxed);
                        shared.run_task(t);
                        any_left = true;
                        break;
                    }
                    Steal::Retry => {
                        any_left = true;
                        break;
                    }
                    Steal::Empty => {}
                }
            }
            if !any_left {
                break;
            }
            continue;
        }

        if idle_spins < 32 {
            idle_spins += 1;
            std::hint::spin_loop();
            continue;
        }
        if idle_spins < 48 {
            idle_spins += 1;
            thread::yield_now();
            continue;
        }

        let mut epoch = shared.park.mutex.lock().unwrap();
        let observed_epoch = *epoch;
        shared.park.parked.fetch_add(1, Ordering::SeqCst);

        if shared.shutdown.load(Ordering::Acquire)
            || !shared.injector.is_empty()
            || shared.pending_tasks.load(Ordering::Acquire) > 0
        {
            if let Some(t) = local.find_task() {
                shared.park.parked.fetch_sub(1, Ordering::SeqCst);
                drop(epoch);
                idle_spins = 0;
                shared.run_task(t);
                continue;
            }
            if shared.shutdown.load(Ordering::Acquire) {
                shared.park.parked.fetch_sub(1, Ordering::SeqCst);
                drop(epoch);
                continue;
            }
        }

        if *epoch == observed_epoch {
            let (new_guard, _) = shared
                .park
                .cvar
                .wait_timeout(epoch, Duration::from_millis(2))
                .unwrap();
            epoch = new_guard;
        }
        shared.park.parked.fetch_sub(1, Ordering::SeqCst);
        drop(epoch);
        idle_spins = 0;
    }
}

// Lock-Free MPSC Mailbox (Dmitry Vyukov Intrusive Linked Queue)

struct MpscNode<T> {
    next: AtomicPtr<MpscNode<T>>,
    value: UnsafeCell<Option<T>>,
}

impl<T> MpscNode<T> {
    fn new(val: Option<T>) -> *mut Self {
        Box::into_raw(Box::new(Self {
            next: AtomicPtr::new(ptr::null_mut()),
            value: UnsafeCell::new(val),
        }))
    }
}

enum PopResult<T> {
    Data(T),
    Empty,
    Inconsistent,
}

/// Lock-free Multi-Producer Single-Consumer FIFO queue (Vyukov algorithm).
///
/// Producers execute wait-free (`swap` + `store`); the single consumer is guaranteed
/// mutual exclusion by the actor's atomic scheduling state machine.
pub struct MpscQueue<T> {
    head: AtomicPtr<MpscNode<T>>,
    tail: UnsafeCell<*mut MpscNode<T>>,
    stub: *mut MpscNode<T>,
}

// SAFETY: Producers synchronize via atomic `head.swap(AcqRel)` and `prev.next.store(Release)`.
// Consumer calls (`pop`) are externally serialized by the actor state machine with Acquire/Release.
unsafe impl<T: Send> Send for MpscQueue<T> {}
unsafe impl<T: Send> Sync for MpscQueue<T> {}

impl<T> MpscQueue<T> {
    pub fn new() -> Self {
        let stub = MpscNode::new(None);
        Self {
            head: AtomicPtr::new(stub),
            tail: UnsafeCell::new(stub),
            stub,
        }
    }

    /// Wait-free enqueue from any producer thread.
    pub fn push(&self, value: T) {
        let node = MpscNode::new(Some(value));
        // AcqRel forms a release sequence across concurrent producers so `prev` is valid.
        let prev = self.head.swap(node, Ordering::AcqRel);
        // SAFETY: `prev` is either `stub` or a previously allocated node that cannot be freed
        // by the consumer until `prev.next` becomes non-null.
        // Release publishes `node`'s initialized value to the consumer.
        unsafe {
            (*prev).next.store(node, Ordering::Release);
        }
    }

    /// Pops the oldest message.
    ///
    /// # Safety
    /// Must never be called concurrently by more than one thread at a time.
    unsafe fn pop_raw(&self) -> PopResult<T> {
        // SAFETY: Caller guarantees single-consumer mutual exclusion.
        unsafe {
            let mut tail = *self.tail.get();
            let mut next = (*tail).next.load(Ordering::Acquire);

            if tail == self.stub {
                if next.is_null() {
                    return PopResult::Empty;
                }
                *self.tail.get() = next;
                tail = next;
                next = (*tail).next.load(Ordering::Acquire);
            }

            if !next.is_null() {
                *self.tail.get() = next;
                let val = (*tail).value.get().as_mut().unwrap().take().unwrap();
                drop(Box::from_raw(tail));
                return PopResult::Data(val);
            }

            let head = self.head.load(Ordering::Acquire);
            if tail != head {
                // A producer swapped `head` but has not yet written `prev.next`.
                return PopResult::Inconsistent;
            }

            // Re-insert `stub` so we can unlink and free the last real node `tail`.
            (*self.stub).next.store(ptr::null_mut(), Ordering::Relaxed);
            let prev = self.head.swap(self.stub, Ordering::AcqRel);
            (*prev).next.store(self.stub, Ordering::Release);

            next = (*tail).next.load(Ordering::Acquire);
            if !next.is_null() {
                *self.tail.get() = next;
                let val = (*tail).value.get().as_mut().unwrap().take().unwrap();
                drop(Box::from_raw(tail));
                return PopResult::Data(val);
            }

            PopResult::Inconsistent
        }
    }

    /// Pops one message, spinning briefly only if a producer is mid-link (`Inconsistent`).
    ///
    /// # Safety
    /// Must never be called concurrently by more than one thread at a time.
    pub unsafe fn pop(&self) -> Option<T> {
        loop {
            // SAFETY: Single-consumer invariant upheld by caller.
            match unsafe { self.pop_raw() } {
                PopResult::Data(v) => return Some(v),
                PopResult::Empty => return None,
                PopResult::Inconsistent => std::hint::spin_loop(),
            }
        }
    }
}

impl<T> Drop for MpscQueue<T> {
    fn drop(&mut self) {
        // SAFETY: `&mut self` guarantees exclusive access with no active producers or consumers.
        unsafe {
            while self.pop().is_some() {}
            drop(Box::from_raw(self.stub));
        }
    }
}

// Oneshot Channel (for Request-Reply `ask`)

#[derive(Debug, PartialEq, Eq)]
pub enum AskError {
    ActorStopped,
    MailboxFull,
    ReplyDropped,
    Timeout,
}

impl fmt::Display for AskError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AskError::ActorStopped => write!(f, "actor is stopped"),
            AskError::MailboxFull => write!(f, "actor mailbox is full"),
            AskError::ReplyDropped => write!(f, "reply channel dropped without response"),
            AskError::Timeout => write!(f, "ask timed out"),
        }
    }
}

struct OneshotInner<T> {
    state: Mutex<Option<Result<T, AskError>>>,
    cvar: Condvar,
}

pub struct OneshotSender<T> {
    inner: Arc<OneshotInner<T>>,
    sent: bool,
}

impl<T> OneshotSender<T> {
    pub fn send(mut self, value: T) {
        let mut guard = self.inner.state.lock().unwrap();
        *guard = Some(Ok(value));
        self.sent = true;
        self.inner.cvar.notify_one();
    }
}

impl<T> Drop for OneshotSender<T> {
    fn drop(&mut self) {
        if !self.sent {
            let mut guard = self.inner.state.lock().unwrap();
            if guard.is_none() {
                *guard = Some(Err(AskError::ReplyDropped));
                self.inner.cvar.notify_one();
            }
        }
    }
}

pub struct OneshotReceiver<T> {
    inner: Arc<OneshotInner<T>>,
}

impl<T> OneshotReceiver<T> {
    pub fn recv(self) -> Result<T, AskError> {
        let mut guard = self.inner.state.lock().unwrap();
        while guard.is_none() {
            guard = self.inner.cvar.wait(guard).unwrap();
        }
        guard.take().unwrap()
    }

    pub fn recv_timeout(self, timeout: Duration) -> Result<T, AskError> {
        let deadline = Instant::now() + timeout;
        let mut guard = self.inner.state.lock().unwrap();
        while guard.is_none() {
            let now = Instant::now();
            if now >= deadline {
                return Err(AskError::Timeout);
            }
            let (g, _) = self
                .inner
                .cvar
                .wait_timeout(guard, deadline - now)
                .unwrap();
            guard = g;
        }
        guard.take().unwrap()
    }
}

pub fn oneshot<T>() -> (OneshotSender<T>, OneshotReceiver<T>) {
    let inner = Arc::new(OneshotInner {
        state: Mutex::new(None),
        cvar: Condvar::new(),
    });
    (
        OneshotSender {
            inner: Arc::clone(&inner),
            sent: false,
        },
        OneshotReceiver { inner },
    )
}

// Typed Actor Runtime with Atomic Scheduling, Backpressure & Supervision

#[derive(Debug, Clone, Copy)]
pub enum SupervisionStrategy {
    Stop,
    Restart { max_restarts: usize },
}

pub trait Actor: Send + 'static {
    type Message: Send + 'static;

    fn on_start(&mut self, _ctx: &ActorContext<Self::Message>) {}
    fn on_message(&mut self, msg: Self::Message, ctx: &ActorContext<Self::Message>);
    fn on_restart(&mut self, _ctx: &ActorContext<Self::Message>, _restart_count: usize) {}
}

pub struct ActorContext<M: Send + 'static> {
    self_ref: ActorRef<M>,
    restart_count: usize,
}

impl<M: Send + 'static> ActorContext<M> {
    pub fn self_ref(&self) -> ActorRef<M> {
        self.self_ref.clone()
    }

    pub fn restart_count(&self) -> usize {
        self.restart_count
    }
}

#[derive(PartialEq, Eq)]
pub enum SendError<M> {
    Full(M),
    Stopped(M),
}

impl<M> SendError<M> {
    pub fn into_inner(self) -> M {
        match self {
            SendError::Full(m) | SendError::Stopped(m) => m,
        }
    }
}

impl<M> fmt::Debug for SendError<M> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SendError::Full(_) => write!(f, "SendError::Full(..)"),
            SendError::Stopped(_) => write!(f, "SendError::Stopped(..)"),
        }
    }
}

impl<M> fmt::Display for SendError<M> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SendError::Full(_) => write!(f, "actor mailbox is full"),
            SendError::Stopped(_) => write!(f, "actor is stopped"),
        }
    }
}

/// Snapshot of combined executor and actor runtime telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SystemStats {
    pub executor: ExecutorStats,
    pub dead_letters: u64,
    pub actor_restarts: u64,
}

struct ActorSystemMetrics {
    dead_letters: AtomicU64,
    actor_restarts: AtomicU64,
}

impl ActorSystemMetrics {
    fn new() -> Self {
        Self {
            dead_letters: AtomicU64::new(0),
            actor_restarts: AtomicU64::new(0),
        }
    }
}

// Atomic actor scheduling states:
// IDLE (0): not queued or running
// RUNNING (1): queued on executor or actively executing on one worker
// NOTIFIED (2): RUNNING and a new message arrived during the current drain
// STOPPED (3): permanently terminated
const STATE_IDLE: u8 = 0;
const STATE_RUNNING: u8 = 1;
const STATE_NOTIFIED: u8 = 2;
const STATE_STOPPED: u8 = 3;

const MAILBOX_BATCH_LIMIT: usize = 64;

trait MailboxEndpoint<M: Send + 'static>: Send + Sync {
    fn try_send_msg(self: Arc<Self>, msg: M) -> Result<(), SendError<M>>;
    fn stop(&self);
    fn restarts(&self) -> usize;
    fn is_stopped(&self) -> bool;
    fn mailbox_len(&self) -> usize;
    fn mailbox_capacity(&self) -> Option<usize>;
}

struct ActorCell<A, F>
where
    A: Actor,
    F: Fn() -> A + Send + Sync + 'static,
{
    executor: Arc<Executor>,
    metrics: Arc<ActorSystemMetrics>,
    mailbox: MpscQueue<A::Message>,
    mailbox_capacity: Option<usize>,
    mailbox_len: AtomicUsize,
    sched_state: AtomicU8,
    actor: UnsafeCell<Option<A>>,
    factory: F,
    strategy: SupervisionStrategy,
    restarts: AtomicUsize,
}

// SAFETY: `actor` is accessed exclusively by the single worker holding the `RUNNING`/`NOTIFIED`
// token in `sched_state`, synchronized via AcqRel/Acquire/Release transitions.
unsafe impl<A, F> Send for ActorCell<A, F>
where
    A: Actor,
    F: Fn() -> A + Send + Sync + 'static,
{
}
unsafe impl<A, F> Sync for ActorCell<A, F>
where
    A: Actor,
    F: Fn() -> A + Send + Sync + 'static,
{
}

struct ActorHandle<A, F>
where
    A: Actor,
    F: Fn() -> A + Send + Sync + 'static,
{
    cell: Arc<ActorCell<A, F>>,
}

impl<A, F> ActorHandle<A, F>
where
    A: Actor,
    F: Fn() -> A + Send + Sync + 'static,
{
    fn schedule(self: &Arc<Self>) {
        let handle = Arc::clone(self);
        self.cell.executor.spawn(move || {
            handle.run_turn();
        });
    }

    fn run_turn(self: Arc<Self>) {
        let cell = &self.cell;
        let mut processed = 0usize;

        loop {
            let cur = cell.sched_state.load(Ordering::Acquire);
            if cur == STATE_STOPPED {
                return;
            }
            if cur == STATE_NOTIFIED {
                let _ = cell.sched_state.compare_exchange(
                    STATE_NOTIFIED,
                    STATE_RUNNING,
                    Ordering::Acquire,
                    Ordering::Relaxed,
                );
            }

            while processed < MAILBOX_BATCH_LIMIT {
                if cell.sched_state.load(Ordering::Acquire) == STATE_STOPPED {
                    return;
                }

                // SAFETY: Holding the `RUNNING`/`NOTIFIED` state guarantees single-consumer access.
                let msg = match unsafe { cell.mailbox.pop() } {
                    Some(m) => {
                        cell.mailbox_len.fetch_sub(1, Ordering::AcqRel);
                        m
                    }
                    None => break,
                };
                processed += 1;

                let self_ref = ActorRef {
                    endpoint: Arc::clone(&self) as Arc<dyn MailboxEndpoint<A::Message>>,
                };
                let ctx = ActorContext {
                    self_ref,
                    restart_count: cell.restarts.load(Ordering::Relaxed),
                };

                // SAFETY: Exclusive access to `cell.actor` guaranteed by `sched_state`.
                let actor_slot = unsafe { &mut *cell.actor.get() };
                if actor_slot.is_none() {
                    let mut fresh = (cell.factory)();
                    fresh.on_start(&ctx);
                    *actor_slot = Some(fresh);
                }

                let outcome: Result<(), Box<dyn Any + Send>> =
                    panic::catch_unwind(AssertUnwindSafe(|| {
                        let actor = actor_slot.as_mut().unwrap();
                        actor.on_message(msg, &ctx);
                    }));

                if outcome.is_err() {
                    *actor_slot = None;
                    match cell.strategy {
                        SupervisionStrategy::Stop => {
                            cell.sched_state.store(STATE_STOPPED, Ordering::Release);
                            return;
                        }
                        SupervisionStrategy::Restart { max_restarts } => {
                            let cur_restarts = cell.restarts.load(Ordering::Acquire);
                            if cur_restarts >= max_restarts {
                                cell.sched_state.store(STATE_STOPPED, Ordering::Release);
                                return;
                            }
                            let count = cell.restarts.fetch_add(1, Ordering::AcqRel) + 1;
                            cell.metrics.actor_restarts.fetch_add(1, Ordering::Relaxed);
                            let restart_ctx = ActorContext {
                                self_ref: ActorRef {
                                    endpoint: Arc::clone(&self)
                                        as Arc<dyn MailboxEndpoint<A::Message>>,
                                },
                                restart_count: count,
                            };
                            let mut fresh = (cell.factory)();
                            fresh.on_restart(&restart_ctx, count);
                            *actor_slot = Some(fresh);
                        }
                    }
                }
            }

            if processed >= MAILBOX_BATCH_LIMIT {
                self.schedule();
                return;
            }

            // AcqRel publishes actor mutations to whichever worker runs next.
            match cell.sched_state.compare_exchange(
                STATE_RUNNING,
                STATE_IDLE,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return,
                Err(STATE_NOTIFIED) => continue,
                Err(STATE_STOPPED) => return,
                Err(other) => {
                    unreachable!("unexpected actor scheduling state during run_turn: {}", other);
                }
            }
        }
    }
}

impl<A, F> MailboxEndpoint<A::Message> for ActorHandle<A, F>
where
    A: Actor,
    F: Fn() -> A + Send + Sync + 'static,
{
    fn try_send_msg(self: Arc<Self>, msg: A::Message) -> Result<(), SendError<A::Message>> {
        if self.cell.sched_state.load(Ordering::Acquire) == STATE_STOPPED {
            self.cell.metrics.dead_letters.fetch_add(1, Ordering::Relaxed);
            return Err(SendError::Stopped(msg));
        }

        if let Some(cap) = self.cell.mailbox_capacity {
            let mut cur = self.cell.mailbox_len.load(Ordering::Acquire);
            loop {
                if cur >= cap {
                    return Err(SendError::Full(msg));
                }
                match self.cell.mailbox_len.compare_exchange_weak(
                    cur,
                    cur + 1,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => break,
                    Err(actual) => cur = actual,
                }
            }
        } else {
            self.cell.mailbox_len.fetch_add(1, Ordering::Relaxed);
        }

        // Enqueue before state transitions so the message is visible to any woken worker.
        self.cell.mailbox.push(msg);

        loop {
            match self.cell.sched_state.load(Ordering::Acquire) {
                STATE_IDLE => {
                    if self
                        .cell
                        .sched_state
                        .compare_exchange(
                            STATE_IDLE,
                            STATE_RUNNING,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_ok()
                    {
                        self.schedule();
                        return Ok(());
                    }
                }
                STATE_RUNNING => {
                    if self
                        .cell
                        .sched_state
                        .compare_exchange(
                            STATE_RUNNING,
                            STATE_NOTIFIED,
                            Ordering::Release,
                            Ordering::Acquire,
                        )
                        .is_ok()
                    {
                        return Ok(());
                    }
                }
                STATE_NOTIFIED => return Ok(()),
                STATE_STOPPED => {
                    self.cell.metrics.dead_letters.fetch_add(1, Ordering::Relaxed);
                    return Ok(());
                }
                _ => unreachable!(),
            }
        }
    }

    fn stop(&self) {
        self.cell.sched_state.store(STATE_STOPPED, Ordering::Release);
    }

    fn restarts(&self) -> usize {
        self.cell.restarts.load(Ordering::Acquire)
    }

    fn is_stopped(&self) -> bool {
        self.cell.sched_state.load(Ordering::Acquire) == STATE_STOPPED
    }

    fn mailbox_len(&self) -> usize {
        self.cell.mailbox_len.load(Ordering::Acquire)
    }

    fn mailbox_capacity(&self) -> Option<usize> {
        self.cell.mailbox_capacity
    }
}

/// Typed, cloneable handle to a running actor.
pub struct ActorRef<M: Send + 'static> {
    endpoint: Arc<dyn MailboxEndpoint<M>>,
}

impl<M: Send + 'static> Clone for ActorRef<M> {
    fn clone(&self) -> Self {
        Self {
            endpoint: Arc::clone(&self.endpoint),
        }
    }
}

impl<M: Send + 'static> ActorRef<M> {
    /// Non-blocking enqueue into the actor mailbox; returns `SendError::Full` when bounded capacity is reached.
    pub fn try_send(&self, msg: M) -> Result<(), SendError<M>> {
        Arc::clone(&self.endpoint).try_send_msg(msg)
    }

    pub fn send(&self, msg: M) -> Result<(), SendError<M>> {
        self.try_send(msg)
    }

    pub fn ask<R, F>(&self, build_msg: F) -> Result<R, AskError>
    where
        R: Send + 'static,
        F: FnOnce(OneshotSender<R>) -> M,
    {
        let (tx, rx) = oneshot();
        let msg = build_msg(tx);
        self.try_send(msg).map_err(|err| match err {
            SendError::Full(_) => AskError::MailboxFull,
            SendError::Stopped(_) => AskError::ActorStopped,
        })?;
        rx.recv()
    }

    pub fn ask_timeout<R, F>(&self, build_msg: F, timeout: Duration) -> Result<R, AskError>
    where
        R: Send + 'static,
        F: FnOnce(OneshotSender<R>) -> M,
    {
        let (tx, rx) = oneshot();
        let msg = build_msg(tx);
        self.try_send(msg).map_err(|err| match err {
            SendError::Full(_) => AskError::MailboxFull,
            SendError::Stopped(_) => AskError::ActorStopped,
        })?;
        rx.recv_timeout(timeout)
    }

    pub fn stop(&self) {
        self.endpoint.stop();
    }

    pub fn restart_count(&self) -> usize {
        self.endpoint.restarts()
    }

    pub fn is_stopped(&self) -> bool {
        self.endpoint.is_stopped()
    }

    pub fn mailbox_len(&self) -> usize {
        self.endpoint.mailbox_len()
    }

    pub fn mailbox_capacity(&self) -> Option<usize> {
        self.endpoint.mailbox_capacity()
    }
}

/// Actor runtime hosting typed actors on top of a work-stealing `Executor`.
pub struct ActorSystem {
    executor: Arc<Executor>,
    metrics: Arc<ActorSystemMetrics>,
}

impl ActorSystem {
    pub fn new(executor: Arc<Executor>) -> Self {
        Self {
            executor,
            metrics: Arc::new(ActorSystemMetrics::new()),
        }
    }

    fn spawn_internal<A, F>(
        &self,
        factory: F,
        strategy: SupervisionStrategy,
        mailbox_capacity: Option<usize>,
    ) -> ActorRef<A::Message>
    where
        A: Actor,
        F: Fn() -> A + Send + Sync + 'static,
    {
        if let Some(cap) = mailbox_capacity {
            assert!(cap >= 1, "bounded mailbox capacity must be >= 1");
        }

        let cell = Arc::new(ActorCell {
            executor: Arc::clone(&self.executor),
            metrics: Arc::clone(&self.metrics),
            mailbox: MpscQueue::new(),
            mailbox_capacity,
            mailbox_len: AtomicUsize::new(0),
            sched_state: AtomicU8::new(STATE_IDLE),
            actor: UnsafeCell::new(None),
            factory,
            strategy,
            restarts: AtomicUsize::new(0),
        });

        let handle: Arc<dyn MailboxEndpoint<A::Message>> = Arc::new(ActorHandle {
            cell: Arc::clone(&cell),
        });

        let init_ctx = ActorContext {
            self_ref: ActorRef {
                endpoint: Arc::clone(&handle),
            },
            restart_count: 0,
        };
        let mut instance = (cell.factory)();
        instance.on_start(&init_ctx);
        // SAFETY: `cell` has not escaped `spawn_internal` yet (state is `IDLE`).
        unsafe {
            *cell.actor.get() = Some(instance);
        }

        ActorRef { endpoint: handle }
    }

    pub fn spawn_supervised<A, F>(
        &self,
        factory: F,
        strategy: SupervisionStrategy,
    ) -> ActorRef<A::Message>
    where
        A: Actor,
        F: Fn() -> A + Send + Sync + 'static,
    {
        self.spawn_internal(factory, strategy, None)
    }

    pub fn spawn_supervised_bounded<A, F>(
        &self,
        factory: F,
        strategy: SupervisionStrategy,
        capacity: usize,
    ) -> ActorRef<A::Message>
    where
        A: Actor,
        F: Fn() -> A + Send + Sync + 'static,
    {
        self.spawn_internal(factory, strategy, Some(capacity))
    }

    pub fn spawn<A: Actor>(&self, actor: A) -> ActorRef<A::Message> {
        let slot = Mutex::new(Some(actor));
        self.spawn_supervised(
            move || {
                slot.lock()
                    .unwrap()
                    .take()
                    .expect("unsupervised actor factory called more than once")
            },
            SupervisionStrategy::Stop,
        )
    }

    pub fn spawn_bounded<A: Actor>(&self, actor: A, capacity: usize) -> ActorRef<A::Message> {
        let slot = Mutex::new(Some(actor));
        self.spawn_supervised_bounded(
            move || {
                slot.lock()
                    .unwrap()
                    .take()
                    .expect("unsupervised actor factory called more than once")
            },
            SupervisionStrategy::Stop,
            capacity,
        )
    }

    pub fn executor(&self) -> &Arc<Executor> {
        &self.executor
    }

    pub fn stats(&self) -> SystemStats {
        SystemStats {
            executor: self.executor.stats(),
            dead_letters: self.metrics.dead_letters.load(Ordering::Relaxed),
            actor_restarts: self.metrics.actor_restarts.load(Ordering::Relaxed),
        }
    }
}

// Stress Tests & Benchmarks

fn test_chase_lev_stress() {
    println!("[Test 1] Chase-Lev Work-Stealing Deque Concurrent Stress Test");
    const TOTAL_ITEMS: usize = 200_000;
    const NUM_THIEVES: usize = 4;

    let (worker, stealer) = new_deque::<usize>(16);
    let producer_done = Arc::new(AtomicBool::new(false));
    let seen = Arc::new(
        (0..=TOTAL_ITEMS)
            .map(|_| AtomicU8::new(0))
            .collect::<Vec<_>>(),
    );

    let t0 = Instant::now();
    let mut thief_handles = Vec::with_capacity(NUM_THIEVES);
    for _ in 0..NUM_THIEVES {
        let s = stealer.clone();
        let done = Arc::clone(&producer_done);
        let seen_ref = Arc::clone(&seen);
        thief_handles.push(thread::spawn(move || {
            let mut local_count: usize = 0;
            let mut local_sum: u128 = 0;
            loop {
                match s.steal() {
                    Steal::Success(v) => {
                        let prev = seen_ref[v].fetch_add(1, Ordering::Relaxed);
                        assert_eq!(prev, 0, "DUPLICATE item stolen: {}", v);
                        local_count += 1;
                        local_sum += v as u128;
                    }
                    Steal::Retry => std::hint::spin_loop(),
                    Steal::Empty => {
                        if done.load(Ordering::Acquire) {
                            match s.steal() {
                                Steal::Success(v) => {
                                    let prev = seen_ref[v].fetch_add(1, Ordering::Relaxed);
                                    assert_eq!(prev, 0, "DUPLICATE item stolen: {}", v);
                                    local_count += 1;
                                    local_sum += v as u128;
                                    continue;
                                }
                                Steal::Retry => continue,
                                Steal::Empty => break,
                            }
                        }
                        thread::yield_now();
                    }
                }
            }
            (local_count, local_sum)
        }));
    }

    let mut owner_count: usize = 0;
    let mut owner_sum: u128 = 0;
    for i in 1..=TOTAL_ITEMS {
        worker.push(i);
        if i % 3 == 0 {
            if let Some(v) = worker.pop() {
                let prev = seen[v].fetch_add(1, Ordering::Relaxed);
                assert_eq!(prev, 0, "DUPLICATE item popped by owner: {}", v);
                owner_count += 1;
                owner_sum += v as u128;
            }
        }
    }
    while let Some(v) = worker.pop() {
        let prev = seen[v].fetch_add(1, Ordering::Relaxed);
        assert_eq!(prev, 0, "DUPLICATE item popped during drain: {}", v);
        owner_count += 1;
        owner_sum += v as u128;
    }
    producer_done.store(true, Ordering::Release);

    let mut total_stolen = 0usize;
    let mut total_count = owner_count;
    let mut total_sum = owner_sum;
    for (idx, h) in thief_handles.into_iter().enumerate() {
        let (cnt, sum) = h.join().expect("thief panicked");
        total_stolen += cnt;
        total_count += cnt;
        total_sum += sum;
        println!("  Thief #{}: stole {:>7} items", idx, cnt);
    }

    let elapsed = t0.elapsed();
    let expected_sum: u128 = (TOTAL_ITEMS as u128) * (TOTAL_ITEMS as u128 + 1) / 2;

    assert_eq!(total_count, TOTAL_ITEMS, "item count mismatch!");
    assert_eq!(total_sum, expected_sum, "sum mismatch!");
    for v in 1..=TOTAL_ITEMS {
        assert_eq!(
            seen[v].load(Ordering::Relaxed),
            1,
            "item {} seen {} times (expected 1)",
            v,
            seen[v].load(Ordering::Relaxed)
        );
    }

    println!(
        "  Owner popped: {} | Thieves stolen: {} | Total: {} | Sum verified: {} | Time: {:.2} ms",
        owner_count,
        total_stolen,
        total_count,
        total_sum,
        elapsed.as_secs_f64() * 1000.0
    );
    println!("  PASS: 0 duplicates, 0 lost items, safe dynamic growth verified.\n");
}

fn seq_fib(n: u64) -> u64 {
    if n <= 1 {
        n
    } else {
        seq_fib(n - 1) + seq_fib(n - 2)
    }
}

fn par_fib(exec: &Executor, n: u64) -> u64 {
    if n <= 26 {
        return seq_fib(n);
    }
    let (a, b) = exec.join(|| par_fib(exec, n - 1), || par_fib(exec, n - 2));
    a + b
}

fn partition(slice: &mut [u64]) -> usize {
    let len = slice.len();
    let mid = len / 2;
    if slice[mid] < slice[0] {
        slice.swap(0, mid);
    }
    if slice[len - 1] < slice[0] {
        slice.swap(0, len - 1);
    }
    if slice[mid] < slice[len - 1] {
        slice.swap(mid, len - 1);
    }
    let pivot = slice[len - 1];
    let mut i = 0;
    for j in 0..len - 1 {
        if slice[j] <= pivot {
            slice.swap(i, j);
            i += 1;
        }
    }
    slice.swap(i, len - 1);
    i
}

fn seq_quicksort(slice: &mut [u64]) {
    if slice.len() <= 32 {
        for i in 1..slice.len() {
            let mut j = i;
            while j > 0 && slice[j - 1] > slice[j] {
                slice.swap(j - 1, j);
                j -= 1;
            }
        }
        return;
    }
    let p = partition(slice);
    let (left, right) = slice.split_at_mut(p);
    seq_quicksort(left);
    seq_quicksort(&mut right[1..]);
}

fn par_quicksort(exec: &Executor, slice: &mut [u64]) {
    if slice.len() <= 8_192 {
        seq_quicksort(slice);
        return;
    }
    let p = partition(slice);
    let (left, right) = slice.split_at_mut(p);
    let right = &mut right[1..];
    exec.join(
        || par_quicksort(exec, left),
        || par_quicksort(exec, right),
    );
}

fn test_workstealing_benchmarks(exec: &Arc<Executor>) {
    println!(
        "[Test 2] Work-Stealing Divide-and-Conquer Benchmarks ({} workers)",
        exec.num_workers()
    );

    const FIB_N: u64 = 41;
    let t_seq_fib = Instant::now();
    let expected_fib = seq_fib(FIB_N);
    let seq_fib_ms = t_seq_fib.elapsed().as_secs_f64() * 1000.0;

    let t_par_fib = Instant::now();
    let actual_fib = par_fib(exec, FIB_N);
    let par_fib_ms = t_par_fib.elapsed().as_secs_f64() * 1000.0;

    assert_eq!(actual_fib, expected_fib, "parallel fib mismatch!");
    println!(
        "  Fibonacci({}): result = {} | Seq: {:.2} ms | Par: {:.2} ms | Speedup: {:.2}x",
        FIB_N,
        actual_fib,
        seq_fib_ms,
        par_fib_ms,
        seq_fib_ms / par_fib_ms
    );

    const N: usize = 2_000_000;
    let mut rng = XorShift64::new(0xDEAD_BEEF_CAFE_BABE);
    let base: Vec<u64> = (0..N).map(|_| rng.next_u64()).collect();
    let mut seq_data = base.clone();
    let mut par_data = base;

    let t_seq_qs = Instant::now();
    seq_quicksort(&mut seq_data);
    let seq_qs_ms = t_seq_qs.elapsed().as_secs_f64() * 1000.0;

    let t_par_qs = Instant::now();
    par_quicksort(exec, &mut par_data);
    let par_qs_ms = t_par_qs.elapsed().as_secs_f64() * 1000.0;

    assert_eq!(par_data, seq_data, "parallel quicksort output mismatch!");
    assert!(par_data.windows(2).all(|w| w[0] <= w[1]), "not sorted!");
    println!(
        "  Quicksort({} elems): Seq: {:.2} ms | Par: {:.2} ms | Speedup: {:.2}x",
        N,
        seq_qs_ms,
        par_qs_ms,
        seq_qs_ms / par_qs_ms
    );
    println!("  PASS: Exact outputs verified with multi-core speedup.\n");
}

fn test_actor_runtime(exec: &Arc<Executor>) {
    println!("[Test 3] Typed Actor Runtime Stress Tests");
    let system = ActorSystem::new(Arc::clone(exec));

    // 3a. 100-actor ring passing 50,000 messages
    enum RingMsg {
        SetNext(ActorRef<RingMsg>),
        Token {
            remaining: usize,
            hops_done: usize,
            done: OneshotSender<usize>,
        },
    }

    struct RingActor {
        next: Option<ActorRef<RingMsg>>,
    }

    impl Actor for RingActor {
        type Message = RingMsg;

        fn on_message(&mut self, msg: RingMsg, _ctx: &ActorContext<RingMsg>) {
            match msg {
                RingMsg::SetNext(n) => self.next = Some(n),
                RingMsg::Token {
                    remaining,
                    hops_done,
                    done,
                } => {
                    if remaining == 0 {
                        done.send(hops_done);
                    } else {
                        self.next
                            .as_ref()
                            .unwrap()
                            .send(RingMsg::Token {
                                remaining: remaining - 1,
                                hops_done: hops_done + 1,
                                done,
                            })
                            .unwrap();
                    }
                }
            }
        }
    }

    const RING_SIZE: usize = 100;
    const RING_HOPS: usize = 50_000;
    let ring: Vec<ActorRef<RingMsg>> = (0..RING_SIZE)
        .map(|_| system.spawn(RingActor { next: None }))
        .collect();
    for i in 0..RING_SIZE {
        ring[i]
            .send(RingMsg::SetNext(ring[(i + 1) % RING_SIZE].clone()))
            .unwrap();
    }

    let t_ring = Instant::now();
    let hops_completed = ring[0]
        .ask(|done| RingMsg::Token {
            remaining: RING_HOPS,
            hops_done: 0,
            done,
        })
        .expect("ring ask failed");
    let ring_ms = t_ring.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(hops_completed, RING_HOPS);
    println!(
        "  3a. Actor Ring ({} actors, {} hops): {:.2} ms ({:.0} msg/sec)",
        RING_SIZE,
        hops_completed,
        ring_ms,
        (RING_HOPS as f64) / (ring_ms / 1000.0)
    );

    // 3b. Fan-out / fan-in aggregator
    enum WorkerMsg {
        Compute {
            value: u64,
            reply_to: ActorRef<AggMsg>,
        },
    }
    struct ComputeWorker;
    impl Actor for ComputeWorker {
        type Message = WorkerMsg;
        fn on_message(&mut self, msg: WorkerMsg, _ctx: &ActorContext<WorkerMsg>) {
            match msg {
                WorkerMsg::Compute { value, reply_to } => {
                    let _ = reply_to.send(AggMsg::Partial(value * value));
                }
            }
        }
    }

    enum AggMsg {
        Start {
            count: u64,
            workers: Vec<ActorRef<WorkerMsg>>,
            reply: OneshotSender<u64>,
        },
        Partial(u64),
    }

    struct Aggregator {
        expected: u64,
        received: u64,
        sum: u64,
        reply: Option<OneshotSender<u64>>,
    }

    impl Actor for Aggregator {
        type Message = AggMsg;
        fn on_message(&mut self, msg: AggMsg, ctx: &ActorContext<AggMsg>) {
            match msg {
                AggMsg::Start {
                    count,
                    workers,
                    reply,
                } => {
                    self.expected = count;
                    self.received = 0;
                    self.sum = 0;
                    self.reply = Some(reply);
                    let me = ctx.self_ref();
                    for i in 1..=count {
                        let w = &workers[(i as usize) % workers.len()];
                        w.send(WorkerMsg::Compute {
                            value: i,
                            reply_to: me.clone(),
                        })
                        .unwrap();
                    }
                }
                AggMsg::Partial(v) => {
                    self.sum += v;
                    self.received += 1;
                    if self.received == self.expected {
                        if let Some(tx) = self.reply.take() {
                            tx.send(self.sum);
                        }
                    }
                }
            }
        }
    }

    const NUM_COMPUTE_WORKERS: usize = 16;
    const FAN_OUT_ITEMS: u64 = 2_000;
    let compute_workers: Vec<ActorRef<WorkerMsg>> = (0..NUM_COMPUTE_WORKERS)
        .map(|_| system.spawn(ComputeWorker))
        .collect();
    let agg = system.spawn(Aggregator {
        expected: 0,
        received: 0,
        sum: 0,
        reply: None,
    });

    let t_fan = Instant::now();
    let actual_sq_sum = agg
        .ask(|reply| AggMsg::Start {
            count: FAN_OUT_ITEMS,
            workers: compute_workers,
            reply,
        })
        .expect("fan-out/fan-in failed");
    let fan_ms = t_fan.elapsed().as_secs_f64() * 1000.0;
    let expected_sq_sum = FAN_OUT_ITEMS * (FAN_OUT_ITEMS + 1) * (2 * FAN_OUT_ITEMS + 1) / 6;
    assert_eq!(actual_sq_sum, expected_sq_sum);
    println!(
        "  3b. Fan-Out/Fan-In ({} tasks across {} workers): sum = {} (exact) | {:.2} ms",
        FAN_OUT_ITEMS, NUM_COMPUTE_WORKERS, actual_sq_sum, fan_ms
    );

    // 3c. Supervision: panic catching and automatic actor restart
    enum CounterMsg {
        Add(i64),
        Get(OneshotSender<(i64, usize)>),
        Crash(OneshotSender<()>),
    }

    struct FragileCounter {
        value: i64,
        restarted_flag: Arc<AtomicUsize>,
    }

    impl Actor for FragileCounter {
        type Message = CounterMsg;

        fn on_message(&mut self, msg: CounterMsg, ctx: &ActorContext<CounterMsg>) {
            match msg {
                CounterMsg::Add(delta) => self.value += delta,
                CounterMsg::Get(tx) => tx.send((self.value, ctx.restart_count())),
                CounterMsg::Crash(_tx) => {
                    panic!("intentional simulated actor crash");
                }
            }
        }

        fn on_restart(&mut self, _ctx: &ActorContext<CounterMsg>, restart_count: usize) {
            self.restarted_flag.store(restart_count, Ordering::Release);
        }
    }

    let restart_hook_count = Arc::new(AtomicUsize::new(0));
    let hook_clone = Arc::clone(&restart_hook_count);
    let supervised = system.spawn_supervised(
        move || FragileCounter {
            value: 0,
            restarted_flag: Arc::clone(&hook_clone),
        },
        SupervisionStrategy::Restart { max_restarts: 2 },
    );

    supervised.send(CounterMsg::Add(42)).unwrap();
    let (v1, r1) = supervised.ask(CounterMsg::Get).unwrap();
    assert_eq!((v1, r1), (42, 0));

    let prev_hook = panic::take_hook();
    panic::set_hook(Box::new(|_| {}));

    let crash1 = supervised.ask(CounterMsg::Crash);
    assert_eq!(crash1, Err(AskError::ReplyDropped));

    supervised.send(CounterMsg::Add(100)).unwrap();
    let (v2, r2) = supervised
        .ask_timeout(CounterMsg::Get, Duration::from_secs(2))
        .expect("restarted actor should respond");
    assert_eq!(v2, 100, "state should reset after restart");
    assert_eq!(r2, 1, "restart count should be 1");
    assert_eq!(restart_hook_count.load(Ordering::Acquire), 1);

    assert_eq!(supervised.ask(CounterMsg::Crash), Err(AskError::ReplyDropped));
    let (v3, r3) = supervised.ask(CounterMsg::Get).unwrap();
    assert_eq!((v3, r3), (0, 2));

    assert_eq!(supervised.ask(CounterMsg::Crash), Err(AskError::ReplyDropped));
    exec.wait_idle();
    assert!(supervised.is_stopped(), "actor should stop after exceeding max_restarts");
    assert_eq!(supervised.restart_count(), 2);
    assert_eq!(supervised.ask(CounterMsg::Get), Err(AskError::ActorStopped));

    panic::set_hook(prev_hook);

    println!(
        "  3c. Supervision: crash #1 -> restarted (state reset 42->0, count=1), \
         crash #2 -> restarted (count=2), crash #3 -> stopped (max_restarts=2)."
    );

    // 3d. Bounded mailbox backpressure and recovery after draining
    struct Gate {
        entered: Mutex<bool>,
        entered_cv: Condvar,
        released: Mutex<bool>,
        released_cv: Condvar,
    }

    impl Gate {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                entered: Mutex::new(false),
                entered_cv: Condvar::new(),
                released: Mutex::new(false),
                released_cv: Condvar::new(),
            })
        }

        fn enter_and_wait(&self) {
            {
                let mut e = self.entered.lock().unwrap();
                *e = true;
                self.entered_cv.notify_all();
            }
            let mut r = self.released.lock().unwrap();
            while !*r {
                r = self.released_cv.wait(r).unwrap();
            }
        }

        fn wait_until_entered(&self) {
            let mut e = self.entered.lock().unwrap();
            while !*e {
                e = self.entered_cv.wait(e).unwrap();
            }
        }

        fn release(&self) {
            let mut r = self.released.lock().unwrap();
            *r = true;
            self.released_cv.notify_all();
        }
    }

    enum BoundedMsg {
        Hold(Arc<Gate>),
        Record(u64),
        Sum(OneshotSender<u64>),
    }

    struct BoundedActor {
        sum: u64,
    }

    impl Actor for BoundedActor {
        type Message = BoundedMsg;
        fn on_message(&mut self, msg: BoundedMsg, _ctx: &ActorContext<BoundedMsg>) {
            match msg {
                BoundedMsg::Hold(g) => g.enter_and_wait(),
                BoundedMsg::Record(v) => self.sum += v,
                BoundedMsg::Sum(tx) => tx.send(self.sum),
            }
        }
    }

    const MAILBOX_CAP: usize = 4;
    let bounded = system.spawn_bounded(BoundedActor { sum: 0 }, MAILBOX_CAP);
    assert_eq!(bounded.mailbox_capacity(), Some(MAILBOX_CAP));

    let gate = Gate::new();
    bounded.try_send(BoundedMsg::Hold(Arc::clone(&gate))).unwrap();
    gate.wait_until_entered();

    for v in 1..=MAILBOX_CAP as u64 {
        bounded.try_send(BoundedMsg::Record(v)).expect("mailbox should accept up to capacity");
    }
    assert_eq!(bounded.mailbox_len(), MAILBOX_CAP);

    let rejected = bounded.try_send(BoundedMsg::Record(99));
    match rejected {
        Err(SendError::Full(BoundedMsg::Record(99))) => {}
        other => panic!("expected SendError::Full(Record(99)), got {:?}", other),
    }
    assert_eq!(bounded.ask(BoundedMsg::Sum), Err(AskError::MailboxFull));

    gate.release();
    exec.wait_idle();
    assert_eq!(bounded.mailbox_len(), 0);
    let drained_sum = bounded
        .ask_timeout(BoundedMsg::Sum, Duration::from_secs(2))
        .expect("bounded actor should recover after draining");
    assert_eq!(drained_sum, 10);

    bounded.try_send(BoundedMsg::Record(32)).expect("try_send should succeed after drain");
    let final_sum = bounded.ask(BoundedMsg::Sum).unwrap();
    assert_eq!(final_sum, 42);
    assert_eq!(bounded.mailbox_len(), 0);
    println!(
        "  3d. Bounded Mailbox Backpressure (cap={}): filled 4/4, rejected overflow with SendError::Full & AskError::MailboxFull, recovered after drain (sum={}).",
        MAILBOX_CAP, final_sum
    );

    // 3e. Dead-letter accounting on stopped actors
    let dl_before = system.stats().dead_letters;
    assert_eq!(dl_before, 1, "expected 1 dead letter from stopped supervised actor ask");

    bounded.stop();
    assert!(bounded.is_stopped());
    const DEAD_SENDS: u64 = 5;
    for i in 0..DEAD_SENDS {
        match bounded.try_send(BoundedMsg::Record(i)) {
            Err(SendError::Stopped(BoundedMsg::Record(v))) => assert_eq!(v, i),
            other => panic!("expected SendError::Stopped, got {:?}", other),
        }
    }
    let dl_after = system.stats().dead_letters;
    assert_eq!(dl_after, dl_before + DEAD_SENDS);
    println!(
        "  3e. Dead-Letter Accounting: {} rejected sends to stopped actor recorded (total dead_letters={}).",
        DEAD_SENDS, dl_after
    );

    // 3f. Work-stealing and runtime telemetry counters
    exec.wait_idle();
    let stats = system.stats();
    assert!(stats.executor.tasks_executed > 0, "tasks_executed must be > 0");
    assert!(stats.executor.local_pops > 0, "local_pops must be > 0");
    if exec.num_workers() > 1 {
        assert!(stats.executor.tasks_stolen > 0, "tasks_stolen must be > 0 on multi-worker executor");
    }
    assert_eq!(stats.actor_restarts, 2, "expected exactly 2 actor restarts");
    assert_eq!(stats.dead_letters, dl_after, "dead_letters counter mismatch");
    println!(
        "  3f. Runtime Telemetry: tasks_executed={} | local_pops={} | injector_pops={} | tasks_stolen={} | actor_restarts={} | dead_letters={}",
        stats.executor.tasks_executed,
        stats.executor.local_pops,
        stats.executor.injector_pops,
        stats.executor.tasks_stolen,
        stats.actor_restarts,
        stats.dead_letters
    );
    println!("  PASS: Ring, fan-out/fan-in, supervision, backpressure, dead-letters, and telemetry verified.\n");
}

fn main() {
    let cpus = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    println!("Work-Stealing Executor & Typed Actor Runtime (Rust std only)");
    println!("Detected logical CPUs: {}\n", cpus);

    test_chase_lev_stress();

    let exec = Executor::new(cpus);
    test_workstealing_benchmarks(&exec);
    test_actor_runtime(&exec);

    exec.shutdown();
    println!("All tests and benchmarks PASSED with clean graceful shutdown!");
}
