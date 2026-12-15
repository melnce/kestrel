//! Order-preserving parallel map. Sequential when `threads == 1` or `n <= 1`.
//! Game `i` is always `f(i)` with no shared RNG, so results do not depend on
//! the thread count.
//!
//! Workers steal the next index from an `AtomicUsize` so a long tail game does
//! not leave other threads idle (static contiguous chunks used to).

pub fn parallel_map<T: Send + 'static>(
    n: usize,
    threads: usize,
    f: impl Fn(usize) -> T + Sync + Send + 'static,
) -> Vec<T> {
    if n == 0 {
        return Vec::new();
    }
    let n_threads = threads.max(1).min(n);
    if n_threads == 1 {
        return (0..n).map(f).collect();
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = n_threads;
        (0..n).map(f).collect()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let f = std::sync::Arc::new(f);
        let next = std::sync::Arc::new(AtomicUsize::new(0));
        let mut handles = Vec::with_capacity(n_threads);
        for _ in 0..n_threads {
            let f = f.clone();
            let next = next.clone();
            handles.push(std::thread::spawn(move || {
                let mut part = Vec::new();
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    part.push((i, f(i)));
                }
                part
            }));
        }
        let mut slots: Vec<Option<T>> = (0..n).map(|_| None).collect();
        for h in handles {
            for (i, v) in h.join().expect("worker panicked") {
                slots[i] = Some(v);
            }
        }
        slots
            .into_iter()
            .map(|v| v.expect("missing result"))
            .collect()
    }
}
