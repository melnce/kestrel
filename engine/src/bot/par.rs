//! Order-preserving parallel map. Sequential when `threads == 1` or `n <= 1`.
//! Game `i` is always `f(i)` with no shared RNG, so results do not depend on
//! the thread count.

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
        let f = std::sync::Arc::new(f);
        let chunk = (n + n_threads - 1) / n_threads;
        let mut handles = Vec::with_capacity(n_threads);
        for t in 0..n_threads {
            let f = f.clone();
            let start = t * chunk;
            let end = ((t + 1) * chunk).min(n);
            handles.push(std::thread::spawn(move || {
                let mut part = Vec::with_capacity(end.saturating_sub(start));
                for i in start..end {
                    part.push(f(i));
                }
                part
            }));
        }
        let mut out = Vec::with_capacity(n);
        for h in handles {
            out.extend(h.join().expect("worker panicked"));
        }
        out
    }
}
