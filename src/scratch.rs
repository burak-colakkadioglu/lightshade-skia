use crate::alpha_runs::AlphaRuns;
use crate::edge::Edge;
use crate::LengthU32;
use alloc::vec::Vec;

#[cfg(feature = "std")]
mod pool {
    use super::*;
    use core::cell::RefCell;
    use std::thread_local;

    const MAX_EDGE_CAP: usize = 2048;
    const MAX_RUN_CAP: usize = 8192;

    thread_local! {
        static EDGES: RefCell<Vec<Edge>> = const { RefCell::new(Vec::new()) };
        static RUNS: RefCell<Option<AlphaRuns>> = const { RefCell::new(None) };
    }

    pub fn take_edges() -> Vec<Edge> {
        EDGES.with(|cell| {
            let mut v = cell.borrow_mut().split_off(0);
            if v.capacity() < 64 {
                v.reserve(64);
            }
            v
        })
    }

    pub fn return_edges(mut v: Vec<Edge>) {
        v.clear();
        if v.capacity() <= MAX_EDGE_CAP {
            EDGES.with(|cell| {
                let mut slot = cell.borrow_mut();
                if v.capacity() > slot.capacity() {
                    *slot = v;
                }
            });
        }
    }

    pub fn take_alpha_runs(width: LengthU32) -> AlphaRuns {
        let mut runs = RUNS
            .with(|cell| cell.borrow_mut().take())
            .unwrap_or_else(|| AlphaRuns::new(width));
        runs.resize_and_reset(width);
        runs
    }

    pub fn return_alpha_runs(runs: AlphaRuns) {
        if runs.runs.capacity() <= MAX_RUN_CAP {
            RUNS.with(|cell| {
                let mut slot = cell.borrow_mut();
                if slot
                    .as_ref()
                    .map_or(true, |cur| runs.runs.capacity() > cur.runs.capacity())
                {
                    *slot = Some(runs);
                }
            });
        }
    }
}

#[cfg(not(feature = "std"))]
mod pool {
    use super::*;

    pub fn take_edges() -> Vec<Edge> {
        Vec::with_capacity(64)
    }

    pub fn return_edges(_v: Vec<Edge>) {}

    pub fn take_alpha_runs(width: LengthU32) -> AlphaRuns {
        AlphaRuns::new(width)
    }

    pub fn return_alpha_runs(_runs: AlphaRuns) {}
}

pub use pool::{return_alpha_runs, return_edges, take_alpha_runs, take_edges};
