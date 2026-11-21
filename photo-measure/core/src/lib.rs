//! Photo Measure core: on-device measurement and calibrated 3D reconstruction.
//!
//! One implementation, shared by the free Photo Measure app and Diamond Mobile.
//! Pure Rust, no network, no model weights. The 3D path takes RGB frames with
//! metric camera poses from the phone's AR session (ARKit/ARCore) and returns a
//! `diamond-spatial/1` report whose `points` are released for measurement and
//! whose `withheld_points` failed multi-view verification.

// Data parallelism is optional (feature `parallel`, on by default). Results
// are identical either way; hosts that must own their threads build with
// `default-features = false`, or cap rayon's global pool themselves.
#[cfg(feature = "parallel")]
macro_rules! rows_mut { ($v:expr, $w:expr) => { ($v).par_chunks_mut($w) } }
#[cfg(not(feature = "parallel"))]
macro_rules! rows_mut { ($v:expr, $w:expr) => { $v.chunks_mut($w) } }
#[cfg(feature = "parallel")]
macro_rules! range_iter { ($r:expr) => { ($r).into_par_iter() } }
#[cfg(not(feature = "parallel"))]
macro_rules! range_iter { ($r:expr) => { ($r).into_iter() } }

pub mod quick;
pub mod raster;
pub mod sift;
pub mod geometry;
pub mod reconstruct;
pub mod refine;
pub mod marker;
pub mod scale;
pub mod limits;
pub mod reference;
pub mod sensors;
pub mod ffi;
