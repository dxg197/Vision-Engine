//! Photo Measure core: on-device measurement and calibrated 3D reconstruction.
//!
//! One implementation, shared by the free Photo Measure app and Diamond Mobile.
//! Pure Rust, no network, no model weights. The 3D path takes RGB frames with
//! metric camera poses from the phone's AR session (ARKit/ARCore) and returns a
//! `diamond-spatial/1` report whose `points` are released for measurement and
//! whose `withheld_points` failed multi-view verification.

pub mod quick;
pub mod raster;
pub mod sift;
pub mod geometry;
pub mod reconstruct;
pub mod refine;
pub mod marker;
pub mod scale;
pub mod ffi;
