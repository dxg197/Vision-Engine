//! Input-size limits shared by the entry points, kept in one place so the C
//! interface, the Rust API and the host apps agree on them.
//!
//! Limits fail closed: an input over a limit is rejected with an error, never
//! truncated or silently downscaled by the caller-facing API.

use serde::{Deserialize, Serialize};

/// Longest image side, in pixels, that Diamond Mobile sends to the core.
pub const MOBILE_PROFILE_MAX_EDGE: u32 = 1024;
/// Frame-count range of a `diamond-mobile` 3D request.
pub const MOBILE_PROFILE_MIN_FRAMES: usize = 2;
pub const MOBILE_PROFILE_MAX_FRAMES: usize = 20;

/// Longest image side, in pixels, accepted by the no-tap reference detector
/// (`reference::detect_reference`, `pm_detect_reference`) without a profile.
pub const REFERENCE_MAX_EDGE: u32 = 4096;
/// Shortest image side, in pixels, the reference detector accepts (the
/// JavaScript detector's lower bound).
pub const REFERENCE_MIN_EDGE: u32 = 16;

/// A request profile: which host the call comes from, and so which limits
/// apply. Absent (`None`) means the general limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Profile {
    /// Diamond Mobile: images of at most [`MOBILE_PROFILE_MAX_EDGE`] px per
    /// side; 3D requests of 2 to 20 frames.
    DiamondMobile,
}

impl Profile {
    pub fn as_str(self) -> &'static str {
        match self {
            Profile::DiamondMobile => "diamond-mobile",
        }
    }

    /// Longest image side accepted under this profile.
    pub fn max_edge(self) -> u32 {
        match self {
            Profile::DiamondMobile => MOBILE_PROFILE_MAX_EDGE,
        }
    }

    /// Check a 3D request's frame rasters `(width, height)` against the profile.
    pub fn check(self, dims: &[(u32, u32)]) -> Result<(), String> {
        let name = self.as_str();
        if !(MOBILE_PROFILE_MIN_FRAMES..=MOBILE_PROFILE_MAX_FRAMES).contains(&dims.len()) {
            return Err(format!(
                "the {name} profile requires {MOBILE_PROFILE_MIN_FRAMES} to {MOBILE_PROFILE_MAX_FRAMES} frames, got {}",
                dims.len()
            ));
        }
        let max = self.max_edge();
        for (k, &(w, h)) in dims.iter().enumerate() {
            if w.max(h) > max {
                return Err(format!(
                    "the {name} profile requires frames of at most {max} pixels per side (frame {k} is {w}x{h})"
                ));
            }
        }
        Ok(())
    }
}

/// Longest image side accepted by the reference detector for a profile.
pub fn reference_max_edge(profile: Option<Profile>) -> u32 {
    profile.map_or(REFERENCE_MAX_EDGE, Profile::max_edge)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_names_and_limits() {
        assert_eq!(serde_json::from_str::<Profile>("\"diamond-mobile\"").unwrap(), Profile::DiamondMobile);
        assert!(serde_json::from_str::<Profile>("\"free-app\"").is_err());
        assert_eq!(Profile::DiamondMobile.as_str(), "diamond-mobile");
        assert_eq!(reference_max_edge(None), 4096);
        assert_eq!(reference_max_edge(Some(Profile::DiamondMobile)), 1024);
        assert!(Profile::DiamondMobile.check(&[(1024, 768); 20]).is_ok());
        assert!(Profile::DiamondMobile.check(&[(1024, 768); 21]).unwrap_err().contains("2 to 20 frames"));
        assert!(Profile::DiamondMobile.check(&[(1025, 768); 3]).unwrap_err().contains("1024 pixels"));
    }
}
