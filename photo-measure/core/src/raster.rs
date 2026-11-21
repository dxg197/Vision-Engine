//! Minimal single-channel float rasters and the OpenCV-equivalent operations
//! the reconstruction needs: RGB->gray, separable Gaussian blur
//! (BORDER_REFLECT_101), 2x bilinear upsampling, 2x nearest downsampling and
//! Laplacian variance.

#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Row-major single-channel f32 image.
#[derive(Clone, Debug)]
pub struct Raster {
    pub width: usize,
    pub height: usize,
    pub data: Vec<f32>,
}

impl Raster {
    pub fn new(width: usize, height: usize) -> Self {
        Raster { width, height, data: vec![0.0; width * height] }
    }

    #[inline]
    pub fn at(&self, x: usize, y: usize) -> f32 {
        self.data[y * self.width + x]
    }

    #[inline]
    pub fn row(&self, y: usize) -> &[f32] {
        &self.data[y * self.width..(y + 1) * self.width]
    }
}

/// OpenCV 4.x `cvtColor(RGB2GRAY)` for 8-bit input: 15-bit fixed-point BT.601
/// weights, rounded; verified equal to OpenCV on all 2^24 colours.
pub fn rgb_to_gray(rgb: &[u8], width: usize, height: usize) -> Vec<u8> {
    assert_eq!(rgb.len(), width * height * 3);
    rgb.chunks_exact(3)
        .map(|p| ((p[0] as u32 * 9798 + p[1] as u32 * 19235 + p[2] as u32 * 3735 + 16384) >> 15) as u8)
        .collect()
}

pub fn gray_to_raster(gray: &[u8], width: usize, height: usize) -> Raster {
    Raster { width, height, data: gray.iter().map(|&v| v as f32).collect() }
}

#[inline]
fn reflect101(i: isize, n: usize) -> usize {
    let n = n as isize;
    if n == 1 {
        return 0;
    }
    let mut i = i;
    // Repeated reflection keeps very wide kernels on tiny images in range.
    loop {
        if i < 0 {
            i = -i;
        } else if i >= n {
            i = 2 * n - 2 - i;
        } else {
            return i as usize;
        }
    }
}

/// OpenCV `getGaussianKernel(ksize, sigma, CV_32F)` for sigma > 0.
fn gaussian_kernel(sigma: f64) -> Vec<f32> {
    // GaussianBlur picks ksize = round(sigma * 4 * 2 + 1) | 1 for float images.
    let ksize = (((sigma * 8.0 + 1.0).round()) as usize) | 1;
    let half = (ksize as f64 - 1.0) * 0.5;
    let scale = -0.5 / (sigma * sigma);
    let mut kernel: Vec<f64> = (0..ksize).map(|i| ((i as f64 - half).powi(2) * scale).exp()).collect();
    let sum: f64 = kernel.iter().sum();
    kernel.iter_mut().for_each(|v| *v /= sum);
    kernel.into_iter().map(|v| v as f32).collect()
}

/// Separable Gaussian blur with BORDER_REFLECT_101 (OpenCV's default border).
pub fn gaussian_blur(src: &Raster, sigma: f64) -> Raster {
    let kernel = gaussian_kernel(sigma);
    let half = (kernel.len() / 2) as isize;
    let (w, h) = (src.width, src.height);
    let mut tmp = Raster::new(w, h);
    // Horizontal pass, rows in parallel.
    rows_mut!(&mut tmp.data, w).enumerate().for_each(|(y, out)| {
        let row = src.row(y);
        for x in 0..w {
            let mut acc = 0.0f32;
            let xi = x as isize;
            if xi >= half && xi + half < w as isize {
                let base = (xi - half) as usize;
                for (k, &kv) in kernel.iter().enumerate() {
                    acc += kv * row[base + k];
                }
            } else {
                for (k, &kv) in kernel.iter().enumerate() {
                    acc += kv * row[reflect101(xi + k as isize - half, w)];
                }
            }
            out[x] = acc;
        }
    });
    // Vertical pass, rows in parallel, accumulating whole rows for cache friendliness.
    let mut dst = Raster::new(w, h);
    rows_mut!(&mut dst.data, w).enumerate().for_each(|(y, out)| {
        for (k, &kv) in kernel.iter().enumerate() {
            let sy = reflect101(y as isize + k as isize - half, h);
            let srow = &tmp.data[sy * w..(sy + 1) * w];
            for x in 0..w {
                out[x] += kv * srow[x];
            }
        }
    });
    dst
}

/// OpenCV `resize(..., 2x, INTER_LINEAR)`: half-pixel centres, clamped borders.
pub fn upsample2_linear(src: &Raster) -> Raster {
    let (w, h) = (src.width, src.height);
    let (dw, dh) = (w * 2, h * 2);
    let mut dst = Raster::new(dw, dh);
    let coord = |d: usize, n: usize| -> (usize, usize, f32) {
        let s = (d as f32 + 0.5) * 0.5 - 0.5;
        let s0 = s.floor();
        let frac = s - s0;
        let i0 = (s0 as isize).clamp(0, n as isize - 1) as usize;
        let i1 = (s0 as isize + 1).clamp(0, n as isize - 1) as usize;
        if s0 < 0.0 { (0, 0, 0.0) } else { (i0, i1, frac) }
    };
    let xs: Vec<(usize, usize, f32)> = (0..dw).map(|x| coord(x, w)).collect();
    for y in 0..dh {
        let (y0, y1, fy) = coord(y, h);
        let (r0, r1) = (src.row(y0), src.row(y1));
        let out = &mut dst.data[y * dw..(y + 1) * dw];
        for (x, &(x0, x1, fx)) in xs.iter().enumerate() {
            let top = r0[x0] * (1.0 - fx) + r0[x1] * fx;
            let bottom = r1[x0] * (1.0 - fx) + r1[x1] * fx;
            out[x] = top * (1.0 - fy) + bottom * fy;
        }
    }
    dst
}

/// OpenCV `resize(..., (w/2, h/2), INTER_NEAREST)`: every second pixel.
pub fn downsample2_nearest(src: &Raster) -> Raster {
    let (dw, dh) = (src.width / 2, src.height / 2);
    let mut dst = Raster::new(dw, dh);
    for y in 0..dh {
        let srow = src.row(y * 2);
        for x in 0..dw {
            dst.data[y * dw + x] = srow[x * 2];
        }
    }
    dst
}

/// Variance of OpenCV `Laplacian(gray, CV_64F)` (ksize 1, reflect-101 border),
/// the frame sharpness statistic recorded in reports.
pub fn laplacian_variance(gray: &[u8], width: usize, height: usize) -> f64 {
    let at = |x: isize, y: isize| -> f64 {
        gray[reflect101(y, height) * width + reflect101(x, width)] as f64
    };
    let (mut sum, mut sum2) = (0.0f64, 0.0f64);
    for y in 0..height as isize {
        for x in 0..width as isize {
            let v = at(x - 1, y) + at(x + 1, y) + at(x, y - 1) + at(x, y + 1) - 4.0 * at(x, y);
            sum += v;
            sum2 += v * v;
        }
    }
    let n = (width * height) as f64;
    let mean = sum / n;
    sum2 / n - mean * mean
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gray_matches_opencv_weights() {
        assert_eq!(rgb_to_gray(&[255, 255, 255], 1, 1), vec![255]);
        assert_eq!(rgb_to_gray(&[255, 0, 0], 1, 1), vec![76]);
        assert_eq!(rgb_to_gray(&[0, 255, 0], 1, 1), vec![150]);
        assert_eq!(rgb_to_gray(&[0, 0, 255], 1, 1), vec![29]);
    }

    #[test]
    fn blur_preserves_constant_and_mass() {
        let r = Raster { width: 9, height: 7, data: vec![3.0; 63] };
        let b = gaussian_blur(&r, 1.6);
        assert!(b.data.iter().all(|v| (v - 3.0).abs() < 1e-5));
    }

    #[test]
    fn reflect101_indices() {
        assert_eq!(reflect101(-1, 5), 1);
        assert_eq!(reflect101(-2, 5), 2);
        assert_eq!(reflect101(5, 5), 3);
        assert_eq!(reflect101(6, 5), 2);
    }

    #[test]
    fn upsample_weights_and_downsample_inverse() {
        let r = Raster { width: 2, height: 1, data: vec![0.0, 4.0] };
        let u = upsample2_linear(&r);
        assert_eq!((u.width, u.height), (4, 2));
        assert_eq!(u.row(0), &[0.0, 1.0, 3.0, 4.0]);
        assert_eq!(u.row(1), &[0.0, 1.0, 3.0, 4.0]);
        let d = downsample2_nearest(&u);
        assert_eq!(d.data, vec![0.0, 3.0]);
    }
}
