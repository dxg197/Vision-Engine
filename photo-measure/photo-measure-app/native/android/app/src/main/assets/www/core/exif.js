/* Photo Measure: read the focal length a phone camera writes into a photo (EXIF). */
(function (root, factory) {
  'use strict';
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  if (root) root.PhotoExif = api;
}(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';
  const TYPICAL_PHONE_F35 = 26;
  /** FocalLengthIn35mmFilm (0xA405) and FocalLength (0x920A) from JPEG or HEIF bytes. */
  function focal(buf) {
    const b = new Uint8Array(buf);
    let start = -1;
    for (let i = 0; i + 6 < b.length; i++) {
      if (b[i] === 0x45 && b[i + 1] === 0x78 && b[i + 2] === 0x69 && b[i + 3] === 0x66 && b[i + 4] === 0 && b[i + 5] === 0) { start = i + 6; break; }
    }
    if (start < 0) return null;
    try {
      const v = new DataView(buf, start), le = v.getUint16(0) === 0x4949, u16 = o => v.getUint16(o, le), u32 = o => v.getUint32(o, le);
      if (u16(2) !== 42) return null;
      const ifd = off => {
        const out = {}, count = u16(off);
        if (count > 500) throw new Error('bad EXIF');
        for (let k = 0; k < count; k++) {
          const e = off + 2 + k * 12, tag = u16(e), type = u16(e + 2);
          if (type === 3) out[tag] = u16(e + 8);
          else if (type === 4) out[tag] = u32(e + 8);
          else if (type === 5) { const o = u32(e + 8), d = u32(o + 4); out[tag] = d ? u32(o) / d : 0; }
        }
        return out;
      };
      const ex = ifd(u32(4))[0x8769];
      if (!ex) return null;
      const e = ifd(ex);
      return { f35: e[0xA405] || null, fmm: e[0x920A] || null };
    } catch { return null; }
  }
  /** Focal length in pixels: a 35 mm-equivalent focal length is defined on the 43.27 mm frame diagonal. */
  function focalPixels(f35, width, height) { return (f35 || TYPICAL_PHONE_F35) * Math.hypot(width, height) / Math.hypot(36, 24); }
  return Object.freeze({ focal, focalPixels, TYPICAL_PHONE_F35 });
}));
