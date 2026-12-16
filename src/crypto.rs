//! SHA-256 with runtime CPU feature detection and hexadecimal codecs.
// ---------------------------------------------------------------------------
// Pure-Rust 256-bit FIPS 180-4 cryptographic hash (zero external crates)
// ---------------------------------------------------------------------------

pub(crate) const H256_INIT: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

macro_rules! r256 {
    ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $k:expr, $w:expr, $t1:ident) => {
        $t1 = (($h as u64)
            + ((($e >> 6 | $e << 26) ^ ($e >> 11 | $e << 21) ^ ($e >> 25 | $e << 7)) as u64)
            + ((($e & $f) ^ ((!$e) & $g)) as u64)
            + ($k as u64)
            + ($w as u64)) as u32;
        $d = (($d as u64) + ($t1 as u64)) as u32;
        $h = (($t1 as u64)
            + ((($a >> 2 | $a << 30) ^ ($a >> 13 | $a << 19) ^ ($a >> 22 | $a << 10)) as u64)
            + ((($a & $b) ^ ($a & $c) ^ ($b & $c)) as u64)) as u32;
    };
}

macro_rules! s256 {
    ($w0:ident, $w1:ident, $w9:ident, $w14:ident) => {{
        $w0 = (($w0 as u64)
            + ((($w1 >> 7 | $w1 << 25) ^ ($w1 >> 18 | $w1 << 14) ^ ($w1 >> 3)) as u64)
            + ($w9 as u64)
            + ((($w14 >> 17 | $w14 << 15) ^ ($w14 >> 19 | $w14 << 13) ^ ($w14 >> 10)) as u64))
            as u32;
        $w0
    }};
}

macro_rules! be32 {
    ($b:ident, $o:expr) => {
        (($b[$o] as u32) << 24)
            | (($b[$o + 1] as u32) << 16)
            | (($b[$o + 2] as u32) << 8)
            | ($b[$o + 3] as u32)
    };
}

#[allow(clippy::manual_rotate, clippy::identity_op)]
#[inline(always)]
fn compress256_scalar(state: &mut [u32; 8], b: &[u8; 64]) {
    let mut w0 = be32!(b, 0);
    let mut w1 = be32!(b, 4);
    let mut w2 = be32!(b, 8);
    let mut w3 = be32!(b, 12);
    let mut w4 = be32!(b, 16);
    let mut w5 = be32!(b, 20);
    let mut w6 = be32!(b, 24);
    let mut w7 = be32!(b, 28);
    let mut w8 = be32!(b, 32);
    let mut w9 = be32!(b, 36);
    let mut w10 = be32!(b, 40);
    let mut w11 = be32!(b, 44);
    let mut w12 = be32!(b, 48);
    let mut w13 = be32!(b, 52);
    let mut w14 = be32!(b, 56);
    let mut w15 = be32!(b, 60);

    let [mut a, mut b0, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    let mut t1: u32;

    r256!(a, b0, c, d, e, f, g, h, 0x428a2f98, w0, t1);
    r256!(h, a, b0, c, d, e, f, g, 0x71374491, w1, t1);
    r256!(g, h, a, b0, c, d, e, f, 0xb5c0fbcf, w2, t1);
    r256!(f, g, h, a, b0, c, d, e, 0xe9b5dba5, w3, t1);
    r256!(e, f, g, h, a, b0, c, d, 0x3956c25b, w4, t1);
    r256!(d, e, f, g, h, a, b0, c, 0x59f111f1, w5, t1);
    r256!(c, d, e, f, g, h, a, b0, 0x923f82a4, w6, t1);
    r256!(b0, c, d, e, f, g, h, a, 0xab1c5ed5, w7, t1);
    r256!(a, b0, c, d, e, f, g, h, 0xd807aa98, w8, t1);
    r256!(h, a, b0, c, d, e, f, g, 0x12835b01, w9, t1);
    r256!(g, h, a, b0, c, d, e, f, 0x243185be, w10, t1);
    r256!(f, g, h, a, b0, c, d, e, 0x550c7dc3, w11, t1);
    r256!(e, f, g, h, a, b0, c, d, 0x72be5d74, w12, t1);
    r256!(d, e, f, g, h, a, b0, c, 0x80deb1fe, w13, t1);
    r256!(c, d, e, f, g, h, a, b0, 0x9bdc06a7, w14, t1);
    r256!(b0, c, d, e, f, g, h, a, 0xc19bf174, w15, t1);

    r256!(
        a,
        b0,
        c,
        d,
        e,
        f,
        g,
        h,
        0xe49b69c1,
        s256!(w0, w1, w9, w14),
        t1
    );
    r256!(
        h,
        a,
        b0,
        c,
        d,
        e,
        f,
        g,
        0xefbe4786,
        s256!(w1, w2, w10, w15),
        t1
    );
    r256!(
        g,
        h,
        a,
        b0,
        c,
        d,
        e,
        f,
        0x0fc19dc6,
        s256!(w2, w3, w11, w0),
        t1
    );
    r256!(
        f,
        g,
        h,
        a,
        b0,
        c,
        d,
        e,
        0x240ca1cc,
        s256!(w3, w4, w12, w1),
        t1
    );
    r256!(
        e,
        f,
        g,
        h,
        a,
        b0,
        c,
        d,
        0x2de92c6f,
        s256!(w4, w5, w13, w2),
        t1
    );
    r256!(
        d,
        e,
        f,
        g,
        h,
        a,
        b0,
        c,
        0x4a7484aa,
        s256!(w5, w6, w14, w3),
        t1
    );
    r256!(
        c,
        d,
        e,
        f,
        g,
        h,
        a,
        b0,
        0x5cb0a9dc,
        s256!(w6, w7, w15, w4),
        t1
    );
    r256!(
        b0,
        c,
        d,
        e,
        f,
        g,
        h,
        a,
        0x76f988da,
        s256!(w7, w8, w0, w5),
        t1
    );
    r256!(
        a,
        b0,
        c,
        d,
        e,
        f,
        g,
        h,
        0x983e5152,
        s256!(w8, w9, w1, w6),
        t1
    );
    r256!(
        h,
        a,
        b0,
        c,
        d,
        e,
        f,
        g,
        0xa831c66d,
        s256!(w9, w10, w2, w7),
        t1
    );
    r256!(
        g,
        h,
        a,
        b0,
        c,
        d,
        e,
        f,
        0xb00327c8,
        s256!(w10, w11, w3, w8),
        t1
    );
    r256!(
        f,
        g,
        h,
        a,
        b0,
        c,
        d,
        e,
        0xbf597fc7,
        s256!(w11, w12, w4, w9),
        t1
    );
    r256!(
        e,
        f,
        g,
        h,
        a,
        b0,
        c,
        d,
        0xc6e00bf3,
        s256!(w12, w13, w5, w10),
        t1
    );
    r256!(
        d,
        e,
        f,
        g,
        h,
        a,
        b0,
        c,
        0xd5a79147,
        s256!(w13, w14, w6, w11),
        t1
    );
    r256!(
        c,
        d,
        e,
        f,
        g,
        h,
        a,
        b0,
        0x06ca6351,
        s256!(w14, w15, w7, w12),
        t1
    );
    r256!(
        b0,
        c,
        d,
        e,
        f,
        g,
        h,
        a,
        0x14292967,
        s256!(w15, w0, w8, w13),
        t1
    );

    r256!(
        a,
        b0,
        c,
        d,
        e,
        f,
        g,
        h,
        0x27b70a85,
        s256!(w0, w1, w9, w14),
        t1
    );
    r256!(
        h,
        a,
        b0,
        c,
        d,
        e,
        f,
        g,
        0x2e1b2138,
        s256!(w1, w2, w10, w15),
        t1
    );
    r256!(
        g,
        h,
        a,
        b0,
        c,
        d,
        e,
        f,
        0x4d2c6dfc,
        s256!(w2, w3, w11, w0),
        t1
    );
    r256!(
        f,
        g,
        h,
        a,
        b0,
        c,
        d,
        e,
        0x53380d13,
        s256!(w3, w4, w12, w1),
        t1
    );
    r256!(
        e,
        f,
        g,
        h,
        a,
        b0,
        c,
        d,
        0x650a7354,
        s256!(w4, w5, w13, w2),
        t1
    );
    r256!(
        d,
        e,
        f,
        g,
        h,
        a,
        b0,
        c,
        0x766a0abb,
        s256!(w5, w6, w14, w3),
        t1
    );
    r256!(
        c,
        d,
        e,
        f,
        g,
        h,
        a,
        b0,
        0x81c2c92e,
        s256!(w6, w7, w15, w4),
        t1
    );
    r256!(
        b0,
        c,
        d,
        e,
        f,
        g,
        h,
        a,
        0x92722c85,
        s256!(w7, w8, w0, w5),
        t1
    );
    r256!(
        a,
        b0,
        c,
        d,
        e,
        f,
        g,
        h,
        0xa2bfe8a1,
        s256!(w8, w9, w1, w6),
        t1
    );
    r256!(
        h,
        a,
        b0,
        c,
        d,
        e,
        f,
        g,
        0xa81a664b,
        s256!(w9, w10, w2, w7),
        t1
    );
    r256!(
        g,
        h,
        a,
        b0,
        c,
        d,
        e,
        f,
        0xc24b8b70,
        s256!(w10, w11, w3, w8),
        t1
    );
    r256!(
        f,
        g,
        h,
        a,
        b0,
        c,
        d,
        e,
        0xc76c51a3,
        s256!(w11, w12, w4, w9),
        t1
    );
    r256!(
        e,
        f,
        g,
        h,
        a,
        b0,
        c,
        d,
        0xd192e819,
        s256!(w12, w13, w5, w10),
        t1
    );
    r256!(
        d,
        e,
        f,
        g,
        h,
        a,
        b0,
        c,
        0xd6990624,
        s256!(w13, w14, w6, w11),
        t1
    );
    r256!(
        c,
        d,
        e,
        f,
        g,
        h,
        a,
        b0,
        0xf40e3585,
        s256!(w14, w15, w7, w12),
        t1
    );
    r256!(
        b0,
        c,
        d,
        e,
        f,
        g,
        h,
        a,
        0x106aa070,
        s256!(w15, w0, w8, w13),
        t1
    );

    r256!(
        a,
        b0,
        c,
        d,
        e,
        f,
        g,
        h,
        0x19a4c116,
        s256!(w0, w1, w9, w14),
        t1
    );
    r256!(
        h,
        a,
        b0,
        c,
        d,
        e,
        f,
        g,
        0x1e376c08,
        s256!(w1, w2, w10, w15),
        t1
    );
    r256!(
        g,
        h,
        a,
        b0,
        c,
        d,
        e,
        f,
        0x2748774c,
        s256!(w2, w3, w11, w0),
        t1
    );
    r256!(
        f,
        g,
        h,
        a,
        b0,
        c,
        d,
        e,
        0x34b0bcb5,
        s256!(w3, w4, w12, w1),
        t1
    );
    r256!(
        e,
        f,
        g,
        h,
        a,
        b0,
        c,
        d,
        0x391c0cb3,
        s256!(w4, w5, w13, w2),
        t1
    );
    r256!(
        d,
        e,
        f,
        g,
        h,
        a,
        b0,
        c,
        0x4ed8aa4a,
        s256!(w5, w6, w14, w3),
        t1
    );
    r256!(
        c,
        d,
        e,
        f,
        g,
        h,
        a,
        b0,
        0x5b9cca4f,
        s256!(w6, w7, w15, w4),
        t1
    );
    r256!(
        b0,
        c,
        d,
        e,
        f,
        g,
        h,
        a,
        0x682e6ff3,
        s256!(w7, w8, w0, w5),
        t1
    );
    r256!(
        a,
        b0,
        c,
        d,
        e,
        f,
        g,
        h,
        0x748f82ee,
        s256!(w8, w9, w1, w6),
        t1
    );
    r256!(
        h,
        a,
        b0,
        c,
        d,
        e,
        f,
        g,
        0x78a5636f,
        s256!(w9, w10, w2, w7),
        t1
    );
    r256!(
        g,
        h,
        a,
        b0,
        c,
        d,
        e,
        f,
        0x84c87814,
        s256!(w10, w11, w3, w8),
        t1
    );
    r256!(
        f,
        g,
        h,
        a,
        b0,
        c,
        d,
        e,
        0x8cc70208,
        s256!(w11, w12, w4, w9),
        t1
    );
    r256!(
        e,
        f,
        g,
        h,
        a,
        b0,
        c,
        d,
        0x90befffa,
        s256!(w12, w13, w5, w10),
        t1
    );
    r256!(
        d,
        e,
        f,
        g,
        h,
        a,
        b0,
        c,
        0xa4506ceb,
        s256!(w13, w14, w6, w11),
        t1
    );
    r256!(
        c,
        d,
        e,
        f,
        g,
        h,
        a,
        b0,
        0xbef9a3f7,
        s256!(w14, w15, w7, w12),
        t1
    );
    r256!(
        b0,
        c,
        d,
        e,
        f,
        g,
        h,
        a,
        0xc67178f2,
        s256!(w15, w0, w8, w13),
        t1
    );

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b0);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sha,sse4.1,ssse3")]
unsafe fn compress256_blocks_shani(state: &mut [u32; 8], mut blocks: &[u8]) {
    use std::arch::x86_64::*;
    // Byte-swap mask for big-endian 32-bit words inside 128-bit XMM registers.
    let shuf_mask = _mm_set_epi64x(
        0x0c0d_0e0f_0809_0a0bu64 as i64,
        0x0405_0607_0001_0203u64 as i64,
    );

    // Load current state: state = [A, B, C, D, E, F, G, H]
    // abef = [A, B, E, F] in lanes [3, 2, 1, 0], cdgh = [C, D, G, H] in lanes [3, 2, 1, 0]
    let tmp0 = _mm_loadu_si128(state.as_ptr() as *const __m128i); // [D, C, B, A] in lanes [3..0] -> lane0=A, lane1=B, lane2=C, lane3=D
    let tmp1 = _mm_loadu_si128(state.as_ptr().add(4) as *const __m128i); // lane0=E, lane1=F, lane2=G, lane3=H
    let dcba = _mm_shuffle_epi32(tmp0, 0xB1); // [C, D, A, B]
    let hgfe = _mm_shuffle_epi32(tmp1, 0x1B); // [E, F, G, H]
    let mut abef = _mm_alignr_epi8(dcba, hgfe, 8); // [A, B, E, F]
    let mut cdgh = _mm_blend_epi16(hgfe, dcba, 0xF0); // [C, D, G, H]

    while blocks.len() >= 64 {
        let ptr = blocks.as_ptr();
        let abef_save = abef;
        let cdgh_save = cdgh;

        macro_rules! rnd4 {
            ($msg:ident, $k0:expr, $k1:expr, $k2:expr, $k3:expr) => {{
                let wk = _mm_add_epi32(
                    $msg,
                    _mm_set_epi32($k3 as i32, $k2 as i32, $k1 as i32, $k0 as i32),
                );
                cdgh = _mm_sha256rnds2_epu32(cdgh, abef, wk);
                let wk_hi = _mm_shuffle_epi32(wk, 0x0E);
                abef = _mm_sha256rnds2_epu32(abef, cdgh, wk_hi);
            }};
        }

        let mut m0 = _mm_shuffle_epi8(_mm_loadu_si128(ptr as *const __m128i), shuf_mask);
        let mut m1 = _mm_shuffle_epi8(_mm_loadu_si128(ptr.add(16) as *const __m128i), shuf_mask);
        let mut m2 = _mm_shuffle_epi8(_mm_loadu_si128(ptr.add(32) as *const __m128i), shuf_mask);
        let mut m3 = _mm_shuffle_epi8(_mm_loadu_si128(ptr.add(48) as *const __m128i), shuf_mask);

        rnd4!(
            m0,
            0x428a2f98u32,
            0x71374491u32,
            0xb5c0fbcfu32,
            0xe9b5dba5u32
        );
        rnd4!(
            m1,
            0x3956c25bu32,
            0x59f111f1u32,
            0x923f82a4u32,
            0xab1c5ed5u32
        );
        m0 = _mm_sha256msg1_epu32(m0, m1);
        rnd4!(
            m2,
            0xd807aa98u32,
            0x12835b01u32,
            0x243185beu32,
            0x550c7dc3u32
        );
        m1 = _mm_sha256msg1_epu32(m1, m2);
        rnd4!(
            m3,
            0x72be5d74u32,
            0x80deb1feu32,
            0x9bdc06a7u32,
            0xc19bf174u32
        );
        m0 = _mm_add_epi32(m0, _mm_alignr_epi8(m3, m2, 4));
        m0 = _mm_sha256msg2_epu32(m0, m3);
        m2 = _mm_sha256msg1_epu32(m2, m3);

        rnd4!(
            m0,
            0xe49b69c1u32,
            0xefbe4786u32,
            0x0fc19dc6u32,
            0x240ca1ccu32
        );
        m1 = _mm_add_epi32(m1, _mm_alignr_epi8(m0, m3, 4));
        m1 = _mm_sha256msg2_epu32(m1, m0);
        m3 = _mm_sha256msg1_epu32(m3, m0);

        rnd4!(
            m1,
            0x2de92c6fu32,
            0x4a7484aau32,
            0x5cb0a9dcu32,
            0x76f988dau32
        );
        m2 = _mm_add_epi32(m2, _mm_alignr_epi8(m1, m0, 4));
        m2 = _mm_sha256msg2_epu32(m2, m1);
        m0 = _mm_sha256msg1_epu32(m0, m1);

        rnd4!(
            m2,
            0x983e5152u32,
            0xa831c66du32,
            0xb00327c8u32,
            0xbf597fc7u32
        );
        m3 = _mm_add_epi32(m3, _mm_alignr_epi8(m2, m1, 4));
        m3 = _mm_sha256msg2_epu32(m3, m2);
        m1 = _mm_sha256msg1_epu32(m1, m2);

        rnd4!(
            m3,
            0xc6e00bf3u32,
            0xd5a79147u32,
            0x06ca6351u32,
            0x14292967u32
        );
        m0 = _mm_add_epi32(m0, _mm_alignr_epi8(m3, m2, 4));
        m0 = _mm_sha256msg2_epu32(m0, m3);
        m2 = _mm_sha256msg1_epu32(m2, m3);

        rnd4!(
            m0,
            0x27b70a85u32,
            0x2e1b2138u32,
            0x4d2c6dfcu32,
            0x53380d13u32
        );
        m1 = _mm_add_epi32(m1, _mm_alignr_epi8(m0, m3, 4));
        m1 = _mm_sha256msg2_epu32(m1, m0);
        m3 = _mm_sha256msg1_epu32(m3, m0);

        rnd4!(
            m1,
            0x650a7354u32,
            0x766a0abbu32,
            0x81c2c92eu32,
            0x92722c85u32
        );
        m2 = _mm_add_epi32(m2, _mm_alignr_epi8(m1, m0, 4));
        m2 = _mm_sha256msg2_epu32(m2, m1);
        m0 = _mm_sha256msg1_epu32(m0, m1);

        rnd4!(
            m2,
            0xa2bfe8a1u32,
            0xa81a664bu32,
            0xc24b8b70u32,
            0xc76c51a3u32
        );
        m3 = _mm_add_epi32(m3, _mm_alignr_epi8(m2, m1, 4));
        m3 = _mm_sha256msg2_epu32(m3, m2);
        m1 = _mm_sha256msg1_epu32(m1, m2);

        rnd4!(
            m3,
            0xd192e819u32,
            0xd6990624u32,
            0xf40e3585u32,
            0x106aa070u32
        );
        m0 = _mm_add_epi32(m0, _mm_alignr_epi8(m3, m2, 4));
        m0 = _mm_sha256msg2_epu32(m0, m3);
        m2 = _mm_sha256msg1_epu32(m2, m3);

        rnd4!(
            m0,
            0x19a4c116u32,
            0x1e376c08u32,
            0x2748774cu32,
            0x34b0bcb5u32
        );
        m1 = _mm_add_epi32(m1, _mm_alignr_epi8(m0, m3, 4));
        m1 = _mm_sha256msg2_epu32(m1, m0);
        m3 = _mm_sha256msg1_epu32(m3, m0);

        rnd4!(
            m1,
            0x391c0cb3u32,
            0x4ed8aa4au32,
            0x5b9cca4fu32,
            0x682e6ff3u32
        );
        m2 = _mm_add_epi32(m2, _mm_alignr_epi8(m1, m0, 4));
        m2 = _mm_sha256msg2_epu32(m2, m1);

        rnd4!(
            m2,
            0x748f82eeu32,
            0x78a5636fu32,
            0x84c87814u32,
            0x8cc70208u32
        );
        m3 = _mm_add_epi32(m3, _mm_alignr_epi8(m2, m1, 4));
        m3 = _mm_sha256msg2_epu32(m3, m2);

        rnd4!(
            m3,
            0x90befffau32,
            0xa4506cebu32,
            0xbef9a3f7u32,
            0xc67178f2u32
        );

        abef = _mm_add_epi32(abef, abef_save);
        cdgh = _mm_add_epi32(cdgh, cdgh_save);
        blocks = &blocks[64..];
    }

    // Store back [A, B, C, D, E, F, G, H]
    let feba = _mm_shuffle_epi32(abef, 0x1B); // [F, E, B, A]
    let dchg = _mm_shuffle_epi32(cdgh, 0xB1); // [D, C, H, G]
    let dcba_out = _mm_blend_epi16(feba, dchg, 0xF0); // [D, C, B, A]
    let hgfe_out = _mm_alignr_epi8(dchg, feba, 8); // [H, G, F, E]
    _mm_storeu_si128(state.as_mut_ptr() as *mut __m128i, dcba_out);
    _mm_storeu_si128(state.as_mut_ptr().add(4) as *mut __m128i, hgfe_out);
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_shani() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static CACHED: AtomicU8 = AtomicU8::new(0);
    match CACHED.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => {
            let ok = std::arch::is_x86_feature_detected!("sha")
                && std::arch::is_x86_feature_detected!("sse4.1")
                && std::arch::is_x86_feature_detected!("ssse3");
            CACHED.store(if ok { 1 } else { 2 }, Ordering::Relaxed);
            ok
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sha2,neon")]
unsafe fn compress256_blocks_arm_sha2(state: &mut [u32; 8], mut blocks: &[u8]) {
    use std::arch::aarch64::*;
    const K256: [[u32; 4]; 16] = [
        [0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5],
        [0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5],
        [0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3],
        [0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174],
        [0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc],
        [0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da],
        [0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7],
        [0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967],
        [0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13],
        [0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85],
        [0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3],
        [0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070],
        [0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5],
        [0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3],
        [0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208],
        [0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2],
    ];

    let mut abcd = vld1q_u32(state.as_ptr());
    let mut efgh = vld1q_u32(state.as_ptr().add(4));

    while blocks.len() >= 64 {
        let ptr = blocks.as_ptr();
        let abcd_save = abcd;
        let efgh_save = efgh;

        let mut m0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(ptr)));
        let mut m1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(ptr.add(16))));
        let mut m2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(ptr.add(32))));
        let mut m3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(ptr.add(48))));

        macro_rules! arm_rnd4 {
            ($msg:ident, $idx:expr) => {{
                let wk = vaddq_u32($msg, vld1q_u32(K256[$idx].as_ptr()));
                let prev_abcd = abcd;
                abcd = vsha256hq_u32(abcd, efgh, wk);
                efgh = vsha256h2q_u32(efgh, prev_abcd, wk);
            }};
        }

        macro_rules! arm_sched_rnd4 {
            ($w0:ident, $w1:ident, $w2:ident, $w3:ident, $idx:expr) => {{
                arm_rnd4!($w0, $idx);
                $w0 = vsha256su0q_u32($w0, $w1);
                $w0 = vsha256su1q_u32($w0, $w2, $w3);
            }};
        }

        arm_sched_rnd4!(m0, m1, m2, m3, 0);
        arm_sched_rnd4!(m1, m2, m3, m0, 1);
        arm_sched_rnd4!(m2, m3, m0, m1, 2);
        arm_sched_rnd4!(m3, m0, m1, m2, 3);

        arm_sched_rnd4!(m0, m1, m2, m3, 4);
        arm_sched_rnd4!(m1, m2, m3, m0, 5);
        arm_sched_rnd4!(m2, m3, m0, m1, 6);
        arm_sched_rnd4!(m3, m0, m1, m2, 7);

        arm_sched_rnd4!(m0, m1, m2, m3, 8);
        arm_sched_rnd4!(m1, m2, m3, m0, 9);
        arm_sched_rnd4!(m2, m3, m0, m1, 10);
        arm_sched_rnd4!(m3, m0, m1, m2, 11);

        arm_rnd4!(m0, 12);
        arm_rnd4!(m1, 13);
        arm_rnd4!(m2, 14);
        arm_rnd4!(m3, 15);

        abcd = vaddq_u32(abcd, abcd_save);
        efgh = vaddq_u32(efgh, efgh_save);
        blocks = &blocks[64..];
    }

    vst1q_u32(state.as_mut_ptr(), abcd);
    vst1q_u32(state.as_mut_ptr().add(4), efgh);
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn has_arm_sha2() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static CACHED: AtomicU8 = AtomicU8::new(0);
    match CACHED.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => {
            let ok = std::arch::is_aarch64_feature_detected!("sha2")
                && std::arch::is_aarch64_feature_detected!("neon");
            CACHED.store(if ok { 1 } else { 2 }, Ordering::Relaxed);
            ok
        }
    }
}

#[inline]
pub(crate) fn compress256(state: &mut [u32; 8], b: &[u8; 64]) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_shani() {
            // SAFETY: runtime feature check confirmed `sha`, `sse4.1`, and `ssse3`.
            unsafe { compress256_blocks_shani(state, b) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if has_arm_sha2() {
            // SAFETY: runtime feature check confirmed `sha2` and `neon`.
            unsafe { compress256_blocks_arm_sha2(state, b) };
            return;
        }
    }
    compress256_scalar(state, b);
}

#[inline]
fn compress256_blocks(state: &mut [u32; 8], blocks: &[u8]) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_shani() {
            let aligned_len = blocks.len() & !63;
            if aligned_len > 0 {
                // SAFETY: runtime feature check confirmed `sha`, `sse4.1`, and `ssse3`.
                unsafe { compress256_blocks_shani(state, &blocks[..aligned_len]) };
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if has_arm_sha2() {
            let aligned_len = blocks.len() & !63;
            if aligned_len > 0 {
                // SAFETY: runtime feature check confirmed `sha2` and `neon`.
                unsafe { compress256_blocks_arm_sha2(state, &blocks[..aligned_len]) };
            }
            return;
        }
    }
    let mut pos = 0usize;
    while pos + 64 <= blocks.len() {
        let block: &[u8; 64] = blocks[pos..pos + 64].try_into().unwrap();
        compress256_scalar(state, block);
        pos += 64;
    }
}

/// Zero-allocation streaming 256-bit FIPS 180-4 hasher.
#[derive(Clone)]
pub struct Hasher256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Default for Hasher256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Hasher256 {
    #[inline]
    pub fn new() -> Self {
        Self {
            state: H256_INIT,
            buf: [0u8; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    #[inline]
    pub fn update(&mut self, mut data: &[u8]) {
        if data.is_empty() {
            return;
        }
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);

        if self.buf_len > 0 {
            let need = 64 - self.buf_len;
            if data.len() < need {
                self.buf[self.buf_len..self.buf_len + data.len()].copy_from_slice(data);
                self.buf_len += data.len();
                return;
            }
            self.buf[self.buf_len..64].copy_from_slice(&data[..need]);
            let block = self.buf;
            compress256(&mut self.state, &block);
            self.buf_len = 0;
            data = &data[need..];
        }

        let aligned_len = data.len() & !63;
        if aligned_len > 0 {
            compress256_blocks(&mut self.state, &data[..aligned_len]);
            data = &data[aligned_len..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    #[inline]
    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;

        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            compress256(&mut self.state, &block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let final_block = self.buf;
        compress256(&mut self.state, &final_block);

        let mut out = [0u8; 32];
        out[0..4].copy_from_slice(&self.state[0].to_be_bytes());
        out[4..8].copy_from_slice(&self.state[1].to_be_bytes());
        out[8..12].copy_from_slice(&self.state[2].to_be_bytes());
        out[12..16].copy_from_slice(&self.state[3].to_be_bytes());
        out[16..20].copy_from_slice(&self.state[4].to_be_bytes());
        out[20..24].copy_from_slice(&self.state[5].to_be_bytes());
        out[24..28].copy_from_slice(&self.state[6].to_be_bytes());
        out[28..32].copy_from_slice(&self.state[7].to_be_bytes());
        out
    }
}

/// Compute the 256-bit FIPS 180-4 digest of `data` in pure `std` Rust.
#[inline]
pub fn hash256(data: &[u8]) -> [u8; 32] {
    let mut h = Hasher256::new();
    h.update(data);
    h.finalize()
}

// ---------------------------------------------------------------------------
// Hex encoding / decoding helpers
// ---------------------------------------------------------------------------

pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

pub fn hex_encode_32(hash: &[u8; 32]) -> String {
    hex_encode(hash)
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

pub fn hex_decode(hex: &str) -> Result<Vec<u8>, HexError> {
    let trimmed = hex.trim();
    if trimmed.len() % 2 != 0 {
        return Err(HexError("odd hex string length"));
    }
    let mut out = Vec::with_capacity(trimmed.len() / 2);
    let bytes = trimmed.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let hi = hex_nibble(bytes[i]).ok_or(HexError("invalid hex character"))?;
        let lo = hex_nibble(bytes[i + 1]).ok_or(HexError("invalid hex character"))?;
        out.push((hi << 4) | lo);
        i += 2;
    }
    Ok(out)
}

pub fn hex_decode_32(hex: &str) -> Result<[u8; 32], HexError> {
    let raw = hex_decode(hex)?;
    if raw.len() != 32 {
        return Err(HexError("expected 64 hex chars (32 bytes)"));
    }
    let mut arr = [0u8; 32];
    arr.copy_from_slice(&raw);
    Ok(arr)
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shani_matches_scalar_across_multi_block_payloads() {
        let mut payload = vec![0u8; 4096];
        for (i, b) in payload.iter_mut().enumerate() {
            *b = (i.wrapping_mul(131).wrapping_add(17) & 0xFF) as u8;
        }
        let mut st_scalar = H256_INIT;
        for chunk in payload.chunks_exact(64) {
            let blk: &[u8; 64] = chunk.try_into().unwrap();
            compress256_scalar(&mut st_scalar, blk);
        }
        let mut st_dispatch = H256_INIT;
        compress256_blocks(&mut st_dispatch, &payload);
        assert_eq!(
            st_dispatch, st_scalar,
            "SHA-NI multi-block state must match scalar bit-for-bit"
        );
    }

    #[test]
    fn fips_180_4_nist_test_vectors() {
        assert_eq!(
            hex_encode_32(&hash256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex_encode_32(&hash256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hex_encode_32(&hash256(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HexError(pub &'static str);
impl std::fmt::Display for HexError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "invalid hex encoding: {}", self.0)
    }
}
impl std::error::Error for HexError {}
