//! The accumulator's and the forward pass's arithmetic, on a backend chosen
//! for this machine, every backend bit-exact with [`scalar`]'s.

// The vector backends' unsafe is of two kinds: loads and stores through a
// pointer to one vector's worth of a slice, and the AVX2 kernels' entry from
// code compiled without the feature, behind a proof it was detected; and on
// NEON, which every target its module compiles for has, the intrinsics
// themselves, which a function must name the feature to call safely.
#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
mod avx2;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[allow(unsafe_code)]
mod neon;
pub(crate) mod scalar;

use crate::accumulator::MAX_CHANGED;
use crate::network::{ACTIVATION_MAX, Activations};

// A vector dot product sums two products of a clipped activation and a weight
// in one `i16` lane.
const _: () = assert!(2 * ACTIVATION_MAX as i32 * -(i8::MIN as i32) <= i16::MAX as i32);

/// The dense layers of a network, as the forward pass reads them.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) struct Layers<'a> {
    pub(crate) h1_bias: &'a [i32],
    /// `h1_bias.len()` rows of `2 × l1`.
    pub(crate) h1_weights: &'a [i8],
    pub(crate) h2_bias: &'a [i32],
    /// `h2_bias.len()` rows of `h1_bias.len()`.
    pub(crate) h2_weights: &'a [i8],
    pub(crate) out_bias: i32,
    /// One per second-layer output.
    pub(crate) out_weights: &'a [i8],
    /// `h1_weights` as [`Backend::blocks`] lays them out for this backend.
    pub(crate) h1_blocks: &'a Blocks,
    /// `h2_weights` as [`Backend::blocks`] lays them out for this backend.
    pub(crate) h2_blocks: &'a Blocks,
}

/// A hidden layer's weights laid out for a vector backend's forward pass, or
/// empty where it reads the rows.
#[derive(Clone, Debug, Default)]
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) struct Blocks {
    pub(crate) weights: Box<[i8]>,
    /// How many of the layout's groups of inputs a lane can sum in `i16`
    /// before it overflows, on these weights.
    pub(crate) window: usize,
}

/// The instruction set a network's arithmetic runs on, chosen once when it is
/// loaded.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Backend {
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Avx2(avx2::Avx2),
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    Neon,
}

impl Backend {
    /// The widest backend this machine runs.
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    pub(crate) fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        if let Some(avx2) = avx2::Avx2::detect() {
            return Self::Avx2(avx2);
        }
        Self::Scalar
    }

    /// The widest backend this machine runs.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    pub(crate) fn detect() -> Self {
        Self::Neon
    }

    /// A hidden layer's `weights`, `rows` rows of `width`, laid out as this
    /// backend's forward pass reads them, or empty where it reads the rows.
    pub(crate) fn blocks(self, weights: &[i8], rows: usize, width: usize) -> Blocks {
        match self {
            #[cfg(target_arch = "x86_64")]
            Self::Avx2(_) => avx2::blocks(weights, rows, width),
            #[allow(unreachable_patterns)]
            _ => {
                let _ = (weights, rows, width);
                Blocks::default()
            }
        }
    }

    /// `out` as `from`, with every one of `removed` taken off and every one of
    /// `added` put on. A caller passes at most [`MAX_CHANGED`] columns each
    /// way, and `from` and every column as long as `out`.
    pub(crate) fn update(
        self,
        out: &mut [i16],
        from: &[i16],
        removed: &[&[i16]],
        added: &[&[i16]],
    ) {
        match self {
            #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
            Self::Scalar => scalar::update(out, from, removed, added),
            #[cfg(target_arch = "x86_64")]
            Self::Avx2(avx2) => avx2.update(out, from, removed, added),
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            Self::Neon => neon::update(out, from, removed, added),
        }
    }

    /// `out` as `bias` plus every one of `columns`. A caller passes `bias` and
    /// every column as long as `out`.
    pub(crate) fn refresh<'a>(
        self,
        out: &mut [i16],
        bias: &[i16],
        columns: impl Iterator<Item = &'a [i16]>,
    ) {
        match self {
            #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
            Self::Scalar => scalar::refresh(out, bias, columns),
            #[cfg(target_arch = "x86_64")]
            Self::Avx2(avx2) => avx2.refresh(out, bias, columns),
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            Self::Neon => neon::refresh(out, bias, columns),
        }
    }

    /// The raw output, before its scale, of `layers` on the side to move's
    /// half `ours` and the other side's `theirs`. A caller passes halves of one
    /// length and `layers` of a network that wide.
    pub(crate) fn forward(
        self,
        layers: &Layers<'_>,
        ours: &[i16],
        theirs: &[i16],
        activations: &mut Activations,
    ) -> i32 {
        match self {
            #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
            Self::Scalar => scalar::forward(layers, ours, theirs, activations),
            #[cfg(target_arch = "x86_64")]
            Self::Avx2(avx2) => avx2.forward(layers, ours, theirs, activations),
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            Self::Neon => neon::forward(layers, ours, theirs, activations),
        }
    }
}

/// Each of `columns` from `start` on, for a vector kernel's scalar tail.
#[cfg_attr(
    not(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon")
    )),
    allow(dead_code)
)]
fn tails<'a>(columns: &[&'a [i16]], start: usize) -> [&'a [i16]; MAX_CHANGED] {
    let mut tails = [&[][..]; MAX_CHANGED];
    for (tail, column) in tails.iter_mut().zip(columns) {
        *tail = &column[start..];
    }
    tails
}

#[cfg(all(
    test,
    any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon")
    )
))]
mod tests {
    use super::*;
    use crate::MAX_ACTIVE;
    use crate::network::{ACTIVATION_MAX, MAX_HIDDEN, MAX_L1};
    use crate::testing::{Rng, SIMD_SHAPE};

    #[cfg(target_arch = "x86_64")]
    use avx2::{I16_LANES, U8_LANES};
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    use neon::{I16_LANES, U8_LANES};

    /// The vector kernels of the backend this machine detected.
    #[cfg(target_arch = "x86_64")]
    fn vector() -> avx2::Avx2 {
        match Backend::detect() {
            Backend::Avx2(avx2) => avx2,
            Backend::Scalar => panic!(
                "this x86_64 machine has no AVX2: the parity tests would compare the scalar code with itself"
            ),
        }
    }

    /// The vector kernels of the backend this machine detected.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    fn vector() -> Neon {
        let Backend::Neon = Backend::detect();
        Neon
    }

    /// NEON's kernels, called as [`avx2::Avx2`]'s are.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[derive(Clone, Copy)]
    struct Neon;

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    impl Neon {
        fn update(self, out: &mut [i16], from: &[i16], removed: &[&[i16]], added: &[&[i16]]) {
            neon::update(out, from, removed, added);
        }

        fn refresh<'a>(
            self,
            out: &mut [i16],
            bias: &[i16],
            columns: impl Iterator<Item = &'a [i16]>,
        ) {
            neon::refresh(out, bias, columns);
        }

        fn forward(
            self,
            layers: &Layers<'_>,
            ours: &[i16],
            theirs: &[i16],
            activations: &mut Activations,
        ) -> i32 {
            neon::forward(layers, ours, theirs, activations)
        }

        fn clip(self, out: &mut [u8], values: &[i16]) {
            neon::clip(out, values);
        }

        fn dot(self, row: &[i8], input: &[u8]) -> i32 {
            neon::dot(row, input)
        }
    }

    /// Asserts that one of `widths` is two whole vectors of `lanes` and a tail.
    fn assert_covers(widths: &[usize], lanes: usize) {
        assert!(
            widths.iter().any(|&w| w > 2 * lanes && w % lanes != 0),
            "no width of {widths:?} is two vectors of {lanes} lanes and a tail"
        );
    }

    fn values<T: TryFrom<i32>>(rng: &mut Rng, n: usize, low: i32, high: i32) -> Vec<T> {
        (0..n)
            .map(|_| {
                T::try_from(rng.between(low, high))
                    .unwrap_or_else(|_| unreachable!("the range fits the type"))
            })
            .collect()
    }

    /// A network's dense layers, drawn so that a sum over a layer's inputs
    /// lands near the clip's range rather than far past it.
    struct DenseLayers {
        h1_bias: Vec<i32>,
        h1_weights: Vec<i8>,
        h2_bias: Vec<i32>,
        h2_weights: Vec<i8>,
        out_bias: i32,
        out_weights: Vec<i8>,
        h1_blocks: Blocks,
        h2_blocks: Blocks,
    }

    impl DenseLayers {
        fn random(rng: &mut Rng, l1: usize, l2: usize, l3: usize) -> Self {
            let spread = |inputs: usize| (64 / inputs.isqrt().max(1)).max(1) as i32;
            let h1_weights = values(rng, l2 * 2 * l1, -spread(2 * l1), spread(2 * l1));
            let h2_weights = values(rng, l3 * l2, -spread(l2), spread(l2));
            let h1_bias = values(rng, l2, 0, 8192);
            let h2_bias = values(rng, l3, 0, 8192);
            let out_weights = values(rng, l3, -128, 127);
            let out_bias = rng.between(-1000, 1000);
            let backend = Backend::detect();
            Self {
                h1_blocks: backend.blocks(&h1_weights, l2, 2 * l1),
                h2_blocks: backend.blocks(&h2_weights, l3, l2),
                h1_bias,
                h1_weights,
                h2_bias,
                h2_weights,
                out_bias,
                out_weights,
            }
        }

        fn layers(&self) -> Layers<'_> {
            Layers {
                h1_bias: &self.h1_bias,
                h1_weights: &self.h1_weights,
                h2_bias: &self.h2_bias,
                h2_weights: &self.h2_weights,
                out_bias: self.out_bias,
                out_weights: &self.out_weights,
                h1_blocks: &self.h1_blocks,
                h2_blocks: &self.h2_blocks,
            }
        }
    }

    const ACCUMULATOR_WIDTHS: [usize; 12] = [1, 7, 8, 9, 15, 16, 17, 33, 36, 145, 256, 257];

    /// `Backend::Scalar` hands each operation to its scalar function with the
    /// arguments in order. Every x86_64 CI runner detects AVX2, so no other
    /// test reaches its arms.
    ///
    /// Sabotage: swap `removed` and `added`, or `ours` and `theirs`, in
    /// `Backend::Scalar`'s arms, or have its refresh skip a column, and this
    /// fails. On an AVX2 machine, the first swap fails no other test in this
    /// crate.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_scalar_backend_calls_the_scalar_code_in_order() {
        let mut rng = Rng::new(0x5EED_1005);
        let (l1, l2, l3) = SIMD_SHAPE;
        let from: Vec<i16> = values(&mut rng, l1, -8192, 8191);
        let columns: Vec<Vec<i16>> = (0..3).map(|_| values(&mut rng, l1, -4096, 4095)).collect();
        let removed = [columns[0].as_slice()];
        let added = [columns[1].as_slice(), columns[2].as_slice()];
        let mut expected = vec![0; l1];
        scalar::update(&mut expected, &from, &removed, &added);
        let mut got = vec![0; l1];
        Backend::Scalar.update(&mut got, &from, &removed, &added);
        assert_eq!(got, expected, "update");

        let columns = columns.iter().map(Vec::as_slice);
        let mut expected = vec![0; l1];
        scalar::refresh(&mut expected, &from, columns.clone());
        let mut got = vec![0; l1];
        Backend::Scalar.refresh(&mut got, &from, columns);
        assert_eq!(got, expected, "refresh");

        let ours: Vec<i16> = values(&mut rng, l1, -64, 191);
        let theirs: Vec<i16> = values(&mut rng, l1, -64, 191);
        let dense = DenseLayers::random(&mut rng, l1, l2, l3);
        let mut expected = Activations::default();
        let raw = scalar::forward(&dense.layers(), &ours, &theirs, &mut expected);
        let mut got = Activations::default();
        let forward = Backend::Scalar.forward(&dense.layers(), &ours, &theirs, &mut got);
        assert_eq!(forward, raw, "forward");
        assert_eq!(got.input[..2 * l1], expected.input[..2 * l1], "forward");
    }

    /// [`SIMD_SHAPE`] gives every kernel a whole vector and a tail: the
    /// accumulator's update and refresh, each half's clip, and each layer's
    /// dot product.
    ///
    /// Sabotage: on x86_64, make `SIMD_SHAPE` (32, 33, 33), (36, 32, 33) or
    /// (36, 33, 31), and this fails.
    #[test]
    fn the_simd_shape_has_a_vector_and_a_tail_in_every_kernel() {
        let (l1, l2, l3) = SIMD_SHAPE;
        for (width, lanes) in [
            (l1, I16_LANES),
            (l1, U8_LANES),
            (2 * l1, U8_LANES),
            (l2, U8_LANES),
            (l3, U8_LANES),
        ] {
            assert!(
                width > lanes && width % lanes != 0,
                "{width} wide on {lanes} lanes"
            );
        }
    }

    /// An update, with zero to [`MAX_CHANGED`] columns either way, matches the
    /// scalar code's at every width, and writes every output; and so does a
    /// refresh of zero to more than twice [`MAX_ACTIVE`] columns, at a width
    /// of whole held blocks of vectors, more vectors and a tail among the
    /// rest. The update is also tried at the accumulator's bound.
    ///
    /// Sabotage: on AVX2, drop the update's or the refresh's scalar tail, have
    /// the update subtract an added column, skip the refresh's copy of the
    /// bias, have it stop after its first batch of columns, or skip the
    /// vectors past its held blocks, and this fails. On NEON, under qemu-aarch64: subtract an added
    /// column, or skip the copy of the bias, and this fails.
    #[test]
    fn an_update_and_a_refresh_match_the_scalar_code() {
        let vector = vector();
        assert_covers(&ACCUMULATOR_WIDTHS, I16_LANES);
        let mut rng = Rng::new(0x5EED_1001);
        for width in ACCUMULATOR_WIDTHS {
            for _ in 0..20 {
                let from: Vec<i16> = values(&mut rng, width, -8192, 8191);
                let columns: Vec<Vec<i16>> = (0..2 * MAX_CHANGED)
                    .map(|_| values(&mut rng, width, -4096, 4095))
                    .collect();
                let columns: Vec<&[i16]> = columns.iter().map(Vec::as_slice).collect();
                for removing in 0..=MAX_CHANGED {
                    for adding in 0..=MAX_CHANGED {
                        let removed = &columns[..removing];
                        let added = &columns[MAX_CHANGED..][..adding];
                        let mut expected = vec![0; width];
                        scalar::update(&mut expected, &from, removed, added);
                        let mut got: Vec<i16> = values(&mut rng, width, -32768, 32767);
                        vector.update(&mut got, &from, removed, added);
                        assert_eq!(got, expected, "{width} wide, -{removing} +{adding}");
                    }
                }

                let bias: Vec<i16> = values(&mut rng, width, -100, 100);
                let columns: Vec<Vec<i16>> = (0..2 * MAX_ACTIVE + 1)
                    .map(|_| values(&mut rng, width, -400, 400))
                    .collect();
                for count in [
                    0,
                    1,
                    rng.below(MAX_ACTIVE + 1),
                    MAX_ACTIVE,
                    2 * MAX_ACTIVE + 1,
                ] {
                    let columns = columns[..count].iter().map(Vec::as_slice);
                    let mut expected = vec![0; width];
                    scalar::refresh(&mut expected, &bias, columns.clone());
                    let mut got: Vec<i16> = values(&mut rng, width, -32768, 32767);
                    vector.refresh(&mut got, &bias, columns);
                    assert_eq!(got, expected, "{width} wide, {count} columns");
                }
            }

            let full = vec![i16::MAX; width];
            let pawn = vec![862; width];
            let mut got = vec![0; width];
            vector.update(&mut got, &full, &[&pawn], &[&pawn]);
            assert_eq!(got, full, "{width} wide, at the bound");
        }
    }

    /// A clip matches the scalar code's over the whole `i16` range, with the
    /// values either side of each end, and of 255, in every lane.
    ///
    /// Sabotage: on AVX2, drop the permute, pack with `packs` for `packus`,
    /// drop `min_epu8`, or drop the scalar tail, and this fails. On NEON,
    /// under qemu-aarch64: narrow the first half with `vmovn_s16` for
    /// `vqmovun_s16`, drop `vminq_u8`, or drop the scalar tail, and this fails.
    #[test]
    fn a_clip_matches_the_scalar_code() {
        let vector = vector();
        const WIDTHS: [usize; 12] = [1, 15, 16, 17, 31, 32, 33, 36, 64, 65, 256, 257];
        assert_covers(&WIDTHS, U8_LANES);
        let edges = [
            i16::MIN,
            -1,
            0,
            1,
            i16::from(ACTIVATION_MAX) - 1,
            i16::from(ACTIVATION_MAX),
            i16::from(ACTIVATION_MAX) + 1,
            254,
            255,
            256,
            i16::MAX,
        ];
        let mut rng = Rng::new(0x5EED_1002);
        for width in WIDTHS {
            let mut inputs: Vec<Vec<i16>> = (0..20)
                .map(|_| values(&mut rng, width, -32768, 32767))
                .collect();
            inputs.extend((0..edges.len()).map(|offset| {
                (0..width)
                    .map(|i| edges[(i + offset) % edges.len()])
                    .collect()
            }));
            for values in inputs {
                let mut expected = vec![0; width];
                scalar::clip(&mut expected, &values);
                let mut got = vec![0xAA; width];
                vector.clip(&mut got, &values);
                assert_eq!(got, expected, "{width} wide, {values:?}");
            }
        }
    }

    /// A dot product matches the scalar code's at every width, including
    /// at the widest input with every input at its ceiling against weights
    /// all at either end of `i8`, where a pair of products is nearest to
    /// saturating.
    ///
    /// Sabotage: on AVX2, swap `maddubs`'s operands, leave the high half out of
    /// the horizontal sum, or drop the scalar tail, and this fails. On NEON,
    /// under qemu-aarch64: drop `vmlal_high_s8`, or drop the scalar tail, and
    /// this fails.
    #[test]
    fn a_dot_product_matches_the_scalar_code() {
        let vector = vector();
        const WIDTHS: [usize; 10] = [1, 15, 16, 17, 31, 32, 33, 72, 512, 4096];
        assert_covers(&WIDTHS, U8_LANES);
        let mut rng = Rng::new(0x5EED_1003);
        for width in WIDTHS {
            for _ in 0..20 {
                let row: Vec<i8> = values(&mut rng, width, -128, 127);
                let input: Vec<u8> = values(&mut rng, width, 0, i32::from(ACTIVATION_MAX));
                assert_eq!(
                    vector.dot(&row, &input),
                    scalar::dot(&row, &input),
                    "{width} wide"
                );
            }
        }
        let input = vec![ACTIVATION_MAX; 4096];
        for weight in [i8::MIN, i8::MAX] {
            let row = vec![weight; 4096];
            let expected = scalar::dot(&row, &input);
            assert_eq!(
                expected,
                4096 * i32::from(ACTIVATION_MAX) * i32::from(weight)
            );
            assert_eq!(vector.dot(&row, &input), expected, "weights at {weight}");
        }
    }

    /// A window of groups summed in `i16` is the widest the weights' magnitudes
    /// let stay in range at a full activation: 16 groups of pairs of 8s or
    /// −8s, since 127 × 16 × 16 ≤ 32 767 < 127 × 16 × 17, every group of
    /// zeros, and one group of `i8::MIN`.
    ///
    /// Sabotage: take the widest window whatever the weights, or sum the
    /// weights without their magnitudes, and this fails.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn a_window_is_the_widest_i16_holds() {
        const GROUPS: usize = 40;
        for (weight, window) in [(8, 16), (-8, 16), (0, GROUPS), (i8::MIN, 1)] {
            let weights = vec![weight; 8 * 4 * GROUPS];
            assert_eq!(
                avx2::blocks(&weights, 8, 4 * GROUPS).window,
                window,
                "{weight}"
            );
        }
    }

    /// A forward pass on rows of `i8::MAX` and of `i8::MIN`, with every input
    /// at its ceiling, matches the scalar code's, where a sum over two of
    /// its groups of inputs would overflow `i16`. Each bias puts its row's
    /// output mid-range, so a wrong sum moves it.
    ///
    /// Sabotage: take the widest window whatever the weights, or have
    /// `blocked` sum one group past each window in `i16`, and this fails.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn a_forward_pass_on_the_widest_weights_matches_the_scalar_code() {
        let vector = vector();
        let mut rng = Rng::new(0x5EED_1006);
        let (l1, l2, l3) = (256, 32, 32);
        let mut dense = DenseLayers::random(&mut rng, l1, l2, l3);
        let width = 2 * l1;
        for (row, (weights, bias)) in dense
            .h1_weights
            .chunks_exact_mut(width)
            .zip(&mut dense.h1_bias)
            .enumerate()
        {
            let weight = if row % 2 == 0 { i8::MAX } else { i8::MIN };
            weights.fill(weight);
            let sum = width as i32 * i32::from(ACTIVATION_MAX) * i32::from(weight);
            *bias = (64 << crate::network::WEIGHT_SHIFT) - sum;
        }
        dense.h1_blocks = Backend::detect().blocks(&dense.h1_weights, l2, width);
        let full = vec![i16::from(ACTIVATION_MAX); l1];
        let mut expected = Activations::default();
        let raw = scalar::forward(&dense.layers(), &full, &full, &mut expected);
        assert!(expected.first[..l2].iter().all(|&v| v == 64));
        let mut got = Activations::default();
        assert_eq!(vector.forward(&dense.layers(), &full, &full, &mut got), raw);
        assert_eq!(got.first[..l2], expected.first[..l2]);
    }

    /// A forward pass matches the scalar code's, output and every activation,
    /// on random layers of each shape, among them one whose second layer is
    /// wider than its first, the widest the loader takes, and one whose first
    /// layer, of at most 32 rows, ends in part of a group of four inputs and
    /// part of a vector of eight rows. Each layer of each shape has an
    /// activation strictly between its clip's ends, so a clip that cut
    /// everything would not pass.
    ///
    /// Sabotage: in `scalar.rs`, read the hidden layers' rows as columns, drop
    /// the output bias, or size the second layer's activations by the first's
    /// width; or on AVX2, drop the clip's permute or the dot product's tail,
    /// read the rows as columns in `layer` or in `blocks`, or have `blocked`
    /// drop its last part of a group, its shift, its `min_epu8` or its
    /// permute, or skip padding a bias short of a whole vector — and this
    /// fails. Make `(40, 3, 36)` `(40, 36, 3)`, or `(37, 30, 31)`
    /// `(36, 30, 31)`, and an assertion on the shapes fails.
    #[test]
    fn a_forward_pass_matches_the_scalar_code() {
        let vector = vector();
        let mut rng = Rng::new(0x5EED_1004);
        let shapes = [
            (256, 32, 32),
            SIMD_SHAPE,
            (1, 1, 1),
            (40, 3, 36),
            (37, 30, 31),
            (MAX_L1, MAX_HIDDEN, MAX_HIDDEN),
        ];
        assert!(
            shapes.iter().any(|&(_, l2, l3)| l3 > l2),
            "no shape's second layer is wider than its first"
        );
        assert!(
            shapes.iter().any(|&(l1, l2, _)| 2 * l1 > 4
                && 2 * l1 % 4 != 0
                && 8 < l2
                && l2 < 32
                && l2 % 8 != 0),
            "no shape's first layer ends in part of a group and part of a vector"
        );
        for (l1, l2, l3) in shapes {
            let mut inside = [false; 3];
            for _ in 0..8 {
                let ours: Vec<i16> = values(&mut rng, l1, -64, 191);
                let theirs: Vec<i16> = values(&mut rng, l1, -64, 191);
                let dense = DenseLayers::random(&mut rng, l1, l2, l3);
                let layers = dense.layers();

                let mut expected = Activations::default();
                let raw = scalar::forward(&layers, &ours, &theirs, &mut expected);
                let activations = [
                    &expected.input[..2 * l1],
                    &expected.first[..l2],
                    &expected.second[..l3],
                ];
                for (inside, layer) in inside.iter_mut().zip(activations) {
                    *inside |= layer.iter().any(|&v| 0 < v && v < ACTIVATION_MAX);
                }

                let mut got = Activations::default();
                got.input.fill(0xAA);
                got.first.fill(0xAA);
                got.second.fill(0xAA);
                assert_eq!(
                    vector.forward(&layers, &ours, &theirs, &mut got),
                    raw,
                    "{l1}"
                );
                assert_eq!(got.input[..2 * l1], expected.input[..2 * l1], "{l1}");
                assert_eq!(got.first[..l2], expected.first[..l2], "{l1}");
                assert_eq!(got.second[..l3], expected.second[..l3], "{l1}");
            }
            assert_eq!(
                inside, [true; 3],
                "{l1}: a layer with every activation clipped"
            );
        }
    }
}
