//! Reference and regression vectors for the FastCDC 2020 implementation.
//!
//! Oracle assumptions and primary sources:
//! - Xia et al., IEEE TPDS 31(9), 2020, DOI 10.1109/TPDS.2020.2984632
//!   (https://doi.org/10.1109/TPDS.2020.2984632):
//!   section 3.6, Algorithm 2 on journal page 2024 defines the byte-at-a-time
//!   scan and the three 8 KiB masks; section 3.7, Algorithm 4 on pages 2024-2025
//!   defines the two-byte scan and says it produces exactly the same chunks;
//!   section 3.5 on pages 2022-2023 defines normalization; sections 4.4-4.6 on
//!   pages 2027-2029 evaluate NC-2 and recommend the balanced FC'-v2 variant.
//! - "C reference" means output compatibility with the later C repository linked
//!   as the FastCDC source from Wen Xia's author homepage, pinned at commit
//!   7d661508aeef2d9be3c7fc6e4b94325ef90205c5. In particular, see
//!   `fastcdc.h` (`GEARv2` and masks):
//!   https://github.com/wxiacode/FastCDC-c/blob/7d661508aeef2d9be3c7fc6e4b94325ef90205c5/fastcdc.h#L14-L128
//!   and `fastcdc.c` (`fastCDC_init`, `normalized_chunking_64`, and
//!   `normalized_chunking_2byes_64`):
//!   https://github.com/wxiacode/FastCDC-c/blob/7d661508aeef2d9be3c7fc6e4b94325ef90205c5/fastcdc.c#L98-L213
//!   The paper's conclusion links an older Destor implementation with different
//!   constants and no two-byte function; these tests deliberately do not mix
//!   that legacy profile into the selected interoperability oracle:
//!   https://github.com/Borelset/destor/blob/b1a3fc440f8fca07303bc51bf7460ab45ac3c1a6/src/chunking/fascdc_chunking.c#L37-L105
//! - The paper specifies a random 256-entry u64 Gear mapping but does not publish
//!   its entries. Therefore the Gear-table tests below assert C compatibility,
//!   not that the Rust table is mathematically invalid FastCDC.
//! - Algorithm 2's 2/8/64 KiB example, the paper's evaluated configurations,
//!   and the pinned C routine's 6/8/32 KiB configuration are not one universal
//!   "default". Every profile test below names the oracle it chooses.
//! - Failures are separated into paper/C output-compatibility checks and Rust
//!   generalized-API checks. The latter cover odd sizes, iterator metadata, and
//!   async parity outside the published C configuration.
//!
//! Several tests intentionally fail. They make each confirmed divergence from
//! the selected paper/C assumptions before any compatibility-breaking fix lands.
//! Tests are ordered by review priority, from externally observable compatibility
//! failures to policy choices, generalized scan edges, and ancillary Rust APIs.

use fastcdc::v2020::{FastCDC, MASKS, Normalization, cut_gear, get_gear_with_seed};

// `fastCDC_init()` followed by either pinned C normalized routine effectively
// uses 6/8/32 KiB and NC-2. This differs from Algorithms 2 and 4's illustrative
// 2/8/64 KiB profile, but is the exact profile assumed by the C vector tests.
const C_MIN_SIZE: usize = 6 * 1024;
const C_AVG_SIZE: usize = 8 * 1024;
const C_MAX_SIZE: usize = 32 * 1024;

// Paper Algorithm 2 terminology: MaskS is the strict pre-target 15-bit mask,
// MaskA is the ordinary 13-bit mask, and MaskL is the relaxed post-target
// 11-bit mask. Equal popcounts alone are insufficient: bit positions determine
// exact compatible cut points.
const C_MASK_SMALL: u64 = 0x0000_d9f0_0353_0000; // MaskS, 15 one-bits
const C_MASK_AVERAGE: u64 = 0x0000_d930_0353_0000; // MaskA, 13 one-bits
const C_MASK_LARGE: u64 = 0x0000_d900_0353_0000; // MaskL, 11 one-bits

// `GEARv2` from pinned `fastcdc.h`. Its SHA-256 when encoded as 256 consecutive
// big-endian u64 values is
// 91894b7a3ce87fd7cb159a0d7f6c8af3e1eda60f88cb7ab5bbfc9a4dc35b7403.
#[rustfmt::skip]
const C_GEAR: [u64; 256] = [
    0xdc377e207d3c5d43, 0x626790b237a4ab52, 0xfad9bf3a472cfe4d, 0xa2a6bc5395bbce52,
    0xce0a8e4ef2f3ee3f, 0xb4b5b36cf31b4d66, 0x468f4da9d12660f7, 0x9005e918384c13d0,
    0x29ba77f861e74697, 0x8237cf1734b2c668, 0xee06f9f1df6ced7b, 0x142936b9399add6a,
    0xcb3c0a27878d6de5, 0x49b827acbe6d77ac, 0x65903aad1d6c1e9f, 0x7a7c66f221cf20ca,
    0x09a0f5565415a795, 0xbe5a882391e5527e, 0x14d2a06077f8339d, 0xcad2bce34bf19652,
    0x5541cc588464c621, 0xc44d981a4aa21e70, 0xb5f4dbb200e75029, 0xa0fc23f2eef70334,
    0xfe36dbfaed334ef3, 0x0dd1b785765b2bb6, 0xcc3461a160502f47, 0x64b1c122c7083b1a,
    0x388e6a418b6fd359, 0x65809585f16ab490, 0x3eb1ec4b9577e4c7, 0xd80e411261617dd8,
    0x7da08fd8df71e169, 0xa20af93edb933a86, 0x59fb1b86e1ff5415, 0x5b596e7a23e7af9a,
    0x50a905ffc0a402c3, 0x3a8cefabefd9dbbe, 0xc9762597ccab4a09, 0xd8de3774872f3efe,
    0xc9f1075d9ebc3c51, 0x3b55ac8bfcf8f51e, 0xe4e88fb0fa555bd1, 0xfa725ab5e019900a,
    0x4be7597f3fcb499d, 0xe108b91410eb4788, 0xb9f7fc4896cbf4c3, 0x8cdaddac2fc852ee,
    0x5c1d3439307f3d03, 0x60e5ae5e93c82d50, 0x340d48d6be8c5b09, 0x9a02c3be5b6c05e8,
    0x56014afc31084d83, 0x85b888f604ea56f2, 0x5cb1a8a10079cb23, 0xc52b57c63ff9a0ca,
    0x0f35659fc64e0143, 0xbdf325035c594f38, 0xd1f8101a35320afd, 0xe899458626d703f8,
    0xbf97f530ac049837, 0x0895021a6620ae70, 0x948596cd24280401, 0x471f6accca7627f4,
    0x4a129ff1164598bd, 0x71405c568bef229e, 0x4fda2755c3737887, 0x909a3cc70ee44b32,
    0xd1a8a3c3dc9fd44d, 0x5ebb36a043ede1ca, 0xf6a89a10d5e68b53, 0xd9bf7a1aaa5016b2,
    0x71030478353d66cb, 0x6806d8ba045b5ae0, 0xa7672b4808466f67, 0xf93e0da0d5011f0a,
    0xa8aeeeec63465029, 0xe958e539a532a76e, 0xfd8bf78ab9628da1, 0xca1eb1fe8a769e6a,
    0x2a96875d6c8f9257, 0x501c523d559d7d12, 0x9b7e72aa3d7f1a65, 0x025554c1d398077a,
    0xcdd8af6cd9c471e1, 0x0039bea30bd9a49e, 0x233b737e0eeee721, 0xd6d57c6896b14ed4,
    0x8dabe80e8c70e265, 0x1b859ed8c291ddbc, 0x6b3385f41e0a598b, 0xcf05250d14390e94,
    0xc58d5e7d9c8b9f73, 0x49a5c7a9ba27febc, 0x4841a129f0804005, 0x0e7ffa313ce3144a,
    0x13d8768f158b32cb, 0x5d4a2c0fe9cd7afe, 0xe5d0ae6ab568df33, 0xd5e94a4243d9b506,
    0xc6dc1d3da6a23d23, 0xf3b4295d0dd364f2, 0x57750173991256b5, 0x119097313522fa6a,
    0xbeecd02c90273c43, 0xef69efdc30e9077e, 0xcf28f3bbba364c83, 0xc8b80c742bfdd966,
    0x83f12924c9400e15, 0xa35b3222d11d583e, 0x9c9a9d426cde5fdd, 0xf298ed021e76023a,
    0xb9e8b29602ced7f3, 0x853af80c4f919742, 0x505b7d96bf01b253, 0xa318b2bff19ed50c,
    0x5308029ce76f358f, 0x09a398f26b33f24a, 0x74595977a450ca7b, 0x4e8468ce85680390,
    0x2436fba706b7bf67, 0xfc0923f5563e8424, 0x5fcbfacf4f88506b, 0xbe722684e90680f2,
    0x1119ab5f71bd737d, 0xc739c71894e34ba8, 0xcd822b0cb4e2e159, 0x67b583610a0410e0,
    0xae18b6eb024bdfdb, 0x865951f3e76f5834, 0x18eebfb065ebcb59, 0xd35f0999dd5e5b00,
    0x241ad24ae452fe07, 0x942b4c3c79dd1dbe, 0x99b14f06198c22a7, 0xe2987fcf99376312,
    0x844daa9a945c9067, 0xfa234ecf470184dc, 0x6d97ccd39c1eb593, 0x8bf12e40249118d0,
    0x923f72bcdb934d2f, 0x69bd5c907fc76c8e, 0xe5827868949fc4f3, 0x4f5d13c3d6e20e0a,
    0x0b3646a9d0111233, 0xf0af68353b17c0c8, 0xc920f56447f90673, 0x8960c8168641fe16,
    0x0fee91d454a19219, 0xb25b446e135cf6b2, 0x761b04f2362314f9, 0xa151afe2fb1ff5be,
    0x2e973d6af5de4037, 0x485c4501258ab54c, 0xf21bd1e05d869951, 0xd79097aaa1050314,
    0x2b5e8c12e04ff4f9, 0x4e43a881e78d9764, 0x16d02eca685abdab, 0x7913757d06ccfaec,
    0x513242305e9af1ef, 0xc847965583801b62, 0x8862452b0de8c5e5, 0xce5ae051740dea5a,
    0x1a028ca4bb2875a3, 0x5680bba4aad7ffa6, 0x324d2adfb43a331b, 0xe456b7b1c0301b68,
    0x7801a00c795d859d, 0x041bdd48db6ae14a, 0x5fa8107e14c841fb, 0xd0e4bdea28bef85c,
    0x77bdb5eb30614b89, 0xdefa9fd302bbd858, 0x08a54bfa54688dad, 0x682ec11a915f0980,
    0xc4af0b1c0ffec719, 0xf76fd41604e89104, 0xeb01bf3d9ced6817, 0xa87180c091474c6e,
    0x351bdb3557277969, 0xee81b4ce09b723aa, 0x03bd353a36b05adb, 0x7bcb44892055af78,
    0xadfb4e960a0ca951, 0x2273bad9b4ac3d74, 0xebb4454444aaa94b, 0xe686846acad641a8,
    0x6a6c096404d1c7a3, 0x3d857f91fc5f6232, 0x5c63557a89fa3a27, 0x3ee7bc50de6d3e04,
    0x2490253782ef8a57, 0x0ad4d59ff8fa5f4c, 0x1c01a62b4c726533, 0x9ef66ba35cb5ab2e,
    0x4c47d62317d71cdf, 0x2a40c557d5a3f2a0, 0xf758338d53442abd, 0x1eaefcd073bcdd10,
    0xb9833e0eb50e8fd7, 0x8c966374151a67b6, 0x3edf7efe33cdfd7b, 0x5a2c4a1a310be558,
    0x69e43fcb628fbeb7, 0x99bd77ef54c90d36, 0xbab1c4f59f066e65, 0x797fd05581e14764,
    0x75de5603975e3ea9, 0x11ef41165111c73c, 0xb7ddf0821a4031f5, 0x3eec9e62cf45d24c,
    0xcda86289d51cd2c7, 0x127483edee743fae, 0x4c62baba754703cf, 0xcd8d463bb2e9583a,
    0xaa38a80cc6c609f3, 0x5f97356ca50a5986, 0x0220a1b6bc88caeb, 0x20420bdd061f48c4,
    0xb0e0c20838c35c57, 0xeddd78004259c3d2, 0xb7b854be9806aa3b, 0xa2256b1fc3bd00fe,
    0x3ea3e4597d23917d, 0xd952cb1a7656852e, 0x89e052b4e095f921, 0x4be913d1c4f79a82,
    0x9d36a507aa427257, 0x069b7818b57dbbf8, 0x21102213d2cae2cd, 0x27ec5888afbdb47e,
    0x4f16a4e8c63e27f9, 0x250a3857af744546, 0x3e97bbeec0fcabdd, 0x4b6c65f8ca7fd632,
    0xa91fce0f23e1be61, 0x5050c5a688052206, 0x9e2e3f1a6b85328f, 0xe09ec18b956f5fea,
    0x4000f41b1b5b25e7, 0x3fbea3faba569084, 0xe471347f40647f65, 0xda7abaa5f3caf2c8,
    0x189201a4940001f9, 0x29e183e37d7da328, 0xd2ae28418f093e67, 0x8e5cb797039be80e,
    0x41604277260a071d, 0x11edac1b01696b0e, 0x6e27fc4394cebee3, 0xeeffd1b2b382a2c0,
    0x02443385d4c4e195, 0x2ee724f1ad94f68e, 0x0a4491e380c5cf7b, 0xeb48a728aaf18d2e,
];

// Expected output generated by compiling the pinned C source, calling
// `fastCDC_init()`, then repeatedly calling both `normalized_chunking_64` and
// `normalized_chunking_2byes_64` over the 65_536-byte xorshift corpus below at
// 6/8/32 KiB NC-2. Both routines actually produce this sequence, so it also
// checks the paper's equivalence claim for an even-sized reference profile.
const C_VECTOR_LENGTHS: [usize; 8] = [11_102, 6_817, 9_098, 7_581, 9_421, 12_251, 8_950, 316];

fn shifted(table: &[u64; 256]) -> [u64; 256] {
    std::array::from_fn(|index| table[index] << 1)
}

// Deterministic vector input: x ^= x<<13; x ^= x>>7; x ^= x<<17; emit x>>56.
// With size=65_536 and seed=0x0123456789abcdef, the expected SHA-256 is
// 9528f089cad97083a2880a097a018801c207e2d19d5443cfea8ff9ca24ae893b.
fn xorshift64_bytes(size: usize, seed: u64) -> Vec<u8> {
    let mut data = Vec::with_capacity(size);
    let mut value = seed;
    while data.len() < size {
        value ^= value << 13;
        value ^= value >> 7;
        value ^= value << 17;
        data.push((value >> 56) as u8);
    }
    data
}

#[allow(clippy::too_many_arguments)]
// A direct transcription of paper Algorithm 2 and pinned C
// `normalized_chunking_64`. It is the semantic oracle for Algorithm 4: start at
// `MinSize`, use `MaskS` while `i < NormalSize`, scan every candidate while
// `i < n`, and force `n` only after no candidate matched. It preserves their
// convention of returning the tested byte index as the chunk length. Unlike the
// paper/C profiles, this accepts odd sizes so it can validate the generalized
// Rust API, which accepts any in-range `usize`.
fn scalar_cut(
    source: &[u8],
    min_size: usize,
    avg_size: usize,
    max_size: usize,
    mask_small: u64,
    mask_large: u64,
    gear: &[u64; 256],
) -> (u64, usize) {
    let end = source.len().min(max_size);
    if end <= min_size {
        return (0, end);
    }

    let center = avg_size.min(end);
    let mut hash = 0u64;
    for (index, mask) in (min_size..end).map(|index| {
        let mask = if index < center {
            mask_small
        } else {
            mask_large
        };
        (index, mask)
    }) {
        hash = (hash << 1).wrapping_add(gear[source[index] as usize]);
        if hash & mask == 0 {
            return (hash, index);
        }
    }
    (hash, end)
}

fn rust_lengths_with_c_constants(data: &[u8]) -> Vec<usize> {
    // Exercise production `v2020::cut_gear` (paper Algorithm 4), injecting only
    // the selected C constants. A passing result isolates the scan math from the
    // built-in profile failures tested below.
    let gear_ls = shifted(&C_GEAR);
    let mut lengths = Vec::new();
    let mut offset = 0;
    while offset < data.len() {
        let (_, length) = cut_gear(
            &data[offset..],
            C_MIN_SIZE,
            C_AVG_SIZE,
            C_MAX_SIZE,
            C_MASK_SMALL,
            C_MASK_LARGE,
            C_MASK_SMALL << 1,
            C_MASK_LARGE << 1,
            &C_GEAR,
            &gear_ls,
        );
        assert!(length > 0, "reference scan must make progress");
        lengths.push(length);
        offset += length;
    }
    lengths
}

fn lengths(chunker: FastCDC<'_>) -> Vec<usize> {
    chunker.map(|chunk| chunk.length).collect()
}

// Highest impact: observable interoperability and its root causes.

#[test]
fn nc2_profile_matches_the_pinned_c_vector_end_to_end() {
    // C compatibility assumption: with the pinned routine's 6/8/32 KiB sizes
    // and NC-2, `FastCDC::with_level` should emit the compiled-C vector. The
    // current Rust built-ins instead select different Gear and two mask values.
    // Expected: [11102, 6817, 9098, 7581, 9421, 12251, 8950, 316].
    // Current actual: [15218, 11503, 9272, 10938, 9302, 9303].
    let data = xorshift64_bytes(65_536, 0x0123_4567_89ab_cdef);
    let chunker = FastCDC::with_level(
        &data,
        C_MIN_SIZE,
        C_AVG_SIZE,
        C_MAX_SIZE,
        Normalization::Level2,
    );
    let actual = lengths(chunker);
    assert_eq!(
        actual, C_VECTOR_LENGTHS,
        "expected pinned FastCDC-c NC-2 lengths {C_VECTOR_LENGTHS:?}; actual Rust built-in Level2 lengths were {actual:?}"
    );
}

#[test]
fn explicit_c_constants_reproduce_the_pinned_c_vector() {
    // Passing control: expected and current output are both C_VECTOR_LENGTHS.
    let data = xorshift64_bytes(65_536, 0x0123_4567_89ab_cdef);
    let actual = rust_lengths_with_c_constants(&data);
    assert_eq!(
        actual, C_VECTOR_LENGTHS,
        "expected injected fastcdc.h tables/masks to reproduce the compiled-C vector {C_VECTOR_LENGTHS:?}; actual Rust cut_gear output was {actual:?}"
    );
}

#[test]
fn built_in_gear_table_matches_the_c_reference() {
    // Compatibility assumption: seed 0 should select pinned `fastcdc.h::GEARv2`.
    // Paper Algorithm 2 permits any fixed random table, so this failure means
    // different C-compatible cut points, not an invalid Gear recurrence.
    let (gear, _) = get_gear_with_seed(0);
    for (index, (&actual, &expected)) in gear.iter().zip(C_GEAR.iter()).enumerate() {
        assert_eq!(
            actual, expected,
            "expected built-in GEAR[{index}] to equal pinned FastCDC-c GEARv2 {expected:#018x}; actual value was {actual:#018x}"
        );
    }
}

#[test]
fn small_mask_matches_the_paper_and_c_reference() {
    // Paper Algorithm 2 and pinned `fastcdc.h` call this stricter 15-bit MaskS.
    let actual = MASKS[15];
    assert_eq!(
        actual, C_MASK_SMALL,
        "expected paper/C MaskS at MASKS[15] = {C_MASK_SMALL:#018x}; actual built-in value was {actual:#018x}"
    );
}

#[test]
fn average_mask_matches_the_paper_and_c_reference() {
    // Paper Algorithm 2 and pinned `fastcdc.h` call this 13-one-bit value MaskA.
    let actual = MASKS[13];
    assert_eq!(
        actual, C_MASK_AVERAGE,
        "expected paper/C MaskA at MASKS[13] = {C_MASK_AVERAGE:#018x}; actual built-in value was {actual:#018x}"
    );
}

#[test]
fn large_mask_matches_the_paper_and_c_reference() {
    // Paper Algorithm 2 and pinned `fastcdc.h` call this looser 11-bit MaskL.
    // This passing control shows the divergence is limited to MaskA and MaskS.
    let actual = MASKS[11];
    assert_eq!(
        actual, C_MASK_LARGE,
        "expected paper/C MaskL at MASKS[11] = {C_MASK_LARGE:#018x}; actual built-in value was {actual:#018x}"
    );
}

#[test]
fn built_in_shifted_gear_table_matches_the_c_reference() {
    // Paper Algorithm 4 and pinned `fastCDC_init()` define Gear_ls[x] as the
    // selected base Gear[x] << 1. C compatibility therefore requires shifting
    // C_GEAR, not merely keeping the Rust base/shifted tables self-consistent.
    // This failure derives from the base-table mismatch; the shift itself works.
    let (_, gear_ls) = get_gear_with_seed(0);
    let expected = shifted(&C_GEAR);
    for (index, (&actual, &expected)) in gear_ls.iter().zip(expected.iter()).enumerate() {
        assert_eq!(
            actual, expected,
            "expected built-in GEAR_LS[{index}] to equal pinned FastCDC-c (GEARv2[{index}] << 1) = {expected:#018x}; actual value was {actual:#018x}"
        );
    }
}

#[test]
fn built_in_shifted_gear_table_is_internally_consistent() {
    // Independent of which base table is chosen, paper Algorithm 4 requires
    // Gear_ls[x] = Gear[x] << 1. Expected and actual should agree for all 256
    // built-in entries; this passing control isolates the C table mismatch.
    let (gear, gear_ls) = get_gear_with_seed(0);
    for (index, (&value, &shifted_value)) in gear.iter().zip(gear_ls.iter()).enumerate() {
        assert_eq!(
            shifted_value,
            value << 1,
            "expected Algorithm 4 relation GEAR_LS[{index}] = GEAR[{index}] << 1 = {:#018x}; actual shifted value was {shifted_value:#018x}",
            value << 1
        );
    }
}

// Important but policy-dependent: the selected convenience-constructor profile.

#[test]
fn convenience_constructor_matches_selected_nc2_policy() {
    // Policy assumption for this compatibility target: the convenience
    // constructor should select NC-2, as used by paper Algorithm 2, evaluated in
    // paper sections 4.4-4.5, and implemented by the pinned normalized C calls.
    // The paper defines no Rust API default; `FastCDC::new` currently chooses
    // Level1 in src/v2020/mod.rs while `with_level(..., Level2)` is the expected
    // policy result here. The C executable itself defaults to ORIGIN_CDC; only
    // its explicitly selected normalized routines provide the NC-2 oracle.
    // Current actual Level1: [15218, 11503, 11956, 8254, 9302, 9303].
    // Expected Level2:       [15218, 11503, 9272, 10938, 9302, 9303].
    let data = xorshift64_bytes(65_536, 0x0123_4567_89ab_cdef);
    let default = lengths(FastCDC::new(&data, C_MIN_SIZE, C_AVG_SIZE, C_MAX_SIZE));
    let nc2 = lengths(FastCDC::with_level(
        &data,
        C_MIN_SIZE,
        C_AVG_SIZE,
        C_MAX_SIZE,
        Normalization::Level2,
    ));
    assert_eq!(
        default, nc2,
        "expected FastCDC::new to match the selected NC-2 compatibility policy {nc2:?}; actual default Level1 lengths were {default:?}"
    );
}

// Algorithmic cut-point correctness, starting with an exact C counterexample.

#[test]
fn odd_eof_tail_scans_its_last_candidate() {
    // Exact pinned-C counterexample to section 3.7's claim (journal p. 2025)
    // that rolling one and two bytes produces exactly the same chunks:
    // `normalized_chunking_64` returns 8192, while
    // `normalized_chunking_2byes_64` returns the odd EOF length 8193. Those
    // results were independently confirmed by compiling both pinned C routines;
    // this test reproduces them with `scalar_cut` and production `cut_gear`.
    let mut source = Vec::with_capacity(8_193);
    let mut state = 5u64;
    for _ in 0..8_192 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        source.push((state >> 56) as u8);
    }
    source.push(219);
    let gear_ls = shifted(&C_GEAR);
    let expected = scalar_cut(
        &source,
        C_MIN_SIZE,
        C_AVG_SIZE,
        C_MAX_SIZE,
        C_MASK_SMALL,
        C_MASK_LARGE,
        &C_GEAR,
    )
    .1;
    assert_eq!(
        expected, 8_192,
        "reference-vector assumption failed: Algorithm 2/pinned C one-byte scan should cut at 8192; got {}",
        expected
    );
    let actual = cut_gear(
        &source,
        C_MIN_SIZE,
        C_AVG_SIZE,
        C_MAX_SIZE,
        C_MASK_SMALL,
        C_MASK_LARGE,
        C_MASK_SMALL << 1,
        C_MASK_LARGE << 1,
        &C_GEAR,
        &gear_ls,
    )
    .1;
    assert_eq!(
        actual, expected,
        "expected Algorithm 4 to honor its exact-cut-point claim and return {expected}; actual two-byte scan skipped byte 8192 and returned {actual}"
    );
}

// Generalized Rust API assumption for the next tests: the paper and C profiles
// use even KiB parameters, but the public constructors/cut_gear accept odd
// in-range `usize` values without documenting rounding. Expected behavior follows
// Algorithm 2's scalar candidate range; current behavior comes from the `/ 2`
// loop bounds in `src/v2020/mod.rs::cut_gear_arr`.

#[test]
fn odd_minimum_is_not_rounded_down_by_the_two_byte_scan() {
    // Algorithm 2 starts at i=MinSize. With an all-zero Gear table, the first
    // tested candidate always matches: expected cut 65. The pair loop initializes
    // index=65/2 and currently tests byte 64, yielding an undersized cut of 64.
    let source = [0u8; 1_024];
    let gear = [0u64; 256];
    let gear_ls = shifted(&gear);
    let expected = scalar_cut(&source, 65, 256, 1_024, 1, 1, &gear).1;
    assert_eq!(
        expected, 65,
        "test-vector assumption failed: scalar Algorithm 2 should first test and cut at odd MinSize 65; got {}",
        expected
    );
    let actual = cut_gear(&source, 65, 256, 1_024, 1, 1, 2, 2, &gear, &gear_ls).1;
    assert_eq!(
        actual, expected,
        "expected Algorithm 2 cut point {expected} without rounding MinSize down; actual two-byte cut point was {actual}"
    );
}

#[test]
fn odd_maximum_scans_the_last_candidate_before_forcing_a_cut() {
    // Algorithm 2 clamps n to MaxSize and scans while i < n. At odd n=1025,
    // byte 1024 is a valid final candidate and is constructed to match: expected
    // cut 1024. `remaining / 2` currently skips it and forces cut 1025.
    let mut source = [1u8; 1_100];
    source[1_024] = 0;
    let mut gear = [0u64; 256];
    gear[1] = 1;
    let gear_ls = shifted(&gear);
    let expected = scalar_cut(&source, 64, 256, 1_025, 1, 1, &gear).1;
    assert_eq!(
        expected, 1_024,
        "test-vector assumption failed: scalar Algorithm 2 should match final candidate 1024; got {}",
        expected
    );
    let actual = cut_gear(&source, 64, 256, 1_025, 1, 1, 2, 2, &gear, &gear_ls).1;
    assert_eq!(
        actual, expected,
        "expected Algorithm 2 cut point {expected} after scanning candidate 1024; actual two-byte forced cut point was {actual}"
    );
}

#[test]
fn odd_average_keeps_the_last_pre_average_candidate_on_the_small_mask() {
    // Algorithm 2 uses MaskS while i < NormalSize. For NormalSize=257,
    // candidate 256 must still use MaskS: expected cut 257. `center / 2`
    // currently moves byte 256 to MaskL and cuts at 256.
    let mut source = [0u8; 1_024];
    source[64..=256].fill(1);
    let mut gear = [0u64; 256];
    gear[1] = 2;
    let gear_ls = shifted(&gear);
    let expected = scalar_cut(&source, 64, 257, 1_024, 2, 1, &gear).1;
    assert_eq!(
        expected, 257,
        "test-vector assumption failed: scalar Algorithm 2 should cut at 257; got {}",
        expected
    );
    let actual = cut_gear(&source, 64, 257, 1_024, 2, 1, 4, 2, &gear, &gear_ls).1;
    assert_eq!(
        actual, expected,
        "expected Algorithm 2 cut point {expected} with byte 256 under MaskS; actual two-byte cut point was {actual}"
    );
}

// Lower impact: Rust-specific returned-hash behavior at an odd forced tail.

#[test]
fn odd_forced_tail_hash_includes_the_last_candidate() {
    // Returning the hash is a Rust extension, not a C compatibility rule. This
    // assertion follows paper Algorithm 4's internal two-byte recurrence: after
    // the first pair yields hash 3, processing the final even candidate must
    // produce (3 << 2) + Gear_ls[1] = 14 before forcing length 67. The pair loop
    // currently skips that byte and returns stale (hash,length)=(3,67).
    let source = [1u8; 67];
    let mut gear = [0u64; 256];
    gear[1] = 1;
    let gear_ls = shifted(&gear);
    let mask = u64::MAX;
    let hash_after_first_pair = gear_ls[1].wrapping_add(gear[1]);
    let expected = (
        (hash_after_first_pair << 2).wrapping_add(gear_ls[1]),
        source.len(),
    );
    assert_eq!(
        expected,
        (14, 67),
        "test-vector assumption failed: Algorithm 4 full-tail hash/length should be (14, 67); got {expected:?}"
    );
    let actual = cut_gear(
        &source,
        64,
        256,
        1_024,
        mask,
        mask,
        mask << 1,
        mask << 1,
        &gear,
        &gear_ls,
    );
    assert_eq!(
        actual, expected,
        "expected Algorithm 4 forced odd-tail hash/length {expected:?}, including byte 66; actual two-byte result was {actual:?}"
    );
}

// Lowest impact: ancillary iterator metadata; chunk boundaries are unaffected.

#[test]
fn size_hint_upper_bound_counts_a_nonempty_subminimum_tail() {
    // Ancillary Rust API regression, not a FastCDC paper/C rule. `FastCDC::next`
    // emits one final chunk when 0 < remaining < min_size, so Rust Iterator's
    // `size_hint` contract permits a lower bound of zero, but any finite upper
    // bound must be >= 1. `src/v2020/mod.rs::size_hint` currently floors
    // remaining/min_size and returns the invalid upper bound `Some(0)`.
    let source = [0u8; 63];
    let chunker = FastCDC::new(&source, 64, 256, 1_024);
    let actual = chunker.size_hint();
    assert!(
        actual.1.is_none_or(|upper| upper >= 1),
        "expected an unbounded upper hint or Some(n >= 1) for the one remaining final chunk; actual size_hint was {actual:?}"
    );
}
