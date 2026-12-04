// Shared external function implementations used by both user-mode and system-mode emulators.
// Mode-specific functions (memory access, TLB, CPUID, MSR, I/O ports, etc.)
// are in the per-mode x86-externals.cpp.

#include "sail_x86_model.h"
#include "x86-cpuid.h"
#include "x86-helpers.h"
#include <cstring>
#include <cmath>
#include <cfenv>
#include <immintrin.h>
#include <wmmintrin.h>
#include <x86intrin.h>
#include <cstdlib>
#include <climits>
#include <initializer_list>

// Debug trace to stderr (unbuffered, visible even when stdout is piped)
int trace_stderr(const char *s) {
  fprintf(stderr, "%s\n", s);
  return 0; // unit
}

namespace x86 {
struct DeterministicRandState {
  bool enabled;
  uint64_t state;
};

static DeterministicRandState &deterministic_rand_state() {
  static DeterministicRandState s = []{
    const char *env = getenv("SAIL_X86_DETERMINISTIC_RDRAND");
    if (!env || !*env) return DeterministicRandState{false, 0};
    char *end = nullptr;
    unsigned long long seed = strtoull(env, &end, 0);
    if (!end || *end != '\0') {
      fprintf(stderr,
              "sail-x86: ignoring invalid SAIL_X86_DETERMINISTIC_RDRAND=%s, "
              "using seed 0\n",
              env);
      seed = 0;
    }
    return DeterministicRandState{true, (uint64_t)seed};
  }();
  return s;
}

static inline bool deterministic_rand_enabled() {
  return deterministic_rand_state().enabled;
}

static inline uint64_t deterministic_rand64() {
  uint64_t &state = deterministic_rand_state().state;
  uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

// Set the host FPU rounding mode based on 2-bit RC field.
static void set_rounding(int rc) {
  switch (rc) {
  case 0: fesetround(FE_TONEAREST); break;
  case 1: fesetround(FE_DOWNWARD); break;
  case 2: fesetround(FE_UPWARD); break;
  case 3: fesetround(FE_TOWARDZERO); break;
  }
}

// Sync host FPU rounding from MXCSR (bits 14:13).
#define SYNC_MXCSR_RC() set_rounding((mxcsr_state.mxcsr >> 13) & 3)

// ROUNDSS/SD/PS/PD and VRNDSCALE imm8 (SDM Vol. 2): imm8[7:4] is the scale m
// (VRNDSCALE only; ROUND* passes 0), imm8[3] suppresses the precision
// exception (no effect on the result), imm8[2] selects MXCSR.RC (1) or
// imm8[1:0] (0) as the rounding direction.  The result is
// round(2^m * x) / 2^m.  A source of magnitude >= 2^(p-1-m) (p = precision
// in bits) is already a multiple of 2^-m and is returned as is (SNaN quieted).
template <typename F>
static F round_scaled(F x, u64 imm, u32 mxcsr, int precision) {
  int m = (int)((imm >> 4) & 0xF);
  if (!(std::fabs(x) < std::ldexp(F(1), precision - 1 - m))) return x + F(0);
  int saved = fegetround();
  set_rounding((imm & 0x04) ? (int)((mxcsr >> 13) & 3) : (int)(imm & 3));
  F r = std::nearbyint(std::ldexp(x, m));
  fesetround(saved);
  return std::ldexp(r, -m);
}

// DAZ: Denormals-Are-Zeros (MXCSR bit 6) — flush denormal inputs to ±0
static inline float f32_daz(float f, u32 mxcsr) {
  if (!(mxcsr & 0x0040))
    return f;
  u32 bits;
  memcpy(&bits, &f, 4);
  if ((bits & 0x7F800000) == 0 && (bits & 0x007FFFFF) != 0) {
    bits &= 0x80000000;  // preserve sign, zero out mantissa
    memcpy(&f, &bits, 4);
  }
  return f;
}

static inline double f64_daz(double f, u32 mxcsr) {
  if (!(mxcsr & 0x0040))
    return f;
  u64 bits;
  memcpy(&bits, &f, 8);
  if ((bits & 0x7FF0000000000000ULL) == 0 && (bits & 0x000FFFFFFFFFFFFFULL) != 0) {
    bits &= 0x8000000000000000ULL;
    memcpy(&f, &bits, 8);
  }
  return f;
}

// FTZ: Flush-To-Zero (MXCSR bit 15) — flush denormal results to ±0
static inline float f32_ftz(float f, u32 mxcsr) {
  if (!(mxcsr & 0x8000))
    return f;
  u32 bits;
  memcpy(&bits, &f, 4);
  if ((bits & 0x7F800000) == 0 && (bits & 0x007FFFFF) != 0) {
    bits &= 0x80000000;
    memcpy(&f, &bits, 4);
  }
  return f;
}

static inline double f64_ftz(double f, u32 mxcsr) {
  if (!(mxcsr & 0x8000))
    return f;
  u64 bits;
  memcpy(&bits, &f, 8);
  if ((bits & 0x7FF0000000000000ULL) == 0 && (bits & 0x000FFFFFFFFFFFFFULL) != 0) {
    bits &= 0x8000000000000000ULL;
    memcpy(&f, &bits, 8);
  }
  return f;
}

// DAZ for raw u64 bit patterns
static inline u64 f32_daz_bits(u64 a, u32 mxcsr) {
  if (!(mxcsr & 0x0040))
    return a;
  u32 bits = (u32)a;
  if ((bits & 0x7F800000) == 0 && (bits & 0x007FFFFF) != 0)
    return bits & 0x80000000;
  return a;
}

static inline u64 f64_daz_bits(u64 a, u32 mxcsr) {
  if (!(mxcsr & 0x0040))
    return a;
  if ((a & 0x7FF0000000000000ULL) == 0 && (a & 0x000FFFFFFFFFFFFFULL) != 0)
    return a & 0x8000000000000000ULL;
  return a;
}

// =========================================================================
// SIMD floating-point exception flags (MXCSR bits 5:0, SDM Vol. 1 §11.5)
// =========================================================================
//
// Each SSE/AVX FP extern ORs the exceptions its operation raises into
// mxcsr_state.raised and returns them with its result; the model
// decides (per masks, AVX-512 write masks and {sae}) what reaches MXCSR or
// becomes #XM.  The flags reported here are those for the operation's raw
// (pre-DAZ) operands as if every exception were masked, except that UE is
// also reported for an exact tiny result when MXCSR.UM is clear (an
// unmasked underflow does not require inexactness).
//
// Scalar SSE operations with a host equivalent run that instruction on the
// host under the guest's RC/DAZ/FTZ with all exceptions masked; the
// remaining operations compute the flags in software.

constexpr u32 FP_IE = 0x01, FP_DE = 0x02, FP_ZE = 0x04, FP_OE = 0x08, FP_UE = 0x10, FP_PE = 0x20;

struct FpFormat {
  int bits;      // total width
  int mant;      // explicit fraction bits
  int emin;      // exponent of the smallest normal
  int emax;      // exponent of the largest finite
};
static constexpr FpFormat FMT16{16, 10, -14, 15};
static constexpr FpFormat FMT32{32, 23, -126, 127};
static constexpr FpFormat FMT64{64, 52, -1022, 1023};

static inline u64 fmt_exp_mask(const FpFormat &f) {
  return ((1ULL << (f.bits - 1 - f.mant)) - 1) << f.mant;
}
static inline u64 fmt_frac_mask(const FpFormat &f) { return (1ULL << f.mant) - 1; }
static inline bool fmt_is_nan(u64 x, const FpFormat &f) {
  return (x & fmt_exp_mask(f)) == fmt_exp_mask(f) && (x & fmt_frac_mask(f)) != 0;
}
static inline bool fmt_is_snan(u64 x, const FpFormat &f) {
  return fmt_is_nan(x, f) && !(x & (1ULL << (f.mant - 1)));
}
static inline bool fmt_is_denormal(u64 x, const FpFormat &f) {
  return (x & fmt_exp_mask(f)) == 0 && (x & fmt_frac_mask(f)) != 0;
}

// IE for SNaN operands and DE for denormal ones (unless DAZ).  Returns
// whether any operand is a NaN, in which case the operation itself raises
// nothing else.
static bool fp_operand_flags(std::initializer_list<u64> xs, const FpFormat &f,
                             u32 guest, u32 *flags, bool denormal = true) {
  bool nan = false;
  for (u64 x : xs) {
    if (fmt_is_nan(x, f)) {
      nan = true;
      if (fmt_is_snan(x, f)) *flags |= FP_IE;
    }
  }
  if (!nan && denormal && !(guest & 0x40))
    for (u64 x : xs)
      if (fmt_is_denormal(x, f)) *flags |= FP_DE;
  return nan;
}

// OE/UE/PE for rounding the value d to the result r in format f.  d is the
// infinitely precise result if d_exact, otherwise it is merely known to be
// inexact.  Tininess is detected after rounding, as on Intel processors.
static u32 fp_rounding_flags(long double d, bool d_exact, long double r,
                             const FpFormat &f, u32 guest) {
  if (std::isnan(d) || std::isinf(d)) return 0;
  u32 flags = 0;
  bool inexact = !d_exact || r != d;
  long double ad = std::fabs(d);
  if (std::isinf(r) || ad >= std::ldexp(1.0L, f.emax + 1)) {
    flags |= FP_OE | FP_PE;
  } else if (d != 0) {
    // Round to the format's precision with an unbounded exponent.
    int e;
    std::frexp(ad, &e);
    long double q = std::ldexp(std::nearbyint(std::ldexp(ad, f.mant + 1 - e)), e - f.mant - 1);
    bool tiny = q < std::ldexp(1.0L, f.emin);
    bool um_masked = guest & 0x0800;
    if (tiny && um_masked && (guest & 0x8000))
      flags |= FP_UE | FP_PE;  // FTZ
    else if (tiny && (inexact || !um_masked))
      flags |= FP_UE;
  }
  if (inexact) flags |= FP_PE;
  return flags;
}

static inline long double fmt_to_ld(u64 x, const FpFormat &f) {
  if (f.bits == 16) { _Float16 h; u16 u = (u16)x; memcpy(&h, &u, 2); return h; }
  if (f.bits == 32) { float v; u32 u = (u32)x; memcpy(&v, &u, 4); return v; }
  double v; memcpy(&v, &x, 8); return v;
}

static inline u64 fmt_daz(u64 x, const FpFormat &f, u32 guest) {
  if ((guest & 0x40) && fmt_is_denormal(x, f)) return x & (1ULL << (f.bits - 1));
  return x;
}

// Float-to-integer conversion: IE for a NaN or an out-of-range result, PE
// when the rounded value differs from the source.
static u32 fp_to_int_flags(u64 x, const FpFormat &f, long double rounded,
                           long double lo, long double hi_excl, u32 guest) {
  if (fmt_is_nan(x, f)) return FP_IE;
  long double v = fmt_to_ld(fmt_daz(x, f, guest), f);
  if (!(rounded >= lo && rounded < hi_excl)) return FP_IE;
  return rounded != v ? FP_PE : 0;
}

// The MXCSR used to run a guest operation on the host: the guest's
// RC/FTZ/DAZ with all exceptions masked and no flags.  FTZ only applies
// when underflow is masked.
static inline u32 native_ctl(u32 guest) {
  u32 m = (guest & 0xE040) | 0x1F80;
  if (!(guest & 0x0800)) m &= ~0x8000u;
  return m;
}

static inline u32 native_ue_fixup(u32 flags, u64 r, const FpFormat &f, u32 guest) {
  if (!(guest & 0x0800) && fmt_is_denormal(r, f)) flags |= FP_UE;
  return flags;
}

#define NATIVE_PROLOGUE "stmxcsr %[s]\n\tldmxcsr %[c]\n\t"
#define NATIVE_EPILOGUE "\n\tstmxcsr %[o]\n\tldmxcsr %[s]"

// x := x INSN y on xmm registers; FMT is the result format (nullptr when
// the instruction produces no FP result).
#define DEFINE_NATIVE_XX(NAME, INSN, FMT)                                      \
  static u32 NAME(u64 a, u64 b, u32 guest) {                                   \
    __m128i x = _mm_cvtsi64_si128((long long)a);                               \
    __m128i y = _mm_cvtsi64_si128((long long)b);                               \
    u32 ctl = native_ctl(guest), save, out;                                    \
    asm volatile(NATIVE_PROLOGUE INSN " %[y], %[x]" NATIVE_EPILOGUE            \
                 : [x] "+x"(x), [s] "=m"(save), [o] "=m"(out)                  \
                 : [y] "x"(y), [c] "m"(ctl)                                    \
                 : "cc");                                                      \
    u32 flags = out & 0x3F;                                                    \
    const FpFormat *fmt = FMT;                                                 \
    if (fmt) flags = native_ue_fixup(flags, (u64)_mm_cvtsi128_si64(x), *fmt, guest); \
    return flags;                                                              \
  }

// GPR := INSN xmm (float-to-integer conversions).
#define DEFINE_NATIVE_TO_INT(NAME, INSN, MOD, T)                               \
  static u32 NAME(u64 a, u32 guest) {                                          \
    __m128i x = _mm_cvtsi64_si128((long long)a);                               \
    T r;                                                                       \
    u32 ctl = native_ctl(guest), save, out;                                    \
    asm volatile(NATIVE_PROLOGUE INSN " %[x], %" MOD "[r]" NATIVE_EPILOGUE     \
                 : [r] "=r"(r), [s] "=m"(save), [o] "=m"(out)                  \
                 : [x] "x"(x), [c] "m"(ctl)                                    \
                 : "cc");                                                      \
    (void)r;                                                                   \
    return out & 0x3F;                                                         \
  }

// xmm := INSN GPR (integer-to-float conversions).
#define DEFINE_NATIVE_FROM_INT(NAME, INSN, T, FMT)                             \
  static u32 NAME(u64 a, u32 guest) {                                          \
    __m128i x = _mm_setzero_si128();                                           \
    T v = (T)a;                                                                \
    u32 ctl = native_ctl(guest), save, out;                                    \
    asm volatile(NATIVE_PROLOGUE INSN " %[v], %[x]" NATIVE_EPILOGUE            \
                 : [x] "+x"(x), [s] "=m"(save), [o] "=m"(out)                  \
                 : [v] "r"(v), [c] "m"(ctl)                                    \
                 : "cc");                                                      \
    return native_ue_fixup(out & 0x3F, (u64)_mm_cvtsi128_si64(x), FMT, guest); \
  }

// x := x * y +/- z (VEX FMA, 213 form), when the host supports FMA.
#define DEFINE_NATIVE_FMA(NAME, INSN, FMT)                                     \
  static u32 NAME(u64 a, u64 b, u64 c, u32 guest) {                            \
    __m128i x = _mm_cvtsi64_si128((long long)a);                               \
    __m128i y = _mm_cvtsi64_si128((long long)b);                               \
    __m128i z = _mm_cvtsi64_si128((long long)c);                               \
    u32 ctl = native_ctl(guest), save, out;                                    \
    asm volatile(NATIVE_PROLOGUE INSN " %[z], %[y], %[x]" NATIVE_EPILOGUE      \
                 : [x] "+x"(x), [s] "=m"(save), [o] "=m"(out)                  \
                 : [y] "x"(y), [z] "x"(z), [c] "m"(ctl)                        \
                 : "cc");                                                      \
    return native_ue_fixup(out & 0x3F, (u64)_mm_cvtsi128_si64(x), FMT, guest); \
  }

DEFINE_NATIVE_XX(native_addss, "addss", &FMT32)
DEFINE_NATIVE_XX(native_subss, "subss", &FMT32)
DEFINE_NATIVE_XX(native_mulss, "mulss", &FMT32)
DEFINE_NATIVE_XX(native_divss, "divss", &FMT32)
DEFINE_NATIVE_XX(native_minss, "minss", &FMT32)
DEFINE_NATIVE_XX(native_maxss, "maxss", &FMT32)
DEFINE_NATIVE_XX(native_sqrtss, "sqrtss", &FMT32)
DEFINE_NATIVE_XX(native_ucomiss, "ucomiss", nullptr)
DEFINE_NATIVE_XX(native_addsd, "addsd", &FMT64)
DEFINE_NATIVE_XX(native_subsd, "subsd", &FMT64)
DEFINE_NATIVE_XX(native_mulsd, "mulsd", &FMT64)
DEFINE_NATIVE_XX(native_divsd, "divsd", &FMT64)
DEFINE_NATIVE_XX(native_minsd, "minsd", &FMT64)
DEFINE_NATIVE_XX(native_maxsd, "maxsd", &FMT64)
DEFINE_NATIVE_XX(native_sqrtsd, "sqrtsd", &FMT64)
DEFINE_NATIVE_XX(native_ucomisd, "ucomisd", nullptr)
DEFINE_NATIVE_XX(native_cvtss2sd, "cvtss2sd", &FMT64)
DEFINE_NATIVE_XX(native_cvtsd2ss, "cvtsd2ss", &FMT32)
DEFINE_NATIVE_TO_INT(native_cvtss2si32, "cvtss2si", "k", u32)
DEFINE_NATIVE_TO_INT(native_cvtss2si64, "cvtss2si", "q", u64)
DEFINE_NATIVE_TO_INT(native_cvttss2si32, "cvttss2si", "k", u32)
DEFINE_NATIVE_TO_INT(native_cvttss2si64, "cvttss2si", "q", u64)
DEFINE_NATIVE_TO_INT(native_cvtsd2si32, "cvtsd2si", "k", u32)
DEFINE_NATIVE_TO_INT(native_cvtsd2si64, "cvtsd2si", "q", u64)
DEFINE_NATIVE_TO_INT(native_cvttsd2si32, "cvttsd2si", "k", u32)
DEFINE_NATIVE_TO_INT(native_cvttsd2si64, "cvttsd2si", "q", u64)
DEFINE_NATIVE_FROM_INT(native_cvtsi2ss32, "cvtsi2ssl", u32, FMT32)
DEFINE_NATIVE_FROM_INT(native_cvtsi2ss64, "cvtsi2ssq", u64, FMT32)
DEFINE_NATIVE_FROM_INT(native_cvtsi2sd64, "cvtsi2sdq", u64, FMT64)
DEFINE_NATIVE_FMA(native_vfmadd213ss, "vfmadd213ss", FMT32)
DEFINE_NATIVE_FMA(native_vfmsub213ss, "vfmsub213ss", FMT32)
DEFINE_NATIVE_FMA(native_vfnmadd213ss, "vfnmadd213ss", FMT32)
DEFINE_NATIVE_FMA(native_vfnmsub213ss, "vfnmsub213ss", FMT32)
DEFINE_NATIVE_FMA(native_vfmadd213sd, "vfmadd213sd", FMT64)
DEFINE_NATIVE_FMA(native_vfmsub213sd, "vfmsub213sd", FMT64)
DEFINE_NATIVE_FMA(native_vfnmadd213sd, "vfnmadd213sd", FMT64)
DEFINE_NATIVE_FMA(native_vfnmsub213sd, "vfnmsub213sd", FMT64)

static bool host_has_fma() {
  static const bool has = __builtin_cpu_supports("fma");
  return has;
}

// Number of significant bits in the significand of x (0 for zero).
static int fmt_sig_bits(u64 x, const FpFormat &f) {
  u64 sig = x & fmt_frac_mask(f);
  if (x & fmt_exp_mask(f)) sig |= 1ULL << f.mant;
  if (!sig) return 0;
  return 64 - __builtin_clzll(sig) - __builtin_ctzll(sig);
}

// Software flags for a fused multiply-add (f16, or hosts without FMA).
// The product is exact in a long double when the operands' significands
// are short enough; the sum's rounding error is checked with TwoSum.
static u32 soft_fma_flags(u64 a, u64 b, u64 c, bool neg_prod, bool neg_c,
                          const FpFormat &f, u32 guest) {
  u32 flags = 0;
  if (fp_operand_flags({a, b, c}, f, guest, &flags)) return flags;
  fesetround(FE_TONEAREST);  // TwoSum needs round-to-nearest
  long double la = fmt_to_ld(fmt_daz(a, f, guest), f);
  long double lb = fmt_to_ld(fmt_daz(b, f, guest), f);
  long double lc = fmt_to_ld(fmt_daz(c, f, guest), f);
  long double p = la * lb;
  if (neg_prod) p = -p;
  if (neg_c) lc = -lc;
  if ((std::isinf(p) && std::isinf(lc) && (p > 0) != (lc > 0)) ||
      ((la == 0 && std::isinf(lb)) || (std::isinf(la) && lb == 0)))
    return flags | FP_IE;
  long double d = p + lc;
  // TwoSum: the rounding error of p + lc.
  long double bv = d - p;
  long double err = (p - (d - bv)) + (lc - bv);
  a = fmt_daz(a, f, guest);
  b = fmt_daz(b, f, guest);
  bool exact = err == 0 && fmt_sig_bits(a, f) + fmt_sig_bits(b, f) <= 64;
  set_rounding((guest >> 13) & 3);
  long double r = f.bits == 32 ? (long double)(float)d
                : f.bits == 64 ? (long double)(double)d
                               : (long double)(_Float16)d;
  return flags | fp_rounding_flags(d, exact, r, f, guest);
}

static inline long double fmt_round(long double v, const FpFormat &f) {
  return f.bits == 32 ? (long double)(float)v
       : f.bits == 64 ? (long double)(double)v
                      : (long double)(_Float16)v;
}

// Integer-to-float conversion of the (exactly representable) value v.
static u32 int_to_fp_flags(long double v, const FpFormat &f, u32 guest) {
  set_rounding((guest >> 13) & 3);
  return fp_rounding_flags(v, true, fmt_round(v, f), f, guest);
}

// Float-to-float conversion of x (format from) to format to.
static u32 fp_convert_flags(u64 x, const FpFormat &from, const FpFormat &to, u32 guest,
                            bool denormal = true) {
  u32 flags = 0;
  if (fp_operand_flags({x}, from, guest, &flags, denormal)) return flags;
  long double v = fmt_to_ld(fmt_daz(x, from, guest), from);
  set_rounding((guest >> 13) & 3);
  return flags | fp_rounding_flags(v, true, fmt_round(v, to), to, guest);
}

// Float-to-integer conversion with result range [lo, hi_excl).
static u32 fp_to_int_range_flags(u64 x, const FpFormat &f, bool trunc,
                                 long double lo, long double hi_excl, u32 guest) {
  if (fmt_is_nan(x, f)) return FP_IE;
  long double v = fmt_to_ld(fmt_daz(x, f, guest), f);
  set_rounding((guest >> 13) & 3);
  return fp_to_int_flags(x, f, trunc ? std::trunc(v) : std::nearbyint(v), lo, hi_excl, guest);
}

// Binary arithmetic on f16 operands (computed exactly in long double where
// possible; division and square root check exactness on the rounded result).
enum class SoftOp { Add, Sub, Mul, Div, Sqrt };
static u32 soft_arith_flags(SoftOp op, u64 a, u64 b, const FpFormat &f, u32 guest) {
  u32 flags = 0;
  bool unary = op == SoftOp::Sqrt;
  if (unary ? fp_operand_flags({a}, f, guest, &flags)
            : fp_operand_flags({a, b}, f, guest, &flags))
    return flags;
  long double x = fmt_to_ld(fmt_daz(a, f, guest), f);
  long double y = unary ? 0 : fmt_to_ld(fmt_daz(b, f, guest), f);
  set_rounding((guest >> 13) & 3);
  long double d;
  bool exact = true;
  switch (op) {
  case SoftOp::Add: d = x + y; break;
  case SoftOp::Sub: d = x - y; break;
  case SoftOp::Mul: d = x * y; break;
  case SoftOp::Div:
    if (y == 0 && x != 0 && !std::isinf(x)) return flags | FP_ZE;
    d = x / y;
    if (!std::isnan(d) && !std::isinf(d)) exact = fmt_round(d, f) * y == x;
    break;
  case SoftOp::Sqrt:
    d = std::sqrt(x);
    if (!std::isnan(d) && !std::isinf(d)) { long double r = fmt_round(d, f); exact = r * r == x; }
    break;
  }
  if (std::isnan(d)) return flags | FP_IE;
  return flags | fp_rounding_flags(d, exact, fmt_round(d, f), f, guest);
}

// MIN/MAX: IE for any NaN operand, DE.
static u32 minmax_flags(u64 a, u64 b, const FpFormat &f, u32 guest) {
  u32 flags = 0;
  if (fp_operand_flags({a, b}, f, guest, &flags)) flags |= FP_IE;
  return flags;
}

// ROUND/VRNDSCALE/VREDUCE: IE for an SNaN, PE unless imm8[3] when the
// rounding changes the value.
static u32 round_flags(u64 a, u64 imm, const FpFormat &f, u32 guest) {
  u32 flags = 0;
  if (fp_operand_flags({a}, f, guest, &flags, false)) return flags;
  long double v = fmt_to_ld(fmt_daz(a, f, guest), f);
  if (!(imm & 8) && std::isfinite(v) && round_scaled(v, imm, guest, f.mant + 1) != v)
    flags |= FP_PE;
  return flags;
}

// VSCALEF: SRC1 * 2^floor(SRC2).
static u32 scalef_flags(u64 a, u64 b, const FpFormat &f, u32 guest) {
  u32 flags = 0;
  if (fp_operand_flags({a, b}, f, guest, &flags)) return flags;
  long double x = fmt_to_ld(fmt_daz(a, f, guest), f);
  long double y = fmt_to_ld(fmt_daz(b, f, guest), f);
  if (std::isinf(y) && ((y > 0 && x == 0) || (y < 0 && std::isinf(x)))) return flags | FP_IE;
  if (std::isinf(x) || std::isinf(y) || x == 0) return flags;
  long double e = std::floor(y);
  e = e > 20000 ? 20000 : e < -20000 ? -20000 : e;
  long double d = std::ldexp(x, (int)e);
  set_rounding((guest >> 13) & 3);
  return flags | fp_rounding_flags(d, true, fmt_round(d, f), f, guest);
}

// VGETMANT: IE for an SNaN or (sign_control[1]) a negative finite nonzero
// source, DE.
static u32 getmant_flags(u64 a, u64 imm, const FpFormat &f, u32 guest) {
  u32 flags = 0;
  if (fp_operand_flags({a}, f, guest, &flags)) return flags;
  long double v = fmt_to_ld(fmt_daz(a, f, guest), f);
  if ((imm & 8) && v < 0 && std::isfinite(v)) flags |= FP_IE;
  return flags;
}

// VFIXUPIMM: imm8 selects ZE/IE per token class of SRC1 (SDM Vol. 2C).
static u32 fixupimm_flags(u64 src1, u64 imm, const FpFormat &f) {
  u64 sign = 1ULL << (f.bits - 1);
  u64 one = f.bits == 32 ? 0x3F800000ULL : 0x3FF0000000000000ULL;
  bool inf = (src1 & ~sign) == fmt_exp_mask(f);
  if (fmt_is_snan(src1, f)) return (imm & 0x10) ? FP_IE : 0;
  if (fmt_is_nan(src1, f)) return 0;
  if ((src1 & ~sign) == 0) return ((imm & 0x01) ? FP_ZE : 0) | ((imm & 0x02) ? FP_IE : 0);
  if (src1 == one) return ((imm & 0x04) ? FP_ZE : 0) | ((imm & 0x08) ? FP_IE : 0);
  if (inf) return (imm & ((src1 & sign) ? 0x20 : 0x80)) ? FP_IE : 0;
  if (src1 & sign) return (imm & 0x40) ? FP_IE : 0;
  return 0;
}

#define RAISE_FP(x) (mxcsr_state.raised |= (x))
#define GUEST_MXCSR (mxcsr_state.mxcsr)

// The model passes each SSE/AVX FP extern (__fpe_*) the MXCSR to compute
// under and takes the exceptions with the result; mxcsr_state is only the
// scratch space of one call.
static inline void fp_enter(MXCSRState &s, u64 mxcsr) {
  s.mxcsr = (u32)mxcsr;
  s.raised = 0;
}

template <class R, class V>
static inline R fp_leave(MXCSRState &s, V v) {
  R out;
  out.zr = v;
  out.zf = s.raised & 0x3F;
  return out;
}

// =========================================================================
// Helper: convert between lbits (Sail arbitrary-width bitvector) and bytes
// =========================================================================

// bits_to_bytes and bytes_to_bits are defined in x86-helpers.h

// Helper: long double <-> lbits(80) conversion
static long double lbits_to_f80(lbits val) {
  u8 bytes[10];
  bits_to_bytes(val, bytes, 10);
  long double result;
  memcpy(&result, bytes, 10);
  return result;
}

static void f80_to_lbits(lbits *out, long double val) {
  u8 bytes[10] = {};
  memcpy(bytes, &val, 10);
  bytes_to_bits(out, bytes, 10, 80);
}

// =========================================================================
// Memory: __read_mem, __write_mem
// =========================================================================

// =========================================================================
// IEEE 754 single-precision (f32) operations
// =========================================================================

// Intel NaN propagation for f32: if both NaN, return SRC1 (a) as QNaN;
// if only one is NaN, return that NaN as QNaN. Returns true if handled.
static bool f32_nan_prop(u64 a, u64 b, u64 *out) {
  u32 ua = (u32)a;
  u32 ub = (u32)b;
  float fa;
  float fb;
  memcpy(&fa, &ua, 4);
  memcpy(&fb, &ub, 4);
  bool a_nan = __builtin_isnan(fa);
  bool b_nan = __builtin_isnan(fb);
  if (!a_nan && !b_nan)
    return false;
  *out = a_nan ? (ua | 0x00400000) : (ub | 0x00400000);
  return true;
}

// Intel NaN propagation for f64.
static bool f64_nan_prop(u64 a, u64 b, u64 *out) {
  double fa;
  double fb;
  memcpy(&fa, &a, 8);
  memcpy(&fb, &b, 8);
  bool a_nan = __builtin_isnan(fa);
  bool b_nan = __builtin_isnan(fb);
  if (!a_nan && !b_nan)
    return false;
  *out = a_nan ? (a | 0x0008000000000000ULL) : (b | 0x0008000000000000ULL);
  return true;
}

struct zfpr32 Model::z__fpe_f32_add(uint64_t zmxcsr, u64 a, u64 b) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(native_addss(a, b, GUEST_MXCSR));
    a = f32_daz_bits(a, mxcsr_state.mxcsr);
    b = f32_daz_bits(b, mxcsr_state.mxcsr);
    u64 nr;
    if (f32_nan_prop(a, b, &nr))
      return nr;
    float fa;
    float fb;
    memcpy(&fa, &a, 4);
    memcpy(&fb, &b, 4);
    SYNC_MXCSR_RC();
    float fr = f32_ftz(fa + fb, mxcsr_state.mxcsr);
    u32 r;
    memcpy(&r, &fr, 4);
    return r;
  }();
  return fp_leave<struct zfpr32>(mxcsr_state, zr_);
}

struct zfpr32 Model::z__fpe_f32_sub(uint64_t zmxcsr, u64 a, u64 b) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(native_subss(a, b, GUEST_MXCSR));
    a = f32_daz_bits(a, mxcsr_state.mxcsr);
    b = f32_daz_bits(b, mxcsr_state.mxcsr);
    u64 nr;
    if (f32_nan_prop(a, b, &nr))
      return nr;
    float fa;
    float fb;
    memcpy(&fa, &a, 4);
    memcpy(&fb, &b, 4);
    SYNC_MXCSR_RC();
    float fr = f32_ftz(fa - fb, mxcsr_state.mxcsr);
    u32 r;
    memcpy(&r, &fr, 4);
    return r;
  }();
  return fp_leave<struct zfpr32>(mxcsr_state, zr_);
}

struct zfpr32 Model::z__fpe_f32_mul(uint64_t zmxcsr, u64 a, u64 b) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(native_mulss(a, b, GUEST_MXCSR));
    a = f32_daz_bits(a, mxcsr_state.mxcsr);
    b = f32_daz_bits(b, mxcsr_state.mxcsr);
    u64 nr;
    if (f32_nan_prop(a, b, &nr))
      return nr;
    float fa;
    float fb;
    memcpy(&fa, &a, 4);
    memcpy(&fb, &b, 4);
    SYNC_MXCSR_RC();
    float fr = f32_ftz(fa * fb, mxcsr_state.mxcsr);
    u32 r;
    memcpy(&r, &fr, 4);
    return r;
  }();
  return fp_leave<struct zfpr32>(mxcsr_state, zr_);
}

struct zfpr32 Model::z__fpe_f32_div(uint64_t zmxcsr, u64 a, u64 b) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(native_divss(a, b, GUEST_MXCSR));
    a = f32_daz_bits(a, mxcsr_state.mxcsr);
    b = f32_daz_bits(b, mxcsr_state.mxcsr);
    u64 nr;
    if (f32_nan_prop(a, b, &nr))
      return nr;
    float fa;
    float fb;
    memcpy(&fa, &a, 4);
    memcpy(&fb, &b, 4);
    SYNC_MXCSR_RC();
    float fr = f32_ftz(fa / fb, mxcsr_state.mxcsr);
    u32 r;
    memcpy(&r, &fr, 4);
    return r;
  }();
  return fp_leave<struct zfpr32>(mxcsr_state, zr_);
}

struct zfpr32 Model::z__fpe_f32_sqrt(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(native_sqrtss(0, a, GUEST_MXCSR));
    a = f32_daz_bits(a, mxcsr_state.mxcsr);
    float fa;
    memcpy(&fa, &a, 4);
    SYNC_MXCSR_RC();
    float fr = f32_ftz(sqrtf(fa), mxcsr_state.mxcsr);
    u32 r;
    memcpy(&r, &fr, 4);
    return r;
  }();
  return fp_leave<struct zfpr32>(mxcsr_state, zr_);
}

struct zfpr32 Model::z__fpe_f32_min(uint64_t zmxcsr, u64 a, u64 b) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(native_minss(a, b, GUEST_MXCSR));
    a = f32_daz_bits(a, mxcsr_state.mxcsr);
    b = f32_daz_bits(b, mxcsr_state.mxcsr);
    float fa;
    float fb;
    memcpy(&fa, &a, 4);
    memcpy(&fb, &b, 4);
    float fr;
    // Per Intel SDM: if either source is NaN or both are zero, return SRC2 (b)
    if (__builtin_isnan(fa) || __builtin_isnan(fb)) {
      fr = fb;
    } else if (fa == 0.0f && fb == 0.0f) {
      fr = fb;
    } else {
      fr = fa < fb ? fa : fb;
    }
    u32 r;
    memcpy(&r, &fr, 4);
    return r;
  }();
  return fp_leave<struct zfpr32>(mxcsr_state, zr_);
}

struct zfpr32 Model::z__fpe_f32_max(uint64_t zmxcsr, u64 a, u64 b) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(native_maxss(a, b, GUEST_MXCSR));
    a = f32_daz_bits(a, mxcsr_state.mxcsr);
    b = f32_daz_bits(b, mxcsr_state.mxcsr);
    float fa;
    float fb;
    memcpy(&fa, &a, 4);
    memcpy(&fb, &b, 4);
    float fr;
    // Per Intel SDM: if either source is NaN or both are zero, return SRC2 (b)
    if (__builtin_isnan(fa) || __builtin_isnan(fb)) {
      fr = fb;
    } else if (fa == 0.0f && fb == 0.0f) {
      fr = fb;
    } else {
      fr = fa > fb ? fa : fb;
    }
    u32 r;
    memcpy(&r, &fr, 4);
    return r;
  }();
  return fp_leave<struct zfpr32>(mxcsr_state, zr_);
}

struct zfpr32 Model::z__fpe_f32_rcp(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    a = f32_daz_bits(a, mxcsr_state.mxcsr);
    float fa;
    memcpy(&fa, &a, 4);
    float fr = 1.0f / fa;
    u32 r;
    memcpy(&r, &fr, 4);
    return r;
  }();
  return fp_leave<struct zfpr32>(mxcsr_state, zr_);
}

struct zfpr32 Model::z__fpe_f32_rsqrt(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    a = f32_daz_bits(a, mxcsr_state.mxcsr);
    float fa;
    memcpy(&fa, &a, 4);
    float fr = 1.0f / sqrtf(fa);
    u32 r;
    memcpy(&r, &fr, 4);
    return r;
  }();
  return fp_leave<struct zfpr32>(mxcsr_state, zr_);
}

struct zfpr32 Model::z__fpe_f32_round(uint64_t zmxcsr, u64 a, u64 imm8) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(round_flags(a, imm8 & 0x0F, FMT32, GUEST_MXCSR));
    a = f32_daz_bits(a, mxcsr_state.mxcsr);
    float fa;
    memcpy(&fa, &a, 4);
    float fr = round_scaled(fa, imm8 & 0x0F, mxcsr_state.mxcsr, 24);
    u32 r;
    memcpy(&r, &fr, 4);
    return r;
  }();
  return fp_leave<struct zfpr32>(mxcsr_state, zr_);
}

// =========================================================================
// IEEE 754 double-precision (f64) operations
// =========================================================================

struct zfpr64 Model::z__fpe_f64_add(uint64_t zmxcsr, u64 a, u64 b) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(native_addsd(a, b, GUEST_MXCSR));
    a = f64_daz_bits(a, mxcsr_state.mxcsr);
    b = f64_daz_bits(b, mxcsr_state.mxcsr);
    u64 nr;
    if (f64_nan_prop(a, b, &nr))
      return nr;
    double fa;
    double fb;
    memcpy(&fa, &a, 8);
    memcpy(&fb, &b, 8);
    SYNC_MXCSR_RC();
    double fr = f64_ftz(fa + fb, mxcsr_state.mxcsr);
    u64 r;
    memcpy(&r, &fr, 8);
    return r;
  }();
  return fp_leave<struct zfpr64>(mxcsr_state, zr_);
}

struct zfpr64 Model::z__fpe_f64_sub(uint64_t zmxcsr, u64 a, u64 b) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(native_subsd(a, b, GUEST_MXCSR));
    a = f64_daz_bits(a, mxcsr_state.mxcsr);
    b = f64_daz_bits(b, mxcsr_state.mxcsr);
    u64 nr;
    if (f64_nan_prop(a, b, &nr))
      return nr;
    double fa;
    double fb;
    memcpy(&fa, &a, 8);
    memcpy(&fb, &b, 8);
    SYNC_MXCSR_RC();
    double fr = f64_ftz(fa - fb, mxcsr_state.mxcsr);
    u64 r;
    memcpy(&r, &fr, 8);
    return r;
  }();
  return fp_leave<struct zfpr64>(mxcsr_state, zr_);
}

struct zfpr64 Model::z__fpe_f64_mul(uint64_t zmxcsr, u64 a, u64 b) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(native_mulsd(a, b, GUEST_MXCSR));
    a = f64_daz_bits(a, mxcsr_state.mxcsr);
    b = f64_daz_bits(b, mxcsr_state.mxcsr);
    u64 nr;
    if (f64_nan_prop(a, b, &nr))
      return nr;
    double fa;
    double fb;
    memcpy(&fa, &a, 8);
    memcpy(&fb, &b, 8);
    SYNC_MXCSR_RC();
    double fr = f64_ftz(fa * fb, mxcsr_state.mxcsr);
    u64 r;
    memcpy(&r, &fr, 8);
    return r;
  }();
  return fp_leave<struct zfpr64>(mxcsr_state, zr_);
}

struct zfpr64 Model::z__fpe_f64_div(uint64_t zmxcsr, u64 a, u64 b) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(native_divsd(a, b, GUEST_MXCSR));
    a = f64_daz_bits(a, mxcsr_state.mxcsr);
    b = f64_daz_bits(b, mxcsr_state.mxcsr);
    u64 nr;
    if (f64_nan_prop(a, b, &nr))
      return nr;
    double fa;
    double fb;
    memcpy(&fa, &a, 8);
    memcpy(&fb, &b, 8);
    SYNC_MXCSR_RC();
    double fr = f64_ftz(fa / fb, mxcsr_state.mxcsr);
    u64 r;
    memcpy(&r, &fr, 8);
    return r;
  }();
  return fp_leave<struct zfpr64>(mxcsr_state, zr_);
}

struct zfpr64 Model::z__fpe_f64_sqrt(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(native_sqrtsd(0, a, GUEST_MXCSR));
    a = f64_daz_bits(a, mxcsr_state.mxcsr);
    double fa;
    memcpy(&fa, &a, 8);
    SYNC_MXCSR_RC();
    double fr = f64_ftz(sqrt(fa), mxcsr_state.mxcsr);
    u64 r;
    memcpy(&r, &fr, 8);
    return r;
  }();
  return fp_leave<struct zfpr64>(mxcsr_state, zr_);
}

struct zfpr64 Model::z__fpe_f64_min(uint64_t zmxcsr, u64 a, u64 b) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(native_minsd(a, b, GUEST_MXCSR));
    a = f64_daz_bits(a, mxcsr_state.mxcsr);
    b = f64_daz_bits(b, mxcsr_state.mxcsr);
    double fa;
    double fb;
    memcpy(&fa, &a, 8);
    memcpy(&fb, &b, 8);
    double fr;
    // Per Intel SDM: if either source is NaN or both are zero, return SRC2 (b)
    if (__builtin_isnan(fa) || __builtin_isnan(fb)) {
      fr = fb;
    } else if (fa == 0.0 && fb == 0.0) {
      fr = fb;
    } else {
      fr = fa < fb ? fa : fb;
    }
    u64 r;
    memcpy(&r, &fr, 8);
    return r;
  }();
  return fp_leave<struct zfpr64>(mxcsr_state, zr_);
}

struct zfpr64 Model::z__fpe_f64_max(uint64_t zmxcsr, u64 a, u64 b) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(native_maxsd(a, b, GUEST_MXCSR));
    a = f64_daz_bits(a, mxcsr_state.mxcsr);
    b = f64_daz_bits(b, mxcsr_state.mxcsr);
    double fa;
    double fb;
    memcpy(&fa, &a, 8);
    memcpy(&fb, &b, 8);
    double fr;
    // Per Intel SDM: if either source is NaN or both are zero, return SRC2 (b)
    if (__builtin_isnan(fa) || __builtin_isnan(fb)) {
      fr = fb;
    } else if (fa == 0.0 && fb == 0.0) {
      fr = fb;
    } else {
      fr = fa > fb ? fa : fb;
    }
    u64 r;
    memcpy(&r, &fr, 8);
    return r;
  }();
  return fp_leave<struct zfpr64>(mxcsr_state, zr_);
}

struct zfpr64 Model::z__fpe_f64_round(uint64_t zmxcsr, u64 a, u64 imm8) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(round_flags(a, imm8 & 0x0F, FMT64, GUEST_MXCSR));
    a = f64_daz_bits(a, mxcsr_state.mxcsr);
    double fa;
    memcpy(&fa, &a, 8);
    double fr = round_scaled(fa, imm8 & 0x0F, mxcsr_state.mxcsr, 53);
    u64 r;
    memcpy(&r, &fr, 8);
    return r;
  }();
  return fp_leave<struct zfpr64>(mxcsr_state, zr_);
}

// =========================================================================
// FP comparison
// =========================================================================

struct zfprcmp Model::z__fpe_f32_compare(uint64_t zmxcsr, u64 a, u64 b) {
  fp_enter(mxcsr_state, zmxcsr);
  enum zFPCompareResult zr_ = [&]() -> enum zFPCompareResult {
    RAISE_FP(native_ucomiss(a, b, GUEST_MXCSR));
    a = f32_daz_bits(a, mxcsr_state.mxcsr);
    b = f32_daz_bits(b, mxcsr_state.mxcsr);
    float fa;
    float fb;
    memcpy(&fa, &a, 4);
    memcpy(&fb, &b, 4);
    if (__builtin_isnan(fa) || __builtin_isnan(fb))
      return zFP_UNORDERED;
    if (fa < fb)
      return zFP_LT;
    if (fa > fb)
      return zFP_GT;
    return zFP_EQ;
  }();
  return fp_leave<struct zfprcmp>(mxcsr_state, zr_);
}

struct zfprcmp Model::z__fpe_f64_compare(uint64_t zmxcsr, u64 a, u64 b) {
  fp_enter(mxcsr_state, zmxcsr);
  enum zFPCompareResult zr_ = [&]() -> enum zFPCompareResult {
    RAISE_FP(native_ucomisd(a, b, GUEST_MXCSR));
    a = f64_daz_bits(a, mxcsr_state.mxcsr);
    b = f64_daz_bits(b, mxcsr_state.mxcsr);
    double fa;
    double fb;
    memcpy(&fa, &a, 8);
    memcpy(&fb, &b, 8);
    if (__builtin_isnan(fa) || __builtin_isnan(fb))
      return zFP_UNORDERED;
    if (fa < fb)
      return zFP_LT;
    if (fa > fb)
      return zFP_GT;
    return zFP_EQ;
  }();
  return fp_leave<struct zfprcmp>(mxcsr_state, zr_);
}

struct zfprcmp Model::z__fpe_f16_compare(uint64_t zmxcsr, u64 a, u64 b) {
  fp_enter(mxcsr_state, zmxcsr);
  enum zFPCompareResult zr_ = [&]() -> enum zFPCompareResult {
    {
      u32 flags = 0;
      fp_operand_flags({a, b}, FMT16, GUEST_MXCSR, &flags);
      RAISE_FP(flags);
    }
    // Convert FP16 to FP32 for comparison
    _Float16 ha;
    _Float16 hb;
    uint16_t ua = (uint16_t)a;
    uint16_t ub = (uint16_t)b;
    memcpy(&ha, &ua, 2);
    memcpy(&hb, &ub, 2);
    float fa = (float)ha;
    float fb = (float)hb;
    if (__builtin_isnan(fa) || __builtin_isnan(fb))
      return zFP_UNORDERED;
    if (fa < fb)
      return zFP_LT;
    if (fa > fb)
      return zFP_GT;
    return zFP_EQ;
  }();
  return fp_leave<struct zfprcmp>(mxcsr_state, zr_);
}

// =========================================================================
// Int <-> Float conversions
// =========================================================================

struct zfpr64 Model::z__fpe_int32_to_f64(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    i32 ia = (i32)a;
    double fr = (double)ia;
    u64 r;
    memcpy(&r, &fr, 8);
    return r;
  }();
  return fp_leave<struct zfpr64>(mxcsr_state, zr_);
}

struct zfpr64 Model::z__fpe_int64_to_f64(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(native_cvtsi2sd64(a, GUEST_MXCSR));
    i64 ia = (i64)a;
    SYNC_MXCSR_RC();
    double fr = (double)ia;
    u64 r;
    memcpy(&r, &fr, 8);
    return r;
  }();
  return fp_leave<struct zfpr64>(mxcsr_state, zr_);
}

struct zfpr32 Model::z__fpe_int32_to_f32(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(native_cvtsi2ss32(a, GUEST_MXCSR));
    i32 ia = (i32)a;
    SYNC_MXCSR_RC();
    float fr = (float)ia;
    u32 r;
    memcpy(&r, &fr, 4);
    return r;
  }();
  return fp_leave<struct zfpr32>(mxcsr_state, zr_);
}

struct zfpr32 Model::z__fpe_int64_to_f32(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(native_cvtsi2ss64(a, GUEST_MXCSR));
    i64 ia = (i64)a;
    SYNC_MXCSR_RC();
    float fr = (float)ia;
    u32 r;
    memcpy(&r, &fr, 4);
    return r;
  }();
  return fp_leave<struct zfpr32>(mxcsr_state, zr_);
}

struct zfpr32 Model::z__fpe_f64_to_int32(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(native_cvtsd2si32(a, GUEST_MXCSR));
    a = f64_daz_bits(a, mxcsr_state.mxcsr);
    double fa;
    memcpy(&fa, &a, 8);
    if (__builtin_isnan(fa) || __builtin_isinf(fa))
      return (u32)INT32_MIN;
    set_rounding((mxcsr_state.mxcsr >> 13) & 3);
    long long r = llrint(fa);
    if (r > INT32_MAX || r < INT32_MIN)
      return (u32)INT32_MIN;
    return (u32)(i32)r;
  }();
  return fp_leave<struct zfpr32>(mxcsr_state, zr_);
}

struct zfpr64 Model::z__fpe_f64_to_int64(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(native_cvtsd2si64(a, GUEST_MXCSR));
    a = f64_daz_bits(a, mxcsr_state.mxcsr);
    double fa;
    memcpy(&fa, &a, 8);
    if (__builtin_isnan(fa) || __builtin_isinf(fa))
      return (u64)INT64_MIN;
    set_rounding((mxcsr_state.mxcsr >> 13) & 3);
    long long r = llrint(fa);
    return (u64)r;
  }();
  return fp_leave<struct zfpr64>(mxcsr_state, zr_);
}

struct zfpr32 Model::z__fpe_f32_to_int32(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(native_cvtss2si32(a, GUEST_MXCSR));
    a = f32_daz_bits(a, mxcsr_state.mxcsr);
    float fa;
    memcpy(&fa, &a, 4);
    if (__builtin_isnan(fa) || __builtin_isinf(fa))
      return (u32)INT32_MIN;
    set_rounding((mxcsr_state.mxcsr >> 13) & 3);
    long long r = llrintf(fa);
    if (r > INT32_MAX || r < INT32_MIN)
      return (u32)INT32_MIN;
    return (u32)(i32)r;
  }();
  return fp_leave<struct zfpr32>(mxcsr_state, zr_);
}

struct zfpr64 Model::z__fpe_f32_to_int64(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(native_cvtss2si64(a, GUEST_MXCSR));
    a = f32_daz_bits(a, mxcsr_state.mxcsr);
    float fa;
    memcpy(&fa, &a, 4);
    if (__builtin_isnan(fa) || __builtin_isinf(fa))
      return (u64)INT64_MIN;
    set_rounding((mxcsr_state.mxcsr >> 13) & 3);
    long long r = llrintf(fa);
    return (u64)r;
  }();
  return fp_leave<struct zfpr64>(mxcsr_state, zr_);
}

struct zfpr32 Model::z__fpe_f64_to_int32_trunc(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(native_cvttsd2si32(a, GUEST_MXCSR));
    double fa;
    memcpy(&fa, &a, 8);
    if (__builtin_isnan(fa) || __builtin_isinf(fa))
      return (u32)INT32_MIN;
    long long r = (long long)fa;
    if (r > INT32_MAX || r < INT32_MIN)
      return (u32)INT32_MIN;
    return (u32)(i32)r;
  }();
  return fp_leave<struct zfpr32>(mxcsr_state, zr_);
}

struct zfpr64 Model::z__fpe_f64_to_int64_trunc(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(native_cvttsd2si64(a, GUEST_MXCSR));
    double fa;
    memcpy(&fa, &a, 8);
    if (__builtin_isnan(fa) || __builtin_isinf(fa))
      return (u64)INT64_MIN;
    // Use long double to avoid UB for values near INT64 boundary
    long double ld = (long double)fa;
    if (ld > (long double)INT64_MAX || ld < (long double)INT64_MIN)
      return (u64)INT64_MIN;
    return (u64)(i64)fa;
  }();
  return fp_leave<struct zfpr64>(mxcsr_state, zr_);
}

struct zfpr32 Model::z__fpe_f32_to_int32_trunc(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(native_cvttss2si32(a, GUEST_MXCSR));
    float fa;
    memcpy(&fa, &a, 4);
    if (__builtin_isnan(fa) || __builtin_isinf(fa))
      return (u32)INT32_MIN;
    long long r = (long long)fa;
    if (r > INT32_MAX || r < INT32_MIN)
      return (u32)INT32_MIN;
    return (u32)(i32)r;
  }();
  return fp_leave<struct zfpr32>(mxcsr_state, zr_);
}

struct zfpr64 Model::z__fpe_f32_to_int64_trunc(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(native_cvttss2si64(a, GUEST_MXCSR));
    float fa;
    memcpy(&fa, &a, 4);
    if (__builtin_isnan(fa) || __builtin_isinf(fa))
      return (u64)INT64_MIN;
    // float can't represent values > 2^63, so no overflow possible for in-range values
    long double ld = (long double)fa;
    if (ld > (long double)INT64_MAX || ld < (long double)INT64_MIN)
      return (u64)INT64_MIN;
    return (u64)(i64)fa;
  }();
  return fp_leave<struct zfpr64>(mxcsr_state, zr_);
}

struct zfpr32 Model::z__fpe_f64_to_f32(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(native_cvtsd2ss(0, a, GUEST_MXCSR));
    a = f64_daz_bits(a, mxcsr_state.mxcsr);
    double fa;
    memcpy(&fa, &a, 8);
    SYNC_MXCSR_RC();
    float fr = f32_ftz((float)fa, mxcsr_state.mxcsr);
    u32 r;
    memcpy(&r, &fr, 4);
    return r;
  }();
  return fp_leave<struct zfpr32>(mxcsr_state, zr_);
}

struct zfpr64 Model::z__fpe_f32_to_f64(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(native_cvtss2sd(0, a, GUEST_MXCSR));
    a = f32_daz_bits(a, mxcsr_state.mxcsr);
    float fa;
    memcpy(&fa, &a, 4);
    double fr = (double)fa;
    u64 r;
    memcpy(&r, &fr, 8);
    return r;
  }();
  return fp_leave<struct zfpr64>(mxcsr_state, zr_);
}

// =========================================================================
// x87 80-bit FP (the __fpx_* externs, run on the host x87)
// =========================================================================

// Each x87 extern is a pure function of its arguments: it runs the
// guest's instruction on the host x87 under the guest control word's PC
// (9:8) and RC (11:10), with every exception masked, and returns the
// result and the status it leaves: the exception flags (FSW bits 5..0)
// in bits 5..0 and C1 (FSW bit 9) in bit 6.  The x87 instructions apply
// PC and RC as the guest's processor would (SDM Vol.1 §8.1.5.2, §4.8.4);
// the transcendental results are the host processor's.  The operation is
// one asm statement between two others that set and read the host's
// control and status words; GCC does not reorder volatile asm statements,
// and loading or storing an 80-bit operand raises nothing.
struct HostX87 {
  u16 saved;
  explicit HostX87(u64 cw) {
    asm volatile("fnstcw %0" : "=m"(saved));
    u16 host = (u16)((cw & 0x0F00) | 0x007F);
    asm volatile("fnclex\n\tfldcw %0" : : "m"(host) : "memory");
  }
  u16 status() {
    u16 sw;
    asm volatile("fnstsw %0" : "=m"(sw) : : "memory");
    return sw;
  }
  ~HostX87() { asm volatile("fnclex\n\tfldcw %0" : : "m"(saved) : "memory"); }
};

// The status bits of an extern's result.  Masked, UE is reported for a
// tiny result only if it is also inexact; unmasked, for any tiny result
// (SDM Vol.1 §4.9.1.5), which a denormal result is.
static u64 x87_status(u16 sw, u64 cw, bool tiny) {
  u64 f = (sw & 0x3F) | ((sw >> 9) & 1) << 6;
  if (tiny && !(cw & 0x10))
    f |= 0x10;
  return f;
}

static bool f80_tiny(long double v) {
  u8 b[10];
  memcpy(b, &v, 10);
  u64 m;
  u16 se;
  memcpy(&m, b, 8);
  memcpy(&se, b + 8, 2);
  return (se & 0x7FFF) == 0 && m != 0;
}

static void x87_ret(struct zfxr80 *rop, u64 cw, u16 sw, long double r) {
  f80_to_lbits(&rop->zr, r);
  rop->zf = x87_status(sw, cw, f80_tiny(r));
}

// FSUBP ST(1),ST(0) and FDIVP ST(1),ST(0) by their encodings (DE E9, DE
// F9): AT&T assemblers swap the operands of the mnemonics.
#define X87_BINOP(name, insn)                                                  \
  void Model::z__fpx_f80_##name(struct zfxr80 *rop, uint64_t cw, lbits a,      \
                                lbits b) {                                     \
    long double x = lbits_to_f80(a), y = lbits_to_f80(b), r;                   \
    u16 sw;                                                                    \
    {                                                                          \
      HostX87 h(cw);                                                           \
      asm volatile(insn : "=t"(r) : "0"(y), "u"(x) : "st(1)");                 \
      sw = h.status();                                                         \
    }                                                                          \
    x87_ret(rop, cw, sw, r);                                                   \
  }

X87_BINOP(add, "faddp")
X87_BINOP(sub, ".byte 0xde, 0xe9")
X87_BINOP(mul, "fmulp")
X87_BINOP(div, ".byte 0xde, 0xf9")

// ST(0) := op ST(0)
#define X87_UNOP(name, insn)                                                   \
  void Model::z__fpx_f80_##name(struct zfxr80 *rop, uint64_t cw, lbits a) {    \
    long double r = lbits_to_f80(a);                                           \
    u16 sw;                                                                    \
    {                                                                          \
      HostX87 h(cw);                                                           \
      asm volatile(insn : "+t"(r));                                            \
      sw = h.status();                                                         \
    }                                                                          \
    x87_ret(rop, cw, sw, r);                                                   \
  }

X87_UNOP(sqrt, "fsqrt")
X87_UNOP(sin, "fsin")
X87_UNOP(cos, "fcos")
X87_UNOP(2xm1, "f2xm1")
X87_UNOP(round, "frndint")

void Model::z__f80_abs(lbits *rop, lbits a) {
  f80_to_lbits(rop, fabsl(lbits_to_f80(a)));
}

void Model::z__f80_chs(lbits *rop, lbits a) {
  f80_to_lbits(rop, -lbits_to_f80(a));
}

// FUCOM (quiet) and FCOM (signaling) of ST(0) = a with ST(1) = b; the
// result is in C3, C2 and C0.
static struct zfxrcmp f80_compare(u64 cw, lbits a, lbits b, bool signaling) {
  long double x = lbits_to_f80(a), y = lbits_to_f80(b);
  u16 sw;
  {
    HostX87 h(cw);
    if (signaling)
      asm volatile("fcom %%st(1)" : : "t"(x), "u"(y));
    else
      asm volatile("fucom %%st(1)" : : "t"(x), "u"(y));
    sw = h.status();
  }
  struct zfxrcmp out;
  switch (sw & 0x4500) {
    case 0x0000: out.zr = zFP_GT; break;
    case 0x0100: out.zr = zFP_LT; break;
    case 0x4000: out.zr = zFP_EQ; break;
    default: out.zr = zFP_UNORDERED; break;
  }
  out.zf = x87_status(sw, cw, false);
  return out;
}

struct zfxrcmp Model::z__fpx_f80_compare(uint64_t cw, lbits a, lbits b) {
  return f80_compare(cw, a, b, false);
}

struct zfxrcmp Model::z__fpx_f80_compare_sig(uint64_t cw, lbits a, lbits b) {
  return f80_compare(cw, a, b, true);
}

// FLD m32fp/m64fp and FILD m16int/m32int/m64int
#define X87_LOAD(name, ctype, insn)                                            \
  void Model::z__fpx_f80_##name(struct zfxr80 *rop, uint64_t cw, u64 a) {      \
    ctype v;                                                                   \
    memcpy(&v, &a, sizeof v);                                                  \
    long double r;                                                             \
    u16 sw;                                                                    \
    {                                                                          \
      HostX87 h(cw);                                                           \
      asm volatile(insn " %1" : "=t"(r) : "m"(v));                             \
      sw = h.status();                                                         \
    }                                                                          \
    x87_ret(rop, cw, sw, r);                                                   \
  }

X87_LOAD(from_f32, u32, "flds")
X87_LOAD(from_f64, u64, "fldl")
X87_LOAD(from_int16, u16, "filds")
X87_LOAD(from_int32, u32, "fildl")
X87_LOAD(from_int64, u64, "fildll")

static bool f32_tiny(u32 v) { return (v & 0x7F800000) == 0 && (v & 0x7FFFFF) != 0; }
static bool f64_tiny(u64 v) {
  return (v & 0x7FF0000000000000ull) == 0 && (v & 0xFFFFFFFFFFFFFull) != 0;
}

// FST m32fp/m64fp, FIST m16int/m32int/m64int and FISTTP: "the integer
// indefinite" for an invalid operation, as the host stores it masked.
#define X87_STORE(name, rtype, ctype, insn, tiny)                              \
  struct rtype Model::z__fpx_f80_##name(uint64_t cw, lbits a) {                \
    long double x = lbits_to_f80(a);                                           \
    ctype v;                                                                   \
    u16 sw;                                                                    \
    {                                                                          \
      HostX87 h(cw);                                                           \
      asm volatile(insn " %0" : "=m"(v) : "t"(x) : "st");                      \
      sw = h.status();                                                         \
    }                                                                          \
    struct rtype out;                                                          \
    out.zr = (u64)v;                                                           \
    out.zf = x87_status(sw, cw, tiny);                                         \
    return out;                                                                \
  }

X87_STORE(to_f32, zfxr32, u32, "fstps", f32_tiny(v))
X87_STORE(to_f64, zfxr64, u64, "fstpl", f64_tiny(v))
X87_STORE(to_int16, zfxr16, u16, "fistps", false)
X87_STORE(to_int32, zfxr32, u32, "fistpl", false)
X87_STORE(to_int64, zfxr64, u64, "fistpll", false)
X87_STORE(to_int16_trunc, zfxr16, u16, "fisttps", false)
X87_STORE(to_int32_trunc, zfxr32, u32, "fisttpl", false)
X87_STORE(to_int64_trunc, zfxr64, u64, "fisttpll", false)

// FLDZ, FLD1 and the constants, which the processor rounds per RC (SDM
// Vol.1 §8.3.8).
#define X87_CONST(name, insn)                                                  \
  void Model::z__fpx_f80_##name(struct zfxr80 *rop, uint64_t cw) {             \
    long double r;                                                             \
    u16 sw;                                                                    \
    {                                                                          \
      HostX87 h(cw);                                                           \
      asm volatile(insn : "=t"(r));                                            \
      sw = h.status();                                                         \
    }                                                                          \
    x87_ret(rop, cw, sw, r);                                                   \
  }

X87_CONST(zzero, "fldz")
X87_CONST(one, "fld1")
X87_CONST(log2_10, "fldl2t")
X87_CONST(log2_e, "fldl2e")
X87_CONST(pi, "fldpi")
X87_CONST(log10_2, "fldlg2")
X87_CONST(ln_2, "fldln2")

// ST(1) op ST(0), popped: FYL2X, FYL2XP1 and FPATAN of (a = ST(1), b =
// ST(0)).
#define X87_POPOP(name, insn)                                                  \
  void Model::z__fpx_f80_##name(struct zfxr80 *rop, uint64_t cw, lbits a,      \
                                lbits b) {                                     \
    long double y = lbits_to_f80(a), x = lbits_to_f80(b), r;                   \
    u16 sw;                                                                    \
    {                                                                          \
      HostX87 h(cw);                                                           \
      asm volatile(insn : "=t"(r) : "0"(x), "u"(y) : "st(1)");                 \
      sw = h.status();                                                         \
    }                                                                          \
    x87_ret(rop, cw, sw, r);                                                   \
  }

X87_POPOP(yl2x, "fyl2x")
X87_POPOP(yl2xp1, "fyl2xp1")
X87_POPOP(atan2, "fpatan")

// FPTAN: tan(ST(0)) replaces ST(0), and 1.0 is pushed (the model pushes
// __f80_one).
void Model::z__fpx_f80_tan(struct zfxr80 *rop, uint64_t cw, lbits a) {
  long double x = lbits_to_f80(a), one, t;
  u16 sw;
  {
    HostX87 h(cw);
    asm volatile("fptan" : "=t"(one), "=u"(t) : "0"(x));
    sw = h.status();
  }
  x87_ret(rop, cw, sw, t);
}

// FSCALE: ST(0) * 2^trunc(ST(1)) of (a = ST(0), b = ST(1)).
void Model::z__fpx_f80_scale(struct zfxr80 *rop, uint64_t cw, lbits a, lbits b) {
  long double x = lbits_to_f80(a), y = lbits_to_f80(b), r;
  u16 sw;
  {
    HostX87 h(cw);
    asm volatile("fscale" : "=t"(r) : "0"(x), "u"(y));
    sw = h.status();
  }
  x87_ret(rop, cw, sw, r);
}

// FXTRACT: the exponent replaces ST(0) and the significand is pushed.
static void f80_extract(struct zfxr80 *rop, u64 cw, lbits a, bool exponent) {
  long double x = lbits_to_f80(a), sig, exp;
  u16 sw;
  {
    HostX87 h(cw);
    asm volatile("fxtract" : "=t"(sig), "=u"(exp) : "0"(x));
    sw = h.status();
  }
  x87_ret(rop, cw, sw, exponent ? exp : sig);
}

void Model::z__fpx_f80_extract_exponent(struct zfxr80 *rop, uint64_t cw, lbits a) {
  f80_extract(rop, cw, a, true);
}

void Model::z__fpx_f80_extract_significand(struct zfxr80 *rop, uint64_t cw, lbits a) {
  f80_extract(rop, cw, a, false);
}

// FBLD and FBSTP.
void Model::z__fpx_f80_from_bcd(struct zfxr80 *rop, uint64_t cw, lbits a) {
  u8 bcd[10];
  bits_to_bytes(a, bcd, 10);
  long double r;
  u16 sw;
  {
    HostX87 h(cw);
    asm volatile("fbld %1" : "=t"(r) : "m"(bcd));
    sw = h.status();
  }
  x87_ret(rop, cw, sw, r);
}

void Model::z__fpx_f80_to_bcd(struct zfxr80 *rop, uint64_t cw, lbits a) {
  long double x = lbits_to_f80(a);
  u8 bcd[10];
  u16 sw;
  {
    HostX87 h(cw);
    asm volatile("fbstp %0" : "=m"(bcd) : "t"(x) : "st");
    sw = h.status();
  }
  bytes_to_bits(&rop->zr, bcd, 10, 80);
  rop->zf = x87_status(sw, cw, false);
}

// FPREM and FPREM1, exactly as their Operation (SDM Vol.2A):
//
//   D := exponent(ST(0)) – exponent(ST(1));
//   IF D < 64
//     Q := ST(0) / ST(1) truncated toward zero (FPREM), or rounded to the
//          nearest integer, ties to even (FPREM1);
//     ST(0) := ST(0) – (ST(1) ∗ Q); C2 := 0; C0, C3, C1 := Q2, Q1, Q0;
//   ELSE
//     C2 := 1;
//     N := An implementation-dependent number between 32 and 63;
//     QQ := (ST(0) / ST(1)) / 2^(D − N) truncated toward zero (both);
//     ST(0) := ST(0) – (ST(1) ∗ QQ ∗ 2^(D − N));
//
// N = 32 + D mod 32 on both vendors: the APM's rule ("N = 32 + (ExpDiff
// mod 32)", Vol.5 FPREM and FPREM1, Action) and, for Intel, the model's
// choice of the implementation-dependent N.  The computation is on the
// 64-bit significands, so it is exact, whatever the rounding control (the
// "exact result" of the Description); a host fmodl or remainderl would
// loop to the complete remainder instead.  The exponent of a denormal
// operand is that of its normalized significand, and the result is
// normalized, or denormal where its exponent requires; a pseudo-denormal
// dividend that is the result (|ST(0)| < |ST(1)|) comes back with
// exponent 1: pseudo-denormals "are handled correctly, considering the
// biased exponent as 1" (SDM Vol.1 §8.2.2), "the processor accepts
// pseudo-denormal source operands but it does not produce pseudo-denormal
// results" (APM Vol.1 §6.3.3.3).
//
// The special operands follow Table 3-33 (FPREM) and 3-34 (FPREM1): an
// unsupported format, an infinite dividend or a zero divisor give the
// indefinite (#IA); a NaN, the QNaN that Vol.1 Table 4-8 selects (as in
// Bochs, with a tie of significands, which the SDM does not decide and the
// APM leaves undefined (Vol.1 Table 6-7, note 4), going to the positive
// NaN); a zero dividend or an infinite divisor give ST(0).
//
// Returns the result in bits 79..0 and Q0, Q1, Q2 and C2 in bits 80..83,
// all zero for a NaN result, which has no quotient.
static void f80_prem(lbits *rop, lbits a, lbits b, bool nearest) {
  u8 bytes[11] = {};
  u64 ma, mb;
  u16 sea, seb;
  bits_to_bytes(a, bytes, 10);
  memcpy(&ma, bytes, 8);
  memcpy(&sea, bytes + 8, 2);
  bits_to_bytes(b, bytes, 10);
  memcpy(&mb, bytes, 8);
  memcpy(&seb, bytes + 8, 2);
  int ea = sea & 0x7FFF, eb = seb & 0x7FFF;
  bool sign = sea >> 15;

  u64 m = 0;
  u16 se = 0;
  unsigned cc = 0;  // Q0, Q1, Q2, C2
  auto unsupported = [](int e, u64 s) { return e != 0 && !(s >> 63); };
  auto is_nan = [](int e, u64 s) { return e == 0x7FFF && (s << 1) != 0; };
  auto finish = [&] {
    memcpy(bytes, &m, 8);
    memcpy(bytes + 8, &se, 2);
    bytes[10] = u8(cc);
    bytes_to_bits(rop, bytes, 11, 84);
  };
  if (unsupported(ea, ma) || unsupported(eb, mb) ||
      (!is_nan(ea, ma) && !is_nan(eb, mb) &&
       (ea == 0x7FFF || (eb == 0 && mb == 0)))) {
    m = 0xC000000000000000ull;  // the real indefinite
    se = 0xFFFF;
    return finish();
  }
  if (is_nan(ea, ma) || is_nan(eb, mb)) {
    bool a_snan = is_nan(ea, ma) && !(ma >> 62 & 1);
    bool b_snan = is_nan(eb, mb) && !(mb >> 62 & 1);
    bool take_a;
    if (is_nan(ea, ma) && is_nan(eb, mb) && a_snan == b_snan) {
      u64 qa = ma | 0xC000000000000000ull, qb = mb | 0xC000000000000000ull;
      take_a = qa != qb ? qa > qb : sea < seb;
    } else {
      // One NaN, or an SNaN and a QNaN: the QNaN.
      take_a = is_nan(ea, ma) && !(a_snan && is_nan(eb, mb));
    }
    m = (take_a ? ma : mb) | 0xC000000000000000ull;
    se = take_a ? sea : seb;
    return finish();
  }

  // Finite operands, ST(1) nonzero: sig * 2^(exp - 16383 - 63) with the
  // significand normalized, the exponent of a denormal below 1.
  auto normalize = [](int &e, u64 &s) {
    if (e == 0 && s != 0) {
      int shift = __builtin_clzll(s);
      s <<= shift;
      e = 1 - shift;
    }
  };
  unsigned __int128 rem;
  int ebase;  // the exponent of rem's units, as of a significand
  bool negate = false;
  if (ea == 0 && ma == 0) {
    rem = 0;
    ebase = 1;
  } else if (eb == 0x7FFF) {
    normalize(ea, ma);
    rem = ma;
    ebase = ea;
  } else {
    normalize(ea, ma);
    normalize(eb, mb);
    int d = ea - eb;
    if (d >= 64) {
      int n = 32 + d % 32;
      rem = ((unsigned __int128)ma << n) % mb;
      ebase = ea - n;
      cc = 8;
    } else if (d < 0) {
      // |ST(0)| < |ST(1)|: Q = 0, but FPREM1 rounds a quotient above 1/2
      // (D = -1 and ma > mb) to 1.
      rem = ma;
      ebase = ea;
      if (nearest && d == -1 && ma > mb) {
        rem = ((unsigned __int128)mb << 1) - ma;
        negate = true;
        cc = 1;
      }
    } else {
      unsigned __int128 num = (unsigned __int128)ma << d;
      u64 q = u64(num / mb);
      rem = num % mb;
      ebase = eb;
      if (nearest && (2 * rem > mb || (2 * rem == mb && (q & 1)))) {
        q++;
        rem = mb - rem;
        negate = true;
      }
      cc = unsigned(q & 7);
    }
  }
  // "When the result is 0, its sign is the same as that of the dividend."
  bool rsign = rem != 0 && negate ? !sign : sign;
  u64 r = u64(rem);
  if (r == 0) {
    m = 0;
    se = u16(rsign << 15);
  } else {
    int shift = __builtin_clzll(r);
    int e = ebase - shift;
    if (e >= 1) {
      m = r << shift;
      se = u16(rsign << 15 | e);
    } else {
      // A denormal: the result is a multiple of the smallest one.
      m = ebase >= 1 ? r << (ebase - 1) : r >> (1 - ebase);
      se = u16(rsign << 15);
    }
  }
  finish();
}

// The result is f80_prem's; the status, which does not depend on how far
// a partial step reduces, the host's.
static void f80_prem_status(struct zfxr84 *rop, u64 cw, lbits a, lbits b, bool nearest) {
  f80_prem(&rop->zr, a, b, nearest);
  long double x = lbits_to_f80(a), y = lbits_to_f80(b), r;
  u16 sw;
  {
    HostX87 h(cw);
    if (nearest)
      asm volatile("fprem1" : "=t"(r) : "0"(x), "u"(y));
    else
      asm volatile("fprem" : "=t"(r) : "0"(x), "u"(y));
    sw = h.status();
  }
  u8 bytes[10];
  bits_to_bytes(rop->zr, bytes, 10);
  long double res;
  memcpy(&res, bytes, 10);
  // C1 is Q0 (bit 80), not a rounding direction: the result is exact.
  rop->zf = x87_status(sw & ~0x0200, cw, f80_tiny(res));
}

void Model::z__fpx_f80_prem(struct zfxr84 *rop, uint64_t cw, lbits a, lbits b) {
  f80_prem_status(rop, cw, a, b, false);
}

void Model::z__fpx_f80_prem1(struct zfxr84 *rop, uint64_t cw, lbits a, lbits b) {
  f80_prem_status(rop, cw, a, b, true);
}

enum zFPClass Model::z__f80_classify(lbits a) {
  long double val = lbits_to_f80(a);
  int cl = std::fpclassify(val);
  switch (cl) {
    case FP_NAN: return zFP_NaN;
    case FP_INFINITE: return zFP_Infinity;
    case FP_ZERO: return zFP_Zero;
    case FP_SUBNORMAL: return zFP_Denormal;
    case FP_NORMAL: return zFP_Normal;
    default: return zFP_Unsupported;
  }
}

// =========================================================================
// RDTSC
// =========================================================================

u64 Model::z__rdtsc(unit) {
  // In system mode, return a simulated TSC. The tsc counter is
  // incremented by the main loop (once per step), so it tracks
  // instruction count. This ensures timer calibration (comparing TSC
  // deltas against PIT intervals) produces consistent results.
  if (zsystem_mode)
    return tsc;
  return __rdtsc();
}

// =========================================================================
// RDRAND / RDSEED
// =========================================================================

struct ztuple_z8z5bv64zCz0z5bv1z9 Model::z__rdrand64(unit) {
  unsigned long long val;
  int ok;
  if (deterministic_rand_enabled()) {
    val = deterministic_rand64();
    ok = 1;
  } else {
    ok = _rdrand64_step(&val);
  }
  struct ztuple_z8z5bv64zCz0z5bv1z9 result;
  result.ztup0 = val;
  result.ztup1 = ok ? 1 : 0;
  return result;
}

struct ztuple_z8z5bv64zCz0z5bv1z9 Model::z__rdseed64(unit) {
  unsigned long long val;
  int ok;
  if (deterministic_rand_enabled()) {
    val = deterministic_rand64();
    ok = 1;
  } else {
    ok = _rdseed64_step(&val);
  }
  struct ztuple_z8z5bv64zCz0z5bv1z9 result;
  result.ztup0 = val;
  result.ztup1 = ok ? 1 : 0;
  return result;
}

// =========================================================================
// Software interrupt (INT n) — stub for user mode
// =========================================================================

unit Model::z__software_interrupt(u64 vec) {
  // In user mode, INT 0x80 was the old Linux syscall interface.
  // For now, just raise a fault exception.
  current_exception->kind = Kind_zFault;
  current_exception->variants.zFault.ztup0 = (i64)vec;
  current_exception->variants.zFault.ztup1 = 0;
  have_exception = true;
  return UNIT;
}

// =========================================================================
// WAIT/FWAIT — no-op in user mode
// =========================================================================

unit Model::z__wait(unit) {
  return UNIT;
}

// =========================================================================
// SYSCALL — handled externally by the emulator run loop
// =========================================================================

unit Model::z__syscall(u64 rip, u64 rflags) {
  // SYSCALL ABI: RCX = return address (next instruction), R11 = saved RFLAGS
  // rip is the address of the SYSCALL instruction itself;
  // zdecode_pos points past it (next instruction address).
  (void)rip;
  zGPR.data[1] = zdecode_pos;  // RCX = next instruction
  zGPR.data[11] = rflags;    // R11 = RFLAGS

  // Advance RIP past the SYSCALL instruction.
  zRIP = zdecode_pos;

  // Signal to the run loop that a syscall happened.
  zsystem_state = zSysSyscall;
  return UNIT;
}

// =========================================================================
// FMA (fused multiply-add) primitives
// =========================================================================

struct zfpr32 Model::z__fpe_f32_fmadd(uint64_t zmxcsr, u64 a, u64 b, u64 c) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(host_has_fma() ? native_vfmadd213ss(a, b, c, GUEST_MXCSR)
                            : soft_fma_flags(a, b, c, false, false, FMT32, GUEST_MXCSR));
    a = f32_daz_bits(a, mxcsr_state.mxcsr);
    b = f32_daz_bits(b, mxcsr_state.mxcsr);
    c = f32_daz_bits(c, mxcsr_state.mxcsr);
    float fa;
    float fb;
    float fc;
    memcpy(&fa, &a, 4);
    memcpy(&fb, &b, 4);
    memcpy(&fc, &c, 4);
    SYNC_MXCSR_RC();
    float fr = f32_ftz(fmaf(fa, fb, fc), mxcsr_state.mxcsr);
    u32 r;
    memcpy(&r, &fr, 4);
    return r;
  }();
  return fp_leave<struct zfpr32>(mxcsr_state, zr_);
}

struct zfpr32 Model::z__fpe_f32_fmsub(uint64_t zmxcsr, u64 a, u64 b, u64 c) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(host_has_fma() ? native_vfmsub213ss(a, b, c, GUEST_MXCSR)
                            : soft_fma_flags(a, b, c, false, true, FMT32, GUEST_MXCSR));
    a = f32_daz_bits(a, mxcsr_state.mxcsr);
    b = f32_daz_bits(b, mxcsr_state.mxcsr);
    c = f32_daz_bits(c, mxcsr_state.mxcsr);
    float fa;
    float fb;
    float fc;
    memcpy(&fa, &a, 4);
    memcpy(&fb, &b, 4);
    memcpy(&fc, &c, 4);
    SYNC_MXCSR_RC();
    float fr = f32_ftz(fmaf(fa, fb, -fc), mxcsr_state.mxcsr);
    u32 r;
    memcpy(&r, &fr, 4);
    return r;
  }();
  return fp_leave<struct zfpr32>(mxcsr_state, zr_);
}

struct zfpr32 Model::z__fpe_f32_fnmadd(uint64_t zmxcsr, u64 a, u64 b, u64 c) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(host_has_fma() ? native_vfnmadd213ss(a, b, c, GUEST_MXCSR)
                            : soft_fma_flags(a, b, c, true, false, FMT32, GUEST_MXCSR));
    a = f32_daz_bits(a, mxcsr_state.mxcsr);
    b = f32_daz_bits(b, mxcsr_state.mxcsr);
    c = f32_daz_bits(c, mxcsr_state.mxcsr);
    float fa;
    float fb;
    float fc;
    memcpy(&fa, &a, 4);
    memcpy(&fb, &b, 4);
    memcpy(&fc, &c, 4);
    SYNC_MXCSR_RC();
    float fr = f32_ftz(fmaf(-fa, fb, fc), mxcsr_state.mxcsr);
    u32 r;
    memcpy(&r, &fr, 4);
    return r;
  }();
  return fp_leave<struct zfpr32>(mxcsr_state, zr_);
}

struct zfpr32 Model::z__fpe_f32_fnmsub(uint64_t zmxcsr, u64 a, u64 b, u64 c) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(host_has_fma() ? native_vfnmsub213ss(a, b, c, GUEST_MXCSR)
                            : soft_fma_flags(a, b, c, true, true, FMT32, GUEST_MXCSR));
    a = f32_daz_bits(a, mxcsr_state.mxcsr);
    b = f32_daz_bits(b, mxcsr_state.mxcsr);
    c = f32_daz_bits(c, mxcsr_state.mxcsr);
    float fa;
    float fb;
    float fc;
    memcpy(&fa, &a, 4);
    memcpy(&fb, &b, 4);
    memcpy(&fc, &c, 4);
    SYNC_MXCSR_RC();
    float fr = f32_ftz(fmaf(-fa, fb, -fc), mxcsr_state.mxcsr);
    u32 r;
    memcpy(&r, &fr, 4);
    return r;
  }();
  return fp_leave<struct zfpr32>(mxcsr_state, zr_);
}

struct zfpr64 Model::z__fpe_f64_fmadd(uint64_t zmxcsr, u64 a, u64 b, u64 c) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(host_has_fma() ? native_vfmadd213sd(a, b, c, GUEST_MXCSR)
                            : soft_fma_flags(a, b, c, false, false, FMT64, GUEST_MXCSR));
    a = f64_daz_bits(a, mxcsr_state.mxcsr);
    b = f64_daz_bits(b, mxcsr_state.mxcsr);
    c = f64_daz_bits(c, mxcsr_state.mxcsr);
    double fa;
    double fb;
    double fc;
    memcpy(&fa, &a, 8);
    memcpy(&fb, &b, 8);
    memcpy(&fc, &c, 8);
    SYNC_MXCSR_RC();
    double fr = f64_ftz(fma(fa, fb, fc), mxcsr_state.mxcsr);
    u64 r;
    memcpy(&r, &fr, 8);
    return r;
  }();
  return fp_leave<struct zfpr64>(mxcsr_state, zr_);
}

struct zfpr64 Model::z__fpe_f64_fmsub(uint64_t zmxcsr, u64 a, u64 b, u64 c) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(host_has_fma() ? native_vfmsub213sd(a, b, c, GUEST_MXCSR)
                            : soft_fma_flags(a, b, c, false, true, FMT64, GUEST_MXCSR));
    a = f64_daz_bits(a, mxcsr_state.mxcsr);
    b = f64_daz_bits(b, mxcsr_state.mxcsr);
    c = f64_daz_bits(c, mxcsr_state.mxcsr);
    double fa;
    double fb;
    double fc;
    memcpy(&fa, &a, 8);
    memcpy(&fb, &b, 8);
    memcpy(&fc, &c, 8);
    SYNC_MXCSR_RC();
    double fr = f64_ftz(fma(fa, fb, -fc), mxcsr_state.mxcsr);
    u64 r;
    memcpy(&r, &fr, 8);
    return r;
  }();
  return fp_leave<struct zfpr64>(mxcsr_state, zr_);
}

struct zfpr64 Model::z__fpe_f64_fnmadd(uint64_t zmxcsr, u64 a, u64 b, u64 c) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(host_has_fma() ? native_vfnmadd213sd(a, b, c, GUEST_MXCSR)
                            : soft_fma_flags(a, b, c, true, false, FMT64, GUEST_MXCSR));
    a = f64_daz_bits(a, mxcsr_state.mxcsr);
    b = f64_daz_bits(b, mxcsr_state.mxcsr);
    c = f64_daz_bits(c, mxcsr_state.mxcsr);
    double fa;
    double fb;
    double fc;
    memcpy(&fa, &a, 8);
    memcpy(&fb, &b, 8);
    memcpy(&fc, &c, 8);
    SYNC_MXCSR_RC();
    double fr = f64_ftz(fma(-fa, fb, fc), mxcsr_state.mxcsr);
    u64 r;
    memcpy(&r, &fr, 8);
    return r;
  }();
  return fp_leave<struct zfpr64>(mxcsr_state, zr_);
}

struct zfpr64 Model::z__fpe_f64_fnmsub(uint64_t zmxcsr, u64 a, u64 b, u64 c) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(host_has_fma() ? native_vfnmsub213sd(a, b, c, GUEST_MXCSR)
                            : soft_fma_flags(a, b, c, true, true, FMT64, GUEST_MXCSR));
    a = f64_daz_bits(a, mxcsr_state.mxcsr);
    b = f64_daz_bits(b, mxcsr_state.mxcsr);
    c = f64_daz_bits(c, mxcsr_state.mxcsr);
    double fa;
    double fb;
    double fc;
    memcpy(&fa, &a, 8);
    memcpy(&fb, &b, 8);
    memcpy(&fc, &c, 8);
    SYNC_MXCSR_RC();
    double fr = f64_ftz(fma(-fa, fb, -fc), mxcsr_state.mxcsr);
    u64 r;
    memcpy(&r, &fr, 8);
    return r;
  }();
  return fp_leave<struct zfpr64>(mxcsr_state, zr_);
}

// =========================================================================
// BF16 dot product: dest += make_fp32(src1_hi)*make_fp32(src2_hi)
//                        + make_fp32(src1_lo)*make_fp32(src2_lo)
// Per SDM: always RNE, DAZ in, FTZ out, MXCSR not consulted.
// =========================================================================

struct zfpr32 Model::z__fpe_vdpbf16ps_elem(uint64_t zmxcsr, u64 dst, u64 src1, u64 src2) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    // Extract BF16 pairs from dword operands
    auto make_fp32 = [](u16 bf16) -> float {
      u32 bits = (u32)bf16 << 16;
      float f;
      memcpy(&f, &bits, 4);
      // DAZ: if denormal, flush to zero (preserve sign)
      if ((bits & 0x7F800000) == 0 && (bits & 0x007FFFFF) != 0) {
        bits &= 0x80000000;
        memcpy(&f, &bits, 4);
      }
      return f;
    };

    u16 s1_lo = (u16)(src1 & 0xFFFF);
    u16 s1_hi = (u16)((src1 >> 16) & 0xFFFF);
    u16 s2_lo = (u16)(src2 & 0xFFFF);
    u16 s2_hi = (u16)((src2 >> 16) & 0xFFFF);

    float fd;
    memcpy(&fd, &dst, 4);
    // DAZ on accumulator input
    u32 dst_bits = (u32)dst;
    if ((dst_bits & 0x7F800000) == 0 && (dst_bits & 0x007FFFFF) != 0) {
      dst_bits &= 0x80000000;
      memcpy(&fd, &dst_bits, 4);
    }

    // Force RNE rounding
    fesetround(FE_TONEAREST);

    // Two multiply-accumulates (not fused per SDM — separate mul + add)
    float p_hi = make_fp32(s1_hi) * make_fp32(s2_hi);
    float p_lo = make_fp32(s1_lo) * make_fp32(s2_lo);
    float result = fd + p_hi + p_lo;

    // FTZ on result
    u32 r;
    memcpy(&r, &result, 4);
    if ((r & 0x7F800000) == 0 && (r & 0x007FFFFF) != 0)
      r &= 0x80000000;
    return r;
  }();
  return fp_leave<struct zfpr32>(mxcsr_state, zr_);
}

// =========================================================================
// Unsigned integer ↔ float conversions
// =========================================================================

struct zfpr32 Model::z__fpe_f32_to_uint32_trunc(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(fp_to_int_range_flags(a, FMT32, true, 0, 4294967296.0L, GUEST_MXCSR));
    float fa;
    memcpy(&fa, &a, 4);
    if (std::isnan(fa) || fa < 0.0f || fa >= 4294967296.0f) return 0xFFFFFFFF;
    return (u32)fa;
  }();
  return fp_leave<struct zfpr32>(mxcsr_state, zr_);
}

struct zfpr32 Model::z__fpe_f32_to_uint32(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(fp_to_int_range_flags(a, FMT32, false, 0, 4294967296.0L, GUEST_MXCSR));
    float fa;
    memcpy(&fa, &a, 4);
    SYNC_MXCSR_RC();
    float rounded = rintf(fa);
    if (std::isnan(rounded) || rounded < 0.0f || rounded >= 4294967296.0f) return 0xFFFFFFFF;
    return (u32)rounded;
  }();
  return fp_leave<struct zfpr32>(mxcsr_state, zr_);
}

struct zfpr64 Model::z__fpe_f32_to_uint64_trunc(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(fp_to_int_range_flags(a, FMT32, true, 0, 18446744073709551616.0L, GUEST_MXCSR));
    float fa;
    memcpy(&fa, &a, 4);
    if (std::isnan(fa) || fa < 0.0f || fa >= 18446744073709551616.0f) return 0xFFFFFFFFFFFFFFFF;
    return (u64)fa;
  }();
  return fp_leave<struct zfpr64>(mxcsr_state, zr_);
}

struct zfpr64 Model::z__fpe_f32_to_uint64(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(fp_to_int_range_flags(a, FMT32, false, 0, 18446744073709551616.0L, GUEST_MXCSR));
    float fa;
    memcpy(&fa, &a, 4);
    SYNC_MXCSR_RC();
    float rounded = rintf(fa);
    if (std::isnan(rounded) || rounded < 0.0f || rounded >= 18446744073709551616.0f) return 0xFFFFFFFFFFFFFFFF;
    return (u64)rounded;
  }();
  return fp_leave<struct zfpr64>(mxcsr_state, zr_);
}

struct zfpr32 Model::z__fpe_f64_to_uint32_trunc(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(fp_to_int_range_flags(a, FMT64, true, 0, 4294967296.0L, GUEST_MXCSR));
    double fa;
    memcpy(&fa, &a, 8);
    if (std::isnan(fa) || fa < 0.0 || fa >= 4294967296.0) return 0xFFFFFFFF;
    return (u32)fa;
  }();
  return fp_leave<struct zfpr32>(mxcsr_state, zr_);
}

struct zfpr32 Model::z__fpe_f64_to_uint32(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(fp_to_int_range_flags(a, FMT64, false, 0, 4294967296.0L, GUEST_MXCSR));
    double fa;
    memcpy(&fa, &a, 8);
    SYNC_MXCSR_RC();
    double rounded = rint(fa);
    if (std::isnan(rounded) || rounded < 0.0 || rounded >= 4294967296.0) return 0xFFFFFFFF;
    return (u32)rounded;
  }();
  return fp_leave<struct zfpr32>(mxcsr_state, zr_);
}

struct zfpr64 Model::z__fpe_f64_to_uint64_trunc(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(fp_to_int_range_flags(a, FMT64, true, 0, 18446744073709551616.0L, GUEST_MXCSR));
    double fa;
    memcpy(&fa, &a, 8);
    if (std::isnan(fa) || fa < 0.0 || fa >= 18446744073709551616.0) return 0xFFFFFFFFFFFFFFFF;
    return (u64)fa;
  }();
  return fp_leave<struct zfpr64>(mxcsr_state, zr_);
}

struct zfpr64 Model::z__fpe_f64_to_uint64(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(fp_to_int_range_flags(a, FMT64, false, 0, 18446744073709551616.0L, GUEST_MXCSR));
    double fa;
    memcpy(&fa, &a, 8);
    SYNC_MXCSR_RC();
    double rounded = rint(fa);
    if (std::isnan(rounded) || rounded < 0.0 || rounded >= 18446744073709551616.0) return 0xFFFFFFFFFFFFFFFF;
    return (u64)rounded;
  }();
  return fp_leave<struct zfpr64>(mxcsr_state, zr_);
}

struct zfpr32 Model::z__fpe_uint32_to_f32(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(int_to_fp_flags((long double)(u32)a, FMT32, GUEST_MXCSR));
    SYNC_MXCSR_RC();
    float fr = (float)(u32)a;
    u32 r;
    memcpy(&r, &fr, 4);
    return r;
  }();
  return fp_leave<struct zfpr32>(mxcsr_state, zr_);
}

struct zfpr32 Model::z__fpe_uint64_to_f32(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(int_to_fp_flags((long double)(u64)a, FMT32, GUEST_MXCSR));
    SYNC_MXCSR_RC();
    float fr = (float)(u64)a;
    u32 r;
    memcpy(&r, &fr, 4);
    return r;
  }();
  return fp_leave<struct zfpr32>(mxcsr_state, zr_);
}

struct zfpr64 Model::z__fpe_uint32_to_f64(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(int_to_fp_flags((long double)(u32)a, FMT64, GUEST_MXCSR));
    double fr = (double)(u32)a;
    u64 r;
    memcpy(&r, &fr, 8);
    return r;
  }();
  return fp_leave<struct zfpr64>(mxcsr_state, zr_);
}

struct zfpr64 Model::z__fpe_uint64_to_f64(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(int_to_fp_flags((long double)(u64)a, FMT64, GUEST_MXCSR));
    SYNC_MXCSR_RC();
    double fr = (double)(u64)a;
    u64 r;
    memcpy(&r, &fr, 8);
    return r;
  }();
  return fp_leave<struct zfpr64>(mxcsr_state, zr_);
}

// =========================================================================
// AVX-512 FP math: VSCALEF, VGETEXP, VRCP14, VRSQRT14
// =========================================================================

// VSCALEF: result = src1 * 2^(floor(src2))
struct zfpr32 Model::z__fpe_f32_scalef(uint64_t zmxcsr, u64 a, u64 b) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(scalef_flags(a, b, FMT32, GUEST_MXCSR));
    float fa;
    float fb;
    memcpy(&fa, &a, 4);
    memcpy(&fb, &b, 4);
    float result = fa * powf(2.0f, floorf(fb));
    u32 r;
    memcpy(&r, &result, 4);
    return r;
  }();
  return fp_leave<struct zfpr32>(mxcsr_state, zr_);
}

struct zfpr64 Model::z__fpe_f64_scalef(uint64_t zmxcsr, u64 a, u64 b) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(scalef_flags(a, b, FMT64, GUEST_MXCSR));
    double da;
    double db;
    memcpy(&da, &a, 8);
    memcpy(&db, &b, 8);
    double result = da * pow(2.0, floor(db));
    memcpy(&a, &result, 8);
    return a;
  }();
  return fp_leave<struct zfpr64>(mxcsr_state, zr_);
}

// VGETEXP: extract unbiased exponent as FP value
struct zfpr32 Model::z__fpe_f32_getexp(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    {
      u32 flags = 0;
      fp_operand_flags({a}, FMT32, GUEST_MXCSR, &flags);
      RAISE_FP(flags);
    }
    float fa;
    memcpy(&fa, &a, 4);
    if (fa == 0.0f || fa == -0.0f) {
      float r = -INFINITY;
      u32 rr;
      memcpy(&rr, &r, 4);
      return rr;
    }
    if (std::isinf(fa)) {
      float r = INFINITY;
      u32 rr;
      memcpy(&rr, &r, 4);
      return rr;
    }
    if (std::isnan(fa)) {
      u32 rr;
      memcpy(&rr, &fa, 4);
      return rr;
    }
    int exp;
    frexpf(fabsf(fa), &exp);
    float result = (float)(exp - 1);  // frexp returns [0.5, 1.0) so exp is biased by 1
    u32 r;
    memcpy(&r, &result, 4);
    return r;
  }();
  return fp_leave<struct zfpr32>(mxcsr_state, zr_);
}

struct zfpr64 Model::z__fpe_f64_getexp(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    {
      u32 flags = 0;
      fp_operand_flags({a}, FMT64, GUEST_MXCSR, &flags);
      RAISE_FP(flags);
    }
    double da;
    memcpy(&da, &a, 8);
    if (da == 0.0 || da == -0.0) {
      double r = -INFINITY;
      memcpy(&a, &r, 8);
      return a;
    }
    if (std::isinf(da)) {
      double r = INFINITY;
      memcpy(&a, &r, 8);
      return a;
    }
    if (std::isnan(da))
      return a;  // NaN passthrough
    int exp;
    frexp(fabs(da), &exp);
    double result = (double)(exp - 1);
    memcpy(&a, &result, 8);
    return a;
  }();
  return fp_leave<struct zfpr64>(mxcsr_state, zr_);
}

// VRCP14: approximate reciprocal (host FPU gives better than 14-bit precision)
struct zfpr32 Model::z__fpe_f32_rcp14(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    float fa;
    memcpy(&fa, &a, 4);
    float result = 1.0f / fa;
    u32 r;
    memcpy(&r, &result, 4);
    return r;
  }();
  return fp_leave<struct zfpr32>(mxcsr_state, zr_);
}

struct zfpr64 Model::z__fpe_f64_rcp14(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    double da;
    memcpy(&da, &a, 8);
    double result = 1.0 / da;
    memcpy(&a, &result, 8);
    return a;
  }();
  return fp_leave<struct zfpr64>(mxcsr_state, zr_);
}

// VRSQRT14: approximate reciprocal square root
struct zfpr32 Model::z__fpe_f32_rsqrt14(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    float fa;
    memcpy(&fa, &a, 4);
    float result = 1.0f / sqrtf(fa);
    u32 r;
    memcpy(&r, &result, 4);
    return r;
  }();
  return fp_leave<struct zfpr32>(mxcsr_state, zr_);
}

struct zfpr64 Model::z__fpe_f64_rsqrt14(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    double da;
    memcpy(&da, &a, 8);
    double result = 1.0 / sqrt(da);
    memcpy(&a, &result, 8);
    return a;
  }();
  return fp_leave<struct zfpr64>(mxcsr_state, zr_);
}

// VRCP28: approximate reciprocal (28-bit precision, same as host FPU)
struct zfpr32 Model::z__fpe_f32_rcp28(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    float fa;
    memcpy(&fa, &a, 4);
    float result = 1.0f / fa;
    u32 r;
    memcpy(&r, &result, 4);
    return r;
  }();
  return fp_leave<struct zfpr32>(mxcsr_state, zr_);
}

struct zfpr64 Model::z__fpe_f64_rcp28(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    double da;
    memcpy(&da, &a, 8);
    double result = 1.0 / da;
    memcpy(&a, &result, 8);
    return a;
  }();
  return fp_leave<struct zfpr64>(mxcsr_state, zr_);
}

// VRSQRT28: approximate reciprocal square root (28-bit precision)
struct zfpr32 Model::z__fpe_f32_rsqrt28(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    float fa;
    memcpy(&fa, &a, 4);
    float result = 1.0f / sqrtf(fa);
    u32 r;
    memcpy(&r, &result, 4);
    return r;
  }();
  return fp_leave<struct zfpr32>(mxcsr_state, zr_);
}

struct zfpr64 Model::z__fpe_f64_rsqrt28(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    double da;
    memcpy(&da, &a, 8);
    double result = 1.0 / sqrt(da);
    memcpy(&a, &result, 8);
    return a;
  }();
  return fp_leave<struct zfpr64>(mxcsr_state, zr_);
}

// VEXP2: approximate 2^x
struct zfpr32 Model::z__fpe_f32_exp2(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    float fa;
    memcpy(&fa, &a, 4);
    float result = exp2f(fa);
    u32 r;
    memcpy(&r, &result, 4);
    return r;
  }();
  return fp_leave<struct zfpr32>(mxcsr_state, zr_);
}

struct zfpr64 Model::z__fpe_f64_exp2(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    double da;
    memcpy(&da, &a, 8);
    double result = exp2(da);
    memcpy(&a, &result, 8);
    return a;
  }();
  return fp_leave<struct zfpr64>(mxcsr_state, zr_);
}

// VRNDSCALE: round to 2^-imm8[7:4] (see round_scaled for the imm8 layout)
struct zfpr32 Model::z__fpe_f32_rndscale(uint64_t zmxcsr, u64 a, u64 imm) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(round_flags(a, imm, FMT32, GUEST_MXCSR));
    float fa;
    memcpy(&fa, &a, 4);
    float result = round_scaled(fa, imm, mxcsr_state.mxcsr, 24);
    u32 r;
    memcpy(&r, &result, 4);
    return r;
  }();
  return fp_leave<struct zfpr32>(mxcsr_state, zr_);
}

struct zfpr64 Model::z__fpe_f64_rndscale(uint64_t zmxcsr, u64 a, u64 imm) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(round_flags(a, imm, FMT64, GUEST_MXCSR));
    double da;
    memcpy(&da, &a, 8);
    double result = round_scaled(da, imm, mxcsr_state.mxcsr, 53);
    memcpy(&a, &result, 8);
    return a;
  }();
  return fp_leave<struct zfpr64>(mxcsr_state, zr_);
}

// VGETMANT: extract normalized mantissa
// imm8[1:0] = normalization interval: 0=[1,2), 1=[1/2,2), 2=[1/2,1), 3=[3/4,3/2)
// imm8[3:2] = sign control: sc[0]=0 preserve src sign, sc[0]=1 force positive
struct zfpr32 Model::z__fpe_f32_getmant(uint64_t zmxcsr, u64 a, u64 imm) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(getmant_flags(a, imm, FMT32, GUEST_MXCSR));
    float fa;
    memcpy(&fa, &a, 4);
    if (std::isnan(fa) || std::isinf(fa) || fa == 0.0f) {
      // Simplified: return input for special cases
      u32 r;
      memcpy(&r, &fa, 4);
      return r;
    }
    int exp;
    float mantissa = frexpf(fabsf(fa), &exp);
    // frexp returns [0.5, 1.0), we want [1.0, 2.0) for interval=0 (default)
    int interval = imm & 3;
    // Adjust for normalization interval
    // interval=0: [1,2) — multiply by 2
    // interval=1: [1/2,2) — if odd exponent, keep [0.5,1); else multiply by 2
    // interval=2: [1/2,1) — keep as-is
    // interval=3: [3/4,3/2) — if mantissa MSB set, keep; else multiply by 2
    if (interval == 0) {
      mantissa *= 2.0f;
    } else if (interval == 1) {
      int unbiased = exp - 1;  // frexp exponent is 1-based
      if ((unbiased & 1) == 0) mantissa *= 2.0f;
    } else if (interval == 2) {
      // Already [0.5, 1.0) from frexp — correct
    } else {
      // interval=3: [3/4, 3/2)
      // If significand bit set (mantissa >= 0.5 in frexp), check position
      if (mantissa >= 0.75f) {
        // Already in [3/4, 3/2)
      } else {
        mantissa *= 2.0f;
      }
    }
    // Sign control: imm8[3:2], sc[0] (bit 2 of imm) = 0: preserve, 1: force positive
    int sc = (imm >> 2) & 3;
    if (!(sc & 1) && fa < 0)
      mantissa = -mantissa;
    u32 r;
    memcpy(&r, &mantissa, 4);
    return r;
  }();
  return fp_leave<struct zfpr32>(mxcsr_state, zr_);
}

struct zfpr64 Model::z__fpe_f64_getmant(uint64_t zmxcsr, u64 a, u64 imm) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(getmant_flags(a, imm, FMT64, GUEST_MXCSR));
    double da;
    memcpy(&da, &a, 8);
    if (std::isnan(da) || std::isinf(da) || da == 0.0)
      return a;
    int exp;
    double mantissa = frexp(fabs(da), &exp);
    int interval = imm & 3;
    if (interval == 0) {
      mantissa *= 2.0;
    } else if (interval == 1) {
      int unbiased = exp - 1;
      if ((unbiased & 1) == 0) mantissa *= 2.0;
    } else if (interval == 2) {
      // Already [0.5, 1.0) from frexp
    } else {
      if (mantissa >= 0.75) {
        // Already in [3/4, 3/2)
      } else {
        mantissa *= 2.0;
      }
    }
    int sc = (imm >> 2) & 3;
    if (!(sc & 1) && da < 0)
      mantissa = -mantissa;
    memcpy(&a, &mantissa, 8);
    return a;
  }();
  return fp_leave<struct zfpr64>(mxcsr_state, zr_);
}

// VREDUCE: reduce = src - round(src) * 2^(-M)
// Simplified: return src - rndscale(src, imm)
struct zfpr32 Model::z__fpe_f32_reduce(uint64_t zmxcsr, u64 a, u64 imm) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    float fa;
    memcpy(&fa, &a, 4);
    u64 rounded = z__f32_rndscale(a, imm);
    float fr;
    memcpy(&fr, &rounded, 4);
    float result = fa - fr;
    u32 r;
    memcpy(&r, &result, 4);
    return r;
  }();
  return fp_leave<struct zfpr32>(mxcsr_state, zr_);
}

struct zfpr64 Model::z__fpe_f64_reduce(uint64_t zmxcsr, u64 a, u64 imm) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    double da;
    memcpy(&da, &a, 8);
    u64 rounded = z__f64_rndscale(a, imm);
    double dr;
    memcpy(&dr, &rounded, 8);
    double result = da - dr;
    memcpy(&a, &result, 8);
    return a;
  }();
  return fp_leave<struct zfpr64>(mxcsr_state, zr_);
}

// VFIXUPIMM: fix up special FP values based on lookup table
// Classify src1 into 8 token types, look up 4-bit response in tbl, apply action.
static u32 fixupimm_sp_response(u32 dst, u32 src1, u32 tbl, u8 imm) {
  // Classify src1 into token type (0-7)
  int exp = (src1 >> 23) & 0xFF;
  u32 frac = src1 & 0x7FFFFF;
  bool sign = (src1 >> 31) != 0;
  int j;
  if (exp == 0xFF && frac != 0 && (frac & 0x400000))
    j = 0;  // QNAN
  else if (exp == 0xFF && frac != 0)
    j = 1;  // SNAN
  else if (exp == 0 && frac == 0)
    j = 2;  // ZERO (includes +0 and -0)
  else if (src1 == 0x3F800000)
    j = 3;  // POS_ONE (+1.0)
  else if (src1 == 0xFF800000)
    j = 4;  // NEG_INF
  else if (src1 == 0x7F800000)
    j = 5;  // POS_INF
  else if (sign)
    j = 6;  // NEG_VALUE
  else
    j = 7;  // POS_VALUE
  int resp = (tbl >> (j * 4)) & 0xF;
  switch (resp) {
  case 0x0: return dst;
  case 0x1: return src1;
  case 0x2: return src1 | 0x00400000;  // QNaN(src1)
  case 0x3: return 0xFFC00000;         // QNaN indefinite
  case 0x4: return 0xFF800000;         // -INF
  case 0x5: return 0x7F800000;         // +INF
  case 0x6: return sign ? 0xFF800000 : 0x7F800000;  // sign-dependent INF
  case 0x7: return 0x80000000;         // -0
  case 0x8: return 0x00000000;         // +0
  case 0x9: return 0xBF800000;         // -1.0
  case 0xA: return 0x3F800000;         // +1.0
  case 0xB: return 0x3F000000;         // 0.5
  case 0xC: return 0x42B40000;         // 90.0
  case 0xD: return 0x3FC90FDB;         // pi/2
  case 0xE: return 0x7F7FFFFF;         // MAX_FLOAT
  case 0xF: return 0xFF7FFFFF;         // -MAX_FLOAT
  default: return dst;
  }
}

struct zfpr32 Model::z__fpe_f32_fixupimm(uint64_t zmxcsr, u64 dst, u64 src1, u64 src2, u64 imm) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(fixupimm_flags(src1, imm, FMT32));
    return fixupimm_sp_response((u32)dst, (u32)src1, (u32)src2, (u8)imm);
  }();
  return fp_leave<struct zfpr32>(mxcsr_state, zr_);
}

static u64 fixupimm_dp_response(u64 dst, u64 src1, u64 tbl, u8 imm) {
  int exp = (src1 >> 52) & 0x7FF;
  u64 frac = src1 & 0xFFFFFFFFFFFFFULL;
  bool sign = (src1 >> 63) != 0;
  int j;
  if (exp == 0x7FF && frac != 0 && (frac & 0x8000000000000ULL))
    j = 0;  // QNAN
  else if (exp == 0x7FF && frac != 0)
    j = 1;  // SNAN
  else if (exp == 0 && frac == 0)
    j = 2;  // ZERO
  else if (src1 == 0x3FF0000000000000ULL)
    j = 3;  // POS_ONE
  else if (src1 == 0xFFF0000000000000ULL)
    j = 4;  // NEG_INF
  else if (src1 == 0x7FF0000000000000ULL)
    j = 5;  // POS_INF
  else if (sign)
    j = 6;  // NEG_VALUE
  else
    j = 7;  // POS_VALUE
  int resp = (tbl >> (j * 4)) & 0xF;
  switch (resp) {
  case 0x0: return dst;
  case 0x1: return src1;
  case 0x2: return src1 | 0x0008000000000000ULL;  // QNaN(src1)
  case 0x3: return 0xFFF8000000000000ULL;          // QNaN indefinite
  case 0x4: return 0xFFF0000000000000ULL;          // -INF
  case 0x5: return 0x7FF0000000000000ULL;          // +INF
  case 0x6: return sign ? 0xFFF0000000000000ULL : 0x7FF0000000000000ULL;
  case 0x7: return 0x8000000000000000ULL;          // -0
  case 0x8: return 0x0000000000000000ULL;          // +0
  case 0x9: return 0xBFF0000000000000ULL;          // -1.0
  case 0xA: return 0x3FF0000000000000ULL;          // +1.0
  case 0xB: return 0x3FE0000000000000ULL;          // 0.5
  case 0xC: return 0x4056800000000000ULL;          // 90.0
  case 0xD: return 0x3FF921FB54442D18ULL;          // pi/2
  case 0xE: return 0x7FEFFFFFFFFFFFFFULL;          // MAX_DOUBLE
  case 0xF: return 0xFFEFFFFFFFFFFFFFULL;          // -MAX_DOUBLE
  default: return dst;
  }
}

struct zfpr64 Model::z__fpe_f64_fixupimm(uint64_t zmxcsr, u64 dst, u64 src1, u64 src2, u64 imm) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(fixupimm_flags(src1, imm, FMT64));
    return fixupimm_dp_response(dst, src1, src2, (u8)imm);
  }();
  return fp_leave<struct zfpr64>(mxcsr_state, zr_);
}

// =========================================================================
// IEEE 754 half-precision (f16) operations — AVX-512 FP16
// =========================================================================

// FP16 DAZ: flush denormal FP16 inputs to ±0
static inline u64 f16_daz_bits(u64 a, u32 mxcsr) {
  if (!(mxcsr & 0x0040))
    return a;
  u16 bits = (u16)a;
  if ((bits & 0x7C00) == 0 && (bits & 0x03FF) != 0)
    return bits & 0x8000;
  return a;
}

// FP16 FTZ: flush denormal FP16 result to ±0
static inline _Float16 f16_ftz(_Float16 f, u32 mxcsr) {
  if (!(mxcsr & 0x8000))
    return f;
  u16 bits;
  memcpy(&bits, &f, 2);
  if ((bits & 0x7C00) == 0 && (bits & 0x03FF) != 0) {
    bits &= 0x8000;
    memcpy(&f, &bits, 2);
  }
  return f;
}

// Intel NaN propagation for f16: SRC1 (a) priority
static bool f16_nan_prop(u64 a, u64 b, u64 *out) {
  u16 ua = (u16)a;
  u16 ub = (u16)b;
  bool a_nan = ((ua & 0x7C00) == 0x7C00) && ((ua & 0x03FF) != 0);
  bool b_nan = ((ub & 0x7C00) == 0x7C00) && ((ub & 0x03FF) != 0);
  if (!a_nan && !b_nan)
    return false;
  *out = a_nan ? (ua | 0x0200) : (ub | 0x0200);  // quiet NaN bit
  return true;
}

static inline u16 f16_arith(u64 a_bits, u64 b_bits, u32 mxcsr,
                             float (*op)(float, float)) {
  a_bits = f16_daz_bits(a_bits, mxcsr);
  b_bits = f16_daz_bits(b_bits, mxcsr);
  // Convert FP16 to float
  _Float16 ha, hb;
  u16 ua = (u16)a_bits, ub = (u16)b_bits;
  memcpy(&ha, &ua, 2);
  memcpy(&hb, &ub, 2);
  float fa = (float)ha, fb = (float)hb;
  set_rounding((mxcsr >> 13) & 3);
  float fr = op(fa, fb);
  // Convert back to FP16
  _Float16 hr = (_Float16)fr;
  hr = f16_ftz(hr, mxcsr);
  u16 r;
  memcpy(&r, &hr, 2);
  return r;
}

struct zfpr16 Model::z__fpe_f16_add(uint64_t zmxcsr, u64 a, u64 b) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(soft_arith_flags(SoftOp::Add, a, b, FMT16, GUEST_MXCSR));
    u64 nr;
    if (f16_nan_prop(a, b, &nr)) return nr;
    return f16_arith(a, b, mxcsr_state.mxcsr,
                     [](float a, float b) { return a + b; });
  }();
  return fp_leave<struct zfpr16>(mxcsr_state, zr_);
}

struct zfpr16 Model::z__fpe_f16_sub(uint64_t zmxcsr, u64 a, u64 b) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(soft_arith_flags(SoftOp::Sub, a, b, FMT16, GUEST_MXCSR));
    u64 nr;
    if (f16_nan_prop(a, b, &nr)) return nr;
    return f16_arith(a, b, mxcsr_state.mxcsr,
                     [](float a, float b) { return a - b; });
  }();
  return fp_leave<struct zfpr16>(mxcsr_state, zr_);
}

struct zfpr16 Model::z__fpe_f16_mul(uint64_t zmxcsr, u64 a, u64 b) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(soft_arith_flags(SoftOp::Mul, a, b, FMT16, GUEST_MXCSR));
    u64 nr;
    if (f16_nan_prop(a, b, &nr)) return nr;
    return f16_arith(a, b, mxcsr_state.mxcsr,
                     [](float a, float b) { return a * b; });
  }();
  return fp_leave<struct zfpr16>(mxcsr_state, zr_);
}

struct zfpr16 Model::z__fpe_f16_div(uint64_t zmxcsr, u64 a, u64 b) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(soft_arith_flags(SoftOp::Div, a, b, FMT16, GUEST_MXCSR));
    u64 nr;
    if (f16_nan_prop(a, b, &nr)) return nr;
    return f16_arith(a, b, mxcsr_state.mxcsr,
                     [](float a, float b) { return a / b; });
  }();
  return fp_leave<struct zfpr16>(mxcsr_state, zr_);
}

struct zfpr16 Model::z__fpe_f16_sqrt(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(soft_arith_flags(SoftOp::Sqrt, a, 0, FMT16, GUEST_MXCSR));
    a = f16_daz_bits(a, mxcsr_state.mxcsr);
    _Float16 ha;
    u16 ua = (u16)a;
    memcpy(&ha, &ua, 2);
    float fa = (float)ha;
    SYNC_MXCSR_RC();
    float fr = sqrtf(fa);
    _Float16 hr = (_Float16)fr;
    hr = f16_ftz(hr, mxcsr_state.mxcsr);
    u16 r;
    memcpy(&r, &hr, 2);
    return r;
  }();
  return fp_leave<struct zfpr16>(mxcsr_state, zr_);
}

struct zfpr16 Model::z__fpe_f16_min(uint64_t zmxcsr, u64 a, u64 b) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(minmax_flags(a, b, FMT16, GUEST_MXCSR));
    a = f16_daz_bits(a, mxcsr_state.mxcsr);
    b = f16_daz_bits(b, mxcsr_state.mxcsr);
    u16 ua = (u16)a, ub = (u16)b;
    _Float16 ha, hb;
    memcpy(&ha, &ua, 2);
    memcpy(&hb, &ub, 2);
    float fa = (float)ha, fb = (float)hb;
    // MINPH: if either is NaN, return src2 (b); if both zero, return src2
    if (__builtin_isnan(fa)) { return b; }
    if (__builtin_isnan(fb)) { return a; }
    if (fa == 0.0f && fb == 0.0f) { return b; }
    _Float16 hr = fa < fb ? ha : hb;
    u16 r;
    memcpy(&r, &hr, 2);
    return r;
  }();
  return fp_leave<struct zfpr16>(mxcsr_state, zr_);
}

struct zfpr16 Model::z__fpe_f16_max(uint64_t zmxcsr, u64 a, u64 b) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(minmax_flags(a, b, FMT16, GUEST_MXCSR));
    a = f16_daz_bits(a, mxcsr_state.mxcsr);
    b = f16_daz_bits(b, mxcsr_state.mxcsr);
    u16 ua = (u16)a, ub = (u16)b;
    _Float16 ha, hb;
    memcpy(&ha, &ua, 2);
    memcpy(&hb, &ub, 2);
    float fa = (float)ha, fb = (float)hb;
    if (__builtin_isnan(fa)) { return b; }
    if (__builtin_isnan(fb)) { return a; }
    if (fa == 0.0f && fb == 0.0f) { return b; }
    _Float16 hr = fa > fb ? ha : hb;
    u16 r;
    memcpy(&r, &hr, 2);
    return r;
  }();
  return fp_leave<struct zfpr16>(mxcsr_state, zr_);
}

// FP16 FMA
struct zfpr16 Model::z__fpe_f16_fmadd(uint64_t zmxcsr, u64 a, u64 b, u64 c) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(soft_fma_flags(a, b, c, false, false, FMT16, GUEST_MXCSR));
    a = f16_daz_bits(a, mxcsr_state.mxcsr);
    b = f16_daz_bits(b, mxcsr_state.mxcsr);
    c = f16_daz_bits(c, mxcsr_state.mxcsr);
    _Float16 ha, hb, hc;
    u16 ua = (u16)a, ub = (u16)b, uc = (u16)c;
    memcpy(&ha, &ua, 2); memcpy(&hb, &ub, 2); memcpy(&hc, &uc, 2);
    SYNC_MXCSR_RC();
    float fr = fmaf((float)ha, (float)hb, (float)hc);
    _Float16 hr = f16_ftz((_Float16)fr, mxcsr_state.mxcsr);
    u16 r; memcpy(&r, &hr, 2); return r;
  }();
  return fp_leave<struct zfpr16>(mxcsr_state, zr_);
}

struct zfpr16 Model::z__fpe_f16_fmsub(uint64_t zmxcsr, u64 a, u64 b, u64 c) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(soft_fma_flags(a, b, c, false, true, FMT16, GUEST_MXCSR));
    a = f16_daz_bits(a, mxcsr_state.mxcsr);
    b = f16_daz_bits(b, mxcsr_state.mxcsr);
    c = f16_daz_bits(c, mxcsr_state.mxcsr);
    _Float16 ha, hb, hc;
    u16 ua = (u16)a, ub = (u16)b, uc = (u16)c;
    memcpy(&ha, &ua, 2); memcpy(&hb, &ub, 2); memcpy(&hc, &uc, 2);
    SYNC_MXCSR_RC();
    float fr = fmaf((float)ha, (float)hb, -(float)hc);
    _Float16 hr = f16_ftz((_Float16)fr, mxcsr_state.mxcsr);
    u16 r; memcpy(&r, &hr, 2); return r;
  }();
  return fp_leave<struct zfpr16>(mxcsr_state, zr_);
}

struct zfpr16 Model::z__fpe_f16_fnmadd(uint64_t zmxcsr, u64 a, u64 b, u64 c) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(soft_fma_flags(a, b, c, true, false, FMT16, GUEST_MXCSR));
    a = f16_daz_bits(a, mxcsr_state.mxcsr);
    b = f16_daz_bits(b, mxcsr_state.mxcsr);
    c = f16_daz_bits(c, mxcsr_state.mxcsr);
    _Float16 ha, hb, hc;
    u16 ua = (u16)a, ub = (u16)b, uc = (u16)c;
    memcpy(&ha, &ua, 2); memcpy(&hb, &ub, 2); memcpy(&hc, &uc, 2);
    SYNC_MXCSR_RC();
    float fr = fmaf(-(float)ha, (float)hb, (float)hc);
    _Float16 hr = f16_ftz((_Float16)fr, mxcsr_state.mxcsr);
    u16 r; memcpy(&r, &hr, 2); return r;
  }();
  return fp_leave<struct zfpr16>(mxcsr_state, zr_);
}

struct zfpr16 Model::z__fpe_f16_fnmsub(uint64_t zmxcsr, u64 a, u64 b, u64 c) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(soft_fma_flags(a, b, c, true, true, FMT16, GUEST_MXCSR));
    a = f16_daz_bits(a, mxcsr_state.mxcsr);
    b = f16_daz_bits(b, mxcsr_state.mxcsr);
    c = f16_daz_bits(c, mxcsr_state.mxcsr);
    _Float16 ha, hb, hc;
    u16 ua = (u16)a, ub = (u16)b, uc = (u16)c;
    memcpy(&ha, &ua, 2); memcpy(&hb, &ub, 2); memcpy(&hc, &uc, 2);
    SYNC_MXCSR_RC();
    float fr = fmaf(-(float)ha, (float)hb, -(float)hc);
    _Float16 hr = f16_ftz((_Float16)fr, mxcsr_state.mxcsr);
    u16 r; memcpy(&r, &hr, 2); return r;
  }();
  return fp_leave<struct zfpr16>(mxcsr_state, zr_);
}

struct zfpr64 Model::z__fpe_f16_to_f64(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(fp_convert_flags(a, FMT16, FMT64, GUEST_MXCSR, false));
    _Float16 h; u16 ua = (u16)a; memcpy(&h, &ua, 2);
    double d = (double)h; u64 r; memcpy(&r, &d, 8); return r;
  }();
  return fp_leave<struct zfpr64>(mxcsr_state, zr_);
}

struct zfpr16 Model::z__fpe_int32_to_f16(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(int_to_fp_flags((long double)(i32)a, FMT16, GUEST_MXCSR));
    int32_t v; memcpy(&v, &a, 4);
    SYNC_MXCSR_RC();
    _Float16 h = (_Float16)v; u16 r; memcpy(&r, &h, 2); return r;
  }();
  return fp_leave<struct zfpr16>(mxcsr_state, zr_);
}

struct zfpr16 Model::z__fpe_int64_to_f16(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(int_to_fp_flags((long double)(i64)a, FMT16, GUEST_MXCSR));
    int64_t v; memcpy(&v, &a, 8);
    SYNC_MXCSR_RC();
    _Float16 h = (_Float16)v; u16 r; memcpy(&r, &h, 2); return r;
  }();
  return fp_leave<struct zfpr16>(mxcsr_state, zr_);
}

// FP16 conversions
struct zfpr32 Model::z__fpe_f16_to_f32(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(fp_convert_flags(a, FMT16, FMT32, GUEST_MXCSR, false));
    _Float16 h; u16 ua = (u16)a; memcpy(&h, &ua, 2);
    float f = (float)h; u32 r; memcpy(&r, &f, 4); return r;
  }();
  return fp_leave<struct zfpr32>(mxcsr_state, zr_);
}

struct zfpr16 Model::z__fpe_f32_to_f16(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(fp_convert_flags(a, FMT32, FMT16, GUEST_MXCSR));
    float f; memcpy(&f, &a, 4);
    SYNC_MXCSR_RC();
    _Float16 h = (_Float16)f; u16 r; memcpy(&r, &h, 2); return r;
  }();
  return fp_leave<struct zfpr16>(mxcsr_state, zr_);
}

u64 Model::z__fpe_vcvtps2ph_flags(uint64_t zmxcsr, u64 a, u64 rc) {
  mxcsr_state.mxcsr = (u32)zmxcsr;
  u32 guest = (GUEST_MXCSR & ~0xE000u) | (u32)(rc & 3) << 13;
  return fp_convert_flags(a, FMT32, FMT16, guest);
}

struct zfpr16 Model::z__fpe_f64_to_f16(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(fp_convert_flags(a, FMT64, FMT16, GUEST_MXCSR));
    double d; memcpy(&d, &a, 8);
    SYNC_MXCSR_RC();
    _Float16 h = (_Float16)d; u16 r; memcpy(&r, &h, 2); return r;
  }();
  return fp_leave<struct zfpr16>(mxcsr_state, zr_);
}

// VCVT(T)SH2SI and the packed VCVT(T)PH2DQ/QQ: a result that exceeds the
// signed range, or a NaN, gives the indefinite integer value 80000000H or
// 80000000_00000000H (SDM Vol. 2C, VCVTSH2SI, Description).
static inline u64 f16_int32_result(float rounded) {
  if (std::isnan(rounded) || rounded < -2147483648.0f || rounded >= 2147483648.0f)
    return 0x80000000u;
  int32_t r = (int32_t)rounded;
  u32 ru; memcpy(&ru, &r, 4); return ru;
}

static inline u64 f16_int64_result(float rounded) {
  if (std::isnan(rounded) || rounded < -9223372036854775808.0f || rounded >= 9223372036854775808.0f)
    return 0x8000000000000000ull;
  int64_t r = (int64_t)rounded;
  u64 ru; memcpy(&ru, &r, 8); return ru;
}

// VCVT(T)SH2USI and the packed VCVT(T)PH2UDQ/UQQ: a result that cannot be
// represented in the unsigned destination (negative, too large, or a NaN)
// gives FFFFFFFFH or FFFFFFFF_FFFFFFFFH (SDM Vol. 2C, VCVTSH2USI and
// VCVTPH2UDQ, Description).
static inline u64 f16_uint32_result(float rounded) {
  if (std::isnan(rounded) || rounded < 0.0f || rounded >= 4294967296.0f)
    return 0xFFFFFFFFu;
  return (uint32_t)rounded;
}

static inline u64 f16_uint64_result(float rounded) {
  if (std::isnan(rounded) || rounded < 0.0f || rounded >= 18446744073709551616.0f)
    return ~0ull;
  return (uint64_t)rounded;
}

struct zfpr32 Model::z__fpe_f16_to_int32(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(fp_to_int_range_flags(a, FMT16, false, -2147483648.0L, 2147483648.0L, GUEST_MXCSR));
    _Float16 h; u16 ua = (u16)a; memcpy(&h, &ua, 2);
    SYNC_MXCSR_RC();
    float f = (float)h;
    return f16_int32_result(nearbyintf(f));
  }();
  return fp_leave<struct zfpr32>(mxcsr_state, zr_);
}

struct zfpr64 Model::z__fpe_f16_to_int64(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(fp_to_int_range_flags(a, FMT16, false, -9223372036854775808.0L, 9223372036854775808.0L, GUEST_MXCSR));
    _Float16 h; u16 ua = (u16)a; memcpy(&h, &ua, 2);
    SYNC_MXCSR_RC();
    float f = (float)h;
    return f16_int64_result(nearbyintf(f));
  }();
  return fp_leave<struct zfpr64>(mxcsr_state, zr_);
}

struct zfpr32 Model::z__fpe_f16_to_int32_trunc(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(fp_to_int_range_flags(a, FMT16, true, -2147483648.0L, 2147483648.0L, GUEST_MXCSR));
    _Float16 h; u16 ua = (u16)a; memcpy(&h, &ua, 2);
    float f = (float)h;
    return f16_int32_result(truncf(f));
  }();
  return fp_leave<struct zfpr32>(mxcsr_state, zr_);
}

struct zfpr64 Model::z__fpe_f16_to_int64_trunc(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(fp_to_int_range_flags(a, FMT16, true, -9223372036854775808.0L, 9223372036854775808.0L, GUEST_MXCSR));
    _Float16 h; u16 ua = (u16)a; memcpy(&h, &ua, 2);
    float f = (float)h;
    return f16_int64_result(truncf(f));
  }();
  return fp_leave<struct zfpr64>(mxcsr_state, zr_);
}

struct zfpr32 Model::z__fpe_f16_to_uint32(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(fp_to_int_range_flags(a, FMT16, false, 0, 4294967296.0L, GUEST_MXCSR));
    _Float16 h; u16 ua = (u16)a; memcpy(&h, &ua, 2);
    SYNC_MXCSR_RC();
    float f = (float)h;
    return f16_uint32_result(nearbyintf(f));
  }();
  return fp_leave<struct zfpr32>(mxcsr_state, zr_);
}

struct zfpr64 Model::z__fpe_f16_to_uint64(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(fp_to_int_range_flags(a, FMT16, false, 0, 18446744073709551616.0L, GUEST_MXCSR));
    _Float16 h; u16 ua = (u16)a; memcpy(&h, &ua, 2);
    SYNC_MXCSR_RC();
    float f = (float)h;
    return f16_uint64_result(nearbyintf(f));
  }();
  return fp_leave<struct zfpr64>(mxcsr_state, zr_);
}

struct zfpr32 Model::z__fpe_f16_to_uint32_trunc(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(fp_to_int_range_flags(a, FMT16, true, 0, 4294967296.0L, GUEST_MXCSR));
    _Float16 h; u16 ua = (u16)a; memcpy(&h, &ua, 2);
    float f = (float)h;
    return f16_uint32_result(truncf(f));
  }();
  return fp_leave<struct zfpr32>(mxcsr_state, zr_);
}

struct zfpr64 Model::z__fpe_f16_to_uint64_trunc(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(fp_to_int_range_flags(a, FMT16, true, 0, 18446744073709551616.0L, GUEST_MXCSR));
    _Float16 h; u16 ua = (u16)a; memcpy(&h, &ua, 2);
    float f = (float)h;
    return f16_uint64_result(truncf(f));
  }();
  return fp_leave<struct zfpr64>(mxcsr_state, zr_);
}

struct zfpr16 Model::z__fpe_uint32_to_f16(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(int_to_fp_flags((long double)(u32)a, FMT16, GUEST_MXCSR));
    uint32_t v = (uint32_t)a;
    SYNC_MXCSR_RC();
    _Float16 h = (_Float16)v; u16 r; memcpy(&r, &h, 2); return r;
  }();
  return fp_leave<struct zfpr16>(mxcsr_state, zr_);
}

struct zfpr16 Model::z__fpe_uint64_to_f16(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(int_to_fp_flags((long double)(u64)a, FMT16, GUEST_MXCSR));
    uint64_t v = (uint64_t)a;
    SYNC_MXCSR_RC();
    _Float16 h = (_Float16)v; u16 r; memcpy(&r, &h, 2); return r;
  }();
  return fp_leave<struct zfpr16>(mxcsr_state, zr_);
}

// VCVTPH2W / VCVTTPH2W: a result that does not fit int16, or a NaN, gives
// the indefinite integer value 8000H (SDM Vol. 2C, VCVTPH2W, Description).
static inline u64 f16_int16_result(float rounded) {
  if (std::isnan(rounded) || rounded < -32768.0f || rounded > 32767.0f)
    return 0x8000;
  int16_t r = (int16_t)rounded;
  u16 ru; memcpy(&ru, &r, 2); return ru;
}

struct zfpr16 Model::z__fpe_f16_to_int16(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(fp_to_int_range_flags(a, FMT16, false, -32768, 32768, GUEST_MXCSR));
    _Float16 h; u16 ua = (u16)a; memcpy(&h, &ua, 2);
    SYNC_MXCSR_RC();
    float f = (float)h;
    return f16_int16_result(nearbyintf(f));
  }();
  return fp_leave<struct zfpr16>(mxcsr_state, zr_);
}

struct zfpr16 Model::z__fpe_f16_to_int16_trunc(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(fp_to_int_range_flags(a, FMT16, true, -32768, 32768, GUEST_MXCSR));
    _Float16 h; u16 ua = (u16)a; memcpy(&h, &ua, 2);
    float f = (float)h;
    return f16_int16_result(truncf(f));
  }();
  return fp_leave<struct zfpr16>(mxcsr_state, zr_);
}

struct zfpr16 Model::z__fpe_int16_to_f16(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(int_to_fp_flags((long double)(int16_t)(u16)a, FMT16, GUEST_MXCSR));
    int16_t v = (int16_t)(u16)a;
    SYNC_MXCSR_RC();
    _Float16 h = (_Float16)v; u16 r; memcpy(&r, &h, 2); return r;
  }();
  return fp_leave<struct zfpr16>(mxcsr_state, zr_);
}

// VCVTPH2UW / VCVTTPH2UW: a result that does not fit uint16 (including a
// negative one), or a NaN, gives the all-ones integer value (SDM Vol. 2C,
// VCVTPH2UW, Description: "the integer value FFFF...H is returned").
static inline u64 f16_uint16_result(float rounded) {
  if (std::isnan(rounded) || rounded < 0.0f || rounded > 65535.0f)
    return 0xFFFF;
  return (uint16_t)rounded;
}

struct zfpr16 Model::z__fpe_f16_to_uint16(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(fp_to_int_range_flags(a, FMT16, false, 0, 65536, GUEST_MXCSR));
    _Float16 h; u16 ua = (u16)a; memcpy(&h, &ua, 2);
    SYNC_MXCSR_RC();
    float f = (float)h;
    return f16_uint16_result(nearbyintf(f));
  }();
  return fp_leave<struct zfpr16>(mxcsr_state, zr_);
}

struct zfpr16 Model::z__fpe_f16_to_uint16_trunc(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(fp_to_int_range_flags(a, FMT16, true, 0, 65536, GUEST_MXCSR));
    _Float16 h; u16 ua = (u16)a; memcpy(&h, &ua, 2);
    float f = (float)h;
    return f16_uint16_result(truncf(f));
  }();
  return fp_leave<struct zfpr16>(mxcsr_state, zr_);
}

struct zfpr16 Model::z__fpe_uint16_to_f16(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(int_to_fp_flags((long double)(u16)a, FMT16, GUEST_MXCSR));
    uint16_t v = (uint16_t)a;
    SYNC_MXCSR_RC();
    _Float16 h = (_Float16)v; u16 r; memcpy(&r, &h, 2); return r;
  }();
  return fp_leave<struct zfpr16>(mxcsr_state, zr_);
}

// FP16 special operations
struct zfpr16 Model::z__fpe_f16_scalef(uint64_t zmxcsr, u64 a, u64 b) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(scalef_flags(a, b, FMT16, GUEST_MXCSR));
    _Float16 ha, hb; u16 ua = (u16)a, ub = (u16)b;
    memcpy(&ha, &ua, 2); memcpy(&hb, &ub, 2);
    float fa = (float)ha, fb = (float)hb;
    SYNC_MXCSR_RC();
    // SDM VSCALEFPH: DEST := SRC1 * POW(2, Floor(SRC2)).
    float fr = fa * exp2f(floorf(fb));
    _Float16 hr = f16_ftz((_Float16)fr, mxcsr_state.mxcsr);
    u16 r; memcpy(&r, &hr, 2); return r;
  }();
  return fp_leave<struct zfpr16>(mxcsr_state, zr_);
}

struct zfpr16 Model::z__fpe_f16_getexp(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    {
      u32 flags = 0;
      fp_operand_flags({a}, FMT16, GUEST_MXCSR, &flags);
      RAISE_FP(flags);
    }
    u16 ua = (u16)a;
    _Float16 ha; memcpy(&ha, &ua, 2);
    float fa = (float)ha;
    if (__builtin_isnan(fa) || __builtin_isinf(fa)) {
      u16 r;
      if (__builtin_isnan(fa)) r = ua | 0x0200;  // QNaN
      else { r = 0x7C00; }  // +Inf
      return r;
    }
    if (fa == 0.0f) return ua & 0x8000 ? 0xFC00 : 0xFC00;  // -Inf
    int exp;
    frexpf(fa, &exp);
    _Float16 hr = (_Float16)(exp - 1);
    u16 r; memcpy(&r, &hr, 2); return r;
  }();
  return fp_leave<struct zfpr16>(mxcsr_state, zr_);
}

struct zfpr16 Model::z__fpe_f16_rcp(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    _Float16 ha; u16 ua = (u16)a; memcpy(&ha, &ua, 2);
    float fa = (float)ha;
    float fr = 1.0f / fa;
    _Float16 hr = (_Float16)fr;
    u16 r; memcpy(&r, &hr, 2); return r;
  }();
  return fp_leave<struct zfpr16>(mxcsr_state, zr_);
}

struct zfpr16 Model::z__fpe_f16_rsqrt(uint64_t zmxcsr, u64 a) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    _Float16 ha; u16 ua = (u16)a; memcpy(&ha, &ua, 2);
    float fa = (float)ha;
    float fr = 1.0f / sqrtf(fa);
    _Float16 hr = (_Float16)fr;
    u16 r; memcpy(&r, &hr, 2); return r;
  }();
  return fp_leave<struct zfpr16>(mxcsr_state, zr_);
}

// VRNDSCALEPH imm8 (SDM Vol. 2C, round_fp16_to_integer): imm8[7:4] is the
// scale m, imm8[2] selects MXCSR.RC (1) or imm8[1:0] (0) as the rounding
// direction; the result is round(2^m * src) / 2^m.
static inline float f16_round_scaled(float fa, u64 imm, u32 mxcsr) {
  int m = (int)((imm >> 4) & 0xF);
  float scale = exp2f((float)m);
  int saved = fegetround();
  if (imm & 0x04) {
    set_rounding((mxcsr >> 13) & 3);
  } else {
    switch ((int)(imm & 3)) {
    case 0: fesetround(FE_TONEAREST); break;
    case 1: fesetround(FE_DOWNWARD); break;
    case 2: fesetround(FE_UPWARD); break;
    case 3: fesetround(FE_TOWARDZERO); break;
    }
  }
  float fr = nearbyintf(fa * scale) / scale;
  fesetround(saved);
  return fr;
}

struct zfpr16 Model::z__fpe_f16_rndscale(uint64_t zmxcsr, u64 a, u64 imm) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(round_flags(a, imm, FMT16, GUEST_MXCSR));
    _Float16 ha; u16 ua = (u16)a; memcpy(&ha, &ua, 2);
    float fa = (float)ha;
    float fr = f16_round_scaled(fa, imm, mxcsr_state.mxcsr);
    _Float16 hr = (_Float16)fr;
    u16 r; memcpy(&r, &hr, 2); return r;
  }();
  return fp_leave<struct zfpr16>(mxcsr_state, zr_);
}

// VGETMANTPH, following the SDM's getmant_fp16 pseudocode (Vol. 2C):
// sign from sign_control[0]; zero and infinity give +/-1.0; a negative
// source with sign_control[1] set gives QNaN_Indefinite; the exponent is
// then set to the bias, or to bias-1 by the normalization interval
// (01: odd unbiased exponent, 10: always, 11: fraction MSB set).
struct zfpr16 Model::z__fpe_f16_getmant(uint64_t zmxcsr, u64 a, u64 imm) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(getmant_flags(a, imm, FMT16, GUEST_MXCSR));
    const int bias = 15;
    u16 ua = (u16)a;
    unsigned sign = (ua >> 15) & 1;
    int exp = (ua >> 10) & 0x1F;
    unsigned frac = ua & 0x3FF;
    unsigned sign_control = (unsigned)((imm >> 2) & 3);
    unsigned interval = (unsigned)(imm & 3);
    unsigned dst_sign = (sign_control & 1) ? 0 : sign;
    bool zero_operand = (exp == 0) && (frac == 0);
    bool denorm_operand = (exp == 0) && (frac != 0);
    bool inf_operand = (exp == 0x1F) && (frac == 0);
    bool nan_operand = (exp == 0x1F) && (frac != 0);
    if (nan_operand) return ua | 0x0200;  // QNaN(src)
    if (zero_operand || inf_operand) return (u16)((dst_sign << 15) | (bias << 10));
    if (sign && (sign_control & 2)) return 0xFE00;  // QNaN_Indefinite
    if (denorm_operand) {
      if (mxcsr_state.mxcsr & 0x40) {  // DAZ: treat as zero
        frac = 0;
      } else {
        exp = 1;
        while ((frac & 0x200) == 0) { frac <<= 1; exp--; }
        frac = (frac << 1) & 0x3FF;  // drop the leading one into the implicit bit
        exp--;
      }
    }
    int unbiased = exp - bias;
    bool odd_exp = (unbiased & 1) != 0;
    bool msb = (frac & 0x200) != 0;
    int dst_exp;
    switch (interval) {
    case 0: dst_exp = bias; break;
    case 1: dst_exp = odd_exp ? bias - 1 : bias; break;
    case 2: dst_exp = bias - 1; break;
    default: dst_exp = msb ? bias - 1 : bias; break;
    }
    return (u16)((dst_sign << 15) | ((unsigned)dst_exp << 10) | frac);
  }();
  return fp_leave<struct zfpr16>(mxcsr_state, zr_);
}

// VREDUCEPH (SDM Vol. 2C): m := imm8[7:4], rc := imm8[1:0], rc_source :=
// imm8[2]; DEST := src - round(2^m * src) / 2^m, the same imm8 layout as
// VRNDSCALEPH.
struct zfpr16 Model::z__fpe_f16_reduce(uint64_t zmxcsr, u64 a, u64 imm) {
  fp_enter(mxcsr_state, zmxcsr);
  u64 zr_ = [&]() -> u64 {
    RAISE_FP(round_flags(a, imm, FMT16, GUEST_MXCSR));
    _Float16 ha; u16 ua = (u16)a; memcpy(&ha, &ua, 2);
    float fa = (float)ha;
    float rounded = f16_round_scaled(fa, imm, mxcsr_state.mxcsr);
    float fr = fa - rounded;
    _Float16 hr = (_Float16)fr;
    u16 r; memcpy(&r, &hr, 2); return r;
  }();
  return fp_leave<struct zfpr16>(mxcsr_state, zr_);
}

} // namespace x86
