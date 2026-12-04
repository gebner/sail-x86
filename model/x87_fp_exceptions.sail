// x86-64 — x87 floating-point exceptions (SDM Vol.1 §8.4 and §8.5;
// APM Vol.1 §6.4.2)
//
// The x87 externs (__fpx_*, extern.sail) compute under the control word
// as if every exception were masked and return the status the operation
// leaves.  The wrappers here pass them x87_cw and collect the status in
// x87_fp_pending, which dispatch_x87 merges into the status word when the
// instruction completes: the flags into FSW bits 5..0 (with ES and B), C1
// into bit 9.  Unmasked exceptions:
//   * a pre-computation exception (IE, DE, ZE) stops the instruction
//     before it changes a register, TOP or memory, as an unmasked stack
//     fault does: "the top-of-stack pointer (TOP) and source operands
//     remain unchanged" (§8.5.1.2, §8.5.2, §8.5.3; APM Vol.1 Table 6-22);
//   * OE and UE store a result with a biased exponent in a register
//     (§8.5.4, §8.5.5), which the model leaves undefined, and store
//     nothing in memory, where the instruction stops as above;
//   * PE does not change the result (§8.5.6).
// Either way FSW.ES is set, and the next waiting x87 instruction reports
// #MF.

// The status (exception flags in bits 5..0, C1 in bit 6) the current
// instruction's externs have returned.
register x87_fp_pending : bits(7)

// Stop the instruction for an unmasked exception, with these flags set.
val x87_fp_stop : bits(6) -> unit
function x87_fp_stop(f) = {
  x87_sw[5..0] = x87_sw[5..0] | f;
  x87_update_es();
  throw X87Unmasked()
}

val x87_fp_take : bits(7) -> unit
function x87_fp_take(f) = {
  if (f[2..0] & ~(x87_cw[2..0])) != 0b000 then x87_fp_stop(0b000 @ f[2..0]);
  x87_fp_pending = x87_fp_pending | f
}

val x87_fp_post_unmasked : bits(7) -> bool
function x87_fp_post_unmasked(f) = (f[4..3] & ~(x87_cw[4..3])) != 0b00

// A result for a register.
val x87_fp_reg : fxr80 -> fp80
function x87_fp_reg(x) = {
  x87_fp_take(x.f);
  if x87_fp_post_unmasked(x.f) then {
    x87_fp_pending[6] = undefined;
    undefined
  } else x.r
}

// The status of a result for memory.
val x87_fp_mem : bits(7) -> unit
function x87_fp_mem(f) = {
  x87_fp_take(f);
  if x87_fp_post_unmasked(f) then x87_fp_stop(f[5..0])
}

function __f80_add(a, b) = x87_fp_reg(__fpx_f80_add(x87_cw, a, b))
function __f80_sub(a, b) = x87_fp_reg(__fpx_f80_sub(x87_cw, a, b))
function __f80_mul(a, b) = x87_fp_reg(__fpx_f80_mul(x87_cw, a, b))
function __f80_div(a, b) = x87_fp_reg(__fpx_f80_div(x87_cw, a, b))
function __f80_sqrt(a) = x87_fp_reg(__fpx_f80_sqrt(x87_cw, a))

function __f80_compare(a, b) = {
  let x = __fpx_f80_compare(x87_cw, a, b);
  x87_fp_take(x.f);
  x.r
}

function __f80_compare_sig(a, b) = {
  let x = __fpx_f80_compare_sig(x87_cw, a, b);
  x87_fp_take(x.f);
  x.r
}

function __f80_from_f32(a) = x87_fp_reg(__fpx_f80_from_f32(x87_cw, a))
function __f80_from_f64(a) = x87_fp_reg(__fpx_f80_from_f64(x87_cw, a))
function __f80_from_int16(a) = x87_fp_reg(__fpx_f80_from_int16(x87_cw, a))
function __f80_from_int32(a) = x87_fp_reg(__fpx_f80_from_int32(x87_cw, a))
function __f80_from_int64(a) = x87_fp_reg(__fpx_f80_from_int64(x87_cw, a))
function __f80_from_bcd(a) = x87_fp_reg(__fpx_f80_from_bcd(x87_cw, a))

function __f80_to_f32(a) = { let x = __fpx_f80_to_f32(x87_cw, a); x87_fp_mem(x.f); x.r }
function __f80_to_f64(a) = { let x = __fpx_f80_to_f64(x87_cw, a); x87_fp_mem(x.f); x.r }
function __f80_to_int16(a) = { let x = __fpx_f80_to_int16(x87_cw, a); x87_fp_mem(x.f); x.r }
function __f80_to_int32(a) = { let x = __fpx_f80_to_int32(x87_cw, a); x87_fp_mem(x.f); x.r }
function __f80_to_int64(a) = { let x = __fpx_f80_to_int64(x87_cw, a); x87_fp_mem(x.f); x.r }
function __f80_to_int16_trunc(a) = { let x = __fpx_f80_to_int16_trunc(x87_cw, a); x87_fp_mem(x.f); x.r }
function __f80_to_int32_trunc(a) = { let x = __fpx_f80_to_int32_trunc(x87_cw, a); x87_fp_mem(x.f); x.r }
function __f80_to_int64_trunc(a) = { let x = __fpx_f80_to_int64_trunc(x87_cw, a); x87_fp_mem(x.f); x.r }
function __f80_to_bcd(a) = { let x = __fpx_f80_to_bcd(x87_cw, a); x87_fp_mem(x.f); x.r }

function __f80_zero() = x87_fp_reg(__fpx_f80_zero(x87_cw))
function __f80_one() = x87_fp_reg(__fpx_f80_one(x87_cw))
function __f80_log2_10() = x87_fp_reg(__fpx_f80_log2_10(x87_cw))
function __f80_log2_e() = x87_fp_reg(__fpx_f80_log2_e(x87_cw))
function __f80_pi() = x87_fp_reg(__fpx_f80_pi(x87_cw))
function __f80_log10_2() = x87_fp_reg(__fpx_f80_log10_2(x87_cw))
function __f80_ln_2() = x87_fp_reg(__fpx_f80_ln_2(x87_cw))

function __f80_extract_exponent(a) = x87_fp_reg(__fpx_f80_extract_exponent(x87_cw, a))
function __f80_extract_significand(a) = x87_fp_reg(__fpx_f80_extract_significand(x87_cw, a))

function __f80_yl2x(a, b) = x87_fp_reg(__fpx_f80_yl2x(x87_cw, a, b))
function __f80_yl2xp1(a, b) = x87_fp_reg(__fpx_f80_yl2xp1(x87_cw, a, b))
function __f80_sin(a) = x87_fp_reg(__fpx_f80_sin(x87_cw, a))
function __f80_cos(a) = x87_fp_reg(__fpx_f80_cos(x87_cw, a))
function __f80_tan(a) = x87_fp_reg(__fpx_f80_tan(x87_cw, a))
function __f80_atan2(a, b) = x87_fp_reg(__fpx_f80_atan2(x87_cw, a, b))
function __f80_2xm1(a) = x87_fp_reg(__fpx_f80_2xm1(x87_cw, a))
function __f80_scale(a, b) = x87_fp_reg(__fpx_f80_scale(x87_cw, a, b))
function __f80_round(a) = x87_fp_reg(__fpx_f80_round(x87_cw, a))

function __f80_prem(a, b) = {
  let x = __fpx_f80_prem(x87_cw, a, b);
  x87_fp_take(x.f);
  if x87_fp_post_unmasked(x.f) then x.r[83..80] @ (undefined : fp80) else x.r
}

function __f80_prem1(a, b) = {
  let x = __fpx_f80_prem1(x87_cw, a, b);
  x87_fp_take(x.f);
  if x87_fp_post_unmasked(x.f) then x.r[83..80] @ (undefined : fp80) else x.r
}
