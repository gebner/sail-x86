#pragma once

#include "../emu-shared/integers.h"
#include <cmath>

struct MXCSRState {
  // Scratch state of one SSE/AVX FP extern call: the MXCSR the model
  // passed in, and the exception flags (MXCSR bits 5:0) the call raised.
  u32 mxcsr = 0x1F80;
  u32 raised = 0;
};

class X86PlatformBase {
public:
  MXCSRState mxcsr_state;

  bool should_exit = false;
  int exit_code = 0;

  // Guest brk (heap) state, managed by the emulated brk syscall.  It
  // belongs to the process, which all guest threads' models share.
  static inline u64 brk_base = 0;
  static inline u64 brk_current = 0;
  static inline u64 brk_limit = 0;  // end of pre-allocated brk region

  // Simulated TSC (unused in user mode — host RDTSC is used instead).
  u64 tsc = 0;
};
