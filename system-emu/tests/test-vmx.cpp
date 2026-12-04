// VMX (VT-x) tests for the Sail x86 model.
//
// Tests the VMX instruction lifecycle: VMXON, VMCLEAR, VMPTRLD,
// VMWRITE, VMREAD, VMLAUNCH/VMRESUME, VM exits.
// Runs entirely within the Sail model (no KVM).

#include <vector>
#include "sail_x86_model.h"
#include "x86-helpers.h"
#include <cassert>
#include <cstdio>
#include <cstring>

// Memory layout
static constexpr u64 CODE_ADDR     = 0x100000;  // 1MB
static constexpr u64 VMXON_REGION  = 0x200000;  // 2MB — VMXON region (4KB aligned)
static constexpr u64 VMCS_REGION   = 0x201000;  // VMCS region (4KB aligned)
static constexpr u64 DATA_ADDR     = 0x202000;  // scratch data
static constexpr u64 STACK_TOP     = 0x280000;
static constexpr u64 GUEST_CODE    = 0x300000;  // guest code runs here
static constexpr u64 GUEST_STACK   = 0x380000;

// The default1 bits of the VMX TRUE control MSRs (SDM Appendix A.3-A.5),
// which VM entry requires set.  The exit controls include "acknowledge
// interrupt on exit", which the model requires.
static constexpr u32 PIN_DEFAULT1   = 0x16;
static constexpr u32 PROC_DEFAULT1  = 0x04006172;
static constexpr u32 EXIT_DEFAULT1  = 0x3EDFB;
static constexpr u32 ENTRY_DEFAULT1 = 0x11FB;

static void init_vmx_model(x86::Model &model) {
  model.model_init();
  model.zinitializze_registers(UNIT);
  x86::enable_all_features(model);

  model.zsystem_mode = false;
  model.zcur_mode = x86::zLongMode;
  model.zcur_cpl = 0;
  model.zSegCache.data[x86::SEG_CS].zseg_l = 1;
  model.zSegCache.data[x86::SEG_CS].zseg_db = 0;
  for (int i = 0; i < 6; i++) {
    model.zSegCache.data[i].zseg_base = 0;
    model.zSegCache.data[i].zseg_limit = 0xFFFFFFFF;
    model.zSegCache.data[i].zseg_present = 1;
    model.zSegCache.data[i].zseg_s = 1;
    model.zSegCache.data[i].zseg_type = 0x3;  // data R/W
    model.zSegCache.data[i].zseg_g = 1;
    model.zSegCache.data[i].zseg_db = 1;
  }
  model.zSegCache.data[x86::SEG_CS].zseg_db = 0;
  model.zSegCache.data[x86::SEG_CS].zseg_l = 1;

  // CR0: PE + ET + NE + WP + PG
  model.zCR0 = (1UL << 0) | (1UL << 4) | (1UL << 5) | (1UL << 16) | (1UL << 31);
  // CR4: PAE + OSFXSR + VMXE
  model.zCR4 = (1UL << 5) | (1UL << 9) | (1UL << 13);
  // EFER: SCE + LME + LMA + NXE
  model.zEFER = (1UL << 0) | (1UL << 8) | (1UL << 10) | (1UL << 11);

  // Enable VMX
  model.zhas_vmx = true;

  assert(model.phys_mem.init(8 * 1024 * 1024));  // 8MB RAM

  // Identity-map first 8MB with 2MB pages
  model.phys_mem.write64(0x1000, 0x2000 | 0x03);  // PML4[0] -> PDPT
  model.phys_mem.write64(0x2000, 0x3000 | 0x03);  // PDPT[0] -> PD
  for (u64 j = 0; j < 4; j++)
    model.phys_mem.write64(0x3000 + j * 8, (j << 21) | 0x83);  // 2MB pages
  model.zCR3 = 0x1000;

  for (int i = 0; i < 16; i++)
    model.zGPR.data[i] = 0;
  model.zGPR.data[4] = STACK_TOP; // RSP

  // Write VMCS revision ID at the start of VMXON and VMCS regions
  model.phys_mem.write32(VMXON_REGION, 1);  // VMCS_REVISION_ID = 1
  model.phys_mem.write32(VMCS_REGION, 1);
}

enum RunResult { RUN_OK = 0, RUN_HALTED = 1, RUN_FAULTED = 2 };

static int run_code(x86::Model &model, u64 code_addr, const u8 *code, size_t len,
                    u64 max_insns = 1000) {
  model.phys_mem.write_bytes(code_addr, code, len);
  model.zRIP = code_addr;

  u64 count = 0;
  while (count < max_insns) {
    model.zstep(UNIT);
    if (model.zfault_pending) return RUN_FAULTED;
    if (model.zsystem_state == x86::zSysHalted) return RUN_HALTED;
    count++;
  }
  return RUN_OK;
}

static int tests_passed = 0;
static int tests_failed = 0;

#define TEST(name) \
  static void test_##name(); \
  static void run_test_##name() { \
    printf("  %-50s", #name); \
    test_##name(); \
    printf("PASS\n"); \
    tests_passed++; \
  } \
  static void test_##name()

#define ASSERT_EQ(a, b) do { \
  auto _a = (a); auto _b = (b); \
  if (_a != _b) { \
    printf("FAIL\n    %s:%d: %s == 0x%lx, expected 0x%lx\n", \
           __FILE__, __LINE__, #a, (u64)_a, (u64)_b); \
    tests_failed++; \
    return; \
  } \
} while(0)

#define ASSERT_TRUE(a) do { \
  if (!(a)) { \
    printf("FAIL\n    %s:%d: %s is false\n", __FILE__, __LINE__, #a); \
    tests_failed++; \
    return; \
  } \
} while(0)

// =========================================================================
// Test: VMXON succeeds with valid setup
// =========================================================================
TEST(vmxon_basic) {
  x86::Model model;
  init_vmx_model(model);

  // Write the VMXON region address at DATA_ADDR (operand for VMXON)
  model.phys_mem.write64(DATA_ADDR, VMXON_REGION);

  // F3 0F C7 /6 mem: VMXON [DATA_ADDR]
  // ModR/M: mod=00, reg=6, rm=100 (SIB) -> 0x34
  // SIB: scale=0, index=4(none), base=5(disp32) -> 0x25
  // disp32 = DATA_ADDR (little-endian)
  u8 code[] = {
    0xF3, 0x0F, 0xC7, 0x34, 0x25,
    (u8)(DATA_ADDR), (u8)(DATA_ADDR >> 8),
    (u8)(DATA_ADDR >> 16), (u8)(DATA_ADDR >> 24),
    0xF4,  // HLT
  };

  int result = run_code(model, CODE_ADDR, code, sizeof(code));
  ASSERT_EQ(result, RUN_HALTED);
  ASSERT_TRUE(model.zin_vmx_root);
  // CF=0, ZF=0 (VMsucceed)
  ASSERT_EQ(model.zCF, 0UL);
  ASSERT_EQ(model.zZF, 0UL);

  model.model_fini();
}

// =========================================================================
// Test: VMXON fails without CR4.VMXE
// =========================================================================
TEST(vmxon_no_vmxe) {
  x86::Model model;
  init_vmx_model(model);
  model.zCR4 &= ~(1UL << 13);  // Clear VMXE

  model.phys_mem.write64(DATA_ADDR, VMXON_REGION);

  u8 code[] = {
    0xF3, 0x0F, 0xC7, 0x34, 0x25,
    (u8)(DATA_ADDR), (u8)(DATA_ADDR >> 8),
    (u8)(DATA_ADDR >> 16), (u8)(DATA_ADDR >> 24),
    0xF4,
  };

  // Should #UD because CR4.VMXE=0
  int result = run_code(model, CODE_ADDR, code, sizeof(code));
  ASSERT_EQ(result, RUN_FAULTED);
  ASSERT_EQ(model.zfault_vector, 6L);  // #UD

  model.model_fini();
}

// =========================================================================
// Test: VMCLEAR + VMPTRLD + VMWRITE + VMREAD round-trip
// =========================================================================
TEST(vmcs_write_read) {
  x86::Model model;
  init_vmx_model(model);

  // VMXON first
  model.phys_mem.write64(DATA_ADDR, VMXON_REGION);
  u8 vmxon[] = {
    0xF3, 0x0F, 0xC7, 0x34, 0x25,
    (u8)(DATA_ADDR), (u8)(DATA_ADDR >> 8),
    (u8)(DATA_ADDR >> 16), (u8)(DATA_ADDR >> 24),
    0xF4,
  };
  run_code(model, CODE_ADDR, vmxon, sizeof(vmxon));
  ASSERT_TRUE(model.zin_vmx_root);

  // VMCLEAR the VMCS region
  model.phys_mem.write64(DATA_ADDR, VMCS_REGION);
  u8 vmclear[] = {
    0x66, 0x0F, 0xC7, 0x34, 0x25,
    (u8)(DATA_ADDR), (u8)(DATA_ADDR >> 8),
    (u8)(DATA_ADDR >> 16), (u8)(DATA_ADDR >> 24),
    0xF4,
  };
  run_code(model, CODE_ADDR, vmclear, sizeof(vmclear));
  ASSERT_EQ(model.zCF, 0UL);
  ASSERT_EQ(model.zZF, 0UL);

  // VMPTRLD the VMCS region
  u8 vmptrld[] = {
    0x0F, 0xC7, 0x34, 0x25,
    (u8)(DATA_ADDR), (u8)(DATA_ADDR >> 8),
    (u8)(DATA_ADDR >> 16), (u8)(DATA_ADDR >> 24),
    0xF4,
  };
  run_code(model, CODE_ADDR, vmptrld, sizeof(vmptrld));
  ASSERT_EQ(model.zCF, 0UL);
  ASSERT_EQ(model.zZF, 0UL);

  // VMWRITE: write 0xDEAD to guest RIP field (encoding 0x681E)
  // 0F 79 /r: VMWRITE r64, r/m64
  // reg = field encoding (in RAX), src = value (in RCX)
  // Actually: VMWRITE reg(encoding), r/m(value)
  // ModR/M: mod=11, reg=RAX(0), rm=RCX(1) -> 0xC1
  model.zGPR.data[0] = 0x681E;       // RAX = guest RIP encoding
  model.zGPR.data[1] = 0xDEADUL;     // RCX = value to write
  u8 vmwrite[] = {
    0x0F, 0x79, 0xC1,  // VMWRITE RAX, RCX
    0xF4,
  };
  run_code(model, CODE_ADDR, vmwrite, sizeof(vmwrite));
  ASSERT_EQ(model.zCF, 0UL);
  ASSERT_EQ(model.zZF, 0UL);

  // VMREAD: read back guest RIP field
  // 0F 78 /r: VMREAD r/m64, r64
  // ModR/M: mod=11, reg=RAX(0), rm=RCX(1) -> 0xC1
  // Reads field (in RAX) to dest (RCX)
  model.zGPR.data[0] = 0x681E;  // RAX = field encoding
  model.zGPR.data[1] = 0;       // Clear RCX
  u8 vmread[] = {
    0x0F, 0x78, 0xC1,  // VMREAD RCX, RAX
    0xF4,
  };
  run_code(model, CODE_ADDR, vmread, sizeof(vmread));
  ASSERT_EQ(model.zCF, 0UL);
  ASSERT_EQ(model.zZF, 0UL);
  ASSERT_EQ(model.zGPR.data[1], 0xDEADUL);  // RCX = read-back value

  // VMCLEAR the current VMCS: it is written back and no VMCS is current
  run_code(model, CODE_ADDR, vmclear, sizeof(vmclear));
  ASSERT_EQ(model.zCF, 0UL);
  ASSERT_EQ(model.zZF, 0UL);
  u8 vmptrst[] = {
    0x0F, 0xC7, 0x3C, 0x25,  // VMPTRST [DATA_ADDR + 8]
    (u8)(DATA_ADDR + 8), (u8)((DATA_ADDR + 8) >> 8),
    (u8)((DATA_ADDR + 8) >> 16), (u8)((DATA_ADDR + 8) >> 24),
    0xF4,
  };
  run_code(model, CODE_ADDR, vmptrst, sizeof(vmptrst));
  ASSERT_EQ(model.phys_mem.read64(DATA_ADDR + 8), ~0ULL);

  // Reloading it restores the field
  run_code(model, CODE_ADDR, vmptrld, sizeof(vmptrld));
  ASSERT_EQ(model.zZF, 0UL);
  model.zGPR.data[1] = 0;
  run_code(model, CODE_ADDR, vmread, sizeof(vmread));
  ASSERT_EQ(model.zGPR.data[1], 0xDEADUL);

  model.model_fini();
}

// =========================================================================
// Test: active VMCSs stay on the processor; the memory image is masked
// =========================================================================
TEST(vmcs_active_slots) {
  static constexpr u64 VMCS_B = 0x208000;
  static constexpr u64 RIP_OFF = 8 + 186 + 40;
  x86::Model model;
  init_vmx_model(model);
  model.phys_mem.write32(VMCS_B, 1);
  for (size_t i = 0; i < model.zvmcs_format_key.len; i++)
    model.zvmcs_format_key.data[i] = (i * 7 + 1) & 0xFF;

  auto mem_insn = [&](std::vector<u8> op, u64 pa) {
    model.phys_mem.write64(DATA_ADDR, pa);
    op.insert(op.end(), { 0x34, 0x25, (u8)DATA_ADDR, (u8)(DATA_ADDR >> 8),
                          (u8)(DATA_ADDR >> 16), (u8)(DATA_ADDR >> 24), 0xF4 });
    run_code(model, CODE_ADDR, op.data(), op.size());
  };
  const std::vector<u8> VMXON = { 0xF3, 0x0F, 0xC7 };
  const std::vector<u8> VMCLEAR = { 0x66, 0x0F, 0xC7 };
  const std::vector<u8> VMPTRLD = { 0x0F, 0xC7 };
  auto guest_rip = [&]() -> u64 {
    model.zGPR.data[0] = 0x681E;
    model.zGPR.data[1] = 0;
    u8 vmread[] = { 0x0F, 0x78, 0xC1, 0xF4 };
    run_code(model, CODE_ADDR, vmread, sizeof(vmread));
    return model.zGPR.data[1];
  };
  u64 key = 0;
  for (int i = 0; i < 8; i++)
    key |= (u64)((((RIP_OFF + i) * 7) + 1) & 0xFF) << (8 * i);

  mem_insn(VMXON, VMXON_REGION);
  mem_insn(VMCLEAR, VMCS_REGION);
  mem_insn(VMCLEAR, VMCS_B);
  mem_insn(VMPTRLD, VMCS_REGION);
  model.zGPR.data[0] = 0x681E;
  model.zGPR.data[1] = 0xDEAD;
  u8 vmwrite[] = { 0x0F, 0x79, 0xC1, 0xF4 };
  run_code(model, CODE_ADDR, vmwrite, sizeof(vmwrite));

  // Switching to B keeps A on the processor: writes to A's region while
  // it is active do not reach its data.
  mem_insn(VMPTRLD, VMCS_B);
  ASSERT_EQ(model.zZF, 0UL);
  model.phys_mem.write64(VMCS_REGION + RIP_OFF, 0x1234);
  mem_insn(VMPTRLD, VMCS_REGION);
  ASSERT_EQ(guest_rip(), 0xDEADUL);

  // VMCLEAR writes A back in the masked format, leaving the revision ID.
  mem_insn(VMCLEAR, VMCS_REGION);
  ASSERT_EQ(model.zZF, 0UL);
  ASSERT_EQ(model.phys_mem.read64(VMCS_REGION + RIP_OFF), 0xDEADUL ^ key);
  ASSERT_EQ(model.phys_mem.read32(VMCS_REGION), 1U);
  mem_insn(VMPTRLD, VMCS_REGION);
  ASSERT_EQ(guest_rip(), 0xDEADUL);

  // VMCLEAR of the active, non-current B frees its slot.
  mem_insn(VMCLEAR, VMCS_B);
  ASSERT_EQ(model.zZF, 0UL);
  for (size_t i = 0; i < model.zvmcs_slot_pa.len; i++)
    ASSERT_EQ(model.zvmcs_slot_pa.data[i].kind, x86::Kind_zNonezIbzK);

  model.model_fini();
}

// =========================================================================
// Test: VMLAUNCH -> guest CPUID -> VM exit with reason 0xA
// =========================================================================
TEST(vmlaunch_cpuid_exit) {
  x86::Model model;
  init_vmx_model(model);

  // --- VMXON ---
  model.phys_mem.write64(DATA_ADDR, VMXON_REGION);
  u8 vmxon[] = {
    0xF3, 0x0F, 0xC7, 0x34, 0x25,
    (u8)(DATA_ADDR), (u8)(DATA_ADDR >> 8),
    (u8)(DATA_ADDR >> 16), (u8)(DATA_ADDR >> 24),
    0xF4,
  };
  run_code(model, CODE_ADDR, vmxon, sizeof(vmxon));
  ASSERT_TRUE(model.zin_vmx_root);

  // --- VMCLEAR ---
  model.phys_mem.write64(DATA_ADDR, VMCS_REGION);
  u8 vmclear[] = {
    0x66, 0x0F, 0xC7, 0x34, 0x25,
    (u8)(DATA_ADDR), (u8)(DATA_ADDR >> 8),
    (u8)(DATA_ADDR >> 16), (u8)(DATA_ADDR >> 24),
    0xF4,
  };
  run_code(model, CODE_ADDR, vmclear, sizeof(vmclear));

  // --- VMPTRLD ---
  u8 vmptrld[] = {
    0x0F, 0xC7, 0x34, 0x25,
    (u8)(DATA_ADDR), (u8)(DATA_ADDR >> 8),
    (u8)(DATA_ADDR >> 16), (u8)(DATA_ADDR >> 24),
    0xF4,
  };
  run_code(model, CODE_ADDR, vmptrld, sizeof(vmptrld));

  // --- Set up VMCS via direct struct access (much simpler than VMWRITE) ---
  // Guest state
  model.zvmcs.zguest_cr0 = model.zCR0;
  model.zvmcs.zguest_cr3 = model.zCR3;
  model.zvmcs.zguest_cr4 = model.zCR4;
  model.zvmcs.zguest_dr7 = 0x400;
  model.zvmcs.zguest_rip = GUEST_CODE;
  model.zvmcs.zguest_rsp = GUEST_STACK;
  model.zvmcs.zguest_rflags = 0x2;  // reserved bit 1
  model.zvmcs.zguest_efer = model.zEFER;

  // Guest segments: flat 64-bit
  model.zvmcs.zguest_cs_selector = 0x08;
  model.zvmcs.zguest_cs_base = 0;
  model.zvmcs.zguest_cs_limit = 0xFFFFFFFF;
  model.zvmcs.zguest_cs_access = 0xA09B;  // L=1, D=0, P=1, S=1, type=0xB (exec/read)

  model.zvmcs.zguest_ss_selector = 0x10;
  model.zvmcs.zguest_ss_base = 0;
  model.zvmcs.zguest_ss_limit = 0xFFFFFFFF;
  model.zvmcs.zguest_ss_access = 0xC093;  // D=1, P=1, S=1, type=0x3 (data r/w)

  model.zvmcs.zguest_ds_selector = 0x10;
  model.zvmcs.zguest_ds_base = 0;
  model.zvmcs.zguest_ds_limit = 0xFFFFFFFF;
  model.zvmcs.zguest_ds_access = 0xC093;

  model.zvmcs.zguest_es_selector = 0x10;
  model.zvmcs.zguest_es_base = 0;
  model.zvmcs.zguest_es_limit = 0xFFFFFFFF;
  model.zvmcs.zguest_es_access = 0xC093;

  model.zvmcs.zguest_fs_selector = 0;
  model.zvmcs.zguest_fs_base = 0;
  model.zvmcs.zguest_fs_limit = 0xFFFFFFFF;
  model.zvmcs.zguest_fs_access = 0x8093;

  model.zvmcs.zguest_gs_selector = 0;
  model.zvmcs.zguest_gs_base = 0;
  model.zvmcs.zguest_gs_limit = 0xFFFFFFFF;
  model.zvmcs.zguest_gs_access = 0x8093;

  model.zvmcs.zguest_tr_selector = 0;
  model.zvmcs.zguest_tr_base = 0;
  model.zvmcs.zguest_tr_limit = 0xFF;
  model.zvmcs.zguest_tr_access = 0x008B;  // busy TSS

  model.zvmcs.zguest_ldtr_selector = 0;
  model.zvmcs.zguest_ldtr_base = 0;
  model.zvmcs.zguest_ldtr_limit = 0;
  model.zvmcs.zguest_ldtr_access = 0x0082;

  model.zvmcs.zguest_gdtr_base = 0;
  model.zvmcs.zguest_gdtr_limit = 0;
  model.zvmcs.zguest_idtr_base = 0;
  model.zvmcs.zguest_idtr_limit = 0;

  model.zvmcs.zguest_vmcs_link_pointer = 0xFFFFFFFFFFFFFFFFULL;
  model.zvmcs.zguest_activity_state = 0;

  // Host state: return to CODE_ADDR + 3 (after VMLAUNCH instruction)
  model.zvmcs.zhost_cr0 = model.zCR0;
  model.zvmcs.zhost_cr3 = model.zCR3;
  model.zvmcs.zhost_cr4 = model.zCR4;
  model.zvmcs.zhost_efer = model.zEFER;
  model.zvmcs.zhost_rip = CODE_ADDR + 3;  // resume after VMLAUNCH
  model.zvmcs.zhost_rsp = STACK_TOP;
  model.zvmcs.zhost_cs_selector = 0x08;
  model.zvmcs.zhost_ss_selector = 0x10;
  model.zvmcs.zhost_ds_selector = 0x10;
  model.zvmcs.zhost_es_selector = 0x10;
  model.zvmcs.zhost_fs_selector = 0;
  model.zvmcs.zhost_gs_selector = 0;
  model.zvmcs.zhost_tr_selector = 0x18;
  model.zvmcs.zhost_gdtr_base = 0;
  model.zvmcs.zhost_idtr_base = 0;

  // VM-exit controls: host address-space size = 64-bit (bit 9)
  model.zvmcs.zpin_based_controls = PIN_DEFAULT1;
  model.zvmcs.zprimary_proc_controls = PROC_DEFAULT1;
  model.zvmcs.zexit_controls = EXIT_DEFAULT1 | (1U << 9);

  // VM-entry controls: IA-32e mode guest (bit 9)
  model.zvmcs.zentry_controls = ENTRY_DEFAULT1 | (1U << 9);

  // Write guest code: CPUID (causes unconditional VM exit)
  u8 guest_code[] = {
    0x0F, 0xA2,  // CPUID
  };
  model.phys_mem.write_bytes(GUEST_CODE, guest_code, sizeof(guest_code));

  // --- VMLAUNCH ---
  // After VM exit, host resumes at host_rip (CODE_ADDR + 3).
  // We put HLT there.
  u8 launch_code[] = {
    0x0F, 0x01, 0xC2,  // VMLAUNCH
    0xF4,              // HLT (host resumes here after VM exit)
  };
  int result = run_code(model, CODE_ADDR, launch_code, sizeof(launch_code));
  ASSERT_EQ(result, RUN_HALTED);

  // After VM exit: we should be back in VMX root, not non-root
  ASSERT_TRUE(model.zin_vmx_root);
  ASSERT_TRUE(!model.zin_vmx_non_root);

  // Check exit reason: CPUID = 0x0A
  ASSERT_EQ(model.zvmcs.zexit_reason, 0x0AU);

  // Check that guest RIP was saved (should be at CPUID instruction)
  ASSERT_EQ(model.zvmcs.zguest_rip, (u64)GUEST_CODE);

  model.model_fini();
}

// =========================================================================
// Test: VMCALL from non-root causes VM exit
// =========================================================================
TEST(vmcall_exit) {
  x86::Model model;
  init_vmx_model(model);

  // --- VMXON ---
  model.phys_mem.write64(DATA_ADDR, VMXON_REGION);
  u8 vmxon[] = {
    0xF3, 0x0F, 0xC7, 0x34, 0x25,
    (u8)(DATA_ADDR), (u8)(DATA_ADDR >> 8),
    (u8)(DATA_ADDR >> 16), (u8)(DATA_ADDR >> 24),
    0xF4,
  };
  run_code(model, CODE_ADDR, vmxon, sizeof(vmxon));

  // --- VMCLEAR + VMPTRLD ---
  model.phys_mem.write64(DATA_ADDR, VMCS_REGION);
  u8 vmclear[] = {
    0x66, 0x0F, 0xC7, 0x34, 0x25,
    (u8)(DATA_ADDR), (u8)(DATA_ADDR >> 8),
    (u8)(DATA_ADDR >> 16), (u8)(DATA_ADDR >> 24),
    0xF4,
  };
  run_code(model, CODE_ADDR, vmclear, sizeof(vmclear));

  u8 vmptrld[] = {
    0x0F, 0xC7, 0x34, 0x25,
    (u8)(DATA_ADDR), (u8)(DATA_ADDR >> 8),
    (u8)(DATA_ADDR >> 16), (u8)(DATA_ADDR >> 24),
    0xF4,
  };
  run_code(model, CODE_ADDR, vmptrld, sizeof(vmptrld));

  // --- Set up VMCS (same as vmlaunch test but guest runs VMCALL) ---
  model.zvmcs.zguest_cr0 = model.zCR0;
  model.zvmcs.zguest_cr3 = model.zCR3;
  model.zvmcs.zguest_cr4 = model.zCR4;
  model.zvmcs.zguest_dr7 = 0x400;
  model.zvmcs.zguest_rip = GUEST_CODE;
  model.zvmcs.zguest_rsp = GUEST_STACK;
  model.zvmcs.zguest_rflags = 0x2;
  model.zvmcs.zguest_efer = model.zEFER;

  model.zvmcs.zguest_cs_selector = 0x08;
  model.zvmcs.zguest_cs_base = 0;
  model.zvmcs.zguest_cs_limit = 0xFFFFFFFF;
  model.zvmcs.zguest_cs_access = 0xA09B;

  model.zvmcs.zguest_ss_selector = 0x10;
  model.zvmcs.zguest_ss_base = 0;
  model.zvmcs.zguest_ss_limit = 0xFFFFFFFF;
  model.zvmcs.zguest_ss_access = 0xC093;

  model.zvmcs.zguest_ds_selector = 0x10;
  model.zvmcs.zguest_ds_base = 0;
  model.zvmcs.zguest_ds_limit = 0xFFFFFFFF;
  model.zvmcs.zguest_ds_access = 0xC093;

  model.zvmcs.zguest_es_selector = 0x10;
  model.zvmcs.zguest_es_base = 0;
  model.zvmcs.zguest_es_limit = 0xFFFFFFFF;
  model.zvmcs.zguest_es_access = 0xC093;

  model.zvmcs.zguest_fs_selector = 0;
  model.zvmcs.zguest_fs_base = 0;
  model.zvmcs.zguest_fs_limit = 0xFFFFFFFF;
  model.zvmcs.zguest_fs_access = 0x8093;

  model.zvmcs.zguest_gs_selector = 0;
  model.zvmcs.zguest_gs_base = 0;
  model.zvmcs.zguest_gs_limit = 0xFFFFFFFF;
  model.zvmcs.zguest_gs_access = 0x8093;

  model.zvmcs.zguest_tr_selector = 0;
  model.zvmcs.zguest_tr_base = 0;
  model.zvmcs.zguest_tr_limit = 0xFF;
  model.zvmcs.zguest_tr_access = 0x008B;

  model.zvmcs.zguest_ldtr_selector = 0;
  model.zvmcs.zguest_ldtr_base = 0;
  model.zvmcs.zguest_ldtr_limit = 0;
  model.zvmcs.zguest_ldtr_access = 0x0082;

  model.zvmcs.zguest_gdtr_base = 0;
  model.zvmcs.zguest_gdtr_limit = 0;
  model.zvmcs.zguest_idtr_base = 0;
  model.zvmcs.zguest_idtr_limit = 0;
  model.zvmcs.zguest_vmcs_link_pointer = 0xFFFFFFFFFFFFFFFFULL;
  model.zvmcs.zguest_activity_state = 0;

  model.zvmcs.zhost_cr0 = model.zCR0;
  model.zvmcs.zhost_cr3 = model.zCR3;
  model.zvmcs.zhost_cr4 = model.zCR4;
  model.zvmcs.zhost_efer = model.zEFER;
  model.zvmcs.zhost_rip = CODE_ADDR + 3;
  model.zvmcs.zhost_rsp = STACK_TOP;
  model.zvmcs.zhost_cs_selector = 0x08;
  model.zvmcs.zhost_ss_selector = 0x10;
  model.zvmcs.zhost_ds_selector = 0x10;
  model.zvmcs.zhost_es_selector = 0x10;
  model.zvmcs.zhost_fs_selector = 0;
  model.zvmcs.zhost_gs_selector = 0;
  model.zvmcs.zhost_tr_selector = 0x18;
  model.zvmcs.zhost_gdtr_base = 0;
  model.zvmcs.zhost_idtr_base = 0;

  model.zvmcs.zpin_based_controls = PIN_DEFAULT1;
  model.zvmcs.zprimary_proc_controls = PROC_DEFAULT1;
  model.zvmcs.zexit_controls = EXIT_DEFAULT1 | (1U << 9);
  model.zvmcs.zentry_controls = ENTRY_DEFAULT1 | (1U << 9);

  // Guest code: VMCALL
  u8 guest_code[] = {
    0x0F, 0x01, 0xC1,  // VMCALL
  };
  model.phys_mem.write_bytes(GUEST_CODE, guest_code, sizeof(guest_code));

  u8 launch_code[] = {
    0x0F, 0x01, 0xC2,  // VMLAUNCH
    0xF4,              // HLT
  };
  int result = run_code(model, CODE_ADDR, launch_code, sizeof(launch_code));
  ASSERT_EQ(result, RUN_HALTED);
  ASSERT_TRUE(model.zin_vmx_root);
  ASSERT_TRUE(!model.zin_vmx_non_root);

  // VMCALL exit reason = 0x12
  ASSERT_EQ(model.zvmcs.zexit_reason, 0x12U);

  model.model_fini();
}

// =========================================================================
// Test: VMCALL from root mode gives VMfailValid
// =========================================================================
TEST(vmcall_in_root) {
  x86::Model model;
  init_vmx_model(model);

  // VMXON
  model.phys_mem.write64(DATA_ADDR, VMXON_REGION);
  u8 vmxon[] = {
    0xF3, 0x0F, 0xC7, 0x34, 0x25,
    (u8)(DATA_ADDR), (u8)(DATA_ADDR >> 8),
    (u8)(DATA_ADDR >> 16), (u8)(DATA_ADDR >> 24),
    0xF4,
  };
  run_code(model, CODE_ADDR, vmxon, sizeof(vmxon));
  ASSERT_TRUE(model.zin_vmx_root);

  // VMCALL in root mode: should set ZF=1 (VMfailValid), error=1
  u8 vmcall[] = {
    0x0F, 0x01, 0xC1,  // VMCALL
    0xF4,
  };
  // Need a current VMCS for VMfailValid to write error
  model.phys_mem.write64(DATA_ADDR, VMCS_REGION);
  u8 vmclear[] = {
    0x66, 0x0F, 0xC7, 0x34, 0x25,
    (u8)(DATA_ADDR), (u8)(DATA_ADDR >> 8),
    (u8)(DATA_ADDR >> 16), (u8)(DATA_ADDR >> 24),
    0xF4,
  };
  run_code(model, CODE_ADDR, vmclear, sizeof(vmclear));
  u8 vmptrld[] = {
    0x0F, 0xC7, 0x34, 0x25,
    (u8)(DATA_ADDR), (u8)(DATA_ADDR >> 8),
    (u8)(DATA_ADDR >> 16), (u8)(DATA_ADDR >> 24),
    0xF4,
  };
  run_code(model, CODE_ADDR, vmptrld, sizeof(vmptrld));

  int result = run_code(model, CODE_ADDR, vmcall, sizeof(vmcall));
  ASSERT_EQ(result, RUN_HALTED);
  ASSERT_EQ(model.zZF, 1UL);  // VMfailValid
  ASSERT_EQ(model.zvmcs.zvm_instruction_error, 1U);  // VMCALL in root

  model.model_fini();
}

// =========================================================================
// Test: VMXOFF
// =========================================================================
TEST(vmxoff) {
  x86::Model model;
  init_vmx_model(model);

  // VMXON
  model.phys_mem.write64(DATA_ADDR, VMXON_REGION);
  u8 vmxon[] = {
    0xF3, 0x0F, 0xC7, 0x34, 0x25,
    (u8)(DATA_ADDR), (u8)(DATA_ADDR >> 8),
    (u8)(DATA_ADDR >> 16), (u8)(DATA_ADDR >> 24),
    0xF4,
  };
  run_code(model, CODE_ADDR, vmxon, sizeof(vmxon));
  ASSERT_TRUE(model.zin_vmx_root);

  // VMXOFF
  u8 vmxoff[] = {
    0x0F, 0x01, 0xC4,  // VMXOFF
    0xF4,
  };
  int result = run_code(model, CODE_ADDR, vmxoff, sizeof(vmxoff));
  ASSERT_EQ(result, RUN_HALTED);
  ASSERT_TRUE(!model.zin_vmx_root);
  ASSERT_TRUE(!model.zin_vmx_non_root);

  model.model_fini();
}

// =========================================================================
// Helper: set up a complete VMCS for guest launch
// =========================================================================
static void setup_guest_vmcs(x86::Model &model, const u8 *guest_code_bytes, size_t len) {
  // VMXON
  model.phys_mem.write64(DATA_ADDR, VMXON_REGION);
  u8 vmxon[] = {
    0xF3, 0x0F, 0xC7, 0x34, 0x25,
    (u8)(DATA_ADDR), (u8)(DATA_ADDR >> 8),
    (u8)(DATA_ADDR >> 16), (u8)(DATA_ADDR >> 24),
    0xF4,
  };
  run_code(model, CODE_ADDR, vmxon, sizeof(vmxon));

  // VMCLEAR + VMPTRLD
  model.phys_mem.write64(DATA_ADDR, VMCS_REGION);
  u8 vmclear[] = {
    0x66, 0x0F, 0xC7, 0x34, 0x25,
    (u8)(DATA_ADDR), (u8)(DATA_ADDR >> 8),
    (u8)(DATA_ADDR >> 16), (u8)(DATA_ADDR >> 24),
    0xF4,
  };
  run_code(model, CODE_ADDR, vmclear, sizeof(vmclear));
  u8 vmptrld[] = {
    0x0F, 0xC7, 0x34, 0x25,
    (u8)(DATA_ADDR), (u8)(DATA_ADDR >> 8),
    (u8)(DATA_ADDR >> 16), (u8)(DATA_ADDR >> 24),
    0xF4,
  };
  run_code(model, CODE_ADDR, vmptrld, sizeof(vmptrld));

  // Guest state
  model.zvmcs.zguest_cr0 = model.zCR0;
  model.zvmcs.zguest_cr3 = model.zCR3;
  model.zvmcs.zguest_cr4 = model.zCR4;
  model.zvmcs.zguest_dr7 = 0x400;
  model.zvmcs.zguest_rip = GUEST_CODE;
  model.zvmcs.zguest_rsp = GUEST_STACK;
  model.zvmcs.zguest_rflags = 0x2;
  model.zvmcs.zguest_efer = model.zEFER;

  model.zvmcs.zguest_cs_selector = 0x08;
  model.zvmcs.zguest_cs_base = 0;
  model.zvmcs.zguest_cs_limit = 0xFFFFFFFF;
  model.zvmcs.zguest_cs_access = 0xA09B;

  model.zvmcs.zguest_ss_selector = 0x10;
  model.zvmcs.zguest_ss_base = 0;
  model.zvmcs.zguest_ss_limit = 0xFFFFFFFF;
  model.zvmcs.zguest_ss_access = 0xC093;

  model.zvmcs.zguest_ds_selector = 0x10;
  model.zvmcs.zguest_ds_base = 0;
  model.zvmcs.zguest_ds_limit = 0xFFFFFFFF;
  model.zvmcs.zguest_ds_access = 0xC093;

  model.zvmcs.zguest_es_selector = 0x10;
  model.zvmcs.zguest_es_base = 0;
  model.zvmcs.zguest_es_limit = 0xFFFFFFFF;
  model.zvmcs.zguest_es_access = 0xC093;

  model.zvmcs.zguest_fs_selector = 0;
  model.zvmcs.zguest_fs_base = 0;
  model.zvmcs.zguest_fs_limit = 0xFFFFFFFF;
  model.zvmcs.zguest_fs_access = 0x8093;

  model.zvmcs.zguest_gs_selector = 0;
  model.zvmcs.zguest_gs_base = 0;
  model.zvmcs.zguest_gs_limit = 0xFFFFFFFF;
  model.zvmcs.zguest_gs_access = 0x8093;

  model.zvmcs.zguest_tr_selector = 0;
  model.zvmcs.zguest_tr_base = 0;
  model.zvmcs.zguest_tr_limit = 0xFF;
  model.zvmcs.zguest_tr_access = 0x008B;

  model.zvmcs.zguest_ldtr_selector = 0;
  model.zvmcs.zguest_ldtr_base = 0;
  model.zvmcs.zguest_ldtr_limit = 0;
  model.zvmcs.zguest_ldtr_access = 0x0082;

  model.zvmcs.zguest_gdtr_base = 0;
  model.zvmcs.zguest_gdtr_limit = 0;
  model.zvmcs.zguest_idtr_base = 0;
  model.zvmcs.zguest_idtr_limit = 0;
  model.zvmcs.zguest_vmcs_link_pointer = 0xFFFFFFFFFFFFFFFFULL;
  model.zvmcs.zguest_activity_state = 0;

  // Host state
  model.zvmcs.zhost_cr0 = model.zCR0;
  model.zvmcs.zhost_cr3 = model.zCR3;
  model.zvmcs.zhost_cr4 = model.zCR4;
  model.zvmcs.zhost_efer = model.zEFER;
  model.zvmcs.zhost_rip = CODE_ADDR + 3;
  model.zvmcs.zhost_rsp = STACK_TOP;
  model.zvmcs.zhost_cs_selector = 0x08;
  model.zvmcs.zhost_ss_selector = 0x10;
  model.zvmcs.zhost_ds_selector = 0x10;
  model.zvmcs.zhost_es_selector = 0x10;
  model.zvmcs.zhost_fs_selector = 0;
  model.zvmcs.zhost_gs_selector = 0;
  model.zvmcs.zhost_tr_selector = 0x18;
  model.zvmcs.zhost_gdtr_base = 0;
  model.zvmcs.zhost_idtr_base = 0;

  model.zvmcs.zpin_based_controls = PIN_DEFAULT1;
  model.zvmcs.zprimary_proc_controls = PROC_DEFAULT1;
  model.zvmcs.zexit_controls = EXIT_DEFAULT1 | (1U << 9);
  model.zvmcs.zentry_controls = ENTRY_DEFAULT1 | (1U << 9);

  // Write guest code
  model.phys_mem.write_bytes(GUEST_CODE, guest_code_bytes, len);
}

// =========================================================================
// Test: VM entry and VM exit without VPID flush the TLB
// =========================================================================
TEST(vm_entry_exit_flush_tlb) {
  x86::Model model;
  init_vmx_model(model);
  // The guest maps linear 0x600000 to physical 0x400000.
  static constexpr u64 G_PML4 = 0x209000, G_PDPT = 0x20A000, G_PD = 0x20B000;
  model.phys_mem.write64(G_PML4, G_PDPT | 0x03);
  model.phys_mem.write64(G_PDPT, G_PD | 0x03);
  for (u64 j = 0; j < 4; j++)
    model.phys_mem.write64(G_PD + j * 8, (j << 21) | 0x83);
  model.phys_mem.write64(G_PD + 3 * 8, 0x400000 | 0x83);
  model.phys_mem.write64(0x600010, 0x1111);
  model.phys_mem.write64(0x400010, 0x2222);

  u8 guest_code[] = { 0x48, 0x8B, 0x1C, 0x25, 0x10, 0x00, 0x60, 0x00,  // mov rbx, [0x600010]
                      0x0F, 0xA2 };                                    // cpuid
  setup_guest_vmcs(model, guest_code, sizeof(guest_code));
  model.zvmcs.zguest_cr3 = G_PML4;
  // The host reads the address before VMLAUNCH and after the exit.
  u8 code[] = { 0x48, 0x8B, 0x0C, 0x25, 0x10, 0x00, 0x60, 0x00,  // mov rcx, [0x600010]
                0x0F, 0x01, 0xC2,                                  // vmlaunch
                0xF4 };
  model.zvmcs.zhost_rip = CODE_ADDR + 11;
  model.zsystem_state = x86::zSysRunning;
  run_code(model, CODE_ADDR, code, sizeof(code));
  ASSERT_EQ(model.zvmcs.zexit_reason, 0x0AU);
  ASSERT_EQ(model.zGPR.data[1], 0x1111UL);
  ASSERT_EQ(model.zGPR.data[3], 0x2222UL);
  model.zsystem_state = x86::zSysRunning;
  u8 after[] = { 0x48, 0x8B, 0x0C, 0x25, 0x10, 0x00, 0x60, 0x00, 0xF4 };
  run_code(model, CODE_ADDR, after, sizeof(after));
  ASSERT_EQ(model.zGPR.data[1], 0x1111UL);
  model.model_fini();
}

// =========================================================================
// Test: RDMSR 0x480 returns VMX_BASIC value
// =========================================================================
TEST(msr_vmx_basic) {
  x86::Model model;
  init_vmx_model(model);

  // RDMSR with ECX = 0x480
  model.zGPR.data[1] = 0x480;  // RCX
  u8 code[] = {
    0x0F, 0x32,  // RDMSR
    0xF4,
  };
  int result = run_code(model, CODE_ADDR, code, sizeof(code));
  ASSERT_EQ(result, RUN_HALTED);
  // VMX_BASIC = 0x0098040000000001 (rev=1, size=1024, WB, TRUE controls)
  u64 msr_val = (model.zGPR.data[2] << 32) | (model.zGPR.data[0] & 0xFFFFFFFF);
  ASSERT_EQ(msr_val, 0x0098040000000001UL);

  model.model_fini();
}

// =========================================================================
// Test: VMXON fails (#GP) when IA32_FEATURE_CONTROL lock bit not set
// =========================================================================
TEST(vmxon_feature_control_locked) {
  x86::Model model;
  init_vmx_model(model);
  model.zia32_feature_control = 0x0;  // Clear lock bit

  model.phys_mem.write64(DATA_ADDR, VMXON_REGION);
  u8 code[] = {
    0xF3, 0x0F, 0xC7, 0x34, 0x25,
    (u8)(DATA_ADDR), (u8)(DATA_ADDR >> 8),
    (u8)(DATA_ADDR >> 16), (u8)(DATA_ADDR >> 24),
    0xF4,
  };
  int result = run_code(model, CODE_ADDR, code, sizeof(code));
  ASSERT_EQ(result, RUN_FAULTED);
  ASSERT_EQ(model.zfault_vector, 13L);  // #GP

  model.model_fini();
}

// =========================================================================
// Test: VMXON fails (#GP) when CR0 misses PE (bit 0)
// =========================================================================
TEST(vmxon_cr0_fixed_bits) {
  x86::Model model;
  init_vmx_model(model);
  model.zCR0 &= ~(1UL << 0);  // Clear PE

  model.phys_mem.write64(DATA_ADDR, VMXON_REGION);
  u8 code[] = {
    0xF3, 0x0F, 0xC7, 0x34, 0x25,
    (u8)(DATA_ADDR), (u8)(DATA_ADDR >> 8),
    (u8)(DATA_ADDR >> 16), (u8)(DATA_ADDR >> 24),
    0xF4,
  };
  int result = run_code(model, CODE_ADDR, code, sizeof(code));
  ASSERT_EQ(result, RUN_FAULTED);
  ASSERT_EQ(model.zfault_vector, 13L);  // #GP

  model.model_fini();
}

// =========================================================================
// Test: Guest HLT with proc_controls[7]=1 causes VM exit with reason 0xC
// =========================================================================
TEST(hlt_exit) {
  x86::Model model;
  init_vmx_model(model);

  u8 guest_code[] = { 0xF4 };  // HLT
  setup_guest_vmcs(model, guest_code, sizeof(guest_code));
  model.zvmcs.zprimary_proc_controls = PROC_DEFAULT1 | (1U << 7);  // HLT exiting

  u8 launch_code[] = {
    0x0F, 0x01, 0xC2,  // VMLAUNCH
    0xF4,              // HLT (host resumes here)
  };
  int result = run_code(model, CODE_ADDR, launch_code, sizeof(launch_code));
  ASSERT_EQ(result, RUN_HALTED);
  ASSERT_TRUE(model.zin_vmx_root);
  ASSERT_TRUE(!model.zin_vmx_non_root);
  ASSERT_EQ(model.zvmcs.zexit_reason, 0x0CU);  // VMEXIT_HLT

  model.model_fini();
}

// =========================================================================
// Test: Guest IN with proc_controls[24]=1 causes VM exit with reason 0x1E
// =========================================================================
TEST(io_exit) {
  x86::Model model;
  init_vmx_model(model);

  // IN AL, 0x71 (port 0x71, size 1 byte, direction=IN)
  u8 guest_code[] = { 0xE4, 0x71 };  // IN AL, 0x71
  setup_guest_vmcs(model, guest_code, sizeof(guest_code));
  model.zvmcs.zprimary_proc_controls = PROC_DEFAULT1 | (1U << 24);  // Unconditional I/O exiting

  u8 launch_code[] = {
    0x0F, 0x01, 0xC2,
    0xF4,
  };
  int result = run_code(model, CODE_ADDR, launch_code, sizeof(launch_code));
  ASSERT_EQ(result, RUN_HALTED);
  ASSERT_TRUE(model.zin_vmx_root);
  ASSERT_EQ(model.zvmcs.zexit_reason, 0x1EU);  // VMEXIT_IO_INSTRUCTION
  // Qualification: port 0x71 in bits [31:16], size=0 (byte) in bits [2:0], direction=IN (bit 3)
  ASSERT_EQ(model.zvmcs.zexit_qualification, (0x71UL << 16) | 0x8UL);

  model.model_fini();
}

// =========================================================================
// Test: VMLAUNCH then VMRESUME works correctly
// =========================================================================
TEST(vmresume) {
  x86::Model model;
  init_vmx_model(model);

  // First: launch with CPUID to get an exit
  u8 guest_cpuid[] = { 0x0F, 0xA2 };  // CPUID
  setup_guest_vmcs(model, guest_cpuid, sizeof(guest_cpuid));

  u8 launch_code[] = {
    0x0F, 0x01, 0xC2,  // VMLAUNCH
    0xF4,
  };
  int result = run_code(model, CODE_ADDR, launch_code, sizeof(launch_code));
  ASSERT_EQ(result, RUN_HALTED);
  ASSERT_TRUE(model.zin_vmx_root);
  ASSERT_EQ(model.zvmcs.zexit_reason, 0x0AU);  // CPUID exit

  // Now: VMRESUME — guest executes CPUID again (set guest RIP back)
  model.zvmcs.zguest_rip = GUEST_CODE;

  u8 resume_code[] = {
    0x0F, 0x01, 0xC3,  // VMRESUME
    0xF4,
  };
  result = run_code(model, CODE_ADDR, resume_code, sizeof(resume_code));
  ASSERT_EQ(result, RUN_HALTED);
  ASSERT_TRUE(model.zin_vmx_root);
  ASSERT_EQ(model.zvmcs.zexit_reason, 0x0AU);  // CPUID exit again

  model.model_fini();
}

// =========================================================================
// Test: MSR bitmap — RDMSR with bit=1 exits, bit=0 doesn't
// =========================================================================
static constexpr u64 MSR_BITMAP_ADDR = 0x204000;  // 4KB aligned
TEST(msr_bitmap) {
  x86::Model model;
  init_vmx_model(model);

  // Set up MSR bitmap: bit for MSR 0x10 (RDMSR, low range) = 1
  // MSR 0x10 is byte 2, bit 0 (0x10 / 8 = 2, 0x10 % 8 = 0)
  memset(model.phys_mem.ram_ptr() + MSR_BITMAP_ADDR, 0, 4096);
  model.phys_mem.write8(MSR_BITMAP_ADDR + 2, 0x01);  // Set bit for MSR 0x10

  // Guest code: MOV ECX, 0x10; RDMSR
  u8 guest_code[] = {
    0xB9, 0x10, 0x00, 0x00, 0x00,  // MOV ECX, 0x10
    0x0F, 0x32,                      // RDMSR
  };
  setup_guest_vmcs(model, guest_code, sizeof(guest_code));
  model.zvmcs.zprimary_proc_controls = PROC_DEFAULT1 | (1U << 28);  // Use MSR bitmaps
  model.zvmcs.zmsr_bitmap = MSR_BITMAP_ADDR;

  u8 launch_code[] = {
    0x0F, 0x01, 0xC2,
    0xF4,
  };
  int result = run_code(model, CODE_ADDR, launch_code, sizeof(launch_code));
  ASSERT_EQ(result, RUN_HALTED);
  ASSERT_TRUE(model.zin_vmx_root);
  ASSERT_EQ(model.zvmcs.zexit_reason, 0x1FU);  // VMEXIT_RDMSR

  model.model_fini();
}

// =========================================================================
// MOV to/from CR exits and the TPR shadow
// =========================================================================
static void launch_guest(x86::Model &model) {
  u8 launch_code[] = {
    0x0F, 0x01, 0xC2,  // VMLAUNCH
    0xF4,              // HLT (host resumes here)
  };
  run_code(model, CODE_ADDR, launch_code, sizeof(launch_code));
}

TEST(cr8_load_exit) {
  x86::Model model;
  init_vmx_model(model);
  u8 guest_code[] = { 0x44, 0x0F, 0x22, 0xC1 };  // MOV CR8, RCX
  setup_guest_vmcs(model, guest_code, sizeof(guest_code));
  model.zvmcs.zprimary_proc_controls = PROC_DEFAULT1 | (1U << 19);  // CR8-load exiting
  model.zGPR.data[1] = 5;
  launch_guest(model);
  ASSERT_TRUE(model.zin_vmx_root && !model.zin_vmx_non_root);
  ASSERT_EQ(model.zvmcs.zexit_reason, 0x1CU);
  ASSERT_EQ(model.zvmcs.zexit_qualification, 0x108UL);  // CR8, MOV to, RCX
  ASSERT_EQ(model.zvmcs.zexit_instr_length, 4U);
  ASSERT_EQ(model.zvmcs.zguest_rip, GUEST_CODE);
  ASSERT_EQ(model.zCR8, 0U);
  model.model_fini();
}

TEST(cr8_store_exit) {
  x86::Model model;
  init_vmx_model(model);
  u8 guest_code[] = { 0x44, 0x0F, 0x20, 0xC2 };  // MOV RDX, CR8
  setup_guest_vmcs(model, guest_code, sizeof(guest_code));
  model.zvmcs.zprimary_proc_controls = PROC_DEFAULT1 | (1U << 20);  // CR8-store exiting
  launch_guest(model);
  ASSERT_EQ(model.zvmcs.zexit_reason, 0x1CU);
  ASSERT_EQ(model.zvmcs.zexit_qualification, 0x218UL);  // CR8, MOV from, RDX
  model.model_fini();
}

TEST(cr3_store_exit) {
  x86::Model model;
  init_vmx_model(model);
  u8 guest_code[] = { 0x0F, 0x20, 0xD8 };  // MOV RAX, CR3
  setup_guest_vmcs(model, guest_code, sizeof(guest_code));
  model.zvmcs.zprimary_proc_controls = PROC_DEFAULT1 | (1U << 16);  // CR3-store exiting
  launch_guest(model);
  ASSERT_EQ(model.zvmcs.zexit_reason, 0x1CU);
  ASSERT_EQ(model.zvmcs.zexit_qualification, 0x13UL);  // CR3, MOV from, RAX
  model.model_fini();
}

TEST(cr3_load_targets) {
  x86::Model model;
  init_vmx_model(model);
  u8 guest_code[] = {
    0x0F, 0x20, 0xD8,  // MOV RAX, CR3
    0x0F, 0x22, 0xD8,  // MOV CR3, RAX
    0x0F, 0xA2,        // CPUID
  };
  setup_guest_vmcs(model, guest_code, sizeof(guest_code));
  model.zvmcs.zprimary_proc_controls = PROC_DEFAULT1 | (1U << 15);  // CR3-load exiting
  model.zvmcs.zcr3_target_count = 2;
  model.zvmcs.zcr3_target_1 = model.zCR3;
  launch_guest(model);
  ASSERT_EQ(model.zvmcs.zexit_reason, 0x0AU);  // CR3 matched a target
  model.model_fini();

  x86::Model model2;
  init_vmx_model(model2);
  setup_guest_vmcs(model2, guest_code, sizeof(guest_code));
  model2.zvmcs.zprimary_proc_controls = PROC_DEFAULT1 | (1U << 15);
  model2.zvmcs.zcr3_target_count = 1;  // target 1 is not considered
  model2.zvmcs.zcr3_target_1 = model2.zCR3;
  launch_guest(model2);
  ASSERT_EQ(model2.zvmcs.zexit_reason, 0x1CU);
  ASSERT_EQ(model2.zvmcs.zexit_qualification, 0x3UL);  // CR3, MOV to, RAX
  ASSERT_EQ(model2.zvmcs.zguest_rip, GUEST_CODE + 3);
  model2.model_fini();
}

static constexpr u64 VAPIC_ADDR = 0x205000;  // 4KB aligned
TEST(tpr_shadow) {
  x86::Model model;
  init_vmx_model(model);
  u8 guest_code[] = {
    0x44, 0x0F, 0x20, 0xC0,        // MOV RAX, CR8
    0xB9, 0x04, 0x00, 0x00, 0x00,  // MOV ECX, 4
    0x44, 0x0F, 0x22, 0xC1,        // MOV CR8, RCX (4 >= threshold: no exit)
    0x44, 0x0F, 0x20, 0xC2,        // MOV RDX, CR8
    0xB9, 0x02, 0x00, 0x00, 0x00,  // MOV ECX, 2
    0x44, 0x0F, 0x22, 0xC1,        // MOV CR8, RCX (2 < 3: TPR below threshold)
    0x0F, 0xA2,                    // CPUID
  };
  setup_guest_vmcs(model, guest_code, sizeof(guest_code));
  model.zvmcs.zprimary_proc_controls = PROC_DEFAULT1 | (1U << 21);  // Use TPR shadow
  model.zvmcs.zvirtual_apic_page_addr = VAPIC_ADDR;
  model.zvmcs.ztpr_threshold = 3;
  model.phys_mem.write32(VAPIC_ADDR + 0x80, 0x0000AB57);
  launch_guest(model);
  ASSERT_TRUE(model.zin_vmx_root && !model.zin_vmx_non_root);
  ASSERT_EQ(model.zGPR.data[0], 5UL);  // VTPR[7:4]
  ASSERT_EQ(model.zGPR.data[2], 4UL);
  ASSERT_EQ(model.phys_mem.read32(VAPIC_ADDR + 0x80), 0x20U);
  ASSERT_EQ(model.zvmcs.zexit_reason, 0x2BU);  // TPR below threshold
  ASSERT_EQ(model.zvmcs.zexit_qualification, 0UL);
  ASSERT_EQ(model.zvmcs.zguest_rip, GUEST_CODE + 26);  // trap-like
  ASSERT_EQ(model.zCR8, 0U);  // the APIC TPR is untouched
  model.model_fini();
}

TEST(tpr_shadow_entry_checks) {
  x86::Model model;
  init_vmx_model(model);
  u8 guest_code[] = { 0x0F, 0xA2 };
  setup_guest_vmcs(model, guest_code, sizeof(guest_code));
  model.zvmcs.zprimary_proc_controls = PROC_DEFAULT1 | (1U << 21);
  model.zvmcs.zvirtual_apic_page_addr = VAPIC_ADDR;
  model.phys_mem.write32(VAPIC_ADDR + 0x80, 0x50);
  model.zvmcs.ztpr_threshold = 6;  // above VTPR[7:4]
  launch_guest(model);
  ASSERT_TRUE(!model.zin_vmx_non_root);
  ASSERT_EQ(model.zvmcs.zvm_instruction_error, 7U);

  model.zvmcs.ztpr_threshold = 5;
  model.zvmcs.zvirtual_apic_page_addr = VAPIC_ADDR + 0x80;  // misaligned
  launch_guest(model);
  ASSERT_TRUE(!model.zin_vmx_non_root);

  model.zvmcs.zvirtual_apic_page_addr = VAPIC_ADDR;
  launch_guest(model);
  ASSERT_EQ(model.zvmcs.zexit_reason, 0x0AU);  // entered and exited on CPUID
  model.model_fini();
}

// Invalid guest control registers are a VM-entry failure (SDM §27.3.1.1,
// §27.8): exit reason 33 with bit 31 set, not VMfailValid.
TEST(guest_cr_entry_failure) {
  for (int which = 0; which < 4; which++) {
    x86::Model model;
    init_vmx_model(model);
    u8 guest_code[] = { 0x0F, 0xA2 };
    setup_guest_vmcs(model, guest_code, sizeof(guest_code));
    model.zvmcs.zvm_instruction_error = 0;
    switch (which) {
    case 0: model.zvmcs.zguest_cr0 &= ~1ULL; break;           // PE without unrestricted guest
    case 1: model.zvmcs.zguest_cr0 |= 1ULL << 32; break;      // reserved CR0 bit
    case 2: model.zvmcs.zguest_cr4 &= ~(1ULL << 5); break;    // IA-32e guest without PAE
    case 3: model.zvmcs.zguest_cr4 |= 1ULL << 40; break;      // reserved CR4 bit
    }
    launch_guest(model);
    ASSERT_TRUE(model.zin_vmx_root && !model.zin_vmx_non_root);
    ASSERT_EQ(model.zvmcs.zexit_reason, 0x80000021U);
    ASSERT_EQ(model.zvmcs.zvm_instruction_error, 0U);
    ASSERT_EQ(model.zvmcs.zlaunch_state, 0U);
    model.model_fini();
  }
}

// =========================================================================
// Test: a guest fault intercepted by the exception bitmap exits to the host
// =========================================================================
TEST(exception_bitmap_exit) {
  x86::Model model;
  init_vmx_model(model);
  u8 guest_code[] = { 0x0F, 0x0B };  // UD2
  setup_guest_vmcs(model, guest_code, sizeof(guest_code));
  model.zvmcs.zexception_bitmap = (1U << 6);  // #UD
  model.zsystem_state = x86::zSysRunning;  // setup_guest_vmcs ends in HLT
  u8 launch[] = { 0x0F, 0x01, 0xC2 };  // VMLAUNCH
  run_code(model, CODE_ADDR, launch, sizeof(launch), 1);
  ASSERT_TRUE(model.zin_vmx_non_root);
  // Deliver the guest's #UD (system mode) so the exception bitmap applies.
  model.zsystem_mode = true;
  model.za20_enabled = true;
  model.zstep(UNIT);
  ASSERT_TRUE(model.zin_vmx_root && !model.zin_vmx_non_root);
  ASSERT_EQ(model.zvmcs.zexit_reason, 0x0U);  // exception or NMI
  ASSERT_EQ(model.zvmcs.zexit_interruption_info, 0x80000306U);
  ASSERT_EQ(model.zvmcs.zguest_rip, GUEST_CODE);  // fault: at the UD2
  ASSERT_EQ(model.zexception_depth, 0L);
  model.model_fini();
}

// =========================================================================
// Test: a VM exit saves the guest's DR7 and sets DR7 to 400H (SDM §28.5.1)
// =========================================================================
TEST(vm_exit_resets_dr7) {
  x86::Model model;
  init_vmx_model(model);
  u8 guest_code[] = { 0x0F, 0xA2 };  // CPUID
  setup_guest_vmcs(model, guest_code, sizeof(guest_code));
  model.zvmcs.zguest_dr7 = 0x700;  // LE and GE: no breakpoint enabled
  launch_guest(model);
  ASSERT_EQ(model.zvmcs.zexit_reason, 0x0AU);  // CPUID
  ASSERT_EQ(model.zvmcs.zguest_dr7, 0x700UL);
  ASSERT_EQ(model.zDR7, 0x400UL);
  model.model_fini();
}

// =========================================================================
// Test: a triple fault in the guest causes VM exit 2, with no IDT-vectoring
// information (SDM §26.2, §28.2.4)
// =========================================================================
TEST(guest_triple_fault_exit) {
  x86::Model model;
  init_vmx_model(model);
  u8 guest_code[] = { 0x0F, 0x0B };  // UD2; the guest's IDT is empty
  setup_guest_vmcs(model, guest_code, sizeof(guest_code));
  model.zsystem_state = x86::zSysRunning;  // setup_guest_vmcs ends in HLT
  u8 launch[] = { 0x0F, 0x01, 0xC2 };  // VMLAUNCH
  run_code(model, CODE_ADDR, launch, sizeof(launch), 1);
  ASSERT_TRUE(model.zin_vmx_non_root);
  // Deliver the guest's #UD (system mode): #UD, #GP, #DF, then a triple fault.
  model.zsystem_mode = true;
  model.za20_enabled = true;
  model.zstep(UNIT);
  ASSERT_TRUE(!model.zfault_pending);
  ASSERT_TRUE(model.zin_vmx_root && !model.zin_vmx_non_root);
  ASSERT_EQ(model.zvmcs.zexit_reason, 0x2U);  // triple fault
  ASSERT_EQ(model.zvmcs.zexit_qualification, 0UL);
  ASSERT_EQ(model.zvmcs.zidt_vectoring_info, 0U);
  ASSERT_EQ(model.zvmcs.zguest_rip, GUEST_CODE);
  model.model_fini();
}

// =========================================================================
// Test: VM entry delivers an injected event whatever the exception bitmap
// says; an exception that the delivery raises is subject to it (SDM §27.6.1.2)
// =========================================================================
static constexpr u64 GUEST_IDT     = 0x206000;  // 4KB aligned
static constexpr u64 GUEST_GDT     = 0x206800;  // same page as the IDT
static constexpr u64 GUEST_HANDLER = 0x301000;

TEST(injected_event_ignores_exception_bitmap) {
  x86::Model model;
  init_vmx_model(model);
  u8 guest_code[] = { 0x90 };  // NOP
  setup_guest_vmcs(model, guest_code, sizeof(guest_code));
  // Guest GDT: selector 08H is a 64-bit code segment; guest IDT: vector 6
  // is a 64-bit interrupt gate to GUEST_HANDLER through it.
  model.phys_mem.write64(GUEST_GDT + 0x08, 0x00AF9B000000FFFFUL);
  model.phys_mem.write64(GUEST_IDT + 6 * 16,
                         (GUEST_HANDLER & 0xFFFF) | 0x08UL << 16 | 0x8E00UL << 32 | (GUEST_HANDLER >> 16) << 48);
  model.zvmcs.zguest_gdtr_base = GUEST_GDT;
  model.zvmcs.zguest_gdtr_limit = 0x17;
  model.zvmcs.zguest_idtr_base = GUEST_IDT;
  model.zvmcs.zguest_idtr_limit = 0xFFF;
  model.zvmcs.zexception_bitmap = (1U << 6);          // intercept #UD
  model.zvmcs.zentry_interruption_info = 0x80000306;  // inject #UD
  model.zsystem_state = x86::zSysRunning;  // setup_guest_vmcs ends in HLT
  model.zsystem_mode = true;
  model.za20_enabled = true;
  u8 launch[] = { 0x0F, 0x01, 0xC2 };  // VMLAUNCH
  run_code(model, CODE_ADDR, launch, sizeof(launch), 1);
  ASSERT_TRUE(model.zin_vmx_non_root);
  ASSERT_EQ(model.zRIP, GUEST_HANDLER);
  ASSERT_EQ(model.zvmcs.zentry_interruption_info, 0x00000306U);
  model.model_fini();
}

TEST(injected_event_delivery_fault_exits) {
  x86::Model model;
  init_vmx_model(model);
  u8 guest_code[] = { 0x90 };  // NOP; the guest's IDT is empty
  setup_guest_vmcs(model, guest_code, sizeof(guest_code));
  model.zvmcs.zexception_bitmap = (1U << 13);         // intercept #GP
  model.zvmcs.zentry_interruption_info = 0x80000306;  // inject #UD
  model.zsystem_state = x86::zSysRunning;  // setup_guest_vmcs ends in HLT
  model.zsystem_mode = true;
  model.za20_enabled = true;
  u8 launch[] = { 0x0F, 0x01, 0xC2 };  // VMLAUNCH
  run_code(model, CODE_ADDR, launch, sizeof(launch), 1);
  // Delivering the #UD raises #GP (no gate), which the bitmap intercepts.
  ASSERT_TRUE(model.zin_vmx_root && !model.zin_vmx_non_root);
  ASSERT_EQ(model.zvmcs.zexit_reason, 0x0U);  // exception or NMI
  ASSERT_EQ(model.zvmcs.zexit_interruption_info, 0x80000B0DU);
  model.model_fini();
}

// =========================================================================
// Test: VM entry checks the controls against the capability MSRs and the
// host state (SDM Vol.3C §27.2)
// =========================================================================
TEST(vmentry_control_and_host_checks) {
  for (int which = 0; which < 4; which++) {
    x86::Model model;
    init_vmx_model(model);
    u8 guest_code[] = { 0x0F, 0xA2 };
    setup_guest_vmcs(model, guest_code, sizeof(guest_code));
    u64 expected = 7;  // invalid control field(s)
    switch (which) {
    case 0: model.zvmcs.zpin_based_controls &= ~0x10U; break;   // default1 bit clear
    case 1: model.zvmcs.zexit_controls &= ~(1U << 15); break;   // no ack on exit
    case 2: model.zvmcs.zhost_rip = 1ULL << 63; expected = 8; break;  // non-canonical
    case 3: model.zvmcs.zhost_tr_selector = 0; expected = 8; break;   // null TR
    }
    launch_guest(model);
    ASSERT_TRUE(model.zin_vmx_root && !model.zin_vmx_non_root);
    ASSERT_EQ((u64)model.zvmcs.zvm_instruction_error, expected);
    model.model_fini();
  }
}

// Launch the guest, then run one guest step in system mode.
static void launch_and_step_guest(x86::Model &model) {
  model.zsystem_state = x86::zSysRunning;  // setup_guest_vmcs ends in HLT
  u8 launch[] = { 0x0F, 0x01, 0xC2 };  // VMLAUNCH
  run_code(model, CODE_ADDR, launch, sizeof(launch), 1);
  ASSERT_TRUE(model.zin_vmx_non_root);
  model.zsystem_mode = true;
  model.za20_enabled = true;
  model.zstep(UNIT);
  ASSERT_TRUE(model.zin_vmx_root && !model.zin_vmx_non_root);
}

// =========================================================================
// Test: the exception bitmap applies to INT3 (a software exception) but
// not to INT n; a fault in the delivery of INT n reports it as IDT-vectoring
// information (SDM Vol.3C §26.2, §28.2.4)
// =========================================================================
TEST(exception_bitmap_event_types) {
  for (int int_n = 0; int_n < 2; int_n++) {
    x86::Model model;
    init_vmx_model(model);
    u8 int3[] = { 0xCC };
    u8 intn3[] = { 0xCD, 0x03 };
    if (int_n) setup_guest_vmcs(model, intn3, sizeof(intn3));
    else setup_guest_vmcs(model, int3, sizeof(int3));
    // The IDT limit is 0: the delivery of vector 3 raises #GP.
    model.zvmcs.zexception_bitmap = (1U << 3) | (1U << 13);
    launch_and_step_guest(model);
    ASSERT_EQ(model.zvmcs.zexit_reason, 0x0U);
    ASSERT_EQ(model.zvmcs.zguest_rip, GUEST_CODE);
    if (int_n) {
      ASSERT_EQ(model.zvmcs.zexit_interruption_info, 0x80000B0DU);  // #GP
      ASSERT_EQ(model.zvmcs.zexit_interruption_errcode, 0x1AU);     // IDT, vector 3
      ASSERT_EQ(model.zvmcs.zidt_vectoring_info, 0x80000403U);      // INT 3
      ASSERT_EQ(model.zvmcs.zexit_instr_length, 2U);
    } else {
      ASSERT_EQ(model.zvmcs.zexit_interruption_info, 0x80000603U);  // INT3
      ASSERT_EQ(model.zvmcs.zidt_vectoring_info, 0U);
      ASSERT_EQ(model.zvmcs.zexit_instr_length, 1U);
    }
    model.model_fini();
  }
}

// =========================================================================
// Test: a #PF VM exit reports the address in the exit qualification and
// leaves CR2 unchanged (SDM Vol.3C §28.2.1)
// =========================================================================
TEST(page_fault_exit_keeps_cr2) {
  x86::Model model;
  init_vmx_model(model);
  u8 guest_code[] = { 0x48, 0x8B, 0x04, 0x25, 0x00, 0x00, 0x80, 0x00 };  // mov rax, [0x800000]
  setup_guest_vmcs(model, guest_code, sizeof(guest_code));
  model.zvmcs.zexception_bitmap = 1U << 14;
  model.zCR2 = 0x1234;
  launch_and_step_guest(model);
  ASSERT_EQ(model.zvmcs.zexit_reason, 0x0U);
  ASSERT_EQ(model.zvmcs.zexit_interruption_info, 0x80000B0EU);
  ASSERT_EQ(model.zvmcs.zexit_interruption_errcode, 0U);  // not present, read
  ASSERT_EQ(model.zvmcs.zexit_qualification, 0x800000UL);
  ASSERT_EQ(model.zCR2, 0x1234UL);
  model.model_fini();
}

// =========================================================================
// Test: interrupt-window exiting exits once IF=1 (SDM Vol.3C §26.7.5)
// =========================================================================
TEST(interrupt_window_exit) {
  x86::Model model;
  init_vmx_model(model);
  u8 guest_code[] = { 0x90 };
  setup_guest_vmcs(model, guest_code, sizeof(guest_code));
  model.zvmcs.zprimary_proc_controls |= 1U << 2;
  model.zvmcs.zguest_rflags = 0x202;
  launch_and_step_guest(model);
  ASSERT_EQ(model.zvmcs.zexit_reason, 0x7U);
  ASSERT_EQ(model.zvmcs.zguest_rip, GUEST_CODE);
  model.model_fini();
}

// =========================================================================
// Test: CR0 bits owned by the host (guest/host mask) read from the read
// shadow, and writes, CLTS and LMSW exit when they would change the shadow
// value; writes that do not exit leave the host-owned bits (SDM Vol.3C
// §26.1.3, §26.3)
// =========================================================================
TEST(cr0_guest_host_mask) {
  for (int which = 0; which < 5; which++) {
    x86::Model model;
    init_vmx_model(model);
    std::vector<u8> code;
    switch (which) {
    case 0: code = { 0x0F, 0x20, 0xC0, 0x0F, 0xA2 }; break;   // mov rax, cr0; cpuid
    case 1: code = { 0x0F, 0x06 }; break;                     // clts
    case 2: code = { 0x0F, 0x20, 0xC0, 0x48, 0x83, 0xC8, 0x08,
                     0x0F, 0x22, 0xC0 }; break;               // set TS via mov cr0
    case 3: code = { 0x0F, 0x20, 0xC0, 0x0F, 0x22, 0xC0,
                     0x0F, 0xA2 }; break;                     // mov cr0, (shadowed) cr0; cpuid
    case 4: code = { 0xB8, 0x08, 0x00, 0x00, 0x00,
                     0x0F, 0x01, 0xF0 }; break;               // lmsw ax (TS)
    }
    setup_guest_vmcs(model, code.data(), code.size());
    model.zvmcs.zcr0_guest_host_mask = 8;                     // TS
    model.zvmcs.zcr0_read_shadow = (which == 2 || which == 4) ? 0 : 8;
    launch_guest(model);
    ASSERT_TRUE(model.zin_vmx_root && !model.zin_vmx_non_root);
    switch (which) {
    case 0:
      ASSERT_EQ(model.zvmcs.zexit_reason, 0xAU);
      ASSERT_EQ(model.zGPR.data[0] & 8, 8UL);
      break;
    case 1:
      ASSERT_EQ(model.zvmcs.zexit_reason, 0x1CU);
      ASSERT_EQ(model.zvmcs.zexit_qualification, 0x20UL);  // CLTS
      break;
    case 2:
      ASSERT_EQ(model.zvmcs.zexit_reason, 0x1CU);
      ASSERT_EQ(model.zvmcs.zexit_qualification, 0UL);     // CR0, MOV to, RAX
      ASSERT_EQ(model.zvmcs.zguest_rip, GUEST_CODE + 7);
      break;
    case 3:
      ASSERT_EQ(model.zvmcs.zexit_reason, 0xAU);
      ASSERT_EQ(model.zvmcs.zguest_cr0 & 8, 0UL);          // TS left as it was
      break;
    case 4:
      ASSERT_EQ(model.zvmcs.zexit_reason, 0x1CU);
      ASSERT_EQ(model.zvmcs.zexit_qualification, 0x80030UL);  // LMSW, source 8
      break;
    }
    model.model_fini();
  }
}

// =========================================================================

static constexpr u64 EPT_PML4 = 0x206000;
static constexpr u64 EPT_PDPT = 0x207000;

static void setup_vm86_guest(x86::Model &model) {
  static const u8 cpuid[] = {0x0f, 0xa2};
  setup_guest_vmcs(model, cpuid, sizeof(cpuid));
  auto &v = model.zvmcs;
  v.zguest_cr0 = 0x21; // PE, NE; unrestricted guest without paging
  v.zguest_cr4 = 0x2000;
  v.zguest_efer = 0;
  v.zentry_controls = ENTRY_DEFAULT1;
  v.zprimary_proc_controls = PROC_DEFAULT1 | (1U << 31);
  // Unrestricted guest, which requires EPT: identity-map the first 1GB.
  v.zsecondary_proc_controls = (1U << 7) | (1U << 1);
  model.phys_mem.write64(EPT_PML4, EPT_PDPT | 7);
  model.phys_mem.write64(EPT_PDPT, (6 << 3) | 0x80 | 7);
  v.zept_pointer = EPT_PML4 | (3 << 3) | 6;
  v.zguest_rip = 0x100;
  v.zguest_rsp = 0x8000;
  v.zguest_rflags = 2 | (1U << 17) | (1U << 19) | (1U << 20);
  v.zguest_cs_selector = 0x2000;
  v.zguest_cs_base = 0x20000;
  v.zguest_cs_limit = 0xffff;
  v.zguest_cs_access = 0xf3;
  v.zguest_ss_selector = v.zguest_ds_selector = v.zguest_es_selector = 0;
  v.zguest_fs_selector = v.zguest_gs_selector = 0;
  v.zguest_ss_base = v.zguest_ds_base = v.zguest_es_base = 0;
  v.zguest_fs_base = v.zguest_gs_base = 0;
  v.zguest_ss_limit = v.zguest_ds_limit = v.zguest_es_limit = 0xffff;
  v.zguest_fs_limit = v.zguest_gs_limit = 0xffff;
  v.zguest_ss_access = v.zguest_ds_access = v.zguest_es_access = 0xf3;
  v.zguest_fs_access = v.zguest_gs_access = 0xf3;
  model.phys_mem.write_bytes(0x20100, cpuid, sizeof(cpuid));
}

TEST(vm86_guest_entry_and_exit) {
  x86::Model model;
  init_vmx_model(model);
  setup_vm86_guest(model);
  const u64 flags = model.zvmcs.zguest_rflags;
  static const u8 launch[] = {0x0f, 0x01, 0xc2};
  model.phys_mem.write_bytes(CODE_ADDR, launch, sizeof(launch));
  model.zRIP = CODE_ADDR;
  model.zsystem_state = x86::zSysRunning;
  model.zstep(UNIT);
  ASSERT_EQ(model.zfault_pending, false);
  ASSERT_EQ(model.zin_vmx_non_root, true);
  ASSERT_EQ(model.zcur_mode, x86::zVirtual8086Mode);
  ASSERT_EQ(model.zcur_cpl, 3L);
  ASSERT_EQ((u64)model.zRIP, 0x100UL);
  ASSERT_EQ((u64)model.zread_rflags(UNIT), flags);
  // Without "load IA32_EFER", the "IA-32e mode guest" control (0) gives LMA,
  // but LME stays set when the guest's CR0.PG is 0 (SDM Vol.3C §27.3.2.1).
  ASSERT_EQ((u64)model.zEFER & 0x500, 0x100UL);

  model.zstep(UNIT); // CPUID exits to the 64-bit host.
  ASSERT_EQ(model.zfault_pending, false);
  ASSERT_EQ(model.zin_vmx_non_root, false);
  ASSERT_EQ(model.zcur_mode, x86::zLongMode);
  ASSERT_EQ(model.zcur_cpl, 0L);
  ASSERT_EQ((u64)model.zvmcs.zexit_reason, 0xaUL);
  ASSERT_EQ((u64)model.zvmcs.zguest_rflags, flags);
  ASSERT_EQ((u64)model.zvmcs.zguest_cs_access, 0xf3UL);
  ASSERT_EQ((u64)model.zread_rflags(UNIT), 2UL);
  ASSERT_EQ((u64)model.zRIP, CODE_ADDR + 3);
  model.model_fini();
}

TEST(vm86_guest_segment_checks) {
  x86::Model model;
  init_vmx_model(model);
  setup_vm86_guest(model);
  ASSERT_EQ(model.zcheck_vmentry_guest_state(UNIT), true);
  model.zvmcs.zguest_cs_base = 0;
  ASSERT_EQ(model.zcheck_vmentry_guest_state(UNIT), false);
  model.zvmcs.zguest_cs_base = 0x20000;
  model.zvmcs.zguest_ss_limit = 0xffffffff;
  ASSERT_EQ(model.zcheck_vmentry_guest_state(UNIT), false);
  model.zvmcs.zguest_ss_limit = 0xffff;
  model.zvmcs.zguest_ds_access = 0x40f3; // 32-bit default is invalid.
  ASSERT_EQ(model.zcheck_vmentry_guest_state(UNIT), false);
  model.zvmcs.zguest_ds_access = 0xf3;
  ASSERT_EQ(model.zcheck_vmentry_guest_state(UNIT), true);
  model.model_fini();
}


TEST(ept_misconfig_exit) {
  // An EPT leaf with memory type 2 is a misconfiguration (SDM Vol.3C
  // §29.3.3.1): the guest's first fetch exits with reason 49.
  x86::Model model;
  init_vmx_model(model);
  setup_vm86_guest(model);
  model.phys_mem.write64(EPT_PDPT, (2 << 3) | 0x80 | 7);
  static const u8 launch[] = {0x0f, 0x01, 0xc2};
  model.phys_mem.write_bytes(CODE_ADDR, launch, sizeof(launch));
  model.zRIP = CODE_ADDR;
  model.zsystem_state = x86::zSysRunning;
  model.zstep(UNIT);
  ASSERT_EQ(model.zin_vmx_non_root, true);
  model.zstep(UNIT);
  ASSERT_EQ(model.zin_vmx_non_root, false);
  ASSERT_EQ((u64)model.zvmcs.zexit_reason, 49UL);
  ASSERT_EQ((u64)model.zvmcs.zguest_physical_address, 0x20100UL);
  model.model_fini();
}

// A guest with MTF (primary control 27) and a 64-bit #UD gate to
// GUEST_HANDLER; the VMLAUNCH has run, in system mode.
static void launch_mtf_guest(x86::Model &model, const u8 *code, size_t len,
                             u32 inject = 0) {
  init_vmx_model(model);
  setup_guest_vmcs(model, code, len);
  model.phys_mem.write64(GUEST_GDT + 0x08, 0x00AF9B000000FFFFUL);
  model.phys_mem.write64(GUEST_IDT + 6 * 16,
                         (GUEST_HANDLER & 0xFFFF) | 0x08UL << 16 | 0x8E00UL << 32 | (GUEST_HANDLER >> 16) << 48);
  model.zvmcs.zguest_gdtr_base = GUEST_GDT;
  model.zvmcs.zguest_gdtr_limit = 0x17;
  model.zvmcs.zguest_idtr_base = GUEST_IDT;
  model.zvmcs.zguest_idtr_limit = 0xFFF;
  model.zvmcs.zprimary_proc_controls |= 1U << 27;
  model.zvmcs.zentry_interruption_info = inject;
  model.zsystem_state = x86::zSysRunning;  // setup_guest_vmcs ends in HLT
  model.zsystem_mode = true;
  model.za20_enabled = true;
  u8 launch[] = { 0x0F, 0x01, 0xC2 };  // VMLAUNCH
  run_code(model, CODE_ADDR, launch, sizeof(launch), 1);
}

// =========================================================================
// Test: the monitor trap flag (SDM Vol.3C §26.5.2): an MTF VM exit after
// one guest instruction, the delivery of its fault, one REP iteration, or
// HLT; before the first instruction after an injection.
// =========================================================================
TEST(monitor_trap_flag) {
  {  // One instruction; the VM entry itself is not followed by an MTF exit.
    x86::Model model;
    u8 code[] = { 0x90, 0x90 };  // NOP; NOP
    launch_mtf_guest(model, code, sizeof(code));
    ASSERT_TRUE(model.zin_vmx_non_root);
    model.zstep(UNIT);
    ASSERT_TRUE(model.zin_vmx_root && !model.zin_vmx_non_root);
    ASSERT_EQ(model.zvmcs.zexit_reason, 0x25U);
    ASSERT_EQ(model.zvmcs.zguest_rip, GUEST_CODE + 1);
    model.model_fini();
  }
  {  // A fault: after its delivery.
    x86::Model model;
    u8 code[] = { 0x0F, 0x0B };  // UD2
    launch_mtf_guest(model, code, sizeof(code));
    model.zstep(UNIT);
    ASSERT_TRUE(!model.zin_vmx_non_root);
    ASSERT_EQ(model.zvmcs.zexit_reason, 0x25U);
    ASSERT_EQ(model.zvmcs.zguest_rip, GUEST_HANDLER);
    ASSERT_EQ(model.zvmcs.zidt_vectoring_info, 0U);
    model.model_fini();
  }
  {  // REP STOSB: after the first iteration.
    x86::Model model;
    u8 code[] = { 0xF3, 0xAA };
    launch_mtf_guest(model, code, sizeof(code));
    model.zGPR.data[1] = 3;
    model.zGPR.data[7] = DATA_ADDR;
    model.zstep(UNIT);
    ASSERT_TRUE(!model.zin_vmx_non_root);
    ASSERT_EQ(model.zvmcs.zexit_reason, 0x25U);
    ASSERT_EQ(model.zvmcs.zguest_rip, GUEST_CODE);
    ASSERT_EQ(model.zGPR.data[1], 2UL);
    model.model_fini();
  }
  {  // HLT: from the HLT activity state.
    x86::Model model;
    u8 code[] = { 0xF4 };
    launch_mtf_guest(model, code, sizeof(code));
    model.zstep(UNIT);
    ASSERT_TRUE(!model.zin_vmx_non_root);
    ASSERT_EQ(model.zvmcs.zexit_reason, 0x25U);
    ASSERT_EQ(model.zvmcs.zguest_rip, GUEST_CODE + 1);
    ASSERT_EQ(model.zvmcs.zguest_activity_state, 1U);
    model.model_fini();
  }
  {  // An injected #UD: before the first instruction of its handler.
    x86::Model model;
    u8 code[] = { 0x90 };
    launch_mtf_guest(model, code, sizeof(code), 0x80000306);
    ASSERT_TRUE(!model.zin_vmx_non_root);
    ASSERT_EQ(model.zvmcs.zexit_reason, 0x25U);
    ASSERT_EQ(model.zvmcs.zguest_rip, GUEST_HANDLER);
    model.model_fini();
  }
  {  // Injected type 7, a pending MTF VM exit: before the first instruction.
    x86::Model model;
    u8 code[] = { 0x90 };
    launch_mtf_guest(model, code, sizeof(code), 0x80000700);
    ASSERT_TRUE(!model.zin_vmx_non_root);
    ASSERT_EQ(model.zvmcs.zexit_reason, 0x25U);
    ASSERT_EQ(model.zvmcs.zguest_rip, GUEST_CODE);
    model.model_fini();
  }
}

TEST(vmx_structures_bypass_ept) {
  // The I/O bitmaps and the VM-exit MSR-store area are at host-physical
  // addresses (SDM Vol.3C §25.6.4, §25.7.2): EPT, which here maps the
  // guest-physical 2-4MB to host-physical 4-6MB, does not apply to them.
  static constexpr u64 EPT_PD = 0x20C000, IO_BITMAP_A = 0x208000, IO_BITMAP_B = 0x209000,
                       MSR_STORE = 0x20A000, EPT_SHIFT = 0x200000;
  x86::Model model;
  init_vmx_model(model);
  setup_vm86_guest(model);
  static const u8 out_e9[] = {0xe6, 0xe9};  // OUT 0E9H, AL
  model.phys_mem.write_bytes(0x20100, out_e9, sizeof(out_e9));
  model.phys_mem.write64(EPT_PDPT, EPT_PD | 7);
  model.phys_mem.write64(EPT_PD, (6 << 3) | 0x80 | 7);
  model.phys_mem.write64(EPT_PD + 8, (0x200000 + EPT_SHIFT) | (6 << 3) | 0x80 | 7);
  memset(model.phys_mem.ram_ptr() + IO_BITMAP_A, 0, 0x2000);
  memset(model.phys_mem.ram_ptr() + IO_BITMAP_A + EPT_SHIFT, 0, 0x2000);
  model.phys_mem.write8(IO_BITMAP_A + 0xe9 / 8, 1 << (0xe9 % 8));
  model.zvmcs.zprimary_proc_controls |= 1U << 25;  // use I/O bitmaps
  model.zvmcs.zio_bitmap_a = IO_BITMAP_A;
  model.zvmcs.zio_bitmap_b = IO_BITMAP_B;
  model.phys_mem.write32(MSR_STORE, 0xC0000102);  // IA32_KERNEL_GS_BASE
  model.phys_mem.write64(MSR_STORE + 8, 0);
  model.phys_mem.write32(MSR_STORE + EPT_SHIFT, 0xC0000102);
  model.phys_mem.write64(MSR_STORE + EPT_SHIFT + 8, 0);
  model.zvmcs.zexit_msr_store_addr = MSR_STORE;
  model.zvmcs.zexit_msr_store_count = 1;
  model.zKERNEL_GS_BASE = 0x1234;
  static const u8 launch[] = {0x0f, 0x01, 0xc2};
  model.phys_mem.write_bytes(CODE_ADDR, launch, sizeof(launch));
  model.zRIP = CODE_ADDR;
  model.zsystem_state = x86::zSysRunning;
  model.zstep(UNIT);
  ASSERT_EQ(model.zin_vmx_non_root, true);
  model.zstep(UNIT);
  ASSERT_EQ(model.zin_vmx_non_root, false);
  ASSERT_EQ((u64)model.zvmcs.zexit_reason, 0x1EUL);  // I/O instruction
  ASSERT_EQ(model.phys_mem.read64(MSR_STORE + 8), 0x1234UL);
  ASSERT_EQ(model.phys_mem.read64(MSR_STORE + EPT_SHIFT + 8), 0UL);
  model.model_fini();
}

TEST(entry_msr_load_efer_fails) {
  // A VM-entry MSR-load entry that WRMSR would #GP on fails VM entry with
  // exit reason 34 and its 1-based index as qualification (SDM Vol.3C
  // §27.4, §27.8); the entries before it are loaded.
  x86::Model model;
  init_vmx_model(model);
  setup_vm86_guest(model);
  model.phys_mem.write32(DATA_ADDR, 0xC0000102);
  model.phys_mem.write64(DATA_ADDR + 8, 0x1234);
  model.phys_mem.write32(DATA_ADDR + 16, 0xC0000080);
  model.phys_mem.write64(DATA_ADDR + 24, 0x1000);  // SVME: reserved
  model.zvmcs.zentry_msr_load_addr = DATA_ADDR;
  model.zvmcs.zentry_msr_load_count = 2;
  u64 efer = model.zEFER;
  static const u8 launch[] = {0x0f, 0x01, 0xc2};
  model.phys_mem.write_bytes(CODE_ADDR, launch, sizeof(launch));
  model.zRIP = CODE_ADDR;
  model.zsystem_state = x86::zSysRunning;
  model.zstep(UNIT);
  ASSERT_EQ(model.zin_vmx_non_root, false);
  ASSERT_EQ((u64)model.zvmcs.zexit_reason, 0x80000022UL);
  ASSERT_EQ((u64)model.zvmcs.zexit_qualification, 2UL);
  ASSERT_EQ((u64)model.zKERNEL_GS_BASE, 0x1234UL);
  ASSERT_EQ((u64)model.zEFER, efer);
  model.model_fini();
}

TEST(pae_guest_pdptes_from_vmcs) {
  // With EPT, VM entry of a guest using PAE paging loads the PDPTEs from
  // the guest-PDPTE fields; a reserved bit fails it with exit
  // qualification 2 (SDM Vol.3C §27.3.1.6, §27.8).
  for (u64 pdpte : {0x1003ULL, 0x1001ULL}) {
    x86::Model model;
    init_vmx_model(model);
    setup_vm86_guest(model);
    model.zvmcs.zguest_cr0 = 0x80000021;
    model.zvmcs.zguest_cr4 = 0x2020;
    model.zvmcs.zguest_pdpte.data[0] = pdpte;
    static const u8 launch[] = {0x0f, 0x01, 0xc2};
    model.phys_mem.write_bytes(CODE_ADDR, launch, sizeof(launch));
    model.zRIP = CODE_ADDR;
    model.zsystem_state = x86::zSysRunning;
    model.zstep(UNIT);
    if (pdpte & 2) {
      ASSERT_EQ(model.zin_vmx_non_root, false);
      ASSERT_EQ((u64)model.zvmcs.zexit_reason, 0x80000021UL);
      ASSERT_EQ((u64)model.zvmcs.zexit_qualification, 2UL);
    } else {
      ASSERT_EQ(model.zin_vmx_non_root, true);
      ASSERT_EQ((u64)model.zpae_pdpte.data[0], pdpte);
    }
    model.model_fini();
  }
}

// =========================================================================
// Test: outside 64-bit mode VMREAD/VMWRITE use 32-bit operands
// =========================================================================
TEST(vmread_vmwrite_32bit) {
  x86::Model model;
  init_vmx_model(model);

  model.phys_mem.write64(DATA_ADDR, VMXON_REGION);
  u8 vmxon[] = {
    0xF3, 0x0F, 0xC7, 0x34, 0x25,
    (u8)(DATA_ADDR), (u8)(DATA_ADDR >> 8),
    (u8)(DATA_ADDR >> 16), (u8)(DATA_ADDR >> 24),
    0xF4,
  };
  run_code(model, CODE_ADDR, vmxon, sizeof(vmxon));
  ASSERT_TRUE(model.zin_vmx_root);
  model.phys_mem.write64(DATA_ADDR, VMCS_REGION);
  u8 vmclear[] = {
    0x66, 0x0F, 0xC7, 0x34, 0x25,
    (u8)(DATA_ADDR), (u8)(DATA_ADDR >> 8),
    (u8)(DATA_ADDR >> 16), (u8)(DATA_ADDR >> 24),
    0xF4,
  };
  run_code(model, CODE_ADDR, vmclear, sizeof(vmclear));
  u8 vmptrld[] = {
    0x0F, 0xC7, 0x34, 0x25,
    (u8)(DATA_ADDR), (u8)(DATA_ADDR >> 8),
    (u8)(DATA_ADDR >> 16), (u8)(DATA_ADDR >> 24),
    0xF4,
  };
  run_code(model, CODE_ADDR, vmptrld, sizeof(vmptrld));
  ASSERT_EQ(model.zZF, 0UL);

  // 32-bit protected mode, paging off
  model.zcur_mode = x86::zProtectedMode;
  model.zCR0 &= ~(1UL << 31);
  model.zEFER &= ~((1UL << 8) | (1UL << 10));
  model.zSegCache.data[x86::SEG_CS].zseg_l = 0;
  model.zSegCache.data[x86::SEG_CS].zseg_db = 1;

  // VMWRITE EAX, EBX: only EBX[31:0] is written
  model.zGPR.data[0] = 0x681E;                 // RAX = guest RIP encoding
  model.zGPR.data[3] = 0xFFFFFFFF00000002ULL;  // RBX
  u8 vmwrite[] = { 0x0F, 0x79, 0xC3, 0xF4 };
  run_code(model, CODE_ADDR, vmwrite, sizeof(vmwrite));
  ASSERT_EQ(model.zZF, 0UL);
  ASSERT_EQ((u64)model.zvmcs.zguest_rip, 0x2UL);

  // VMREAD [disp32], EAX: only 4 bytes of the field are stored
  model.phys_mem.write64(DATA_ADDR, ~0ULL);
  model.zvmcs.zguest_rip = 0x100000005ULL;
  model.zGPR.data[0] = 0x681E;
  u8 vmread[] = {
    0x0F, 0x78, 0x05,
    (u8)(DATA_ADDR), (u8)(DATA_ADDR >> 8),
    (u8)(DATA_ADDR >> 16), (u8)(DATA_ADDR >> 24),
    0xF4,
  };
  run_code(model, CODE_ADDR, vmread, sizeof(vmread));
  ASSERT_EQ(model.zZF, 0UL);
  ASSERT_EQ(model.phys_mem.read64(DATA_ADDR), 0xFFFFFFFF00000005ULL);

  model.model_fini();
}

int main() {
  printf("VMX tests:\n");
  run_test_vmxon_basic();
  run_test_vmxon_no_vmxe();
  run_test_vmcs_write_read();
  run_test_vmlaunch_cpuid_exit();
  run_test_vmcall_exit();
  run_test_vmcall_in_root();
  run_test_vmxoff();
  run_test_msr_vmx_basic();
  run_test_vmxon_feature_control_locked();
  run_test_vmxon_cr0_fixed_bits();
  run_test_hlt_exit();
  run_test_io_exit();
  run_test_vmresume();
  run_test_msr_bitmap();
  run_test_cr8_load_exit();
  run_test_cr8_store_exit();
  run_test_cr3_store_exit();
  run_test_cr3_load_targets();
  run_test_tpr_shadow();
  run_test_tpr_shadow_entry_checks();
  run_test_guest_cr_entry_failure();
  run_test_exception_bitmap_exit();
  run_test_vm_exit_resets_dr7();
  run_test_guest_triple_fault_exit();
  run_test_injected_event_ignores_exception_bitmap();
  run_test_injected_event_delivery_fault_exits();
  run_test_vmentry_control_and_host_checks();
  run_test_exception_bitmap_event_types();
  run_test_page_fault_exit_keeps_cr2();
  run_test_interrupt_window_exit();
  run_test_cr0_guest_host_mask();
  run_test_vmcs_active_slots();
  run_test_vm_entry_exit_flush_tlb();
  run_test_vm86_guest_entry_and_exit();
  run_test_vm86_guest_segment_checks();
  run_test_ept_misconfig_exit();
  run_test_vmx_structures_bypass_ept();
  run_test_monitor_trap_flag();
  run_test_pae_guest_pdptes_from_vmcs();
  run_test_entry_msr_load_efer_fails();
  run_test_vmread_vmwrite_32bit();
  printf("\n%d passed, %d failed\n", tests_passed, tests_failed);
  return tests_failed > 0 ? 1 : 0;
}
