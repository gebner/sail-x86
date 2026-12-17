// x86-64 — VMX VM Entry, VM Exit, and Helpers
//
// SDM Vol.3C Chapter 25-28: VM Entries and VM Exits.
//
// VMfail/VMsucceed result helpers, vm_entry(), complete_vm_exit(),
// and VM-exit guard functions.
//
// Follows the SMM pattern (deliver_smi / exec_rsm) for bulk state
// save/restore.

// =========================================================================
// VMfail result helpers (SDM Vol.3C §31.2)
//
// VMX instructions set RFLAGS to indicate success/failure:
//   VMsucceed:     CF=0, PF=0, AF=0, ZF=0, SF=0, OF=0
//   VMfailValid:   ZF=1, all others 0; write error number to VMCS
//   VMfailInvalid: CF=1, all others 0 (no current VMCS)
// =========================================================================

val vmx_succeed : unit -> unit
function vmx_succeed() = {
  CF = 0b0; PF = 0b0; AF = 0b0; ZF = 0b0; SF = 0b0; OF = 0b0
}

val vmx_fail_invalid : unit -> unit
function vmx_fail_invalid() = {
  CF = 0b1; PF = 0b0; AF = 0b0; ZF = 0b0; SF = 0b0; OF = 0b0
}

// SDM Vol.3C §31.2 VMfail(ErrorNumber): VMfailValid with a current VMCS,
// else VMfailInvalid.
val vmx_fail : dword -> unit
function vmx_fail(error_number) = match vmcs_ptr {
  Some(_) => {
    CF = 0b0; PF = 0b0; AF = 0b0; ZF = 0b1; SF = 0b0; OF = 0b0;
    vmcs.vm_instruction_error = error_number
  },
  None() => vmx_fail_invalid(),
}

// VMX instructions are recognised only in protected and 64-bit mode;
// real-address, virtual-8086 and compatibility mode raise #UD.
val vmx_mode_ok : unit -> bool
function vmx_mode_ok() = cur_mode == ProtectedMode | cur_mode == LongMode

// VMXON/VMCS region address: 4KB-aligned and within MAXPHYADDR
// (IA32_VMX_BASIC[48] = 0).
val vmx_valid_region_addr : qword -> bool
function vmx_valid_region_addr(pa) = pa[11..0] == 0x000 & phys_addr_ok(pa)

// EPTP check against IA32_VMX_EPT_VPID_CAP as reported: UC or WB memory
// type, 4-level walk, no A/D bits, reserved bits clear (SDM §26.2.1.1).
val valid_eptp : qword -> bool
function valid_eptp(eptp) =
  (eptp[2..0] == 0b000 | eptp[2..0] == 0b110) & eptp[5..3] == 0b011
  & eptp[11..6] == zeros() & phys_addr_ok(eptp)

// =========================================================================
// VM-Entry Checks (SDM Vol.3C §27.1-27.3)
//
// Validate VMCS control fields and host/guest state before VM entry.
// Returns true if checks pass, false otherwise.
// =========================================================================

// "Use TPR shadow" (primary processor-based control 21): MOV to/from CR8
// that does not exit accesses VTPR, the 32-bit field at offset 80H of the
// virtual-APIC page, instead of the APIC TPR (SDM Vol.3C §30.3).  The
// virtual-APIC address is a host physical address, so the access bypasses
// EPT.
val vmx_tpr_shadow : unit -> bool
function vmx_tpr_shadow() = in_vmx_non_root & vmcs.primary_proc_controls[21] == 0b1

val read_vtpr : unit -> dword
function read_vtpr() = mem_read_event(32, acc_implicit, vmcs.virtual_apic_page_addr + 0x0000000000000080)

// VMX capability MSRs (SDM Vol.3C Appendix A), as RDMSR reports them and
// as the VM-entry checks enforce them.  IA32_VMX_BASIC[55] = 1, so the
// TRUE_*_CTLS MSRs govern the checks (Appendix A.2).  Bits 31:0 are the
// allowed 0-settings (a 1 there means the control must be 1), bits 63:32
// the allowed 1-settings.  Only controls that the model implements are
// allowed to be 1:
//   pin-based: external-interrupt and NMI exiting (no virtual NMIs or
//     preemption timer);
//   primary: no NMI-window, MWAIT, RDPMC or MONITOR exiting;
//   secondary: EPT, RDTSCP, VPID, WBINVD exiting, unrestricted guest,
//     INVPCID, VM functions;
//   exit: no IA32_PERF_GLOBAL_CTRL load.  "Acknowledge interrupt on exit"
//     must be 1: the platform hands the model an interrupt only by
//     acknowledging it, so it cannot leave one pending in the APIC;
//   entry: no IA32_PERF_GLOBAL_CTRL load, entry to SMM or dual-monitor
//     deactivation.
let VMX_BASIC              : qword = 0x0098040000000001
let VMX_PINBASED_CTLS      : qword = 0x0000001F00000016
let VMX_PROCBASED_CTLS     : qword = 0xDFB9F3FE0401E172
let VMX_EXIT_CTLS          : qword = 0x003FEFFF0003EDFF
let VMX_ENTRY_CTLS         : qword = 0x0000D3FF000011FF
let VMX_TRUE_PINBASED_CTLS : qword = 0x0000001F00000016
let VMX_TRUE_PROCBASED_CTLS : qword = 0xDFB9F3FE04006172
let VMX_TRUE_EXIT_CTLS     : qword = 0x003FEFFF0003EDFB
let VMX_TRUE_ENTRY_CTLS    : qword = 0x0000D3FF000011FB
let VMX_PROCBASED_CTLS2    : qword = 0x000030EA00000000
let VMX_CR0_FIXED0         : qword = 0x0000000080000021  // PE NE PG
let VMX_CR0_FIXED1         : qword = 0x00000000FFFFFFFF
let VMX_CR4_FIXED0         : qword = 0x0000000000002000  // VMXE
// The CR4 bits that MOV to CR4 accepts (insn_baseline.sail).
let VMX_CR4_FIXED1         : qword = 0x000000011BFF7FFF

// A control field satisfies a capability MSR: every must-be-1 bit set and
// no bit set that is not allowed to be 1 (SDM Vol.3C §27.2.1.1).
val vmx_ctls_ok : (dword, qword) -> bool
function vmx_ctls_ok(value, cap) =
  (value & cap[31..0]) == cap[31..0] & (value & ~(cap[63..32])) == zeros()

// CR0/CR4 against the fixed-bit MSRs (SDM Vol.3C Appendix A.7, A.8).
val vmx_cr_fixed_ok : (qword, qword, qword) -> bool
function vmx_cr_fixed_ok(value, fixed0, fixed1) =
  (value & fixed0) == fixed0 & (value & ~(fixed1)) == zeros()

// A physical address within MAXPHYADDR.
val vmx_phys_ok : qword -> bool
function vmx_phys_ok(pa) = phys_addr_ok(pa)

// A VM-exit or VM-entry MSR area: 16-byte aligned, and its last byte
// within MAXPHYADDR (SDM Vol.3C §27.2.1.2, §27.2.1.3).
val vmx_msr_area_ok : (qword, dword) -> bool
function vmx_msr_area_ok(addr, count) =
  count == zeros() | (addr[3..0] == 0x0 & vmx_phys_ok(addr)
    & vmx_phys_ok(addr + (zero_extend(count) << 4) - 1))

// The VM-entry interruption-information field of a valid event (SDM
// Vol.3C §27.2.1.3): no reserved type (1, or 7 without the monitor trap
// flag); NMI vector 2; hardware exception vector at most 31; an error code
// exactly for a hardware exception that has one, outside unrestricted
// real mode, with bits 31:16 clear; reserved bits 30:12 clear; an
// instruction length of 1 to 15 for a software interrupt or exception.
val vmx_injection_ok : unit -> bool
function vmx_injection_ok() = {
  let info = vmcs.entry_interruption_info;
  let vec : bits(8) = info[7..0];
  let typ : bits(3) = info[10..8];
  let unrestricted : bool = vmcs.primary_proc_controls[31] == 0b1
                          & vmcs.secondary_proc_controls[7] == 0b1;
  let wants_ec : bool =
    (~(unrestricted) | vmcs.guest_cr0[0] == 0b1) & typ == 0b011
    & (vec == 0x08 | vec == 0x0A | vec == 0x0B | vec == 0x0C | vec == 0x0D
       | vec == 0x0E | vec == 0x11);
  let len = unsigned(vmcs.entry_instr_length);
  // Type 7 (other event) with vector 0 is a pending MTF VM exit, valid with
  // the "monitor trap flag" control (§27.2.1.3).
  (typ != 0b111 | vec == 0x00 & vmcs.primary_proc_controls[27] == 0b1)
  & typ != 0b001
  & (typ != 0b010 | vec == 0x02)
  & (typ != 0b011 | unsigned(vec) <= 31)
  & ((info[11] == 0b1) == wants_ec)
  & (info[11] == 0b0 | vmcs.entry_exception_errcode[31..16] == zeros())
  & info[30..12] == zeros()
  & (~(typ == 0b100 | typ == 0b101 | typ == 0b110) | (1 <= len & len <= 15))
}

// A valid IA32_PAT value: every entry a memory type 0, 1, 4, 5, 6 or 7
// (SDM Vol.3C §27.2.2, §27.3.1.1).
val vmx_pat_ok : qword -> bool
function vmx_pat_ok(pat) = {
  var ok : bool = true;
  foreach (i from 0 to 7) {
    let t : bits(8) = pat[8 * i + 7 .. 8 * i];
    if ~(t == 0x00 | t == 0x01 | t == 0x04 | t == 0x05 | t == 0x06 | t == 0x07) then
      ok = false
  };
  ok
}

// Check VM-execution control fields, VM-exit controls, VM-entry controls.
// SDM Vol.3C §27.2.1: Checks on VMX Controls.
val check_vmentry_controls : unit -> bool
function check_vmentry_controls() = {
  let pin = vmcs.pin_based_controls;
  let proc1 = vmcs.primary_proc_controls;
  let exit_ctl = vmcs.exit_controls;
  let entry_ctl = vmcs.entry_controls;
  // With "activate secondary controls" 0 the secondary controls are not
  // checked and act as 0 (SDM §25.6.2).
  let sec : dword = if proc1[31] == 0b1 then vmcs.secondary_proc_controls else zeros();

  if ~(vmx_ctls_ok(pin, VMX_TRUE_PINBASED_CTLS)) then return false;
  if ~(vmx_ctls_ok(proc1, VMX_TRUE_PROCBASED_CTLS)) then return false;
  if ~(vmx_ctls_ok(sec, VMX_PROCBASED_CTLS2)) then return false;
  if ~(vmx_ctls_ok(exit_ctl, VMX_TRUE_EXIT_CTLS)) then return false;
  if ~(vmx_ctls_ok(entry_ctl, VMX_TRUE_ENTRY_CTLS)) then return false;

  // CR3-target count must not exceed 4 (SDM §27.2.1.1)
  if unsigned(vmcs.cr3_target_count) > 4 then return false;

  // I/O and MSR bitmap addresses: 4-KByte aligned, within MAXPHYADDR
  if proc1[25] == 0b1 then {
    if ~(vmx_valid_region_addr(vmcs.io_bitmap_a)) then return false;
    if ~(vmx_valid_region_addr(vmcs.io_bitmap_b)) then return false
  };
  if proc1[28] == 0b1 & ~(vmx_valid_region_addr(vmcs.msr_bitmap)) then return false;

  // If "use TPR shadow" (bit 21) (SDM Vol.3C §27.2.1.1): the virtual-APIC
  // address must be 4-KByte aligned; without virtual-interrupt delivery
  // (not supported) bits 31:4 of the TPR threshold must be 0; and without
  // "virtualize APIC accesses" (not supported) the TPR threshold[3:0] must
  // not exceed VTPR[7:4].
  if proc1[21] == 0b1 then {
    if ~(vmx_valid_region_addr(vmcs.virtual_apic_page_addr)) then return false;
    if vmcs.tpr_threshold[31..4] != zeros() then return false;
    let vtpr = read_vtpr();
    if unsigned(vmcs.tpr_threshold[3..0]) > unsigned(vtpr[7..4]) then return false
  };

  // EPT, VPID and VM-function controls (SDM §27.2.1.1)
  if sec[1] == 0b1 & ~(valid_eptp(vmcs.ept_pointer)) then return false;
  if sec[5] == 0b1 & vmcs.vpid == 0x0000 then return false;
  if sec[7] == 0b1 & sec[1] == 0b0 then return false;
  if sec[13] == 0b1 then {
    if vmcs.vm_function_controls[63..1] != zeros() then return false;
    if vmcs.vm_function_controls[0] == 0b1
       & (sec[1] == 0b0 | ~(vmx_valid_region_addr(vmcs.eptp_list_address))) then return false
  };

  // VM-exit and VM-entry MSR areas: 16-byte aligned, last byte within
  // MAXPHYADDR (SDM §27.2.1.2, §27.2.1.3)
  if ~(vmx_msr_area_ok(vmcs.exit_msr_store_addr, vmcs.exit_msr_store_count)) then return false;
  if ~(vmx_msr_area_ok(vmcs.exit_msr_load_addr, vmcs.exit_msr_load_count)) then return false;
  if ~(vmx_msr_area_ok(vmcs.entry_msr_load_addr, vmcs.entry_msr_load_count)) then return false;

  // VM-entry event injection (SDM §27.2.1.3)
  if vmcs.entry_interruption_info[31] == 0b1 & ~(vmx_injection_ok()) then return false;

  true
}

// Guest-state checks (SDM Vol.3C §27.3.1).
val valid_vm86_segment : (word, qword, dword, dword) -> bool
function valid_vm86_segment(selector, base, limit, access) =
  base == (zero_extend(64, selector) << 4) & limit == 0x0000FFFF & access == 0x000000F3

// Access-rights bits common to the usable segment registers other than in
// virtual-8086 mode: present, reserved bits 11:8 and 31:17 clear, and the
// granularity consistent with the limit (SDM §27.3.1.2).
val vmx_seg_common_ok : (dword, dword) -> bool
function vmx_seg_common_ok(limit, access) =
  access[7] == 0b1 & access[11..8] == 0x0 & access[31..17] == zeros()
  & (limit[11..0] == 0xFFF | access[15] == 0b0)
  & (limit[31..20] == 0x000 | access[15] == 0b1)

// DS, ES, FS or GS: when usable, an accessed data or readable code
// segment, S = 1, and outside unrestricted guest a DPL not below the RPL
// for data and nonconforming code.
val vmx_data_seg_ok : (word, dword, dword, bool) -> bool
function vmx_data_seg_ok(sel, limit, access, unrestricted) =
  access[16] == 0b1
  | (access[0] == 0b1 & (access[3] == 0b0 | access[1] == 0b1) & access[4] == 0b1
     & (unrestricted | access[3..2] == 0b11 | unsigned(access[6..5]) >= unsigned(sel[1..0]))
     & vmx_seg_common_ok(limit, access))

val check_vmentry_guest_segments : (bool, bool, bool) -> bool
function check_vmentry_guest_segments(ia32e, unrestricted, vm86) = {
  let cs_ar = vmcs.guest_cs_access;
  let ss_ar = vmcs.guest_ss_access;
  let tr_ar = vmcs.guest_tr_access;
  let ldtr_ar = vmcs.guest_ldtr_access;
  let ldtr_usable : bool = ldtr_ar[16] == 0b0;

  // Selectors
  if vmcs.guest_tr_selector[2] == 0b1 then return false;
  if ldtr_usable & vmcs.guest_ldtr_selector[2] == 0b1 then return false;
  if ~(vm86) & ~(unrestricted)
     & vmcs.guest_ss_selector[1..0] != vmcs.guest_cs_selector[1..0] then return false;

  // Bases
  if ~(is_canonical_linear(vmcs.guest_tr_base)) then return false;
  if ~(is_canonical_linear(vmcs.guest_fs_base)) then return false;
  if ~(is_canonical_linear(vmcs.guest_gs_base)) then return false;
  if ldtr_usable & ~(is_canonical_linear(vmcs.guest_ldtr_base)) then return false;
  if vmcs.guest_cs_base[63..32] != zeros() then return false;
  if ss_ar[16] == 0b0 & vmcs.guest_ss_base[63..32] != zeros() then return false;
  if vmcs.guest_ds_access[16] == 0b0 & vmcs.guest_ds_base[63..32] != zeros() then return false;
  if vmcs.guest_es_access[16] == 0b0 & vmcs.guest_es_base[63..32] != zeros() then return false;

  if vm86 then {
    // Virtual-8086 mode uses fixed segment caches, including a data-type
    // CS cache.
    if ~(valid_vm86_segment(vmcs.guest_cs_selector, vmcs.guest_cs_base,
                           vmcs.guest_cs_limit, cs_ar)) then return false;
    if ~(valid_vm86_segment(vmcs.guest_ss_selector, vmcs.guest_ss_base,
                           vmcs.guest_ss_limit, ss_ar)) then return false;
    if ~(valid_vm86_segment(vmcs.guest_ds_selector, vmcs.guest_ds_base,
                           vmcs.guest_ds_limit, vmcs.guest_ds_access)) then return false;
    if ~(valid_vm86_segment(vmcs.guest_es_selector, vmcs.guest_es_base,
                           vmcs.guest_es_limit, vmcs.guest_es_access)) then return false;
    if ~(valid_vm86_segment(vmcs.guest_fs_selector, vmcs.guest_fs_base,
                           vmcs.guest_fs_limit, vmcs.guest_fs_access)) then return false;
    if ~(valid_vm86_segment(vmcs.guest_gs_selector, vmcs.guest_gs_base,
                           vmcs.guest_gs_limit, vmcs.guest_gs_access)) then return false
  } else {
    // CS: accessed code (or, with unrestricted guest, accessed read/write
    // data), S = 1, present, DPL per type, never unusable.
    let cs_type = cs_ar[3..0];
    let ss_dpl = unsigned(ss_ar[6..5]);
    let cs_dpl = unsigned(cs_ar[6..5]);
    if ~(cs_type == 0x9 | cs_type == 0xB | cs_type == 0xD | cs_type == 0xF
         | (unrestricted & cs_type == 0x3)) then return false;
    if cs_ar[4] == 0b0 | cs_ar[16] == 0b1 then return false;
    if ~(vmx_seg_common_ok(vmcs.guest_cs_limit, cs_ar)) then return false;
    if cs_type == 0x3 & cs_dpl != 0 then return false;
    if (cs_type == 0x9 | cs_type == 0xB) & cs_dpl != ss_dpl then return false;
    if (cs_type == 0xD | cs_type == 0xF) & cs_dpl > ss_dpl then return false;
    if ia32e & cs_ar[13] == 0b1 & cs_ar[14] == 0b1 then return false;

    // SS: when usable, read/write data with S = 1; its DPL is the RPL
    // outside unrestricted guest, and 0 for a data-type CS or in real
    // mode.
    if ss_ar[16] == 0b0 then {
      if ~(ss_ar[3..0] == 0x3 | ss_ar[3..0] == 0x7) | ss_ar[4] == 0b0 then return false;
      if ~(vmx_seg_common_ok(vmcs.guest_ss_limit, ss_ar)) then return false
    };
    if ~(unrestricted) & ss_dpl != unsigned(vmcs.guest_ss_selector[1..0]) then return false;
    if (cs_type == 0x3 | vmcs.guest_cr0[0] == 0b0) & ss_dpl != 0 then return false;

    if ~(vmx_data_seg_ok(vmcs.guest_ds_selector, vmcs.guest_ds_limit,
                         vmcs.guest_ds_access, unrestricted)) then return false;
    if ~(vmx_data_seg_ok(vmcs.guest_es_selector, vmcs.guest_es_limit,
                         vmcs.guest_es_access, unrestricted)) then return false;
    if ~(vmx_data_seg_ok(vmcs.guest_fs_selector, vmcs.guest_fs_limit,
                         vmcs.guest_fs_access, unrestricted)) then return false;
    if ~(vmx_data_seg_ok(vmcs.guest_gs_selector, vmcs.guest_gs_limit,
                         vmcs.guest_gs_access, unrestricted)) then return false
  };

  // TR: a busy TSS (64-bit, or also 16-bit outside IA-32e mode), S = 0,
  // usable.
  let tr_type = tr_ar[3..0];
  if ~(tr_type == 0xB | (~(ia32e) & tr_type == 0x3)) then return false;
  if tr_ar[4] == 0b1 | tr_ar[16] == 0b1 then return false;
  if ~(vmx_seg_common_ok(vmcs.guest_tr_limit, tr_ar)) then return false;

  // LDTR: when usable, an LDT descriptor with S = 0.
  if ldtr_usable then {
    if ldtr_ar[3..0] != 0x2 | ldtr_ar[4] == 0b1 then return false;
    if ~(vmx_seg_common_ok(vmcs.guest_ldtr_limit, ldtr_ar)) then return false
  };

  // GDTR and IDTR (§27.3.1.3)
  if ~(is_canonical_linear(vmcs.guest_gdtr_base)) then return false;
  if ~(is_canonical_linear(vmcs.guest_idtr_base)) then return false;
  if vmcs.guest_gdtr_limit[31..16] != zeros() then return false;
  if vmcs.guest_idtr_limit[31..16] != zeros() then return false;

  true
}

val check_vmentry_guest_state : unit -> bool
function check_vmentry_guest_state() = {
  let entry_ctl = vmcs.entry_controls;
  let ia32e : bool = entry_ctl[9] == 0b1;
  let load_debug : bool = entry_ctl[2] == 0b1;
  let unrestricted : bool = vmcs.primary_proc_controls[31] == 0b1
                          & vmcs.secondary_proc_controls[7] == 0b1;
  let cr0 = vmcs.guest_cr0;
  let cr4 = vmcs.guest_cr4;
  let rflags = vmcs.guest_rflags;
  let vm86 : bool = rflags[17] == 0b1;

  // Control registers, debug registers and MSRs (§27.3.1.1).  With
  // unrestricted guest, PE and PG need not be set.
  let cr0_fixed0 : qword = if unrestricted then VMX_CR0_FIXED0 & 0xFFFFFFFF7FFFFFFE
                            else VMX_CR0_FIXED0;
  if ~(vmx_cr_fixed_ok(cr0, cr0_fixed0, VMX_CR0_FIXED1)) then return false;
  if cr0[31] == 0b1 & cr0[0] == 0b0 then return false;
  if ~(vmx_cr_fixed_ok(cr4, VMX_CR4_FIXED0, VMX_CR4_FIXED1)) then return false;
  if load_debug then {
    if (vmcs.guest_debugctl & 0xFFFFFFFFFFFF003C) != zeros() then return false;
    if vmcs.guest_dr7[63..32] != zeros() then return false
  };
  if ia32e & (cr0[31] == 0b0 | cr4[5] == 0b0) then return false;
  if ~(ia32e) & cr4[17] == 0b1 then return false;
  if ~(vmx_phys_ok(vmcs.guest_cr3)) then return false;
  if ~(is_canonical_linear(vmcs.guest_sysenter_esp)) then return false;
  if ~(is_canonical_linear(vmcs.guest_sysenter_eip)) then return false;
  if entry_ctl[14] == 0b1 & ~(vmx_pat_ok(vmcs.guest_pat)) then return false;
  if entry_ctl[15] == 0b1 then {
    let efer = vmcs.guest_efer;
    if (efer & 0xFFFFFFFFFFFFF2FE) != zeros() then return false;
    if (efer[10] == 0b1) != ia32e then return false;
    if cr0[31] == 0b1 & efer[8] != efer[10] then return false
  };

  // Segments, GDTR and IDTR (§27.3.1.2, §27.3.1.3)
  if ~(check_vmentry_guest_segments(ia32e, unrestricted, vm86)) then return false;

  // RIP and RFLAGS (§27.3.1.4)
  let cs_l : bool = vmcs.guest_cs_access[13] == 0b1;
  if ia32e & cs_l then {
    if ~(is_canonical_linear(vmcs.guest_rip)) then return false
  } else {
    if vmcs.guest_rip[63..32] != zeros() then return false
  };
  if (rflags & 0xFFFFFFFFFFC0802A) != 0x0000000000000002 then return false;
  if vm86 & (ia32e | cr0[0] == 0b0) then return false;
  let info = vmcs.entry_interruption_info;
  let injecting : bool = info[31] == 0b1;
  let inj_type : bits(3) = info[10..8];
  let inj_vec : bits(8) = info[7..0];
  let inj_extint : bool = injecting & inj_type == 0b000;
  let inj_nmi : bool = injecting & inj_type == 0b010;
  if inj_extint & rflags[9] == 0b0 then return false;

  // Non-register state (§27.3.1.5).  Activity states: active, HLT and
  // wait-for-SIPI (IA32_VMX_MISC[8:6]); HLT needs SS.DPL 0 and admits
  // only external interrupts, NMIs, #DB and #MC; wait-for-SIPI admits no
  // event.
  let activity = vmcs.guest_activity_state;
  if ~(activity == 0x00000000 | activity == 0x00000001 | activity == 0x00000003) then
    return false;
  if activity == 0x00000001 then {
    if vmcs.guest_ss_access[6..5] != 0b00 then return false;
    if injecting & ~(inj_type == 0b000 | inj_type == 0b010
                    | (inj_type == 0b011 & (inj_vec == 0x01 | inj_vec == 0x12))) then
      return false
  };
  if activity == 0x00000003 & injecting then return false;

  // Interruptibility state: bits 31:4 reserved (no SGX); not both STI and
  // MOV SS blocking; STI blocking needs IF; no blocking by STI or MOV SS
  // in a non-active state or with an injected external interrupt; no MOV
  // SS blocking (nor NMI blocking, without virtual NMIs) with an injected
  // NMI; no SMI blocking outside SMM.  Whether STI blocking may accompany
  // an injected NMI is model-specific (§27.3.1.5), so either outcome is
  // possible.
  let intr = vmcs.guest_interruptibility;
  let sti_blk : bool = intr[0] == 0b1;
  let movss_blk : bool = intr[1] == 0b1;
  if intr[31..4] != zeros() then return false;
  if sti_blk & movss_blk then return false;
  if sti_blk & rflags[9] == 0b0 then return false;
  if (sti_blk | movss_blk) & activity != 0x00000000 then return false;
  if inj_extint & (sti_blk | movss_blk) then return false;
  if inj_nmi & (movss_blk | intr[3] == 0b1) then return false;
  if inj_nmi & sti_blk & (undefined : bool) then return false;
  if intr[2] == 0b1 then return false;

  // Pending debug exceptions: B3-B0, enabled breakpoint and BS only; in a
  // blocking or HLT state BS is set exactly for a pending single step
  // (TF = 1 and IA32_DEBUGCTL.BTF = 0).
  let pend = vmcs.guest_pending_dbg_exc;
  if (pend & 0xFFFFFFFFFFFFAFF0) != zeros() then return false;
  if sti_blk | movss_blk | activity == 0x00000001 then {
    let debugctl : qword = if load_debug then vmcs.guest_debugctl else IA32_DEBUGCTL;
    let single_step : bool = rflags[8] == 0b1 & debugctl[1] == 0b0;
    if (pend[14] == 0b1) != single_step then return false
  };

  true
}

// The VMCS link pointer (§27.3.1.5): either all ones, or the 4-KByte
// aligned address of a region that starts with the VMCS revision
// identifier and a clear shadow-VMCS indicator (no VMCS shadowing).
val check_vmentry_link_pointer : unit -> bool
function check_vmentry_link_pointer() = {
  let link = vmcs.guest_vmcs_link_pointer;
  link == ones()
  | (vmx_valid_region_addr(link) & host_phys_read(32, link) == VMCS_REVISION_ID)
}

// Host-state checks (SDM Vol.3C §27.2.2-§27.2.4).
val check_vmentry_host_state : unit -> bool
function check_vmentry_host_state() = {
  let host64 : bool = vmcs.exit_controls[9] == 0b1;

  // Control registers and MSRs (§27.2.2)
  if ~(vmx_cr_fixed_ok(vmcs.host_cr0, VMX_CR0_FIXED0, VMX_CR0_FIXED1)) then return false;
  if ~(vmx_cr_fixed_ok(vmcs.host_cr4, VMX_CR4_FIXED0, VMX_CR4_FIXED1)) then return false;
  if ~(vmx_phys_ok(vmcs.host_cr3)) then return false;
  if ~(is_canonical_linear(vmcs.host_sysenter_esp)) then return false;
  if ~(is_canonical_linear(vmcs.host_sysenter_eip)) then return false;
  if vmcs.exit_controls[19] == 0b1 & ~(vmx_pat_ok(vmcs.host_pat)) then return false;
  if vmcs.exit_controls[21] == 0b1 then {
    // Only SCE, LME, LMA and NXE are defined; LMA and LME match the
    // host address-space size.
    if (vmcs.host_efer & 0xFFFFFFFFFFFFF2FE) != zeros() then return false;
    if (vmcs.host_efer[10] == 0b1) != host64 then return false;
    if (vmcs.host_efer[8] == 0b1) != host64 then return false
  };

  // Segment and descriptor-table registers (§27.2.3): RPL and TI clear;
  // CS and TR not null, nor SS for a 32-bit host; canonical bases.
  if vmcs.host_es_selector[2..0] != 0b000 then return false;
  if vmcs.host_cs_selector[2..0] != 0b000 then return false;
  if vmcs.host_ss_selector[2..0] != 0b000 then return false;
  if vmcs.host_ds_selector[2..0] != 0b000 then return false;
  if vmcs.host_fs_selector[2..0] != 0b000 then return false;
  if vmcs.host_gs_selector[2..0] != 0b000 then return false;
  if vmcs.host_tr_selector[2..0] != 0b000 then return false;
  if vmcs.host_cs_selector == 0x0000 then return false;
  if vmcs.host_tr_selector == 0x0000 then return false;
  if ~(host64) & vmcs.host_ss_selector == 0x0000 then return false;
  if ~(is_canonical_linear(vmcs.host_fs_base)) then return false;
  if ~(is_canonical_linear(vmcs.host_gs_base)) then return false;
  if ~(is_canonical_linear(vmcs.host_gdtr_base)) then return false;
  if ~(is_canonical_linear(vmcs.host_idtr_base)) then return false;
  if ~(is_canonical_linear(vmcs.host_tr_base)) then return false;

  // Address-space size (§27.2.4): a 64-bit host exactly when VM entry
  // starts in IA-32e mode; only a 64-bit host can enter an IA-32e guest.
  if host64 != (EFER[10] == 0b1) then return false;
  if host64 then {
    if vmcs.host_cr4[5] == 0b0 then return false;  // PAE
    if ~(is_canonical_linear(vmcs.host_rip)) then return false
  } else {
    if vmcs.entry_controls[9] == 0b1 then return false;
    if vmcs.host_cr4[17] == 0b1 then return false;  // PCIDE
    if vmcs.host_rip[63..32] != zeros() then return false
  };

  true
}

// The MSR-load loop of vm_exit_load_host, in a function of its own: Lean
// 4.32's `do` elaborator fails on it inline.
val vm_exit_msr_load : unit -> unit
function vm_exit_msr_load() = {
  var msr_off : qword = zeros();
  var msr_rem : dword = vmcs.exit_msr_load_count;
  while unsigned(msr_rem) > 0 do {
    let entry_addr : qword = vmcs.exit_msr_load_addr + msr_off;
    let msr_idx : dword = host_phys_read(entry_addr);
    let msr_val : qword = host_phys_read(entry_addr + 8);
    match msr_idx {
      // A value WRMSR would #GP on is a VMX abort (SDM §28.7), which the
      // model does not have; it leaves IA32_EFER as it is.
      0xC0000080 => if efer_write_ok(msr_val) then efer_write(msr_val),
      0xC0000100 => SegCache[FS].seg_base = msr_val,
      0xC0000101 => SegCache[GS].seg_base = msr_val,
      0xC0000102 => KERNEL_GS_BASE = msr_val,
      _ => msr_write(msr_idx, msr_val),
    };
    msr_off = msr_off + 16;
    msr_rem = msr_rem - 1
  }
}

// Record the exit reason and load host state from the VMCS (SDM §28.5).
// Shared by VM exits and VM-entry failures, which skip the guest-state save.
val vm_exit_load_host : (dword, qword) -> unit
function vm_exit_load_host(reason, qual) = {
  vmx_mtf_pending = false;
  vmcs.exit_reason = reason;
  vmcs.exit_qualification = qual;

  // --- Load host state from VMCS (SDM §28.5) ---
  let host64 : bool = vmcs.exit_controls[9] == 0b1;
  // CR0: PE, MP, EM, TS, NE, WP, AM and PG are loaded; ET, CD, NW and the
  // reserved bits are not (§28.5.1). PE, NE and PG are fixed to 1 in VMX
  // operation (the host-state checks require them in host_cr0); they must be
  // loaded, as an unrestricted guest may have cleared PE and PG.
  let cr0_loaded : qword = 0x000000008005002F;
  CR0 = (CR0 & ~(cr0_loaded)) | (vmcs.host_cr0 & cr0_loaded);
  CR3 = vmcs.host_cr3;
  ptc_vmx_transition();
  __tlb_flush();
  CR4 = vmcs.host_cr4 | VMX_CR4_FIXED0;
  DR7 = 0x0000000000000400;
  IA32_DEBUGCTL = zeros();
  IA32_SYSENTER_CS = zero_extend(vmcs.host_sysenter_cs);
  IA32_SYSENTER_ESP = vmcs.host_sysenter_esp;
  IA32_SYSENTER_EIP = vmcs.host_sysenter_eip;
  if vmcs.exit_controls[19] == 0b1 then IA32_PAT = vmcs.host_pat;
  // Without "load IA32_EFER", LMA and LME follow the host address-space
  // size.
  if vmcs.exit_controls[21] == 0b1 then EFER = vmcs.host_efer
  else {
    EFER[10] = vmcs.exit_controls[9];
    EFER[8] = vmcs.exit_controls[9]
  };

  v(RSP) = vmcs.host_rsp;
  RIP = vmcs.host_rip;

  // Segment registers (§28.5.2): the host selectors; flat segments with
  // base 0 (FS and GS from the host-state area), limit 4 GBytes, DPL 0;
  // a data segment register with a null selector is unusable.  CS is
  // 64-bit code for a 64-bit host, 32-bit code otherwise.
  write_segreg(ES, vmcs.host_es_selector);
  write_segreg(CS, vmcs.host_cs_selector);
  write_segreg(SS, vmcs.host_ss_selector);
  write_segreg(DS, vmcs.host_ds_selector);
  write_segreg(FS, vmcs.host_fs_selector);
  write_segreg(GS, vmcs.host_gs_selector);
  foreach (seg from 0 to 5) {
    SegCache[seg].seg_base = 0x0000000000000000;
    SegCache[seg].seg_limit = 0xFFFFFFFF;
    SegCache[seg].seg_type = 0x3;
    SegCache[seg].seg_s = 0b1;
    SegCache[seg].seg_dpl = 0;
    SegCache[seg].seg_present = if read_segreg(seg) == 0x0000 then 0b0 else 0b1;
    SegCache[seg].seg_db = 0b1;
    SegCache[seg].seg_g = 0b1;
    SegCache[seg].seg_l = 0b0;
  };
  SegCache[CS].seg_type = 0xB;
  SegCache[CS].seg_present = 0b1;
  SegCache[CS].seg_l = if host64 then 0b1 else 0b0;
  SegCache[CS].seg_db = if host64 then 0b0 else 0b1;
  SegCache[FS].seg_base = vmcs.host_fs_base;
  SegCache[GS].seg_base = vmcs.host_gs_base;

  // TR: a busy 32/64-bit TSS with limit 67H; LDTR unusable; GDTR and
  // IDTR limits FFFFH.
  TR = vmcs.host_tr_selector;
  TR_base = vmcs.host_tr_base;
  TR_limit = 0x00000067;
  TR_type = 0xB;
  LDTR = 0x0000;
  LDTR_valid = false;
  GDTR_base = vmcs.host_gdtr_base;
  GDTR_limit = 0xFFFF;
  IDTR_base = vmcs.host_idtr_base;
  IDTR_limit = 0xFFFF;

  // Processor mode from the host address-space size
  set_mode(if host64 then LongMode else ProtectedMode);

  // No blocking by STI or MOV SS in the host
  sti_shadow = 0;
  ss_shadow = 0;

  // Host is always CPL 0
  cur_cpl = 0;
  system_state = SysRunning;

  // --- VM-exit MSR load (SDM §28.5.4) ---
  // Load host MSRs from the MSR-load area.
  if unsigned(vmcs.exit_msr_load_count) > 0 then vm_exit_msr_load();

  // --- Return to VMX root operation ---
  in_vmx_non_root = false;
  ept_active = false;
  // A host using PAE paging reloads its PDPTEs from host CR3 (SDM §28.5.4).
  // A reserved bit in one is a VMX abort, which the model does not have:
  // the first use of the PDPTE is then a #PF.
  if pae_paging(CR0, CR4, EFER[10]) then pae_pdpte = read_pdptes(CR3);
  // A VM exit during event delivery ends that delivery: the host starts
  // with no exception being delivered.
  exception_depth = 0;
  // in_vmx_root remains true

  // RFLAGS: SDM §28.5.5: "RFLAGS is cleared, except bit 1 (always 1)"
  write_rflags(0x0000000000000002);
  RF = bitzero;
  VIF = bitzero;
  VIP = bitzero;

  // Transfer control to host RIP
  next_rip = Some(RIP)
}

// =========================================================================
// VM Entry (SDM Vol.3C Chapter 27)
//
// Called by VMLAUNCH/VMRESUME. Validates VMCS, loads guest state from
// the current VMCS into architectural registers, enters non-root.
// =========================================================================

val vm_entry : bool -> unit
function vm_entry(is_launch) = {
  // Check launch state
  if is_launch then {
    if vmcs.launch_state != 0x00000000 then {
      vmx_fail(VMXERR_VMLAUNCH_NONCLEAR);
      return ()
    }
  } else {
    if vmcs.launch_state != 0x00000001 then {
      vmx_fail(VMXERR_VMRESUME_NONLAUNCHED);
      return ()
    }
  };

  // --- VM-entry checks (SDM Vol.3C Chapter 27) ---
  // Control and host-state failures are VMfailValid; a guest-state failure
  // is a VM-entry-failure VM exit (SDM §27.8: reason 33 with bit 31 set).
  if ~(check_vmentry_controls()) then {
    vmx_fail(VMXERR_VMENTRY_INVALID_CTRL);
    return ()
  };
  if ~(check_vmentry_host_state()) then {
    vmx_fail(VMXERR_VMENTRY_INVALID_HOST);
    return ()
  };
  if ~(check_vmentry_guest_state()) then {
    vm_exit_load_host(0x80000000 | VMEXIT_ENTRY_FAIL_GUEST, zeros());
    return ()
  };
  // A bad VMCS link pointer reports exit qualification 4 (SDM §27.8).
  if ~(check_vmentry_link_pointer()) then {
    vm_exit_load_host(0x80000000 | VMEXIT_ENTRY_FAIL_GUEST, 0x0000000000000004);
    return ()
  };
  // A guest using PAE paging: its PDPTEs come from the guest-PDPTE fields
  // with EPT, else from the PDPT at guest CR3.  A reserved bit in a present
  // one fails VM entry with exit qualification 2 (SDM §27.3.1.6, §27.8).
  if pae_paging(vmcs.guest_cr0, vmcs.guest_cr4, vmcs.entry_controls[9]) then {
    let ept : bool = vmcs.primary_proc_controls[31] == 0b1
                   & vmcs.secondary_proc_controls[1] == 0b1;
    let pdptes = if ept then vmcs.guest_pdpte else read_pdptes(vmcs.guest_cr3);
    if ~(pdptes_ok(pdptes)) then {
      vm_exit_load_host(0x80000000 | VMEXIT_ENTRY_FAIL_GUEST, 0x0000000000000002);
      return ()
    };
    pae_pdpte = pdptes
  };

  // --- Load guest control registers and MSRs (SDM §27.3.2.1) ---
  CR0 = vmcs.guest_cr0;
  CR3 = vmcs.guest_cr3;
  ptc_vmx_transition();
  __tlb_flush();
  CR4 = vmcs.guest_cr4;
  if vmcs.entry_controls[2] == 0b1 then {
    DR7 = vmcs.guest_dr7;
    IA32_DEBUGCTL = vmcs.guest_debugctl
  };
  IA32_SYSENTER_CS = zero_extend(vmcs.guest_sysenter_cs);
  IA32_SYSENTER_ESP = vmcs.guest_sysenter_esp;
  IA32_SYSENTER_EIP = vmcs.guest_sysenter_eip;
  if vmcs.entry_controls[14] == 0b1 then IA32_PAT = vmcs.guest_pat;
  // Without "load IA32_EFER", LMA follows "IA-32e mode guest", and so does
  // LME if the guest's CR0.PG is 1; otherwise LME is unmodified (SDM
  // Vol.3C §27.3.2.1).
  if vmcs.entry_controls[15] == 0b1 then EFER = vmcs.guest_efer
  else {
    EFER[10] = vmcs.entry_controls[9];
    if vmcs.guest_cr0[31] == 0b1 then EFER[8] = vmcs.entry_controls[9]
  };

  // --- Load guest RIP, RSP, RFLAGS ---
  RIP = vmcs.guest_rip;
  v(RSP) = vmcs.guest_rsp;
  write_rflags(vmcs.guest_rflags);
  RF = vmcs.guest_rflags[16];
  VIF = vmcs.guest_rflags[19];
  VIP = vmcs.guest_rflags[20];

  // --- Load guest segment registers ---
  write_segreg(ES, vmcs.guest_es_selector);
  SegCache[ES].seg_base = vmcs.guest_es_base;
  SegCache[ES].seg_limit = vmcs.guest_es_limit;
  SegCache[ES].seg_type = vmcs.guest_es_access[3..0];
  SegCache[ES].seg_s = vmcs.guest_es_access[4];
  SegCache[ES].seg_dpl = unsigned(vmcs.guest_es_access[6..5]);
  SegCache[ES].seg_present = vmcs.guest_es_access[7] & ~(vmcs.guest_es_access[16]);
  SegCache[ES].seg_db = vmcs.guest_es_access[14];
  SegCache[ES].seg_g = vmcs.guest_es_access[15];
  SegCache[ES].seg_l = vmcs.guest_es_access[13];

  write_segreg(CS, vmcs.guest_cs_selector);
  SegCache[CS].seg_base = vmcs.guest_cs_base;
  SegCache[CS].seg_limit = vmcs.guest_cs_limit;
  SegCache[CS].seg_type = vmcs.guest_cs_access[3..0];
  SegCache[CS].seg_s = vmcs.guest_cs_access[4];
  SegCache[CS].seg_dpl = unsigned(vmcs.guest_cs_access[6..5]);
  SegCache[CS].seg_present = vmcs.guest_cs_access[7];
  SegCache[CS].seg_db = vmcs.guest_cs_access[14];
  SegCache[CS].seg_g = vmcs.guest_cs_access[15];
  SegCache[CS].seg_l = vmcs.guest_cs_access[13];

  write_segreg(SS, vmcs.guest_ss_selector);
  SegCache[SS].seg_base = vmcs.guest_ss_base;
  SegCache[SS].seg_limit = vmcs.guest_ss_limit;
  SegCache[SS].seg_type = vmcs.guest_ss_access[3..0];
  SegCache[SS].seg_s = vmcs.guest_ss_access[4];
  SegCache[SS].seg_dpl = unsigned(vmcs.guest_ss_access[6..5]);
  SegCache[SS].seg_present = vmcs.guest_ss_access[7] & ~(vmcs.guest_ss_access[16]);
  SegCache[SS].seg_db = vmcs.guest_ss_access[14];
  SegCache[SS].seg_g = vmcs.guest_ss_access[15];
  SegCache[SS].seg_l = vmcs.guest_ss_access[13];

  write_segreg(DS, vmcs.guest_ds_selector);
  SegCache[DS].seg_base = vmcs.guest_ds_base;
  SegCache[DS].seg_limit = vmcs.guest_ds_limit;
  SegCache[DS].seg_type = vmcs.guest_ds_access[3..0];
  SegCache[DS].seg_s = vmcs.guest_ds_access[4];
  SegCache[DS].seg_dpl = unsigned(vmcs.guest_ds_access[6..5]);
  SegCache[DS].seg_present = vmcs.guest_ds_access[7] & ~(vmcs.guest_ds_access[16]);
  SegCache[DS].seg_db = vmcs.guest_ds_access[14];
  SegCache[DS].seg_g = vmcs.guest_ds_access[15];
  SegCache[DS].seg_l = vmcs.guest_ds_access[13];

  write_segreg(FS, vmcs.guest_fs_selector);
  SegCache[FS].seg_base = vmcs.guest_fs_base;
  SegCache[FS].seg_limit = vmcs.guest_fs_limit;
  SegCache[FS].seg_type = vmcs.guest_fs_access[3..0];
  SegCache[FS].seg_s = vmcs.guest_fs_access[4];
  SegCache[FS].seg_dpl = unsigned(vmcs.guest_fs_access[6..5]);
  SegCache[FS].seg_present = vmcs.guest_fs_access[7] & ~(vmcs.guest_fs_access[16]);
  SegCache[FS].seg_db = vmcs.guest_fs_access[14];
  SegCache[FS].seg_g = vmcs.guest_fs_access[15];
  SegCache[FS].seg_l = vmcs.guest_fs_access[13];

  write_segreg(GS, vmcs.guest_gs_selector);
  SegCache[GS].seg_base = vmcs.guest_gs_base;
  SegCache[GS].seg_limit = vmcs.guest_gs_limit;
  SegCache[GS].seg_type = vmcs.guest_gs_access[3..0];
  SegCache[GS].seg_s = vmcs.guest_gs_access[4];
  SegCache[GS].seg_dpl = unsigned(vmcs.guest_gs_access[6..5]);
  SegCache[GS].seg_present = vmcs.guest_gs_access[7] & ~(vmcs.guest_gs_access[16]);
  SegCache[GS].seg_db = vmcs.guest_gs_access[14];
  SegCache[GS].seg_g = vmcs.guest_gs_access[15];
  SegCache[GS].seg_l = vmcs.guest_gs_access[13];

  // LDTR and TR
  LDTR = vmcs.guest_ldtr_selector;
  LDTR_base = vmcs.guest_ldtr_base;
  LDTR_limit = vmcs.guest_ldtr_limit;
  LDTR_valid = vmcs.guest_ldtr_access[16] == 0b0;
  TR = vmcs.guest_tr_selector;
  TR_base = vmcs.guest_tr_base;
  TR_limit = vmcs.guest_tr_limit;
  TR_type = vmcs.guest_tr_access[3..0];

  // GDTR and IDTR
  GDTR_base = vmcs.guest_gdtr_base;
  GDTR_limit = vmcs.guest_gdtr_limit[15..0];
  IDTR_base = vmcs.guest_idtr_base;
  IDTR_limit = vmcs.guest_idtr_limit[15..0];

  // --- Set processor mode from guest state ---
  set_mode(if EFER[10] == 0b1 then {
    if SegCache[CS].seg_l == 0b1 then LongMode else CompatibilityMode
  } else if CR0[0] == 0b1 then {
    if vmcs.guest_rflags[17] == bitone then Virtual8086Mode else ProtectedMode
  } else {
    RealMode
  });

  // Virtual-8086 CPL is always 3; selector low bits are address bits.
  cur_cpl = if cur_mode == Virtual8086Mode then 3
            else unsigned(vmcs.guest_cs_selector[1..0]);

  // --- Interruptibility state (SDM §27.3.2.5): blocking by STI or MOV
  // SS covers the first guest instruction ---
  sti_shadow = if vmcs.guest_interruptibility[0] == 0b1 then 2 else 0;
  ss_shadow = if vmcs.guest_interruptibility[1] == 0b1 then 2 else 0;

  // --- Activity state ---
  system_state = match vmcs.guest_activity_state {
    0x00000001 => SysHalted,
    0x00000003 => SysWaitForSIPI,
    _ => SysRunning,
  };

  // --- VM-entry MSR load (SDM §27.6) ---
  // An entry on which WRMSR would #GP fails VM entry, with its 1-based index as
  // exit qualification (SDM §27.8).
  var msr_fail : qword = zeros();
  if unsigned(vmcs.entry_msr_load_count) > 0 then {
    var msr_off : qword = zeros();
    var msr_idx_n : qword = zeros();
    var msr_rem : dword = vmcs.entry_msr_load_count;
    while unsigned(msr_rem) > 0 & msr_fail == zeros() do {
      let entry_addr : qword = vmcs.entry_msr_load_addr + msr_off;
      let msr_idx : dword = host_phys_read(entry_addr);
      let msr_val : qword = host_phys_read(entry_addr + 8);
      msr_idx_n = msr_idx_n + 1;
      match msr_idx {
        0xC0000080 =>
          if efer_write_ok(msr_val) then efer_write(msr_val)
          else msr_fail = msr_idx_n,
        0xC0000100 => SegCache[FS].seg_base = msr_val,
        0xC0000101 => SegCache[GS].seg_base = msr_val,
        0xC0000102 => KERNEL_GS_BASE = msr_val,
        _ => msr_write(msr_idx, msr_val),
      };
      msr_off = msr_off + 16;
      msr_rem = msr_rem - 1
    }
  };
  if msr_fail != zeros() then {
    vm_exit_load_host(0x80000000 | VMEXIT_ENTRY_FAIL_MSR, msr_fail);
    return ()
  };

  // --- Switch to VMX non-root ---
  in_vmx_non_root = true;
  // Cache EPT-active flag for fast phys_read/phys_write path
  ept_active = vmcs.primary_proc_controls[31] == 0b1
             & vmcs.secondary_proc_controls[1] == 0b1;

  // Mark as launched (for VMRESUME)
  if is_launch then vmcs.launch_state = 0x00000001;

  // --- VM-entry event injection (SDM §27.6) ---
  // If entry_interruption_info[31] (valid) is set, inject the event.  With
  // the "monitor trap flag" control, an MTF VM exit is then pending before
  // the first guest instruction (SDM Vol.3C §26.5.2); type 7 injects
  // just that pending MTF VM exit (§27.6.2).
  vmx_mtf_pending = false;
  if vmcs.entry_interruption_info[31] == 0b1 & vmcs.entry_interruption_info[10..8] == 0b111 then {
    vmx_mtf_pending = true;
    vmcs.entry_interruption_info = vmcs.entry_interruption_info & 0x7FFFFFFF
  } else if vmcs.entry_interruption_info[31] == 0b1 then {
    vmx_mtf_pending = vmcs.primary_proc_controls[27] == 0b1;
    let inj_vec : exception_vector = unsigned(vmcs.entry_interruption_info[7..0]);
    let inj_type : bits(3) = vmcs.entry_interruption_info[10..8];
    let has_ec : bool = vmcs.entry_interruption_info[11] == 0b1;
    let ec : dword = if has_ec then vmcs.entry_exception_errcode else 0x00000000;
    // Interruption type (SDM Vol.3C Table 25-13): 0 external interrupt,
    // 2 NMI, 3 hardware exception, 4 software interrupt, 5 privileged
    // software exception (INT1), 6 software exception (INT3, INTO).
    let kind : EventKind =
      if inj_type == 0b000 | inj_type == 0b010 then EV_ExternalInt
      else if inj_type == 0b100 | inj_type == 0b110 then EV_SoftwareInt
      else EV_Exception;
    // Injection bypasses the exception bitmap; a software interrupt or
    // exception pushes RIP plus the VM-entry instruction length (§27.6.1).
    next_event_type = Some(inj_type);
    next_event_injected = true;
    if inj_type == 0b100 | inj_type == 0b101 | inj_type == 0b110 then
      sw_return_rip = Some(RIP + zero_extend(vmcs.entry_instr_length));
    deliver_exception_fuel(64, inj_vec, ec, kind);
    // Clear valid bit after injection
    vmcs.entry_interruption_info = vmcs.entry_interruption_info & 0x7FFFFFFF
  };

  // Set next_rip so step() transfers control to guest RIP
  next_rip = Some(RIP)
}

// =========================================================================
// VM Exit (SDM Vol.3C Chapter 28)
//
// Called when a VM exit occurs. Saves guest state to VMCS, loads host
// state from VMCS, records exit reason and qualification.
// =========================================================================

// Encode segment access rights for VMCS save (SDM §24.4.1):
// Bits 3:0 = type, 4 = S, 6:5 = DPL, 7 = P, 13 = L, 14 = D/B, 15 = G,
// 16 = unusable (a data segment register without a usable segment).
val encode_seg_access : segreg_idx -> dword
function encode_seg_access(seg) = {
  zero_extend(SegCache[seg].seg_type)
  | (zero_extend(SegCache[seg].seg_s) << 4)
  | (to_bits(32, SegCache[seg].seg_dpl) << 5)
  | (zero_extend(SegCache[seg].seg_present) << 7)
  | (zero_extend(SegCache[seg].seg_l) << 13)
  | (zero_extend(SegCache[seg].seg_db) << 14)
  | (zero_extend(SegCache[seg].seg_g) << 15)
  | (if seg != CS & SegCache[seg].seg_present == 0b0 then 0x00010000 else 0x00000000)
}

// The MSR-store loop of complete_vm_exit, in a function of its own: Lean
// 4.32's `do` elaborator fails on it inline.
val vm_exit_msr_store : unit -> unit
function vm_exit_msr_store() = {
  var msr_off : qword = zeros();
  var msr_rem : dword = vmcs.exit_msr_store_count;
  while unsigned(msr_rem) > 0 do {
    let entry_addr : qword = vmcs.exit_msr_store_addr + msr_off;
    let msr_idx : dword = host_phys_read(entry_addr);
    let msr_val : qword = match msr_idx {
      0xC0000080 => EFER,
      0xC0000100 => SegCache[FS].seg_base,
      0xC0000101 => SegCache[GS].seg_base,
      0xC0000102 => KERNEL_GS_BASE,
      _ => msr_read(msr_idx),
    };
    host_phys_write(64, entry_addr + 8, msr_val);
    msr_off = msr_off + 16;
    msr_rem = msr_rem - 1
  }
}

val complete_vm_exit : (dword, qword) -> unit
function complete_vm_exit(reason, qual) = {
  // IDT-vectoring information: the event whose delivery the exit
  // interrupted (SDM §28.2.4), with the instruction length of a software
  // interrupt or exception.
  vmcs.idt_vectoring_info = vectoring_info;
  vmcs.idt_vectoring_errcode = vectoring_err;
  let vtype = vectoring_info[10..8];
  if vectoring_info[31] == 0b1 & (vtype == 0b100 | vtype == 0b101 | vtype == 0b110) then
    vmcs.exit_instr_length = vectoring_len;
  vectoring_info = zeros();
  sw_return_rip = None();
  // --- Save guest state to VMCS ---
  vmcs.guest_cr0 = CR0;
  vmcs.guest_cr3 = CR3;
  vmcs.guest_cr4 = CR4;
  // With EPT, the PDPTEs of a guest using PAE paging; undefined values for
  // any other guest (SDM §28.3.4).
  if ept_active then {
    if pae_paging(CR0, CR4, EFER[10]) then vmcs.guest_pdpte = pae_pdpte
    else {
      foreach (i from 0 to 3) {
        let e : qword = undefined;
        vmcs.guest_pdpte[i] = e
      }
    }
  };
  // Debug controls, IA32_PAT and IA32_EFER per the "save" VM-exit
  // controls; the SYSENTER MSRs always (SDM §28.3.1).
  if vmcs.exit_controls[2] == 0b1 then {
    vmcs.guest_dr7 = DR7;
    vmcs.guest_debugctl = IA32_DEBUGCTL
  };
  if vmcs.exit_controls[18] == 0b1 then vmcs.guest_pat = IA32_PAT;
  if vmcs.exit_controls[20] == 0b1 then vmcs.guest_efer = EFER;
  vmcs.guest_sysenter_cs = IA32_SYSENTER_CS[31..0];
  vmcs.guest_sysenter_esp = IA32_SYSENTER_ESP;
  vmcs.guest_sysenter_eip = IA32_SYSENTER_EIP;

  // VMX_MISC[5]: the "IA-32e mode guest" entry control receives EFER.LMA.
  vmcs.entry_controls[9] = EFER[10];
  vmcs.guest_rip = RIP;
  vmcs.guest_rsp = v(64, RSP);
  vmcs.guest_rflags = read_rflags();

  // Save segment registers
  vmcs.guest_es_selector = read_segreg(ES);
  vmcs.guest_cs_selector = read_segreg(CS);
  vmcs.guest_ss_selector = read_segreg(SS);
  vmcs.guest_ds_selector = read_segreg(DS);
  vmcs.guest_fs_selector = read_segreg(FS);
  vmcs.guest_gs_selector = read_segreg(GS);

  vmcs.guest_es_base = SegCache[ES].seg_base;
  vmcs.guest_cs_base = SegCache[CS].seg_base;
  vmcs.guest_ss_base = SegCache[SS].seg_base;
  vmcs.guest_ds_base = SegCache[DS].seg_base;
  vmcs.guest_fs_base = SegCache[FS].seg_base;
  vmcs.guest_gs_base = SegCache[GS].seg_base;

  vmcs.guest_es_limit = SegCache[ES].seg_limit;
  vmcs.guest_cs_limit = SegCache[CS].seg_limit;
  vmcs.guest_ss_limit = SegCache[SS].seg_limit;
  vmcs.guest_ds_limit = SegCache[DS].seg_limit;
  vmcs.guest_fs_limit = SegCache[FS].seg_limit;
  vmcs.guest_gs_limit = SegCache[GS].seg_limit;

  // Save segment access rights (SDM §28.3.1.2)
  vmcs.guest_es_access = encode_seg_access(ES);
  vmcs.guest_cs_access = encode_seg_access(CS);
  vmcs.guest_ss_access = encode_seg_access(SS);
  vmcs.guest_ds_access = encode_seg_access(DS);
  vmcs.guest_fs_access = encode_seg_access(FS);
  vmcs.guest_gs_access = encode_seg_access(GS);

  vmcs.guest_gdtr_base = GDTR_base;
  vmcs.guest_gdtr_limit = zero_extend(GDTR_limit);
  vmcs.guest_idtr_base = IDTR_base;
  vmcs.guest_idtr_limit = zero_extend(IDTR_limit);

  vmcs.guest_tr_selector = TR;
  vmcs.guest_tr_base = TR_base;
  vmcs.guest_tr_limit = TR_limit;
  vmcs.guest_tr_access[3..0] = TR_type;
  vmcs.guest_ldtr_selector = LDTR;
  vmcs.guest_ldtr_base = LDTR_base;
  vmcs.guest_ldtr_limit = LDTR_limit;
  vmcs.guest_ldtr_access[16] = if LDTR_valid then 0b0 else 0b1;

  // Save activity state
  vmcs.guest_activity_state = match system_state {
    SysHalted => 0x00000001,
    SysWaitForSIPI => 0x00000003,
    _ => 0x00000000,
  };

  // Save interruptibility state: blocking by STI and by MOV SS
  vmcs.guest_interruptibility[1..0] =
    (if ss_shadow != 0 then 0b1 else 0b0) @ (if sti_shadow != 0 then 0b1 else 0b0);

  // exit_instr_length is set by the throwing instruction when applicable

  // --- VM-exit MSR store (SDM §28.4.2) ---
  // Save guest MSRs listed in the MSR-store area.
  if unsigned(vmcs.exit_msr_store_count) > 0 then vm_exit_msr_store();

  vm_exit_load_host(reason, qual)
}

// =========================================================================
// VM-Exit Guard Functions
//
// One-liner guards inserted at the top of instructions that cause
// conditional or unconditional VM exits. No-ops when not in VMX
// non-root mode.
// =========================================================================

// Unconditional VM exit for CPUID (SDM §26.1.2: always exits).
val vmx_exit_cpuid : unit -> unit
function vmx_exit_cpuid() = {
  if in_vmx_non_root then {
    vmcs.exit_instr_length = (decode_pos - insn_start)[31..0];
    throw VMExit(VMEXIT_CPUID, 0x0000000000000000)
  }
}

// Unconditional VM exit for INVD (SDM §26.1.2).
val vmx_exit_invd : unit -> unit
function vmx_exit_invd() = {
  if in_vmx_non_root then {
    vmcs.exit_instr_length = (decode_pos - insn_start)[31..0];
    throw VMExit(VMEXIT_INVD, 0x0000000000000000)
  }
}

// Unconditional VM exit for XSETBV (SDM §26.1.2).
val vmx_exit_xsetbv : unit -> unit
function vmx_exit_xsetbv() = {
  if in_vmx_non_root then {
    vmcs.exit_instr_length = (decode_pos - insn_start)[31..0];
    throw VMExit(VMEXIT_XSETBV, 0x0000000000000000)
  }
}

// VMX instructions in non-root cause unconditional VM exit (SDM §26.1.2).
val vmx_exit_vmx_insn : dword -> unit
function vmx_exit_vmx_insn(reason) = {
  if in_vmx_non_root then {
    vmcs.exit_instr_length = (decode_pos - insn_start)[31..0];
    throw VMExit(reason, 0x0000000000000000)
  }
}

// Common checks of the VMX instructions other than VMXON and VMCALL
// (SDM Vol.3C Chapter 31 Operation): #UD outside VMX operation or outside
// protected/64-bit mode, VM exit in non-root, #GP(0) at CPL > 0.
val vmx_insn_check : dword -> unit
function vmx_insn_check(exit_reason) = {
  if ~(in_vmx_root | in_vmx_non_root) | ~(vmx_mode_ok()) then raise_UD();
  vmx_exit_vmx_insn(exit_reason);
  if cur_cpl != 0 then raise_GP0()
}

// =========================================================================
// Conditional VM-Exit Guards (Phase 3)
//
// Each guard checks in_vmx_non_root and the relevant VMCS control bit.
// If both are set, throws VMExit with the appropriate reason/qualification.
// =========================================================================

// HLT exit: primary_proc_controls bit 7 (SDM §25.1, Table 25-6)
val vmx_exit_if_hlt : unit -> unit
function vmx_exit_if_hlt() = {
  if in_vmx_non_root & vmcs.primary_proc_controls[7] == 0b1 then {
    vmcs.exit_instr_length = (decode_pos - insn_start)[31..0];
    throw VMExit(VMEXIT_HLT, 0x0000000000000000)
  }
}

// INVLPG exit: primary_proc_controls bit 9 (SDM §25.1, Table 25-6)
val vmx_exit_if_invlpg : qword -> unit
function vmx_exit_if_invlpg(linear_addr) = {
  if in_vmx_non_root & vmcs.primary_proc_controls[9] == 0b1 then {
    vmcs.exit_instr_length = (decode_pos - insn_start)[31..0];
    throw VMExit(VMEXIT_INVLPG, linear_addr)
  }
}

// RDTSC exit: primary_proc_controls bit 12 (SDM §25.1, Table 25-6)
val vmx_exit_if_rdtsc : unit -> unit
function vmx_exit_if_rdtsc() = {
  if in_vmx_non_root & vmcs.primary_proc_controls[12] == 0b1 then {
    vmcs.exit_instr_length = (decode_pos - insn_start)[31..0];
    throw VMExit(VMEXIT_RDTSC, 0x0000000000000000)
  }
}

// MSR bitmap helper (SDM §25.1.3):
// Returns true if the bitmap indicates VM exit for the given MSR.
// The 4KB bitmap has 4 regions of 1KB each:
//   0x000: Read bitmap for MSRs 0x00000000–0x00001FFF
//   0x400: Read bitmap for MSRs 0xC0000000–0xC0001FFF
//   0x800: Write bitmap for MSRs 0x00000000–0x00001FFF
//   0xC00: Write bitmap for MSRs 0xC0000000–0xC0001FFF
val vmx_check_msr_bitmap : (dword, bool) -> bool
function vmx_check_msr_bitmap(msr_idx, is_write) = {
  // Determine region base offset and MSR-relative index
  var region_base : qword = zeros();
  var msr_rel : bits(13) = zeros();
  var in_range : bool = false;

  if msr_idx <=_u 0x00001FFF then {
    region_base = if is_write then 0x0000000000000800 else zeros();
    msr_rel = msr_idx[12..0];
    in_range = true
  } else if msr_idx >=_u 0xC0000000 & msr_idx <=_u 0xC0001FFF then {
    region_base = if is_write then 0x0000000000000C00 else 0x0000000000000400;
    msr_rel = msr_idx[12..0];
    in_range = true
  };

  if ~(in_range) then {
    // MSR not covered by bitmap → exit unconditionally
    true
  } else {
    // msr_rel[12:3] = byte offset, msr_rel[2:0] = bit within byte
    let addr : qword = vmcs.msr_bitmap + region_base + zero_extend(msr_rel[12..3]);
    let byte_val : bits(8) = host_phys_read(addr);
    let bit_in_byte : range(0, 7) = unsigned(msr_rel[2..0]);
    byte_val[bit_in_byte] == 0b1
  }
}

// RDMSR exit: primary_proc_controls bit 28 (use MSR bitmaps) (SDM §25.1)
// If bit 28 = 0, all RDMSR exit unconditionally.
// If bit 28 = 1, consult MSR bitmap for the specific MSR (in ECX).
val vmx_exit_if_rdmsr : unit -> unit
function vmx_exit_if_rdmsr() = {
  if in_vmx_non_root then {
    let should_exit : bool = if vmcs.primary_proc_controls[28] == 0b0 then
      true  // No MSR bitmaps → exit unconditionally
    else
      vmx_check_msr_bitmap(v(RCX), false);
    if should_exit then {
      vmcs.exit_instr_length = (decode_pos - insn_start)[31..0];
      throw VMExit(VMEXIT_RDMSR, 0x0000000000000000)
    }
  }
}

// WRMSR exit: same control bit 28 as RDMSR
val vmx_exit_if_wrmsr : unit -> unit
function vmx_exit_if_wrmsr() = {
  if in_vmx_non_root then {
    let should_exit : bool = if vmcs.primary_proc_controls[28] == 0b0 then
      true
    else
      vmx_check_msr_bitmap(v(RCX), true);
    if should_exit then {
      vmcs.exit_instr_length = (decode_pos - insn_start)[31..0];
      throw VMExit(VMEXIT_WRMSR, 0x0000000000000000)
    }
  }
}

// MOV DR exit: primary_proc_controls bit 23 (SDM §25.1, Table 25-6)
val vmx_exit_if_dr_access : unit -> unit
function vmx_exit_if_dr_access() = {
  if in_vmx_non_root & vmcs.primary_proc_controls[23] == 0b1 then {
    vmcs.exit_instr_length = (decode_pos - insn_start)[31..0];
    throw VMExit(VMEXIT_DR_ACCESS, 0x0000000000000000)
  }
}

// I/O bitmap helper (SDM §25.1.3):
// Bitmap A: ports 0x0000–0x7FFF (at vmcs.io_bitmap_a)
// Bitmap B: ports 0x8000–0xFFFF (at vmcs.io_bitmap_b)
// Returns true if any bit in the range [port, port+size-1] is set.
val vmx_check_io_bitmap : (word, operand_size) -> bool
function vmx_check_io_bitmap(port, size) = {
  let nbytes : bits(3) = match size {
    8  => 0b001,
    16 => 0b010,
    32 => 0b100,
    _  => 0b100,
  };
  var any_set : bool = false;
  foreach (i from 0 to 3) {
    if to_bits(3, i) <_u nbytes then {
      let p : bits(17) = zero_extend(port) + zero_extend(to_bits(3, i));
      if p[16] == 0b0 then {
        let port16 : word = p[15..0];
        let bitmap_base : qword = if port16[15] == 0b0 then vmcs.io_bitmap_a else vmcs.io_bitmap_b;
        // Bit index within the 32K-port region
        let bit_idx : bits(15) = port16[14..0];
        let addr : qword = bitmap_base + zero_extend(bit_idx[14..3]);
        let byte_val : bits(8) = host_phys_read(addr);
        let bit_in_byte : range(0, 7) = unsigned(bit_idx[2..0]);
        if byte_val[bit_in_byte] == 0b1 then any_set = true
      }
    }
  };
  any_set
}

// I/O exit: primary_proc_controls bit 24 (unconditional I/O exit) or
// bit 25 (use I/O bitmaps). SDM §25.1, Table 25-6.
// If bit 25 = 1, consult I/O bitmap.
// If bit 24 = 1, all IN/OUT exit unconditionally.
val vmx_exit_if_io : (word, operand_size, bool) -> unit
function vmx_exit_if_io(port, size, is_in) = {
  // The I/O bitmaps are consulted only in VMX non-root operation (SDM
  // Vol.3C §26.1.3).
  let should_exit : bool =
    if ~(in_vmx_non_root) then false
    else if vmcs.primary_proc_controls[25] == 0b1 then
      vmx_check_io_bitmap(port, size)
    else
      vmcs.primary_proc_controls[24] == 0b1;
  if should_exit then {
    // Qualification: SDM Table 28-5
    // Bits 2:0 = size - 1 (0=byte,1=word,3=dword)
    // Bit 3 = direction (1=IN, 0=OUT)
    // Bit 4 = string (0 for IN/OUT)
    // Bits 31:16 = port number
    let size_enc : qword = match size {
      8  => 0x0000000000000000,
      16 => 0x0000000000000001,
      32 => 0x0000000000000003,
      64 => 0x0000000000000003,
    };
    let dir_bit : qword = if is_in then 0x0000000000000008 else 0x0000000000000000;
    let qual : qword = size_enc | dir_bit | (zero_extend(port) << 16);
    vmcs.exit_instr_length = (decode_pos - insn_start)[31..0];
    throw VMExit(VMEXIT_IO_INSTRUCTION, qual)
  }
}

// PAUSE exit: primary_proc_controls bit 30 (SDM §25.1, Table 25-6)
val vmx_exit_if_pause : unit -> unit
function vmx_exit_if_pause() = {
  if in_vmx_non_root & vmcs.primary_proc_controls[30] == 0b1 then {
    vmcs.exit_instr_length = (decode_pos - insn_start)[31..0];
    throw VMExit(VMEXIT_PAUSE, 0x0000000000000000)
  }
}

// WBINVD exit: secondary_proc_controls bit 6 (SDM §25.1, Table 25-7)
val vmx_exit_if_wbinvd : unit -> unit
function vmx_exit_if_wbinvd() = {
  if in_vmx_non_root then {
    // WBINVD exiting is controlled by secondary proc controls bit 6.
    // But also check activate-secondary (primary bit 31).
    if vmcs.primary_proc_controls[31] == 0b1 & vmcs.secondary_proc_controls[6] == 0b1 then {
      vmcs.exit_instr_length = (decode_pos - insn_start)[31..0];
      throw VMExit(VMEXIT_WBINVD, 0x0000000000000000)
    }
  }
}

// RDTSCP exit: secondary_proc_controls bit 3 (SDM §25.3)
// The secondary processor-based control `n`, which counts as 0 unless the
// primary control "activate secondary controls" is set.
val vmx_secondary_on : range(0, 31) -> bool
function vmx_secondary_on(n) =
  vmcs.primary_proc_controls[31] == 0b1 & vmcs.secondary_proc_controls[n] == 0b1

// RDTSCP in VMX non-root operation (SDM Vol.3C §26.3, §26.1.3): #UD
// unless "enable RDTSCP" is set, a VM exit with "RDTSC exiting".
val vmx_rdtscp_ud : unit -> unit
function vmx_rdtscp_ud() =
  if in_vmx_non_root & ~(vmx_secondary_on(3)) then raise_UD()

val vmx_exit_if_rdtscp : unit -> unit
function vmx_exit_if_rdtscp() = {
  if in_vmx_non_root & vmcs.primary_proc_controls[12] == 0b1 then {
    vmcs.exit_instr_length = (decode_pos - insn_start)[31..0];
    throw VMExit(VMEXIT_RDTSCP, 0x0000000000000000)
  }
}

// INVPCID in VMX non-root operation: #UD unless "enable INVPCID" is set, a
// VM exit with "INVLPG exiting".  The exit qualification (the operand's
// displacement) is not modelled.
val vmx_invpcid_ud : unit -> unit
function vmx_invpcid_ud() =
  if in_vmx_non_root & ~(vmx_secondary_on(12)) then raise_UD()

val vmx_exit_if_invpcid : unit -> unit
function vmx_exit_if_invpcid() = {
  if in_vmx_non_root & vmcs.primary_proc_controls[9] == 0b1 then {
    vmcs.exit_instr_length = (decode_pos - insn_start)[31..0];
    throw VMExit(VMEXIT_INVPCID, undefined)
  }
}


// Exit qualification for control-register accesses (SDM Vol.3C Table
// 28-3): bits 3:0 the CR number, bits 5:4 the access type (0 MOV to CR,
// 1 MOV from CR, 2 CLTS, 3 LMSW), bits 11:8 the general-purpose register
// operand.
val cr_access_qual : (range(0, 15), bits(2), gpr_idx) -> qword
function cr_access_qual(cr_idx, access_type, reg) =
  zero_extend(to_bits(4, reg) @ 0b00 @ access_type @ to_bits(4, cr_idx))

// With "CR3-load exiting", MOV to CR3 exits "unless the value of its
// source operand is equal to one of the CR3-target values"; only the first
// CR3-target-count values are considered (SDM Vol.3C §26.1.3).
val cr3_is_target : qword -> bool
function cr3_is_target(value) = {
  let n = unsigned(vmcs.cr3_target_count);
  (n > 0 & value == vmcs.cr3_target_0) | (n > 1 & value == vmcs.cr3_target_1)
  | (n > 2 & value == vmcs.cr3_target_2) | (n > 3 & value == vmcs.cr3_target_3)
}

// MOV to CR exits (SDM Vol.3C §26.1.3).  For CR0 and CR4 the bits set in
// the guest/host mask are owned by the host: the write exits when it would
// give such a bit a value other than the read shadow's.
val vmx_exit_if_cr_write : (range(0, 15), qword, gpr_idx) -> unit
function vmx_exit_if_cr_write(cr_idx, new_val, reg) = {
  if in_vmx_non_root then {
    let should_exit : bool = match cr_idx {
      0 => (new_val & vmcs.cr0_guest_host_mask) != (vmcs.cr0_read_shadow & vmcs.cr0_guest_host_mask),
      3 => vmcs.primary_proc_controls[15] == 0b1 & ~(cr3_is_target(new_val)),
      4 => (new_val & vmcs.cr4_guest_host_mask) != (vmcs.cr4_read_shadow & vmcs.cr4_guest_host_mask),
      // CR8-load exiting
      8 => vmcs.primary_proc_controls[19] == 0b1,
      _ => false,
    };
    if should_exit then {
      vmcs.exit_instr_length = (decode_pos - insn_start)[31..0];
      throw VMExit(VMEXIT_CR_ACCESS, cr_access_qual(cr_idx, 0b00, reg))
    }
  }
}

// The value a MOV to CR0 or CR4 that does not exit writes: it leaves the
// host-owned bits unmodified (SDM Vol.3C §26.3).
val vmx_cr_write_value : (range(0, 15), qword) -> qword
function vmx_cr_write_value(cr_idx, new_val) =
  if ~(in_vmx_non_root) then new_val
  else match cr_idx {
    0 => (new_val & ~(vmcs.cr0_guest_host_mask)) | (CR0 & vmcs.cr0_guest_host_mask),
    4 => (new_val & ~(vmcs.cr4_guest_host_mask)) | (CR4 & vmcs.cr4_guest_host_mask),
    _ => new_val,
  }

// In VMX operation a CR0 or CR4 value must respect the fixed bits (SDM
// Vol.3C §24.8); with "unrestricted guest", PE and PG may be 0.
val vmx_cr_fixed_check : (range(0, 15), qword) -> unit
function vmx_cr_fixed_check(cr_idx, value) =
  if in_vmx_root then {
    let ok : bool = match cr_idx {
      0 => {
        let fixed0 : qword =
          if in_vmx_non_root & vmx_secondary_on(7) then VMX_CR0_FIXED0 & ~(0x0000000080000001)
          else VMX_CR0_FIXED0;
        vmx_cr_fixed_ok(value, fixed0, VMX_CR0_FIXED1)
      },
      4 => vmx_cr_fixed_ok(value, VMX_CR4_FIXED0, VMX_CR4_FIXED1),
      _ => true,
    };
    if ~(ok) then raise_GP0()
  }

// CLTS in VMX non-root operation (SDM Vol.3C §26.1.3, §26.3): with TS
// owned by the host it exits if the read shadow's TS is 1, and otherwise
// leaves CR0.TS unchanged.  Returns whether CLTS clears CR0.TS.
val vmx_clts : unit -> bool
function vmx_clts() =
  if ~(in_vmx_non_root) | vmcs.cr0_guest_host_mask[3] == 0b0 then true
  else if vmcs.cr0_read_shadow[3] == 0b1 then {
    vmcs.exit_instr_length = (decode_pos - insn_start)[31..0];
    throw VMExit(VMEXIT_CR_ACCESS, 0x0000000000000020);
    false
  } else false

// LMSW in VMX non-root operation (SDM Vol.3C §26.1.3): exits if it would
// set a host-owned PE whose shadow is 0, or give a host-owned MP, EM or TS
// a value other than the shadow's.  The qualification has access type 3,
// the operand type (bit 6) and the source data (bits 31:16).
val vmx_exit_if_lmsw : (word, bool) -> unit
function vmx_exit_if_lmsw(src, is_mem) =
  if in_vmx_non_root then {
    let mask : bits(4) = vmcs.cr0_guest_host_mask[3..0];
    let shadow : bits(4) = vmcs.cr0_read_shadow[3..0];
    let pe_exit : bool = mask[0] == 0b1 & shadow[0] == 0b0 & src[0] == 0b1;
    let other_exit : bool = ((src[3..1] ^ shadow[3..1]) & mask[3..1]) != 0b000;
    if pe_exit | other_exit then {
      vmcs.exit_instr_length = (decode_pos - insn_start)[31..0];
      throw VMExit(VMEXIT_CR_ACCESS,
                   zero_extend(src) << 16 | (if is_mem then 0x0000000000000040 else zeros())
                   | 0x0000000000000030)
    }
  }

// MOV from CR exits: CR3-store exiting and CR8-store exiting (SDM
// Vol.3C §26.1.3).
val vmx_exit_if_cr_read : (range(0, 15), gpr_idx) -> unit
function vmx_exit_if_cr_read(cr_idx, reg) = {
  if in_vmx_non_root then {
    let should_exit : bool = match cr_idx {
      3 => vmcs.primary_proc_controls[16] == 0b1,
      8 => vmcs.primary_proc_controls[20] == 0b1,
      _ => false,
    };
    if should_exit then {
      vmcs.exit_instr_length = (decode_pos - insn_start)[31..0];
      throw VMExit(VMEXIT_CR_ACCESS, cr_access_qual(cr_idx, 0b01, reg))
    }
  }
}

// MOV to CR8 with the TPR shadow: "bits 7:4 of VTPR are written with bits
// 3:0 of the source operand, and the remainder of VTPR (bits 3:0 and bits
// 31:8) are cleared", then TPR virtualization: without virtual-interrupt
// delivery, a VM exit occurs if VTPR[7:4] < TPR threshold[3:0] (SDM
// Vol.3C §30.3, §30.1.2).  The exit is trap-like, taken by step() after
// the instruction completes.
val write_vtpr : bits(4) -> unit
function write_vtpr(tpr) = {
  let vtpr : dword = zero_extend(tpr @ 0x0);
  mem_write_event(32, acc_implicit, vmcs.virtual_apic_page_addr + 0x0000000000000080, vtpr);
  if unsigned(tpr) < unsigned(vmcs.tpr_threshold[3..0]) then
    vmx_tpr_below_pending = true
}

// CR read: for CR0/CR4, return shadow value for masked bits (SDM §26.1.3).
// Returns true if the read was handled (caller should use returned value),
// false if no VMX interception needed.
val vmx_cr_read_shadow : range(0, 15) -> option(qword)
function vmx_cr_read_shadow(cr_idx) = {
  if in_vmx_non_root then {
    match cr_idx {
      0 => Some((CR0 & ~(vmcs.cr0_guest_host_mask)) | (vmcs.cr0_read_shadow & vmcs.cr0_guest_host_mask)),
      4 => Some((CR4 & ~(vmcs.cr4_guest_host_mask)) | (vmcs.cr4_read_shadow & vmcs.cr4_guest_host_mask)),
      // MOV from CR8 with the TPR shadow reads VTPR[7:4] (SDM Vol.3C §30.3)
      8 => if vmx_tpr_shadow() then Some(zero_extend(read_vtpr()[7..4])) else None(),
      _ => None(),
    }
  } else {
    None()
  }
}

// CR0 as the guest reads it: in VMX non-root operation the host-owned
// bits come from the read shadow.
val vmx_guest_cr0 : unit -> qword
function vmx_guest_cr0() = match vmx_cr_read_shadow(0) { Some(v) => v, None() => CR0 }
