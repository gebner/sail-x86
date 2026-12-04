// x86-64 — VMX Instruction Implementations
//
// SDM Vol.3C Chapter 31: VMX Instructions.
// VMXON, VMXOFF, VMPTRLD, VMPTRST, VMCLEAR, VMREAD, VMWRITE,
// VMLAUNCH, VMRESUME, VMCALL, VMFUNC, INVEPT, INVVPID.
//
// Each instruction follows the SDM check order: #UD, VM exit in non-root,
// #GP(0) at CPL > 0, then operand reads, so memory operands take the
// MemRef and fault only after those checks.

// VMfail/VMsucceed and vmx_insn_check are defined in vmx.sail (compiled
// before this file).

// =========================================================================
// VMXON — Enter VMX Operation (SDM Vol.3C §24.11.5, §31.2.1)
//
// Encoding: F3 0F C7 /6 mem
// Operand: m64 containing physical address of VMXON region.
// =========================================================================

val exec_vmxon : MemRef -> unit
function exec_vmxon(m) = {
  if ~(has_vmx) | CR4[13] == 0b0 | ~(vmx_mode_ok()) then raise_UD();
  vmx_exit_vmx_insn(VMEXIT_VMXON);
  if cur_cpl != 0 then raise_GP0();

  if in_vmx_root then {
    vmx_fail(VMXERR_VMXON_IN_ROOT);
    return ()
  };

  // IA32_FEATURE_CONTROL checks (SDM §24.11.5):
  // Lock bit (bit 0) must be set, and VMX-outside-SMX (bit 2) must be enabled.
  if ia32_feature_control[0] == 0b0 then raise_GP0();
  if ia32_feature_control[2] == 0b0 then raise_GP0();

  // CR0 fixed-bit enforcement (SDM §24.8):
  // (CR0 & CR0_FIXED0) == CR0_FIXED0 and (CR0 | ~CR0_FIXED1) == CR0
  let cr0_fixed0 : qword = 0x0000000080000021;  // PE + NE + PG
  let cr0_fixed1 : qword = 0x00000000FFFFFFFF;
  if (CR0 & cr0_fixed0) != cr0_fixed0 then raise_GP0();
  if (CR0 & cr0_fixed1) != CR0 then raise_GP0();

  // CR4 fixed-bit enforcement:
  let cr4_fixed0 : qword = 0x0000000000002000;  // VMXE
  let cr4_fixed1 : qword = 0x00000000FFFFFFFF;
  if (CR4 & cr4_fixed0) != cr4_fixed0 then raise_GP0();
  if (CR4 & cr4_fixed1) != CR4 then raise_GP0();

  let vmxon_pa : qword = read_mem(m);
  if ~(vmx_valid_region_addr(vmxon_pa)) then {
    vmx_fail_invalid();
    return ()
  };

  // Revision identifier, bit 31 included (must be 0)
  let rev_id : dword = phys_read(32, vmxon_pa);
  if rev_id != VMCS_REVISION_ID then {
    vmx_fail_invalid();
    return ()
  };

  // Enter VMX root operation
  in_vmx_root = true;
  in_vmx_non_root = false;
  vmxon_region_pa = vmxon_pa;
  vmcs_ptr = None();
  vmcs_slots_drop();

  vmx_succeed()
}

// =========================================================================
// VMXOFF — Leave VMX Operation (SDM Vol.3C §31.2.2)
//
// Encoding: 0F 01 C4
// =========================================================================

val exec_vmxoff : unit -> unit
function exec_vmxoff() = {
  vmx_insn_check(VMEXIT_VMXOFF);

  in_vmx_root = false;
  in_vmx_non_root = false;
  // Active VMCSs that software did not VMCLEAR are lost; their memory
  // images are left as they are.
  vmcs_ptr = None();
  vmcs_slots_drop();

  // Clear CR4.VMXE is NOT done by VMXOFF per SDM — software must do it.
  vmx_succeed()
}

// =========================================================================
// VMPTRLD — Load Pointer to VMCS (SDM Vol.3C §31.2.3.1)
//
// Encoding: NP 0F C7 /6 mem
// Operand: m64 containing physical address of VMCS region.
//
// Makes the specified VMCS current.  Its data come from the processor if
// it is active, else from memory.
// =========================================================================

val exec_vmptrld : MemRef -> unit
function exec_vmptrld(m) = {
  vmx_insn_check(VMEXIT_VMPTRLD);

  let new_vmcs_pa : qword = read_mem(m);

  if ~(vmx_valid_region_addr(new_vmcs_pa)) then {
    vmx_fail(VMXERR_VMPTRLD_INVALID_ADDR);
    return ()
  };

  // Cannot VMPTRLD the VMXON region
  if new_vmcs_pa == vmxon_region_pa then {
    vmx_fail(VMXERR_VMPTRLD_VMXON_PTR);
    return ()
  };

  // Revision identifier, bit 31 included (shadow VMCS is not supported)
  let rev_id : dword = phys_read(32, new_vmcs_pa);
  if rev_id != VMCS_REVISION_ID then {
    vmx_fail(VMXERR_VMPTRLD_WRONG_REV);
    return ()
  };

  // The previous current VMCS stays active, on the processor.
  let already_current : bool = match vmcs_ptr { Some(pa) => pa == new_vmcs_pa, None() => false };
  if ~(already_current) then {
    match vmcs_ptr { Some(old_pa) => vmcs_slot_put(old_pa, vmcs), None() => () };
    vmcs_ptr = Some(new_vmcs_pa);
    match vmcs_slot_find(new_vmcs_pa) {
      Some(i) => { vmcs = vmcs_slot_data[i]; vmcs_slot_pa[i] = None() },
      None() => vmcs_deserialize(new_vmcs_pa),
    }
  };

  vmx_succeed()
}

// =========================================================================
// VMCLEAR — Clear VMCS (SDM Vol.3C §31.2.3.2)
//
// Encoding: 66 0F C7 /6 mem
// Operand: m64 containing physical address of VMCS region.
//
// Sets the launch state to "clear", writes the VMCS data back to memory
// and makes the VMCS inactive (and not current).
// =========================================================================

val exec_vmclear : MemRef -> unit
function exec_vmclear(m) = {
  vmx_insn_check(VMEXIT_VMCLEAR);

  let clear_pa : qword = read_mem(m);

  if ~(vmx_valid_region_addr(clear_pa)) then {
    vmx_fail(VMXERR_VMCLEAR_INVALID_ADDR);
    return ()
  };

  // Cannot VMCLEAR the VMXON region
  if clear_pa == vmxon_region_pa then {
    vmx_fail(VMXERR_VMCLEAR_VMXON_PTR);
    return ()
  };

  // Write the data back to memory with launch state "clear"; the VMCS
  // becomes inactive.
  let is_current : bool = match vmcs_ptr { Some(pa) => pa == clear_pa, None() => false };
  if is_current then {
    vmcs.launch_state = 0x00000000;
    vmcs_serialize(clear_pa, vmcs);
    vmcs_ptr = None()
  } else match vmcs_slot_find(clear_pa) {
    Some(i) => {
      vmcs_slot_data[i].launch_state = 0x00000000;
      vmcs_serialize(clear_pa, vmcs_slot_data[i]);
      vmcs_slot_pa[i] = None()
    },
    None() => vmcs_put(32, clear_pa, clear_pa + 8 + 656, 0x00000000),
  };

  vmx_succeed()
}

// =========================================================================
// VMPTRST — Store Pointer to VMCS (SDM Vol.3C §31.2.3.3)
//
// Encoding: 0F C7 /7 mem
// Operand: m64 destination for the current VMCS pointer.
//
// Stores the physical address of the current VMCS to the destination.
// If no current VMCS, stores FFFFFFFFFFFFFFFF.
// =========================================================================

val exec_vmptrst : MemRef -> unit
function exec_vmptrst(m) = {
  vmx_insn_check(VMEXIT_VMPTRST);

  let result : qword = match vmcs_ptr {
    Some(pa) => pa,
    None() => 0xFFFFFFFFFFFFFFFF,
  };
  write_mem(m, result);

  vmx_succeed()
}

// =========================================================================
// VMREAD — Read Field from VMCS (SDM Vol.3C §31.2.4)
//
// Encoding: 0F 78 (modrm)
// Operands: r/m destination, r source (field encoding).
// Operand size is 64 bits in 64-bit mode and 32 bits otherwise.
// =========================================================================

val exec_vmread : (Prefixes, RM, gpr_idx) -> unit
function exec_vmread(_, dest, src_reg) = {
  vmx_insn_check(VMEXIT_VMREAD);

  // Must have a current VMCS
  match vmcs_ptr {
    None() => { vmx_fail_invalid(); return () },
    Some(_) => (),
  };

  let os : {32, 64} = if cur_mode == LongMode then 64 else 32;
  let enc : qword = zero_extend(v(os, src_reg));
  if enc[63..32] != zeros() then {
    vmx_fail(VMXERR_VMRW_UNSUPPORTED_FIELD);
    return ()
  };

  match vmcs_read_field(enc[31..0]) {
    Some(value) => {
      v(os, dest) = value[(os - 1) .. 0];
      vmx_succeed()
    },
    None() => vmx_fail(VMXERR_VMRW_UNSUPPORTED_FIELD),
  }
}

// =========================================================================
// VMWRITE — Write Field to VMCS (SDM Vol.3C §31.2.5)
//
// Encoding: 0F 79 (modrm)
// Operands: r field encoding, r/m value.
// Operand size is 64 bits in 64-bit mode and 32 bits otherwise.
// =========================================================================

val exec_vmwrite : (Prefixes, RM, gpr_idx) -> unit
function exec_vmwrite(_, src, reg) = {
  vmx_insn_check(VMEXIT_VMWRITE);

  // Must have a current VMCS
  match vmcs_ptr {
    None() => { vmx_fail_invalid(); return () },
    Some(_) => (),
  };

  let os : {32, 64} = if cur_mode == LongMode then 64 else 32;
  let enc : qword = zero_extend(v(os, reg));
  let value : qword = zero_extend(v(os, src));
  if enc[63..32] != zeros() then {
    vmx_fail(VMXERR_VMRW_UNSUPPORTED_FIELD);
    return ()
  };
  let encoding : dword = enc[31..0];

  // Check if the field is recognized and writable
  if vmcs_write_field(encoding, value) then
    vmx_succeed()
  else {
    // Distinguish: is the field recognized-but-read-only, or unknown?
    match vmcs_read_field(encoding) {
      Some(_) => vmx_fail(VMXERR_VMWRITE_READONLY),
      None() => vmx_fail(VMXERR_VMRW_UNSUPPORTED_FIELD),
    }
  }
}

// =========================================================================
// VMLAUNCH — Launch Virtual Machine (SDM Vol.3C §31.2.7)
//
// Encoding: 0F 01 C2
// Requires current VMCS with launch_state = "clear" (0).
// Performs VM entry: validates VMCS, loads guest state, enters non-root.
// =========================================================================

val exec_vmlaunch : unit -> unit
function exec_vmlaunch() = {
  vmx_insn_check(VMEXIT_VMLAUNCH);

  // Must have a current VMCS
  match vmcs_ptr {
    None() => { vmx_fail_invalid(); return () },
    Some(_) => (),
  };

  vm_entry(true)
}

// =========================================================================
// VMRESUME — Resume Virtual Machine (SDM Vol.3C §31.2.7)
//
// Encoding: 0F 01 C3
// Requires current VMCS with launch_state = "launched" (1).
// =========================================================================

val exec_vmresume : unit -> unit
function exec_vmresume() = {
  vmx_insn_check(VMEXIT_VMRESUME);

  match vmcs_ptr {
    None() => { vmx_fail_invalid(); return () },
    Some(_) => (),
  };

  vm_entry(false)
}

// =========================================================================
// VMCALL — Call to VM Monitor (SDM Vol.3C §31.2.6)
//
// Encoding: 0F 01 C1
// In VMX non-root: VM exit before the mode and CPL checks.
// In VMX root without dual-monitor treatment: VMfail(1).
// =========================================================================

val exec_vmcall : unit -> unit
function exec_vmcall() = {
  if ~(in_vmx_root | in_vmx_non_root) then raise_UD();
  vmx_exit_vmx_insn(VMEXIT_VMCALL);
  if ~(vmx_mode_ok()) then raise_UD();
  if cur_cpl != 0 then raise_GP0();
  vmx_fail(VMXERR_VMCALL_IN_ROOT)
}

// =========================================================================
// INVEPT / INVVPID (SDM Vol.3C §31.3)
//
// Encodings: 66 0F 38 80 /r (INVEPT), 66 0F 38 81 /r (INVVPID); r, m128.
// They invalidate the model's cached entries as the SDM requires (§29.4.3);
// the C emulator's software TLB is not tagged and is flushed whole.
// =========================================================================

// Invalidation type: register operand, bits 31:0 outside 64-bit mode.
val vmx_inv_type : gpr_idx -> qword
function vmx_inv_type(r) =
  if cur_mode == LongMode then v(64, r) else zero_extend(v(32, r))

val exec_invept : (gpr_idx, MemRef) -> unit
function exec_invept(r, m) = {
  vmx_insn_check(VMEXIT_INVEPT);
  let ty = vmx_inv_type(r);
  // Types 1 (single-context) and 2 (all-context) are supported
  if ty != 0x0000000000000001 & ty != 0x0000000000000002 then {
    vmx_fail(VMXERR_INVEPT_INVVPID_OPERAND);
    return ()
  };
  let desc : xmmword = read_mem(m);
  if ty == 0x0000000000000001 & ~(valid_eptp(desc[63..0])) then {
    vmx_fail(VMXERR_INVEPT_INVVPID_OPERAND);
    return ()
  };
  // The guest-physical and combined mappings of the EP4TA, or all of them.
  if ty == 0x0000000000000001 then {
    let ep4ta : qword = desc[63..0] & 0x000FFFFFFFFFF000;
    ptc_invalidate({ ptc_sel_ept() with sel_ep4ta = Some(ep4ta) });
    ptc_invalidate({ ptc_sel_all() with sel_combined = Some(true), sel_ep4ta = Some(ep4ta) })
  } else {
    ptc_invalidate(ptc_sel_ept());
    ptc_invalidate({ ptc_sel_all() with sel_combined = Some(true) })
  };
  __tlb_flush();
  vmx_succeed()
}

val exec_invvpid : (gpr_idx, MemRef) -> unit
function exec_invvpid(r, m) = {
  vmx_insn_check(VMEXIT_INVVPID);
  let ty = vmx_inv_type(r);
  // Types 0 (address), 1 (single-context), 2 (all-context) and
  // 3 (single-context retaining globals) are supported
  if unsigned(ty) > 3 then {
    vmx_fail(VMXERR_INVEPT_INVVPID_OPERAND);
    return ()
  };
  let desc : xmmword = read_mem(m);
  if desc[63..16] != zeros()
     | (ty != 0x0000000000000002 & desc[15..0] == 0x0000)
     | (ty == 0x0000000000000000 & ~(is_canonical_linear(desc[127..64]))) then {
    vmx_fail(VMXERR_INVEPT_INVVPID_OPERAND);
    return ()
  };
  // The linear and combined mappings of the VPID: for the address, all,
  // or all but global ones; type 2 those of every VPID but 0.
  let vpid : bits(16) = desc[15..0];
  match ty[1..0] {
    0b00 => ptc_invalidate({ ptc_sel_all() with sel_vpid = Some(vpid), sel_addr = Some(desc[127..64]) }),
    0b01 => ptc_invalidate({ ptc_sel_all() with sel_vpid = Some(vpid) }),
    0b10 => ptc_invalidate({ ptc_sel_all() with sel_not_vpid0 = true }),
    _ => ptc_invalidate({ ptc_sel_all() with sel_vpid = Some(vpid), sel_globals = false }),
  };
  __tlb_flush();
  vmx_succeed()
}

// =========================================================================
// VMFUNC — Invoke VM Function (SDM Vol.3C §31.3; Vol.3C §26.5.6)
//
// Encoding: NP 0F 01 D4
// Only VM function 0 (EPTP switching) is supported. Valid only in VMX
// non-root with "enable VM functions"; no CPL or mode check.
// =========================================================================

val exec_vmfunc : unit -> unit
function exec_vmfunc() = {
  let enabled : bool = vmcs.primary_proc_controls[31] == 0b1
                     & vmcs.secondary_proc_controls[13] == 0b1;
  if ~(in_vmx_non_root) | ~(enabled) | unsigned(v(32, RAX)) > 63 then raise_UD();
  if v(32, RAX) != 0x00000000 | vmcs.vm_function_controls[0] == 0b0
     | unsigned(v(32, RCX)) >= 512 then vmx_exit_vmx_insn(VMEXIT_VMFUNC);
  // The EPTP list is host-physical: read it without EPT translation, as
  // ept_walk does for EPT paging structures.
  let eptp : qword = mem_read_event(64, acc_implicit,
                       vmcs.eptp_list_address + (zero_extend(v(32, RCX)) << 3));
  if ~(valid_eptp(eptp)) then vmx_exit_vmx_insn(VMEXIT_VMFUNC);
  vmcs.ept_pointer = eptp;
  __tlb_flush()
}
