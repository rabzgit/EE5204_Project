"""Build the C client for the Cortex-M33 and measure it without the board.

For every (mode, quant, hidden, group) config:
  * RAM  : .data + .bss from the linked ELF (real static footprint) + stack high-water
           mark measured by emulating every entry point (stack pre-filled with a pattern).
  * Flash: .text + .rodata + .data init.
For per-operation compute cost (crypto, training step, DP noise, encoding):
  * instruction counts from emulation (Unicorn, Cortex-M33 + FPU), exact for this binary;
  * a cycle ESTIMATE from a simple Cortex-M33 timing model (below). The board's DWT cycle
    counter replaces it later.

Writes mcu/costs.json, which fedpriv/energy.py turns into energy per client per round.

  python mcu/measure.py              # full table (~5-10 min)
  python mcu/measure.py --quick      # one config, for testing
Needs: arm-none-eabi-gcc (+ newlib), pip install unicorn capstone pyelftools
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FW = os.path.join(HERE, "firmware")
RAM_BASE, RAM_MAP = 0x20000000, 32 << 20
FLASH_BASE, FLASH_MAP = 0x08000000, 2 << 20
RET = 0x0FFFF000          # return trap address (mapped, never executed)
STACK_FILL = 0xA5
BOARD_RAM = 256 * 1024
BOARD_FLASH = 1536 * 1024

CFLAGS = ["-mcpu=cortex-m33", "-mthumb", "-mfloat-abi=hard", "-mfpu=fpv5-sp-d16", "-O2",
          "-ffunction-sections", "-fdata-sections", "-fno-math-errno", "-Wall", "-Wextra", "-Werror"]
LDFLAGS = ["-T", os.path.join(FW, "link.ld"), "-nostartfiles", "--specs=nano.specs", "--specs=nosys.specs",
           "-Wl,--gc-sections", "-lm"]


def _need(tool):
    if shutil.which(tool) is None:
        sys.exit(f"{tool} not found. Install the Arm GNU toolchain (e.g. apt install gcc-arm-none-eabi "
                 f"libnewlib-arm-none-eabi) and re-run.")


# ------------------------------------------------------------------ build
_MONO_O = None


def build(hidden: int, last_layer: bool, int8: bool, group: int, outdir: str) -> str:
    global _MONO_O
    if _MONO_O is None:  # Monocypher does not depend on the config; compile once
        _MONO_O = os.path.join(outdir, "monocypher.o")
        subprocess.run(["arm-none-eabi-gcc", *CFLAGS, "-Wno-error", "-c", os.path.join(FW, "monocypher", "monocypher.c"),
                        "-o", _MONO_O], check=True)
    defs = [f"-DHIDDEN={hidden}", f"-DLAST_LAYER={int(last_layer)}", f"-DQUANT_INT8={int(int8)}", f"-DGROUP={group}"]
    elf = os.path.join(outdir, f"fl_{'ll' if last_layer else 'full'}_{'i8' if int8 else 'f32'}_h{hidden}_g{group}.elf")
    srcs = [os.path.join(FW, f) for f in ("fl_client.c", "shamir.c", "bench.c", "weights.c")]
    subprocess.run(["arm-none-eabi-gcc", *CFLAGS, *defs, "-I", FW, *srcs, _MONO_O, *LDFLAGS, "-o", elf], check=True)
    return elf


def sizes(elf: str) -> dict:
    from elftools.elf.elffile import ELFFile
    out = {"text": 0, "data": 0, "bss": 0}
    with open(elf, "rb") as f:
        for s in ELFFile(f).iter_sections():
            if s.name in (".text", ".ARM.exidx"):
                out["text"] += s["sh_size"]
            elif s.name == ".data":
                out["data"] += s["sh_size"]
            elif s.name == ".bss":
                out["bss"] += s["sh_size"]
    return out


# ------------------------------------------------------------------ emulation
class Emu:
    """Cortex-M33 (+FPU) emulator for calling single functions of the ELF."""

    def __init__(self, elf: str, count: bool):
        from capstone import CS_ARCH_ARM, CS_MODE_MCLASS, CS_MODE_THUMB, CS_MODE_V8, Cs
        from elftools.elf.elffile import ELFFile
        from unicorn import UC_ARCH_ARM, UC_HOOK_BLOCK, UC_MODE_MCLASS, UC_MODE_THUMB, Uc
        from unicorn.arm_const import UC_CPU_ARM_CORTEX_M33

        self.uc = Uc(UC_ARCH_ARM, UC_MODE_THUMB | UC_MODE_MCLASS)
        self.uc.ctl_set_cpu_model(UC_CPU_ARM_CORTEX_M33)
        self.uc.mem_map(FLASH_BASE, FLASH_MAP)
        self.uc.mem_map(RAM_BASE, RAM_MAP)
        self.uc.mem_map(RET & ~0xFFF, 0x1000)
        self.sym = {}
        with open(elf, "rb") as f:
            e = ELFFile(f)
            for seg in e.iter_segments():
                if seg["p_type"] == "PT_LOAD" and seg["p_filesz"]:
                    self.uc.mem_write(seg["p_vaddr"], seg.data())
            for s in e.get_section_by_name(".symtab").iter_symbols():
                if s.name:
                    self.sym[s.name] = (s["st_value"], s["st_size"])
            self.static_end = self.sym["_end_static"][0]
        self.stack_top = RAM_BASE + RAM_MAP - 64
        self.stack_lo = self.stack_top - (1 << 20)
        self.cs = Cs(CS_ARCH_ARM, CS_MODE_THUMB | CS_MODE_MCLASS | CS_MODE_V8)
        self.cs.detail = False
        self.block_cache = {}
        self.n_instr = 0
        self.n_cycles = 0
        if count:
            self.uc.hook_add(UC_HOOK_BLOCK, self._on_block)

    # ---- approximate Cortex-M33 timing model (documented in mcu/README.md)
    @staticmethod
    def _cyc(mn: str, ops: str) -> int:
        mn = mn.split(".")[0]
        if mn in ("vdiv", "vsqrt"):
            return 14
        if mn in ("vmla", "vmls", "vfma", "vfms", "vnmla", "vnmls", "vfnma", "vfnms"):
            return 3
        if mn in ("sdiv", "udiv"):
            return 6
        if mn in ("ldm", "ldmia", "ldmdb", "pop", "vpop", "vldm", "vldmia"):
            return 1 + ops.count(",") + 1
        if mn in ("stm", "stmia", "stmdb", "push", "vpush", "vstm", "vstmia", "vstmdb"):
            return 1 + ops.count(",")
        if mn.startswith("ldr") or mn.startswith("vldr"):
            return 2
        return 1

    def _on_block(self, uc, addr, size, _):
        c = self.block_cache.get(addr)
        if c is None:
            code = bytes(uc.mem_read(addr, size))
            ins = list(self.cs.disasm_lite(code, addr))
            c = (len(ins), sum(self._cyc(m, o) for _, _, m, o in ins) + 1)  # +1: branch/pipeline refill
            self.block_cache[addr] = c
        self.n_instr += c[0]
        self.n_cycles += c[1]

    def fill_floats(self, name: str, rng, scale=0.05):
        addr, size = self.sym[name]
        self.uc.mem_write(addr, (rng.normal(0, scale, size // 4)).astype(np.float32).tobytes())

    def call(self, name: str, *args) -> dict:
        from unicorn.arm_const import (UC_ARM_REG_LR, UC_ARM_REG_R0, UC_ARM_REG_R1, UC_ARM_REG_R2,
                                       UC_ARM_REG_R3, UC_ARM_REG_SP)
        self.uc.mem_write(self.stack_lo, bytes([STACK_FILL]) * (self.stack_top - self.stack_lo))
        for r, a in zip((UC_ARM_REG_R0, UC_ARM_REG_R1, UC_ARM_REG_R2, UC_ARM_REG_R3), args):
            self.uc.reg_write(r, a)
        self.uc.reg_write(UC_ARM_REG_SP, self.stack_top)
        self.uc.reg_write(UC_ARM_REG_LR, RET | 1)
        i0, c0 = self.n_instr, self.n_cycles
        t0 = time.time()
        self.uc.emu_start(self.sym[name][0] | 1, RET)
        mem = bytes(self.uc.mem_read(self.stack_lo, self.stack_top - self.stack_lo))
        used = len(mem) - next((i for i, b in enumerate(mem) if b != STACK_FILL), len(mem))
        return {"instr": self.n_instr - i0, "cycles": self.n_cycles - c0, "stack": used,
                "host_s": round(time.time() - t0, 2)}


def _init_model(emu: Emu, rng):
    for name in ("W1", "b1", "W2", "b2", "x_buf"):
        if name in emu.sym:
            emu.fill_floats(name, rng, 0.5 if name == "x_buf" else 0.05)


def unit_costs(elf: str) -> dict:
    """Per-operation costs that do not depend on the model config."""
    emu = Emu(elf, count=True)
    r = {}
    for op, fn in [("x25519_keygen", "bench_x25519_pub"), ("x25519_dh", "bench_x25519_dh"),
                   ("kdf", "bench_kdf"), ("aead_enc", "bench_aead_enc")]:
        r[op] = emu.call(fn)
    rt = emu.call("bench_aead_roundtrip")
    r["aead_dec"] = {k: rt[k] - r["aead_enc"][k] if k in ("instr", "cycles") else rt[k] for k in rt}
    a, b = emu.call("bench_prg", 4), emu.call("bench_prg", 68)
    r["prg_per_byte"] = {k: (b[k] - a[k]) / (64 * 64) for k in ("instr", "cycles")} | {"stack": b["stack"]}
    sh = {n: emu.call("bench_shamir", n) for n in (3, 5, 10, 15)}
    # cost ~ a + b * n * (t-1), t = n//2+1: least-squares fit
    X = np.array([[1, n * (n // 2)] for n in sh])
    for k in ("instr", "cycles"):
        y = np.array([sh[n][k] for n in sh], float)
        coef = np.linalg.lstsq(X, y, rcond=None)[0]
        r.setdefault("shamir_split_32B", {})[k] = {"a": float(coef[0]), "b_per_n_tminus1": float(coef[1])}
    r["shamir_split_32B"]["stack"] = max(v["stack"] for v in sh.values())
    r["shamir_split_32B"]["measured"] = {str(n): sh[n]["cycles"] for n in sh}
    return r


def config_costs(elf: str, group: int, rng, count_secagg: bool) -> dict:
    emu = Emu(elf, count=True)
    _init_model(emu, rng)
    steps = [emu.call("bench_train_step", lab) for lab in (0, 2, 5)]  # avg over labels / changing weights
    r = {"train_step": {k: (int(np.mean([s[k] for s in steps])) if k != "stack" else max(s[k] for s in steps))
                        for k in steps[0]},
         "dp_clip_noise": emu.call("bench_dp"),
         "encode": emu.call("bench_encode")}
    stacks = [v["stack"] for v in r.values()]
    if group > 1:
        emu_sa = emu if count_secagg else Emu(elf, count=False)
        r["sa_round0"] = emu_sa.call("bench_sa_round0")
        r["sa_round1"] = emu_sa.call("bench_sa_round1", 1)
        r["sa_round2"] = emu_sa.call("bench_sa_round2", 1)
        stacks += [r[k]["stack"] for k in ("sa_round0", "sa_round1", "sa_round2")]
    r["stack_hwm"] = max(stacks)
    return r


def main():
    _need("arm-none-eabi-gcc")
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, nargs="+", default=[16, 32, 64, 128])
    ap.add_argument("--group", type=int, nargs="+", default=[1, 5, 10, 20])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "costs.json"))
    a = ap.parse_args()
    if a.quick:
        a.hidden, a.group = [16], [1, 5]
    rng = np.random.default_rng(0)
    gcc = subprocess.run(["arm-none-eabi-gcc", "--version"], capture_output=True, text=True).stdout.splitlines()[0]
    out = {"meta": {"target": "EFR32MG24B310F1536IM48 (xG24-DK2601B), Cortex-M33 + FPv5-SP",
                    "board_ram_bytes": BOARD_RAM, "board_flash_bytes": BOARD_FLASH,
                    "compiler": gcc, "cflags": " ".join(CFLAGS), "crypto": "Monocypher 4.0.2 (software)",
                    "cycles_note": "estimate from instruction mix (see mcu/README.md); instructions are exact "
                                   "for this binary; replace with DWT->CYCCNT on the board",
                    "ram_note": "FL client only (.data+.bss+stack HWM). The radio stack (BLE/Thread/Zigbee) "
                                "and RTOS need extra RAM not counted here.",
                    "generated": time.strftime("%Y-%m-%d %H:%M")},
           "unit": {}, "configs": {}}
    with tempfile.TemporaryDirectory() as td:
        t0 = time.time()
        ref = build(16, True, True, 5, td)
        out["unit"] = unit_costs(ref)
        print("unit costs (cycles):", {k: v["cycles"] if isinstance(v.get("cycles"), (int, float)) else v["cycles"]
                                       for k, v in out["unit"].items()})
        for h, ll, i8, g in itertools.product(a.hidden, (False, True), (False, True), a.group):
            elf = build(h, ll, i8, g, td)
            sz = sizes(elf)
            # count instructions for SecAgg rounds only on a small cross-check config (slow in Python)
            cc = config_costs(elf, g, rng, count_secagg=(h == 16 and g == 5))
            ram = sz["data"] + sz["bss"] + cc["stack_hwm"]
            flash = sz["text"] + sz["data"]
            key = f"{'last_layer' if ll else 'full'}|{'int8' if i8 else 'fp32'}|{h}|{g}"
            out["configs"][key] = {"ram_static": sz["data"] + sz["bss"], "stack_hwm": cc["stack_hwm"],
                                   "ram_total": ram, "flash": flash,
                                   "fits_ram": ram <= BOARD_RAM, "fits_flash": flash <= BOARD_FLASH,
                                   "ops": {k: v for k, v in cc.items() if k != "stack_hwm"}}
            print(f"{key:28s} RAM {ram / 1024:7.1f} KB ({'fits' if ram <= BOARD_RAM else 'DOES NOT FIT'})  "
                  f"flash {flash / 1024:6.1f} KB  train_step {cc['train_step']['cycles']:>9,} cyc  "
                  f"[{time.time() - t0:.0f}s]")
    # Mask-add cost per element = measured round 2 minus its DH/KDF/PRG part (counted configs only)
    u = out["unit"]
    for q, bits in (("int8", 16), ("fp32", 32)):
        key = f"full|{q}|16|5"
        if key in out["configs"] and out["configs"][key]["ops"]["sa_round2"]["cycles"] > 0:
            g, P = 5, 16 * 561 + 16 + 6 * 16 + 6
            meas = out["configs"][key]["ops"]["sa_round2"]
            for k in ("instr", "cycles"):
                base = (g - 1) * (u["x25519_dh"][k] + u["kdf"][k]) + g * P * bits / 8 * u["prg_per_byte"][k]
                u.setdefault(f"mask_add_u{bits}_per_elem", {})[k] = (meas[k] - base) / (g * P)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print("->", a.out)


if __name__ == "__main__":
    main()
