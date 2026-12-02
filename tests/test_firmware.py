"""Cross-checks between the C client (emulated Cortex-M33) and the Python simulator.
Skipped automatically if the Arm toolchain or unicorn/capstone/pyelftools are missing."""
import hashlib
import os
import shutil
import sys
import tempfile

import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "mcu"))

pytest.importorskip("unicorn")
pytest.importorskip("capstone")
pytest.importorskip("elftools")
if shutil.which("arm-none-eabi-gcc") is None:
    pytest.skip("arm-none-eabi-gcc not installed", allow_module_level=True)

import measure  # noqa: E402
from fedpriv import secagg, shamir  # noqa: E402


@pytest.fixture(scope="module")
def emu():
    td = tempfile.mkdtemp()
    measure._MONO_O = None
    elf = measure.build(16, True, True, 5, td)
    return measure.Emu(elf, count=False)


def _read(emu, name, n):
    return bytes(emu.uc.mem_read(emu.sym[name][0], n))


def test_prg_matches_python(emu):
    emu.call("bench_prg", 1)
    key = _read(emu, "k32", 32)
    c_stream = _read(emu, "blk", 64)
    py = secagg.prg(key, 32, 16).astype(np.uint16).tobytes()
    assert c_stream == py


def test_kdf_matches_python(emu):
    emu.call("bench_kdf")
    assert _read(emu, "o32", 32) == hashlib.blake2b(bytes(36), digest_size=32).digest()


def test_c_shamir_shares_reconstruct_in_python(emu):
    n = 7
    emu.call("bench_shamir", n)
    secret = _read(emu, "k32", 32)
    raw = _read(emu, "bench_shares", n * 32)
    shares = {x: raw[(x - 1) * 32: x * 32] for x in range(1, n + 1)}
    t = n // 2 + 1
    assert shamir.combine({x: shares[x] for x in (2, 4, 5, 7)[:t]}) == secret
    assert shamir.combine({x: shares[x] for x in (1, 3)}) != secret


def test_train_step_matches_numpy(emu):
    """One SGD step in C must produce the same last-layer update as fedpriv.model."""
    from fedpriv.model import grads
    rng = np.random.default_rng(3)
    for name in ("W1", "b1", "W2", "b2", "x_buf"):  # W1/b1 sit in flash; the emulator can write them
        emu.fill_floats(name, rng, 0.5)
    emu.uc.mem_write(emu.sym["upd"][0], bytes(emu.sym["upd"][1]))
    H = 16
    W1 = np.frombuffer(_read(emu, "W1", H * 561 * 4), np.float32).reshape(H, 561)
    b1 = np.frombuffer(_read(emu, "b1", H * 4), np.float32)
    W2 = np.frombuffer(_read(emu, "W2", 6 * H * 4), np.float32).reshape(6, H).copy()
    b2 = np.frombuffer(_read(emu, "b2", 24), np.float32).copy()
    x = np.frombuffer(_read(emu, "x_buf", 561 * 4), np.float32)[None, :]
    emu.call("bench_train_step", 4)
    upd = np.frombuffer(_read(emu, "upd", (6 * H + 6) * 4), np.float32)
    _, g = grads({"W1": W1, "b1": b1, "W2": W2, "b2": b2}, x, np.array([4]), ("W2", "b2"))
    want = -0.05 * np.concatenate([g["W2"].ravel(), g["b2"]])
    assert np.abs(want[:-6]).max() > 1e-3  # hidden layer is active, so the test is not trivial
    assert np.allclose(upd, want, rtol=1e-4, atol=1e-6)
