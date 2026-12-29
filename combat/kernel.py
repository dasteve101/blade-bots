"""Builds tick.cpp, one tick of the physics as a single program, and runs it on tensors: on an AMD card, or on the processor to check it.

It does exactly what the loop over _substep() in sim.py does, which stays the reference (tests/check_kernel.py compares them).
The card's compiler comes with PyTorch.
"""
import ctypes as C
import hashlib
import os
import subprocess
from pathlib import Path

import torch

from . import sim as S

SOURCE = Path(__file__).with_name("tick.cpp")
INPUTS = ("x", "q", "v", "w", "arena", "qt", "att", "motor", "gon", "pairs", "pon", "best", "bestp", "bestc", "bests", "clash", "clashp", "kick",
          "side", "ca", "cb", "bend", "goal", "akp", "akd", "atau", "free")
# what comes out, each with the shape and type of an input
OUTPUTS = ("x", "q", "v", "w", "best", "bestp", "bestc", "bests", "clash", "clashp", "kick", "side", "foot", "bend")


def tables(sim):
    """The constants of sim.py and the tables of its Sim, as C."""
    out = []
    num = lambda v: f"{float(v)!r}f"

    def table(name, t, kind="float"):
        v = torch.as_tensor(t).flatten().tolist()
        out.append(f"TABLE {kind} {name}[{len(v)}] = {{{', '.join(num(e) if kind == 'float' else str(int(e)) for e in v)}}};")
    ints = dict(NB=S.NB, NC=S.NC, NG=sim.ng, NJ=S.NJ, SUBSTEPS=S.SUBSTEPS, GRIPS=S.GRIPS, PAIRS=len(sim.rob_a))
    out += [f"#define {k} {v}" for k, v in ints.items()]
    floats = {k: getattr(S, k) for k in ("H", "GRAV", "MU_GROUND", "MU_BODY", "RIM", "BLADE_GRIP", "OWN_OUT", "TURN_MOST", "DEAD", "DRAG", "JOULE", "SLASH_MOST",
                                         "HIT_SPEED", "STAB_SPEED", "STAB_TIP", "STAB_LINE")}
    for name, vals in (("LIFT", S.LIFT), ("EDGE", S.EDGE), ("WEIGHT", S.WEIGHT), ("BEHIND", S.BEHIND)):
        floats.update({f"{name}{k}": v for k, v in enumerate(vals)})
    out += [f"#define {k} {num(v)}" for k, v in floats.items()]
    order = [j for c in S.COLORS for j in c]
    drive = [d.flatten() for d in sim.drive]
    joint = lambda k: torch.stack([c[k][0, i] for c in sim.colors for i in range(c[k].shape[1] // 2)])[torch.argsort(torch.tensor(order))]
    for name, t in dict(MASS=S.MASS, INERTIA=S.INERTIA, CRAD=sim.crad, CDMG=sim.cdmg, ELBOW=sim.elbow[:2], TIP=sim.cb[0, :2], CDIR=sim.cdir[0], DISC=sim.disc,
                        STAB_GAIN=sim.stab_gain, STAB_MOST=sim.stab_most, GLOC=sim.gloc[0, :sim.ng], GRAD=sim.grad[0, :sim.ng], ANKLE=sim.ankle,
                        ANKLE_LO=S.ANKLE_LO, ANKLE_HI=S.ANKLE_HI, JKP=drive[0], JKD=drive[1], JTAU=drive[2], JLO=sim.jlo, JHI=sim.jhi, JLA=joint("la"), JLB=joint("lb")).items():
        table(name, t)
    for name, t in dict(CBODY=sim.cbody, ROB_A=sim.rob_a, ROB_B=sim.rob_b, KICKER=sim.kicker, KICKABLE=sim.kickable, METAL=sim.metal, SHIN=S.SHINS, GBODY=sim.gbody[:sim.ng],
                        STEEL=sim.steel[0, :sim.ng], JPAR=sim.jpar, JCH=sim.jch, ORDER=order).items():
        table(name, t, "int")
    return "\n".join(out) + "\n"


class Args(C.Structure):
    _fields_ = [(k, C.c_void_p) for k in INPUTS] + [("o" + k, C.c_void_p) for k in OUTPUTS]


class Kernel:
    def __init__(self, sim):
        self.gpu = torch.device(sim.device).type == "cuda"
        self.launch = (self._gpu if self.gpu else self._cpu)(tables(sim) + SOURCE.read_text())

    def _cpu(self, code):
        code = ("#include <cmath>\nusing namespace std;\n#define FN static inline\n#define TABLE static const\n" + code +
                '\nextern "C" void tick(const Args *A, int n) { for (int k = 0; k < n; k++) fight(*A, k); }\n')
        out = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "blade-bots"
        out.mkdir(parents=True, exist_ok=True)
        lib = out / f"tick-{hashlib.sha256(code.encode()).hexdigest()[:16]}.so"
        if not lib.exists():
            new = lib.with_suffix(f".{os.getpid()}")
            subprocess.run(["g++", "-O3", "-march=native", "-shared", "-fPIC", "-x", "c++", "-", "-o", str(new)], input=code.encode(), check=True)
            new.replace(lib)
        f = C.CDLL(str(lib)).tick
        return lambda a, n: f(C.byref(a), n)

    def _gpu(self, code):
        code = ("#define FN __device__ inline\n#define TABLE static __device__ const\n" + code +
                '\nextern "C" __global__ void tick(Args A, int n) { int k = blockIdx.x * blockDim.x + threadIdx.x; if (k < n) fight(A, k); }\n')
        libs = Path(torch.__file__).parent / "lib"
        rtc, hip = C.CDLL(str(libs / "libhiprtc.so")), C.CDLL(str(libs / "libamdhip64.so"))

        def ok(err, what):
            if err:
                raise RuntimeError(f"{what} failed with error {err}")
        prog, size = C.c_void_p(), C.c_size_t()
        ok(rtc.hiprtcCreateProgram(C.byref(prog), code.encode(), b"tick.cpp", 0, None, None), "creating the program")
        arch = torch.cuda.get_device_properties(0).gcnArchName
        options = (C.c_char_p * 2)(f"--gpu-architecture={arch}".encode(), b"-O3")
        if rtc.hiprtcCompileProgram(prog, 2, options):
            rtc.hiprtcGetProgramLogSize(prog, C.byref(size))
            log = C.create_string_buffer(size.value + 1)
            rtc.hiprtcGetProgramLog(prog, log)
            raise RuntimeError("tick.cpp does not compile:\n" + log.value.decode()[:4000])
        ok(rtc.hiprtcGetCodeSize(prog, C.byref(size)), "sizing the program")
        binary = C.create_string_buffer(size.value)
        ok(rtc.hiprtcGetCode(prog, binary), "reading the program")
        rtc.hiprtcDestroyProgram(C.byref(prog))
        module, f = C.c_void_p(), C.c_void_p()
        ok(hip.hipModuleLoadData(C.byref(module), binary), "loading the program")
        ok(hip.hipModuleGetFunction(C.byref(f), module, b"tick"), "finding the program")

        class Call(C.Structure):
            _fields_ = [("a", Args), ("n", C.c_int)]

        def launch(a, n, group=64):
            call = Call(a, n)
            size = C.c_size_t(C.sizeof(call))
            extra = (C.c_void_p * 5)(1, C.addressof(call), 2, C.addressof(size), 3)       # buffer pointer, buffer size, end
            stream = C.c_void_p(torch.cuda.current_stream().cuda_stream)                # in line with PyTorch's own work
            ok(hip.hipModuleLaunchKernel(f, -(-n // group), 1, 1, group, 1, 1, 0, stream, None, extra), "running the program")
        return launch

    def __call__(self, *given):
        """The tensors named in INPUTS -> those in OUTPUTS."""
        given = {k: t.contiguous() for k, t in zip(INPUTS, given, strict=True)}
        n = given["x"].shape[0]
        out = {k: torch.empty_like(given[k]) if k != "foot" else torch.empty(n, 2, 2, device=given["x"].device) for k in OUTPUTS}
        for k, t in given.items():
            assert t.dtype == {"gon": torch.bool, "pon": torch.bool, "pairs": torch.long, "bestc": torch.long}.get(k, torch.float32), k
        self.launch(Args(*[t.data_ptr() for t in given.values()], *[t.data_ptr() for t in out.values()]), n)
        return tuple(out.values())
