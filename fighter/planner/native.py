"""Build the native C++ CUDA kernels with NVRTC, launch on Torch's stream."""

import ctypes
from pathlib import Path

import torch
from cuda.bindings import driver as cu
from cuda.bindings import nvrtc


def checked(result):
    code, *rest = result
    if int(code):
        raise RuntimeError(f"CUDA error {code!r}")
    return rest[0] if rest else None


class Kernels:
    def __init__(self):
        torch.empty(1, device="cuda")
        folder = Path(__file__).parent
        code = (folder / "arena.cu").read_bytes()
        prog = checked(nvrtc.nvrtcCreateProgram(code, b"g1.cu", 0, [], []))
        try:
            major, minor = torch.cuda.get_device_capability()
            opts = [b"--std=c++17", f"--gpu-architecture=sm_{major}{minor}".encode()]
            result = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
            if int(result[0]):
                log = bytes(checked(nvrtc.nvrtcGetProgramLogSize(prog)))
                checked(nvrtc.nvrtcGetProgramLog(prog, log))
                raise RuntimeError(log.decode())
            binary = bytes(checked(nvrtc.nvrtcGetCUBINSize(prog)))
            checked(nvrtc.nvrtcGetCUBIN(prog, binary))
        finally:
            checked(nvrtc.nvrtcDestroyProgram(prog))
        self.module = checked(cu.cuModuleLoadData(binary))
        self.functions = {}

    def launch(self, name, size, *args):
        if name not in self.functions:
            self.functions[name] = checked(
                cu.cuModuleGetFunction(self.module, name.encode())
            )
        params = []
        for arg in args:
            if isinstance(arg, torch.Tensor):
                if not arg.is_cuda or not arg.is_contiguous():
                    raise ValueError(f"{name} requires contiguous CUDA tensors")
                arg = ctypes.c_void_p(arg.data_ptr())
            elif isinstance(arg, int):
                arg = ctypes.c_int(arg)
            elif isinstance(arg, float):
                arg = ctypes.c_float(arg)
            else:
                raise TypeError(type(arg))
            params.append(arg)
        pointers = (ctypes.c_void_p * len(args))(*(ctypes.addressof(p) for p in params))
        stream = cu.CUstream(torch.cuda.current_stream().cuda_stream)
        checked(
            cu.cuLaunchKernel(
                self.functions[name],
                (size + 127) // 128,
                1,
                1,
                128,
                1,
                1,
                0,
                stream,
                ctypes.addressof(pointers),
                0,
            )
        )
