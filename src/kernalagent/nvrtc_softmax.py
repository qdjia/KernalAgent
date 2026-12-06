"""Fused row Softmax compiled by the NVRTC bundled with Windows PyTorch."""

import ctypes as c
import hashlib
import os
import sys
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from time import perf_counter

SOURCE = r"""
template<bool Maximum>
__device__ float warp_reduce(float value) {
    for (int offset = 16; offset > 0; offset /= 2) {
        float other = __shfl_down_sync(0xffffffffu, value, offset);
        value = Maximum ? fmaxf(value, other) : value + other;
    }
    return value;
}

template<bool Maximum>
__device__ float block_reduce(float value, float* partials) {
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    value = warp_reduce<Maximum>(value);
    if (lane == 0) partials[warp] = value;
    __syncthreads();
    if (warp == 0) {
        const float identity = Maximum ? -__int_as_float(0x7f800000) : 0.0f;
        value = lane < THREADS / 32 ? partials[lane] : identity;
        value = warp_reduce<Maximum>(value);
        if (lane == 0) partials[0] = value;
    }
    __syncthreads();
    return partials[0];
}

extern "C" __global__ void fused_row_softmax(const float* input, float* output) {
    constexpr int pack = WIDTH % 4 == 0 ? 4 : 1;
    constexpr int slots = (WIDTH / pack + THREADS - 1) / THREADS;
    const auto row = static_cast<unsigned long long>(blockIdx.x) * WIDTH;
    input += row;
    output += row;
    __shared__ float maxima[THREADS / 32];
    __shared__ float sums[THREADS / 32];
    const float neg_inf = -__int_as_float(0x7f800000);
    float values[slots][pack];
    float maximum = neg_inf;
    #pragma unroll
    for (int slot = 0; slot < slots; ++slot) {
        const int column = threadIdx.x + slot * THREADS;
        if constexpr (pack == 4) {
            const float4 data = column < WIDTH / 4
                ? reinterpret_cast<const float4*>(input)[column]
                : make_float4(neg_inf, neg_inf, neg_inf, neg_inf);
            values[slot][0] = data.x;
            values[slot][1] = data.y;
            values[slot][2] = data.z;
            values[slot][3] = data.w;
        } else {
            values[slot][0] = column < WIDTH ? input[column] : neg_inf;
        }
        #pragma unroll
        for (int i = 0; i < pack; ++i) maximum = fmaxf(maximum, values[slot][i]);
    }
    maximum = block_reduce<true>(maximum, maxima);
    float sum = 0.0f;
    #pragma unroll
    for (int slot = 0; slot < slots; ++slot) {
        #pragma unroll
        for (int i = 0; i < pack; ++i) {
            const float value = __expf(values[slot][i] - maximum);
            values[slot][i] = value;
            sum += value;
        }
    }
    const float inverse = 1.0f / block_reduce<false>(sum, sums);
    #pragma unroll
    for (int slot = 0; slot < slots; ++slot) {
        const int column = threadIdx.x + slot * THREADS;
        if (column >= WIDTH / pack) continue;
        if constexpr (pack == 4) {
            reinterpret_cast<float4*>(output)[column] = make_float4(
                values[slot][0] * inverse, values[slot][1] * inverse,
                values[slot][2] * inverse, values[slot][3] * inverse);
        } else {
            output[column] = values[slot][0] * inverse;
        }
    }
}
""".encode("ascii")

PTR = c.c_void_p
PPTR = c.POINTER(PTR)
INT = c.c_int
UINT = c.c_uint
STR = c.c_char_p
PSTR = c.POINTER(STR)
SIZE = c.c_size_t


def bind(library, name, *types, result=INT):
    function = getattr(library, name)
    function.argtypes = types
    function.restype = result
    return function


def check(status: int, action: str, detail: str = "") -> None:
    if status:
        raise RuntimeError(f"{action} failed with CUDA/NVRTC status {status}{detail}")


@cache
def compile_kernel(torch_lib: Path, arch: str, width: int, threads: int) -> tuple[bytes, str, list[str]]:
    with os.add_dll_directory(str(torch_lib)):
        nvrtc = c.CDLL(str(torch_lib / "nvrtc64_120_0.dll"))
        create = bind(nvrtc, "nvrtcCreateProgram", PPTR, STR, STR, INT, PSTR, PSTR)
        compile_program = bind(nvrtc, "nvrtcCompileProgram", PTR, INT, PSTR)
        destroy = bind(nvrtc, "nvrtcDestroyProgram", PPTR)
        version = bind(nvrtc, "nvrtcVersion", c.POINTER(INT), c.POINTER(INT))
        major, minor = INT(), INT()
        check(version(c.byref(major), c.byref(minor)), "nvrtcVersion")
        program = PTR()
        check(create(c.byref(program), SOURCE, b"fused_row_softmax.cu", 0, None, None), "nvrtcCreateProgram")
        options = [f"--gpu-architecture={arch}", "--std=c++17", f"-DWIDTH={width}", f"-DTHREADS={threads}"]
        arguments = (STR * len(options))(*(option.encode("ascii") for option in options))
        try:
            status = compile_program(program, len(arguments), arguments)
            size = SIZE()
            if status:
                log_size = bind(nvrtc, "nvrtcGetProgramLogSize", PTR, c.POINTER(SIZE))
                read_log = bind(nvrtc, "nvrtcGetProgramLog", PTR, PTR)
                check(log_size(program, c.byref(size)), "nvrtcGetProgramLogSize")
                log = c.create_string_buffer(size.value)
                check(read_log(program, log), "nvrtcGetProgramLog")
                check(status, "nvrtcCompileProgram", f"\n{log.value.decode(errors='replace')}")
            cubin_size = bind(nvrtc, "nvrtcGetCUBINSize", PTR, c.POINTER(SIZE))
            read_cubin = bind(nvrtc, "nvrtcGetCUBIN", PTR, PTR)
            check(cubin_size(program, c.byref(size)), "nvrtcGetCUBINSize")
            cubin = c.create_string_buffer(size.value)
            check(read_cubin(program, cubin), "nvrtcGetCUBIN")
            return cubin.raw, f"{major.value}.{minor.value}", options
        finally:
            destroy(c.byref(program))


@contextmanager
def prepare(torch, inputs):
    if sys.platform != "win32":
        raise RuntimeError("nvrtc_fused requires Windows and CUDA-enabled PyTorch")
    (tensor,) = inputs
    width = tensor.shape[-1]
    rows = tensor.numel() // width
    if tensor.dtype != torch.float32 or not tensor.is_contiguous() or width > 8192 or rows >= 2**31:
        raise ValueError("nvrtc_fused requires contiguous float32 Softmax with width <= 8192 and rows < 2**31")

    major, minor = torch.cuda.get_device_capability(tensor.device)
    arch = f"sm_{major}{minor}"
    threads = 128 if width % 4 == 0 else 256
    started = perf_counter()
    before = compile_kernel.cache_info().hits
    cubin, version, options = compile_kernel(Path(torch.__file__).parent / "lib", arch, width, threads)
    cached = compile_kernel.cache_info().hits > before
    compiled = perf_counter()
    driver = c.WinDLL("nvcuda.dll")
    load = bind(driver, "cuModuleLoadData", PPTR, PTR)
    get_kernel = bind(driver, "cuModuleGetFunction", PPTR, PTR, STR)
    unload = bind(driver, "cuModuleUnload", PTR)
    launch = bind(driver, "cuLaunchKernel", PTR, UINT, UINT, UINT, UINT, UINT, UINT, UINT, PTR, PPTR, PPTR)
    module, kernel = PTR(), PTR()
    check(load(c.byref(module), c.create_string_buffer(cubin)), "cuModuleLoadData")
    try:
        check(get_kernel(c.byref(kernel), module, b"fused_row_softmax"), "cuModuleGetFunction")
        stream = torch.cuda.current_stream(tensor.device).cuda_stream
        input_pointer, output_pointer = PTR(tensor.data_ptr()), PTR()
        arguments = (PTR * 2)(c.addressof(input_pointer), c.addressof(output_pointer))

        def operation(input_tensor):
            output = torch.empty_like(input_tensor)
            output_pointer.value = output.data_ptr()
            check(launch(kernel, rows, 1, 1, threads, 1, 1, 0, stream, arguments, None), "cuLaunchKernel")
            return output

        yield operation, {
            "nvrtc_version": version,
            "architecture": arch,
            "source_sha256": hashlib.sha256(SOURCE).hexdigest(),
            "compile_options": options,
            "compile_cache_hit": cached,
            "compile_ms": 0.0 if cached else (compiled - started) * 1000,
            "module_init_ms": (perf_counter() - compiled) * 1000,
        }
    finally:
        try:
            torch.cuda.current_stream(tensor.device).synchronize()
        finally:
            unload(module)
