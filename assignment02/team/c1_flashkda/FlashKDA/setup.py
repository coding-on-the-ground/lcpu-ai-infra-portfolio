import os
import subprocess
from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension, CUDA_HOME

this_dir = os.path.dirname(os.path.abspath(__file__))
subprocess.run(["git", "submodule", "update", "--init", "cutlass"])


def is_flag_set(flag: str) -> bool:
    return os.getenv(flag, "FALSE").lower() in ["true", "1", "y", "yes"]


def get_nvcc_thread_args():
    nvcc_threads = os.getenv("NVCC_THREADS") or "32"
    return ["--threads", nvcc_threads]


def get_k2_split_flag():
    split = int(os.getenv("K2_VALUE_SPLIT", "0"))
    if split not in (0, 1, 2, 4, 8):
        raise ValueError("K2_VALUE_SPLIT must be one of 0(auto), 1, 2, 4, 8")
    return f"-DK2_VALUE_SPLIT={split}"


def get_chunk_flag():
    chunk = int(os.getenv("KDA_CHUNK", "16"))
    if chunk not in (16, 32):
        raise ValueError("KDA_CHUNK must be one of 16, 32")
    return f"-DKDA_CHUNK={chunk}"


def get_tcgen05_flag():
    # tcgen05 Phase-6 state update (SM100/103 only).  Two builds (flag
    # on/off) give the same-batch HMMA-vs-tcgen05 A/B.
    return "-DK2_TCGEN05_PHASE6=1" if is_flag_set("FLASH_KDA_TCGEN05_PHASE6") else "-DK2_TCGEN05_PHASE6=0"


def get_tcgen05_direct_a_flag():
    # Store K_restored transposed in the K1 workspace and let the K2 TMA
    # producer place it directly in tcgen05's canonical A layout.
    return "-DK2_TCGEN05_DIRECT_A=1" if is_flag_set("FLASH_KDA_TCGEN05_DIRECT_A") else "-DK2_TCGEN05_DIRECT_A=0"


def get_k2_stage_flags():
    input_stages = int(os.getenv("K2_INPUT_STAGES", "3"))
    output_stages = int(os.getenv("K2_OUTPUT_STAGES", "2"))
    if input_stages not in (2, 3, 4):
        raise ValueError("K2_INPUT_STAGES must be one of 2, 3, 4")
    if output_stages not in (1, 2, 3):
        raise ValueError("K2_OUTPUT_STAGES must be one of 1, 2, 3")
    return [
        f"-DK2_INPUT_STAGES={input_stages}",
        f"-DK2_OUTPUT_STAGES={output_stages}",
    ]


SUPPORTED_CUDA_ARCHS = ["90a", "100a", "103a", "120a"]


def detect_cuda_arch():
    import torch

    if not torch.cuda.is_available():
        return None

    major, minor = torch.cuda.get_device_capability(torch.cuda.current_device())
    return f"{major}{minor}a"


def get_arch_flags():
    assert CUDA_HOME is not None, "PyTorch must be compiled with CUDA support"

    requested = os.getenv("FLASH_KDA_CUDA_ARCHS", "auto").lower()
    if requested == "auto":
        arch = detect_cuda_arch()
        if arch is None:
            raise RuntimeError(
                "FLASH_KDA_CUDA_ARCHS=auto requires a visible CUDA device. "
                "Set FLASH_KDA_CUDA_ARCHS=all to build all supported archs."
            )
        archs = [arch]
    elif requested == "all":
        archs = SUPPORTED_CUDA_ARCHS
    else:
        archs = [arch.strip() for arch in requested.split(",") if arch.strip()]

    flags = []
    for arch in archs:
        flags.extend(["-gencode", f"arch=compute_{arch},code=sm_{arch}"])
    return flags


ext_modules = [
    CUDAExtension(
        name='flash_kda_C',
        sources=[
            'csrc/flash_kda.cpp',
            'csrc/smxx/fwd_launch.cu',
        ],
        include_dirs=[
            os.path.join(this_dir, 'cutlass', 'include'),
            os.path.join(this_dir, 'cutlass', 'examples', 'common'),
            os.path.join(this_dir, 'cutlass', 'tools', 'util', 'include'),
            os.path.join(this_dir, 'csrc'),
        ],
        extra_compile_args={
            'cxx': ['-O3', '-Wno-psabi', get_chunk_flag()],
            'nvcc': [
                '-O3',
                '-U__CUDA_NO_HALF_OPERATORS__',
                '-U__CUDA_NO_HALF_CONVERSIONS__',
                '-U__CUDA_NO_HALF2_OPERATORS__',
                '-U__CUDA_NO_BFLOAT16_CONVERSIONS__',
                '--expt-relaxed-constexpr',
                '--expt-extended-lambda',
                '--use_fast_math',
                '--ptxas-options=-v,--register-usage-level=10,--warn-on-spills',
                '-lineinfo',
                get_k2_split_flag(),
                get_chunk_flag(),
                get_tcgen05_flag(),
                get_tcgen05_direct_a_flag(),
                *get_k2_stage_flags(),
                *get_nvcc_thread_args(),
                *get_arch_flags(),
            ],
        },
    )
]
cmdclass = {"build_ext": BuildExtension}

rev = os.getenv("FLASH_KDA_VERSION_SUFFIX", "")
if not rev:
    try:
        cmd = ["git", "rev-parse", "--short", "HEAD"]
        rev = "+" + subprocess.check_output(cmd, cwd=this_dir).decode("ascii").rstrip()
    except Exception:
        rev = ""

setup(
    name='flash_kda',
    version='0.0.1' + rev,
    description='FlashKDA: Flash Kimi Delta Attention',
    ext_modules=ext_modules,
    packages=['flash_kda'],
    cmdclass=cmdclass,
    zip_safe=False,
)
