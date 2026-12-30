"""Optional CUDA build for Windows x64, with a forward-compatible PTX image."""
import subprocess
from pathlib import Path
from build_native import VCVARS
root = Path(__file__).resolve().parent
cmd = (f'call "{VCVARS}" >nul && nvcc -allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH -O3 --fmad=false '
       '-gencode arch=compute_75,code=sm_75 -gencode arch=compute_75,code=compute_75 '
       '--cudart static --shared gpu_groups.cu -o naksha_groups.dll')
if __name__ == '__main__':
    import tempfile
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        subprocess.run('cmd.exe /d /c '+cmd.replace('gpu_groups.cu',f'"{root / "gpu_groups.cu"}"').replace('naksha_groups.dll',f'"{root / "naksha_groups.dll"}"'),cwd=tmp,check=True)
