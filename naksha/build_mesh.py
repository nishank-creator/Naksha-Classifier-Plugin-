"""Build the CPU-only progressive mesh with strict FP and OpenMP."""
import subprocess
import tempfile
from pathlib import Path
from build_native import VCVARS
root = Path(__file__).resolve().parent
if __name__ == '__main__':
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        cmd = Path(tmp) / 'compile.cmd'
        cmd.write_text(f'@call "{VCVARS}" >nul\n@cl /nologo /O2 /fp:strict /openmp /EHsc /std:c++17 /LD "{root / "ground_mesh.cpp"}" /Fe:ground_mesh.dll\n')
        subprocess.run(['cmd','/d','/c',str(cmd)], cwd=tmp,check=True)
        (root/'ground_mesh.dll').write_bytes((Path(tmp)/'ground_mesh.dll').read_bytes())
