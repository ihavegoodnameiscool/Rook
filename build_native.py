"""Build Rook's four native board encoders beside their Python wrappers."""
from pathlib import Path
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "native"
OUT = ROOT / "src"
COMPILER = os.environ.get("CXX") or shutil.which("clang++") or shutil.which("c++")
if not COMPILER:
    raise SystemExit("Install a C++17 compiler such as LLVM clang++ and try again.")

names = ("lattice", "relay", "crown", "aegis")
if sys.platform == "win32":
    suffix = ".dll"
    flags = ["-std=c++17", "-O3", "-shared"]
elif sys.platform == "darwin":
    suffix = ".so"
    flags = ["-std=c++17", "-O3", "-fPIC", "-dynamiclib"]
elif sys.platform.startswith("linux"):
    suffix = ".so"
    flags = ["-std=c++17", "-O3", "-fPIC", "-shared"]
else:
    raise SystemExit(f"Unsupported platform: {sys.platform}")

for name in names:
    source = SRC / f"{name}.cpp"
    library = name if name == "lattice" else f"{name}_native"
    target = OUT / f"{library}{suffix}"
    command = [COMPILER, *flags, str(source), "-o", str(target)]
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True)
print(f"Built {len(names)} native libraries in {OUT}")
