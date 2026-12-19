#!/usr/bin/env python3
"""CMake launcher: compare Clang's hot matrix code while retaining one GCC/OpenMP runtime."""
import os
from pathlib import Path
import shutil
import sys


def main():
    command = sys.argv[1:]
    if not command:
        raise SystemExit("pass the compiler command through CMAKE_CXX_COMPILER_LAUNCHER")
    if any(arg.endswith("/ggml-cpu/llamafile/sgemm.cpp") for arg in command):
        compiler = shutil.which("clang++")
        if not compiler:
            raise SystemExit("clang++ is required for the matrix compiler comparison")
        command[0] = compiler
        # This translation unit has no OpenMP regions; ggml's GCC thread pool
        # distributes its work. Keep the rest of ggml and ANE readback on GCC,
        # avoiding a second OpenMP runtime from a whole-project Clang build.
        command = [arg for arg in command if arg != "-fopenmp"]
        print("matrix compiler comparison: clang++ for sgemm.cpp", file=sys.stderr)
    os.execvp(command[0], command)


if __name__ == "__main__":
    main()
