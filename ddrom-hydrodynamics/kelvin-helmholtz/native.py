"""Compile the numerical kernels in a temporary directory on macOS or Linux."""

import ctypes
from hashlib import file_digest
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def compile_kernel(filename, *, contraction):
    source = Path(__file__).with_name(filename)
    compiler = shlex.split(os.environ.get("CC", "cc"))
    if not compiler:
        raise ValueError("Set CC to a C99 compiler command")
    mode = "-dynamiclib" if sys.platform == "darwin" else "-shared"
    flags = ["-O3", f"-ffp-contract={contraction}", "-std=c99", "-fPIC", mode]
    with tempfile.TemporaryDirectory(prefix="kh_fem_") as directory:
        output = Path(directory) / "kernel.so"
        try:
            subprocess.run([*compiler, *flags, str(source), "-o", str(output)],
                           check=True, capture_output=True, text=True)
        except FileNotFoundError as error:
            raise RuntimeError(f"Install a C99 compiler or set CC. Could not run {compiler[0]!r}") from error
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f"Could not compile {filename}: {error.stderr.strip()}") from error
        library = ctypes.CDLL(str(output))
    version = subprocess.check_output([*compiler, "--version"], text=True).splitlines()[0]
    return library, {"compiler": version, "flags": flags, "kernel_sha256": sha256(source)}
