"""Build the serial Athena++ OT executable and the local flux bridge."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent
BUILD = HERE / ".build"
REV = "5756e631ad52016aa6b8a27995c7cd955963a145"
DIGEST = "2981823ce93e24a168ce99284244834fcf69ef8b4f4bfed1b6cbce11d39c4f33"
VORTEX_REV = "823614c90b594472747a0ac2a699e4a454f300d2"
VORTEX_DIGEST = "226e81620cbcabbbeff81b2989312c13163db64667aca1a1b3778aab9921ebfe"


def prepare_hlld(source, output):
    """Instantiate the pinned scalar HLLD algebra on dual numbers.

    Keep the upstream wave selection (including degenerate states) in one
    place. Strip the surrounding AthenaArray loads and stores. Fail the build
    if the pinned kernel's boundaries move.
    """
    src = source / "src"
    hlld = (src / "hydro/rsolvers/mhd/hlld.cpp").read_text()
    speed = (src / "eos/adiabatic_mhd.cpp").read_text()
    hydro = (src / "hydro/hydro.cpp").read_text()

    def section(text, start, end):
        pos = text.index(start)
        return text[pos:text.index(end, pos)]

    preamble = section(hlld, "//===", "//!")
    functions = (section(speed, "\nReal EquationOfState::FastMagnetosonicSpeed(", "\n}")
                 + "\n}\n" + section(hydro, "\nReal Hydro::GetWeightForCT(", "\n}") + "\n}\n")
    functions = functions.replace("EquationOfState::", "").replace("Hydro::", "")
    (output / "wave_speeds.inc").write_text(preamble + functions.replace("std::sqrt", "sqrt"))
    solve = (section(hlld, "struct Cons1D", "//-----")
             + section(hlld, "    Cons1D ul,ur;", "    //--- Step 1.")
             + section(hlld, "    // Compute L/R states", "    flx(IDN,k,j,i)"))
    # Unqualified math calls find the dual overloads by argument-dependent lookup.
    solve = solve.replace("pmy_block->peos->", "").replace("peos->", "")
    (output / "hlld.inc").write_text(preamble + solve.replace("std::sqrt", "sqrt")
                                   .replace("std::abs", "abs"))


def build(archive, jobs, vortex=False):
    rev, digest = (VORTEX_REV, VORTEX_DIGEST) if vortex else (REV, DIGEST)
    url = f"https://codeload.github.com/PrincetonUniversity/athena/tar.gz/{rev}"
    output = BUILD / "vortex" if vortex else BUILD
    output.mkdir(exist_ok=True, parents=True)
    source = output / f"athena-{rev}"
    mac = sys.platform == "darwin"
    compiler = "clang++" if mac else "g++"
    if not (source / "Makefile").exists():
        with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
            if archive is None:
                archive = Path(tmp) / "athena.tar.gz"
                subprocess.run(["curl", "-L", "--fail", "-o", archive, url], check=True)
            if hashlib.sha256(archive.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Unexpected Athena++ archive. Use {url}")
            with tarfile.open(archive) as tar:
                tar.extractall(output, filter="data")
        choice = "clang++-apple" if mac else compiler
        subprocess.run([sys.executable, "configure.py", "--prob=orszag_tang", "-b",
                        "--flux=hlld", f"--cxx={choice}", "--cflag=-fPIC"],
                       cwd=source, check=True)
    subprocess.run(["make", "-s", "-j", str(jobs)], cwd=source, check=True)
    prepare_hlld(source, output)
    # Link the same objects as the native executable, replacing only its entry point.
    objects = sorted(p for p in (source / "obj").glob("*.o") if p.name != "main.o")
    subprocess.run([compiler, "-std=c++11", "-O3", "-fPIC", "-dynamiclib" if mac else "-shared",
                    "-I", source / "src", "-I", output, f"-DOT_VORTEX={int(vortex)}",
                    HERE / "bridge.cpp", *objects, "-o", output / "libot.so"], check=True)
    link = output / "athena"
    link.unlink(missing_ok=True)
    link.symlink_to(Path(source.name) / "bin" / "athena")
    print(f"Built the OT operator and native reference in {output}")


def online():
    """Stand-alone executable using the same MHD solver objects as the bridge."""
    output = BUILD / "vortex"
    source = output / f"athena-{VORTEX_REV}"
    objects = sorted(p for p in (source / "obj").glob("*.o") if p.name != "main.o")
    if not objects:
        raise RuntimeError("Build the bridge with --vortex first")
    mac = sys.platform == "darwin"
    blas = ["-framework", "Accelerate", "-Wno-deprecated-declarations"] if mac else ["-lopenblas"]
    subprocess.run(["clang++" if mac else "g++", "-std=c++17", "-O3",
                    "-I", source/"src", "-I", output, "-DOT_VORTEX=1",
                    HERE/"online.cpp", *objects, *blas, "-o", output/"ot_online"], check=True)
    print(f"Built {output/'ot_online'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="local copy of the pinned .tar.gz")
    parser.add_argument("-j", "--jobs", type=int, default=4)
    parser.add_argument("--vortex", action="store_true", help="use the ideal-ot-athena solver revision")
    parser.add_argument("--online", action="store_true", help="link the C++ MHD forecast driver")
    args = parser.parse_args()
    if args.vortex or not args.online:
        build(args.archive, args.jobs, args.vortex)
    if args.online:
        online()
