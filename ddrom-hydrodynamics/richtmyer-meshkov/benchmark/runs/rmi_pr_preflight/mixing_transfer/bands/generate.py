"""Build the 12-band decoder from the immutable projected fan solver."""

from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from fit_bands import HERE, RUNS


CORE = RUNS/"rmi_pr_preflight/rmi_next/core"
OUTPUT = RUNS/"rmi_pr_preflight/rmi_next/decoder/decoder.h"
TRAINED = HERE/"trained.json"


def replace(text, a, b):
    if text.count(a) != 1:
        raise ValueError(f"Missing or repeated parent source marker: {a}")
    return text.replace(a,b)


def check_training():
    record = json.loads(TRAINED.read_text())
    with (HERE/"fit_bands.py").open("rb") as stream:
        assert file_digest(stream,"sha256").hexdigest() == record["source_sha256"]
    return np.asarray(record["phase_profiles"]["12"])


def main():
    table = check_training().astype("f")
    theta = np.pi*(np.arange(48)+.5)/48
    initial = np.cos(theta).reshape(12,4).mean(axis=1).astype("f")
    literal = lambda x: float(x).hex()+"f"
    rows = ",\n".join("    {"+", ".join(map(literal, row))+"}" for row in table)
    (HERE/"phase_data.h").write_text("static const float initial_phase[12] = {"+
                                    ", ".join(map(literal, initial))+"};\n"+
                                    "static const float phase_table[27][12] = {\n"+rows+"\n};\n")
    source = (CORE/"p3.c").read_text()
    source = replace(source, '#include "initial.h"',
                     '#include "../../rmi_next/core/initial.h"')
    source = replace(source, '#include "p3.h"', '#include "band_fan.h"')
    (HERE/"band_solver.c").write_text(source)
    header = (CORE/"p3.h").read_text()
    header = replace(header, "    int a,b,c,d,delta,w,shock;",
                     "    int a,b,c,d,delta,w,shock;\n    float initial_amplitude;")
    header = replace(header, "    float amp=z->amplitude;",
                     "    float amp=z->amplitude;\n    out->initial_amplitude=amp;")
    start = header.index("static inline void restore_fan")
    end = header.index("static inline double fan_speed")
    header = header[:start]+'#include "phase_data.h"\n#include "layout.h"\n'+header[end:]
    header = header[:header.index("void materialize(")]
    (HERE/"band_fan.h").write_text(header)
    decoder = OUTPUT.read_text()
    start = decoder.index("#if defined(__aarch64__)\nstatic inline")
    end = decoder.index("static inline void four_rows")
    (HERE/"quartets.h").write_text(decoder[start:end])


if __name__ == "__main__":
    main()
