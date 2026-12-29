"""CIF reading with a documented fallback. Raw files are never modified.

Some CIFs in the Kou et al. set (e.g. pMOF_*, written by 'EQeq! by Chris Wilmer') end with a bare '_end' line.
ASE parses '_end' as a tag whose value is missing and raises IndexError. The fallback removes such bare '_end'
lines in memory and parses the text again; nothing else is changed."""
import io
from ase.io import read


def read_cif(path):
    """Return (atoms, used_fallback)."""
    try:
        return read(path, format="cif"), False
    except IndexError:
        with open(path, errors="replace") as fh:
            lines = [l for l in fh.read().splitlines() if l.strip() != "_end"]
        return read(io.StringIO("\n".join(lines) + "\n"), format="cif"), True
