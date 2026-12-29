"""Family / topology labels parsed from CIF names (Kou et al. 2026 dataset naming)."""
import re

_TOPO = re.compile(r"_f\d+_([a-z0-9\-]+?)(?:\.sym|$)")


def family(name: str) -> str:
    if name.startswith("hypotheticalMOF"):
        return "NW"
    if name.startswith("ddmof"):
        return "ddmof"
    if re.match(r"^m\d+_o\d+", name):
        return "Ottawa"
    if "irmof" in name:
        return "irmof"
    if re.match(r"^[a-z]{3}_N\d+", name):
        return "tobacco_like"
    return "other"


def library(key: str) -> str:
    """Source library of a structure, from its canonical name (added 2026-12-25). Unlike family(), structures made by one
    builder stay together: 'Cu2O8-AZO_A-irmof7_A_No106' (family irmof) and 'Cu2O8-ADC_A-AZO_A_No308' (family other) are
    both 'linker'. The nine groups have the same sizes as the nine libraries of Chowdhury et al. 2026."""
    if key.startswith("hypotheticalmof_"):
        return "NW"
    if key.startswith("ddmof"):
        return "ddmof"
    if re.match(r"^m\d+_o\d+", key):
        return "Ottawa"
    if re.search(r"_no\d+$", key):
        return "linker"
    if key.startswith("cuf_"):
        return "cuf"
    if key.startswith("pmof_"):
        return "pmof"
    if re.search(r"_syn\d+$", key):
        return "syn"
    if re.match(r"^[a-z]{3}(_[a-z])?_n\d+_e\d+", key):
        return "node_edge"
    return "experimental"


def topology(name: str) -> str:
    """Net name of Ottawa-style structures, e.g. 'm2_o1_o10_f0_pcu.sym.66' -> 'pcu', 'm2_o33_o24_xaq' -> 'xaq'.
    (Before 2026-10-12 only names with an '_f<k>_' token were parsed; 4,215 Ottawa names had no topology.)"""
    m = _TOPO.search(name)
    if m:
        return m.group(1)
    if re.match(r"^m\d+_o\d+", name):
        return re.sub(r"\.sym.*$", "", name).split("_")[-1]
    return ""


def canonical_name(n: str) -> str:
    """Matching key robust to '-' vs '_' / case / spacing differences (raw names are never altered)."""
    k = re.sub(r"[^0-9a-z]+", "_", n.lower()).strip("_")
    return re.sub(r"^hmof_", "hypotheticalmof_", k)      # NW CIF files are 'hMOF_*', labels use 'hypotheticalMOF_*'
