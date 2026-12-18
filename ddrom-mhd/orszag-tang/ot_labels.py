"""MHD model names and compatibility with existing forecast files."""

POD = "POD-DDFEM"
AUTOENCODER = "autoencoder DDFEM"
_LEGACY = {POD: "DD-LS-ROM", AUTOENCODER: "DD-NM-ROM"}


def display_name(name):
    for label, legacy in _LEGACY.items():
        if name == legacy:
            return label
    return name


def forecast_file(folder, family, case, patch, rank, *, reading=False):
    family = display_name(family)
    suffix = f"_{case:03d}_p{patch}_r{rank}.npz"
    path = folder / (family.replace(" ", "_") + suffix)
    if reading and not path.exists():
        return folder / (_LEGACY[family] + suffix)
    return path
