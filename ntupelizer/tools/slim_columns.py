import awkward as ak


ALEPH_IP_CONVENTIONS = ("standard", "aleph")


WANTED_COLUMNS = [
    "file_id",
    "event_id",
    "reco_jet_p4",
    "reco_cand_p4s",
    "reco_cand_charges",
    "reco_cand_pdgs",
    "reco_cand_signed_dz",
    "reco_cand_dz_error",
    "reco_cand_signed_dxy",
    "reco_cand_dxy_error",
    "gen_jet_p4",
    "gen_jet_tau_p4",
    "gen_jet_tau_full_p4",
    "gen_jet_tau_vis_energy",
    "gen_jet_tau_decaymode",
    "gen_jet_tau_decaymode_rare",
    "gen_jet_tau_charge",
    "gen_jet_tau_DV_x",
    "gen_jet_tau_DV_y",
    "gen_jet_tau_DV_z",
    "gen_jet_tau_vis_daughter_p4s",
    "gen_jet_tau_vis_daughter_pdgs",
    "gen_jet_tau_vis_daughter_pdgs_rare",
    "gen_jet_tau_vis_daughter_charges",
]


def slim_column_sources(available, aleph_ip_convention="standard", wanted=WANTED_COLUMNS):
    """Map canonical slim names to their input columns, in output order."""
    if aleph_ip_convention not in ALEPH_IP_CONVENTIONS:
        raise ValueError("aleph_ip_convention must be 'standard' or 'aleph'")
    alternate = {
        name.removesuffix("_aleph"): name for name in available
        if name.startswith(("reco_cand_", "event_reco_cand_")) and name.endswith("_aleph")
    }
    names = dict.fromkeys([*wanted, "ClassBitset"])
    present = set(available)
    sources = {}
    for name in names:
        source = alternate.get(name, name) if aleph_ip_convention == "aleph" else name
        if source in present:
            sources[name] = source
    return sources


def project_columns(data, sources):
    """Select columns without changing values, row order, or nested types."""
    return ak.Array({name: data[source] for name, source in sources.items()})