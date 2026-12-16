"""Translate l2e output using the ALEPH conventions from fm-data.

The prompt-track fit estimates the transverse beam position and residual beam
width. Its thresholds are analysis choices, not EDM4hep format requirements.
The event z reference uses a softer track cut to retain low-multiplicity events.
EDM4hep stores the track covariance as the packed lower triangle in the order
(d0, phi, omega, z0, tanLambda, time); the propagation below uses only variances.
"""

import awkward as ak
import numpy as np

from ntupelizer.tools import lifetime as lt


CM_TO_MM = 10.0
MM_PER_M = 1000.0

# Convert curvature in 1/m to transverse momentum in GeV in ALEPH's solenoid.
ALEPH_FIELD_T = 1.5
PT_PER_TESLA_M = 0.299792458
MIN_ABS_CURVATURE_PER_M = 1e-12

# Prompt-track selection and iterative clipping for the beam-spot fit (fm-data).
BEAM_FIT_MIN_PT_GEV = 1.0
BEAM_FIT_MAX_D0_MM = 2.0
BEAM_FIT_MIN_RUN_TRACKS = 2000
BEAM_FIT_ITERATIONS = 5
BEAM_FIT_CLIP_SIGMAS = 3.0
BEAM_FIT_MIN_SIGMA_MM = 1e-3

# Use tracks most sensitive to each transverse axis to estimate its beam width.
BEAM_WIDTH_MIN_PROJECTION_SQUARED = 0.8
BEAM_WIDTH_MIN_TRACKS = 50
NORMAL_IQR_PER_SIGMA = 1.349

# Track selection for the event z median and a floor for error propagation.
Z_REFERENCE_MIN_PT_GEV = 0.5
MIN_IP_MM = 1e-10

# Diagonal offsets in the packed EDM4hep track covariance.
TRACK_PARAMETER_COUNT = 6
COVARIANCE_SIZE = TRACK_PARAMETER_COUNT * (TRACK_PARAMETER_COUNT + 1) // 2
COVARIANCE_DIAGONAL = np.cumsum(np.arange(1, TRACK_PARAMETER_COUNT + 1)) - 1


# l2e copies the ALEPH EFOL class to ParticleID.type. See the class table in
# aleph-sim/upstream/l2e/README.md under "Reconstructed particles". The choice
# to treat forward classes 7 and 8 as photons follows fm-data's lep/aleph.py.
EFOL_CHARGED_HADRON = 0
EFOL_ELECTRON = 1
EFOL_MUON = 2
EFOL_V0_DAUGHTER = 3
EFOL_PHOTON = 4
EFOL_NEUTRAL_HADRON = 5
EFOL_FORWARD_CALORIMETERS = (7, 8)
CHARGED_PION_MASS_GEV = 0.13957039


def reco_pdg(pid_type, charge):
    """Encode EFOL classes as PDG IDs, using pion/kaon proxies for hadrons."""
    sign = ak.values_astype(np.sign(charge), np.int32)
    forward_first, forward_second = EFOL_FORWARD_CALORIMETERS
    return (
        (pid_type == EFOL_ELECTRON) * (-11 * sign)
        + (pid_type == EFOL_MUON) * (-13 * sign)
        + ((pid_type == EFOL_PHOTON) | (pid_type == forward_first) | (pid_type == forward_second)) * 22
        + ((pid_type == EFOL_CHARGED_HADRON) | (pid_type == EFOL_V0_DAUGHTER)) * (211 * sign)
        + (pid_type == EFOL_NEUTRAL_HADRON) * 130
    )


def reco_mass(pid_type, stored_mass):
    """Use the charged-pion hypothesis for V0 daughter tracks stored with zero mass."""
    return ak.where(pid_type == EFOL_V0_DAUGHTER, CHARGED_PION_MASS_GEV, stored_mass)


def sign_impact_parameter(name, values, pca_x, pca_y, pca_z, ref_x, ref_y, ref_z, jets):
    """Sign transverse-PCA distances against the jet: z for dz/z0, xy otherwise."""
    if name in ("dz", "dz_2d", "z0"):
        projection = (pca_z - ref_z) * jets.pz
    else:
        projection = (pca_x - ref_x) * jets.px + (pca_y - ref_y) * jets.py
    return ak.where(projection >= 0, np.abs(values), -np.abs(values))


def _linked_states(events, reco_collection, track_collection):
    begins = events[f"{reco_collection}.tracks_begin"]
    ends = events[f"{reco_collection}.tracks_end"]
    links = events[f"_{reco_collection}_tracks.index"]
    state_begins = events[f"{track_collection}.trackStates_begin"]
    state_ends = events[f"{track_collection}.trackStates_end"]

    def lookup(values, indices):
        valid = ak.fill_none((indices >= 0) & (indices < ak.num(values)), False)
        return values[ak.mask(ak.fill_none(indices, 0), valid)]

    track_indices = lookup(links, ak.mask(begins, begins < ends))
    state_indices = lookup(state_begins, track_indices)
    return ak.mask(state_indices, ak.fill_none(state_indices < lookup(state_ends, track_indices), False))


def _beamspot(d0, phi, errors):
    """Fit d0 = -x sin(phi) + y cos(phi) and subtract measurement variance from the widths."""
    design = np.stack((-np.sin(phi), np.cos(phi)), axis=1)

    def robust_sigma(values):
        quartiles = np.percentile(values, [25, 75])
        return (quartiles[1] - quartiles[0]) / NORMAL_IQR_PER_SIGMA

    keep = np.abs(d0) < BEAM_FIT_MAX_D0_MM
    if not keep.any():
        return np.zeros(4)
    for _ in range(BEAM_FIT_ITERATIONS):
        center = np.linalg.lstsq(design[keep], d0[keep], rcond=None)[0]
        residual = d0 - design @ center
        clipped = np.abs(residual) < BEAM_FIT_CLIP_SIGMAS * max(
            robust_sigma(residual[keep]), BEAM_FIT_MIN_SIGMA_MM
        )
        if not clipped.any():
            break
        keep = clipped
    widths = []
    for direction in design.T**2:
        selected = keep & (direction > BEAM_WIDTH_MIN_PROJECTION_SQUARED)
        if selected.sum() < BEAM_WIDTH_MIN_TRACKS:
            widths.append(0.0)
        else:
            variance = robust_sigma(residual[selected])**2 - np.median(errors[selected]**2)
            widths.append(np.sqrt(max(0.0, variance / np.mean(direction[selected]))))
    return np.array([*center, *widths])


def _event_median(values):
    ordered = ak.sort(values, axis=1)
    counts = ak.num(ordered)
    positions = ak.local_index(ordered)
    lower = ak.firsts(ordered[positions == (counts - 1) // 2])
    upper = ak.firsts(ordered[positions == counts // 2])
    return (lower + upper) / 2


def lifetime_columns(events, reco_collection, track_collection):
    """Return FCC-style and fm-data lifetime features with the same ALEPH reference."""
    prefix = f"_{track_collection}_trackStates"
    indices = _linked_states(events, reco_collection, track_collection)
    indices = ak.mask(indices, ak.fill_none(indices < ak.num(events[f"{prefix}.D0"]), False))
    has_track = ~ak.is_none(indices, axis=1)
    linked = ak.drop_none(indices, axis=1)

    def state(name):
        return ak.to_numpy(ak.flatten(events[f"{prefix}.{name}"][linked], axis=1))

    d0 = -CM_TO_MM * state("D0")
    z0 = CM_TO_MM * state("Z0")
    omega = state("omega") / CM_TO_MM
    phi, tanl = state("phi"), state("tanLambda")
    origin = [CM_TO_MM * state(f"referencePoint.{axis}") for axis in "xyz"]
    covariance = state(f"covMatrix.values[{COVARIANCE_SIZE}]").reshape(-1, COVARIANCE_SIZE)
    d0_var, phi_var, _, z0_var, tanl_var, _ = covariance[:, COVARIANCE_DIAGONAL].T
    d0_error, phi_error, z0_error, tanl_error = (
        scale * np.sqrt(np.maximum(variance, 0))
        for scale, variance in ((CM_TO_MM, d0_var), (1, phi_var), (CM_TO_MM, z0_var), (1, tanl_var))
    )
    track_counts = ak.to_numpy(ak.num(linked))
    track_events = np.repeat(np.arange(len(events)), track_counts)
    runs = ak.to_numpy(ak.firsts(events["EventHeader.runNumber"]))
    track_runs = runs[track_events]
    pt = PT_PER_TESLA_M * ALEPH_FIELD_T / np.maximum(np.abs(omega) * MM_PER_M, MIN_ABS_CURVATURE_PER_M)
    x0, y0, z_origin = lt.calc_track_origin_vectorized(phi, d0, z0, *origin)
    d0_at_origin = -np.sin(phi) * x0 + np.cos(phi) * y0

    def fit(selection):
        return _beamspot(d0_at_origin[selection], phi[selection], d0_error[selection])

    prompt = pt > BEAM_FIT_MIN_PT_GEV
    file_fit = fit(prompt)
    beam = np.empty((len(events), 4))
    for run in np.unique(runs):
        selected = prompt & (track_runs == run)
        beam[runs == run] = fit(selected) if selected.sum() >= BEAM_FIT_MIN_RUN_TRACKS else file_fit
    ref_x, ref_y, sigma_x, sigma_y = beam.T

    def beam_coordinate(axis):
        name = f"BeamSpot.position.{axis}"
        if name not in events.fields:
            return np.full(len(events), np.nan)
        return CM_TO_MM * ak.to_numpy(ak.fill_none(ak.firsts(events[name]), np.nan))

    beam_x, beam_y = beam_coordinate("x"), beam_coordinate("y")
    from_beamspot = np.isfinite(beam_x) & np.isfinite(beam_y) & ((beam_x != 0) | (beam_y != 0))
    ref_x, ref_y = np.where(from_beamspot, beam_x, ref_x), np.where(from_beamspot, beam_y, ref_y)
    vx, vy = ref_x[track_events], ref_y[track_events]
    arc = lt.calc_pca_arc_length_vectorized(phi, tanl, x0, y0, z_origin, vx, vy, 0.0, use_2d=True)
    track_z = ak.unflatten(z_origin + arc * tanl, track_counts)
    high_pt_z = track_z[ak.unflatten(pt > Z_REFERENCE_MIN_PT_GEV, track_counts)]
    ref_z = ak.to_numpy(ak.fill_none(ak.where(
        ak.num(high_pt_z) > 0, _event_median(high_pt_z), _event_median(track_z)
    ), 0.0))
    vz = ref_z[track_events]
    arc_3d = lt.calc_pca_arc_length_vectorized(
        phi, tanl, x0, y0, z_origin, vx, vy, vz, use_2d=False
    )

    def closest_point(arc_length, use_2d):
        arc_error = lt.calc_pca_arc_length_error_vectorized(
            phi, tanl, d0, x0, y0, z_origin, d0_error, phi_error, z0_error, tanl_error,
            vx, vy, vz, use_2d=use_2d,
        )
        pca = lt.calc_pca_position_vectorized(arc_length, phi, tanl, x0, y0, z_origin)
        pca_errors = lt.calc_pca_position_error_vectorized(
            arc_length, arc_error, phi, d0, d0_error, phi_error, z0_error, tanl, tanl_error,
        )
        ip = lt.calc_impact_parameters_vectorized(*pca, *pca_errors, vx, vy, vz)
        return ip, pca, pca_errors

    ip_3d, pca_3d, errors_3d = closest_point(arc_3d, use_2d=False)
    ip_2d, pca_2d, errors_2d = closest_point(arc, use_2d=True)
    ip_aleph = dict(ip_2d)
    beam_variance = (sigma_x[track_events] * np.sin(phi))**2 + (sigma_y[track_events] * np.cos(phi))**2
    ip_aleph["dxy_error"] = np.sqrt(ip_2d["dxy_error"]**2 + beam_variance)
    d3 = np.hypot(ip_aleph["dxy"], ip_aleph["dz"])
    ip_aleph["d3"] = d3
    ip_aleph["d3_error"] = np.hypot(
        ip_aleph["dxy"] * ip_aleph["dxy_error"], ip_aleph["dz"] * ip_aleph["dz_error"]
    ) / np.where(d3 > MIN_IP_MM, d3, 1.0)
    common = {
        "d0": d0, "z0": z0, "phi0": phi, "tanL": tanl, "omega": omega,
        "d0_error": d0_error, "z0_error": z0_error,
        **dict(zip(("vertex_x", "vertex_y", "vertex_z"), (vx, vy, vz))),
    }
    flat_has_track = ak.to_numpy(ak.flatten(has_track))
    counts = ak.num(indices)

    def restore(values):
        flat = np.full(len(flat_has_track), lt.INVALID_VALUE, dtype=float)
        flat[flat_has_track] = values
        return ak.unflatten(flat, counts)

    def table(ip, transverse_ip, pca, pca_errors):
        values = {
            **common,
            **ip,
            **{f"{name}_2d": transverse_ip[name] for name in ("dxy", "dz", "d3")},
            **{f"{name}_2d_error": transverse_ip[f"{name}_error"] for name in ("dxy", "dz", "d3")},
            **dict(zip(("pca_x", "pca_y", "pca_z"), pca)),
            **dict(zip(("pca_x_error", "pca_y_error", "pca_z_error"), pca_errors)),
        }
        return ak.zip({name: restore(column) for name, column in values.items()})

    reference = {
        "event_ref_x": ref_x, "event_ref_y": ref_y, "event_ref_z": ref_z,
        "event_beam_sigma_x": sigma_x, "event_beam_sigma_y": sigma_y,
        "event_ref_from_beamspot": ak.values_astype(from_beamspot, np.int32),
    }
    return (
        table(ip_3d, ip_2d, pca_3d, errors_3d),
        table(ip_aleph, ip_aleph, pca_2d, errors_2d),
        reference,
    )