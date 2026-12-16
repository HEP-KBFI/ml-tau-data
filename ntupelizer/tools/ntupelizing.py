import os.path
from typing import Optional

import awkward as ak
import numpy as np
import uproot
from omegaconf import DictConfig, OmegaConf
from particle import pdgid

from ntupelizer.tools import aleph
from ntupelizer.tools import clustering as cl
from ntupelizer.tools import gen_tau_info_matcher as gtim
from ntupelizer.tools import general as g
from ntupelizer.tools import lifetime as lt
from ntupelizer.tools import matching as m
from ntupelizer.tools import particle_filters as pfl
from ntupelizer.tools.tau_decaymode import (
  LEPTONIC_DECAY_MODE,
  MIXED_DECAY_MODE,
)


# LUHEPC/PYHEPC maps KS 1-10 to 1, 11-20 to 2, 21-30 to 3, and others to 0.
# Only the supported JETSET 7.4 codes are accepted (hep-ph/9508391, hep-ph/0603175).
_HEPMC_STATUS_BY_KS = {
    1: 1,  # Undecayed particle or unfragmented single/last parton.
    2: 1,  # Unfragmented parton followed by more in the same colour singlet.
    3: 1,  # Unfragmented parton with special colour-flow information.
    4: 1,  # Particle that did not decay within the allowed volume.
    5: 1,  # Particle marked by the user for forced decay.
    11: 2,  # Decayed particle or fragmented single/last parton.
    12: 2,  # Fragmented parton followed by more in the singlet, or mixed B decay.
    13: 2,  # Parton removed during a special colour-flow rearrangement.
    14: 2,  # Parton that branched, with special colour-flow information.
    15: 2,  # Particle forced to decay by user intervention.
    21: 3,  # Event documentation line.
}


def _decode_aleph_statuses(history_codes, event_numbers=None):
    counts = ak.to_numpy(ak.num(history_codes, axis=1))
    codes = ak.to_numpy(ak.flatten(history_codes, axis=1), allow_missing=False)
    if codes.size and not np.issubdtype(codes.dtype, np.integer):
        raise ValueError("ALEPH FKIN history codes must be integers")

    ks = codes // 10000
    statuses = np.full(codes.shape, -1, dtype=np.int32)
    statuses[codes == 0] = 0  # No generator history (e.g. GALEPH-created particles).
    for source, target in _HEPMC_STATUS_BY_KS.items():
        statuses[ks == source] = target

    if np.any(statuses < 0):
        index = np.argmin(statuses)
        offsets = np.concatenate(([0], np.cumsum(counts)))
        event_index = np.searchsorted(offsets, index, side="right") - 1
        event_id = event_numbers[event_index] if event_numbers is not None else None
        event_label = f"event {event_id}" if event_id is not None else f"entry {event_index}"
        raise ValueError(
            f"Unsupported FKIN history code {codes[index]} (KS {ks[index]}), "
            f"{event_label}, FKIN row {index - offsets[event_index] + 1}"
        )
    return ak.unflatten(statuses, counts)


class EDM4HEPNtupelizer:
    def __init__(self, cfg: DictConfig, debug=False):
        print(OmegaConf.to_yaml(cfg, resolve=True))
        self.cfg = cfg
        self.tree_path = self.cfg.tree_path
        self.branches = self.cfg.branches
        self.reco_particles_collection = self.cfg.reco_particles_collection
        self.mc_particles_collection = self.cfg.mc_particles_collection
        self.idx_map_branch = self.cfg.idx_map_branch
        self.include_lifetime_variables = self.cfg.include_lifetime_variables
        self.keep_event_metadata = self.cfg.keep_event_metadata
        self.track_collection = self.cfg.track_collection
        self.vertex_collection = self.cfg.vertex_collection
        self.is_aleph = self.cfg.get("edm_source") == "aleph"
        self.gen_particles_without_parents = self.is_aleph and self.cfg.get(
            "gen_particles_without_parents", False
        )
        if self.is_aleph:
            self.reco_particles_collection = "RecoParticles"
            self.track_collection = "Tracks"
            self.vertex_collection = "Vertices"
        self.lifetime_vars = self.cfg.lifetime_vars
        self.signed_lifetime_vars = self.cfg.signed_lifetime_vars
        self.debug = debug

    def _load_input_file(
        self, path: str, tree_path: str = "events", branches: list = None
    ) -> ak.Array:
        raise NotImplementedError("Please implement input loader for your subclass")

    @staticmethod
    def _get_file_id(path: str) -> int:
        # Maps /some/path/to/input/root/file_with_long_name_12345.root to integer 12345.
        # Resolves to -1 if it's not possible to extract the integer from the file name.
        filename = os.path.splitext(os.path.basename(path))[0]
        try:
            return int(filename.rsplit("_", 1)[-1])
        except ValueError:
            return -1

    def retrieve_dummy_tau_values(self, gen_jets):
        # `ak.without_parameters` drops vector's Momentum4D record parameter.  The
        # signal p4s lose it anyway on their way through get_matched_gen_tau_property,
        # so keeping it here would make signal and background concatenate into a
        # union of two otherwise identical record types.
        filler = ak.without_parameters(g.reinitialize_p4(ak.zeros_like(gen_jets)))
        gen_jet_tau_info = {
            "gen_jet_tau_vis_energy": ak.zeros_like(gen_jets.eta),
            # int64 to match the signal decay modes (classify_decay_modes).
            "gen_jet_tau_decaymode": ak.values_astype(
                ak.ones_like(gen_jets.eta) * -1, np.int64
            ),
            "gen_jet_tau_charge": ak.full_like(gen_jets.eta, -999, dtype=np.int64),
            # `filler` is already in the standard schema, so it matches the signal
            # p4s field-for-field.  Re-zipping it under {pt, eta, phi, energy}
            # would rename vector's rho/t coordinates and make the background
            # p4s unmergeable with the signal ones.
            "gen_jet_tau_full_p4": filler,
            "gen_jet_tau_p4": filler,
            # Must match the signal key names produced by fill_tau_info: gen_jet_{tau_DV_x}
            "gen_jet_tau_DV_x": ak.zeros_like(gen_jets.eta),
            "gen_jet_tau_DV_y": ak.zeros_like(gen_jets.eta),
            "gen_jet_tau_DV_z": ak.zeros_like(gen_jets.eta),
        }
        return gen_jet_tau_info

    def get_jet_constituent_property(
        self, reco_property, constituent_idx, num_ptcls_per_jet
    ):
        reco_property_flat = reco_property[ak.flatten(constituent_idx, axis=-1)]
        ret = ak.from_iter(
            [
                ak.unflatten(reco_property_flat[i], num_ptcls_per_jet[i], axis=-1)
                for i in range(len(num_ptcls_per_jet))
            ]
        )
        return ret

    def get_candid_from_pdg(self, particles: ak.Array):
        pdg_ids = particles.PDG
        flat_charges = ak.flatten(np.abs(particles.charge) > 0)
        flat_np_pdg = ak.to_numpy(ak.flatten(pdg_ids))
        is_hadron = np.vectorize(pdgid.is_hadron)(flat_np_pdg)
        candid_np = np.where(
            is_hadron,
            np.where(np.abs(flat_charges) > 0, 211, 130),
            np.abs(flat_np_pdg),
        )
        candid = ak.unflatten(candid_np, ak.num(pdg_ids))
        return candid

    def retrieve_jet_tau_info(
        self, arrays: ak.Array, gen_jets: ak.Array, signal_sample: bool = True
    ):
        if signal_sample:
            matcher = gtim.GenTauInfoMatcher(
                arrays=arrays, gen_jets=gen_jets, idx_map_branch=self.idx_map_branch
            )
            jet_tau_info = matcher.fill_tau_info()
        else:
            jet_tau_info = self.retrieve_dummy_tau_values(gen_jets=gen_jets)
        return jet_tau_info

    def ntupelize(
        self,
        input_path: str,
        output_path: Optional[str] = None,
        signal_sample: bool = True,
    ):
        arrays = self._load_input_file(input_path)
        if self.keep_event_metadata:
            event_ids = ak.firsts(arrays["EventHeader.eventNumber"])
            file_ids = ak.Array(
                np.full(len(event_ids), self._get_file_id(input_path), dtype=np.int64)
            )
        reco_particles, reco_particles_p4 = pfl.RecoParticleFilter(
            arrays=arrays, p_type=self.reco_particles_collection
        ).results
        mc_particles, mc_particles_p4 = pfl.MCParticleFilter(
            arrays=arrays,
            p_type=self.cfg.mc_particles_collection,
            select_parentless=self.gen_particles_without_parents,
        ).results
        print("Clustering reco jets ...")
        reco_jets, reco_constituent_indices = cl.RecoJetClusterer(
            particles=reco_particles, particles_p4=reco_particles_p4
        ).results
        # By default, gen jets with an e/mu constituent are removed before
        # matching, and reco jets with an e/mu candidate are vetoed below.
        # include_leptonic_tau_decays retains these jets for any sample; for
        # signal, it also keeps leptonic and mixed tau decay modes below.
        keep_leptonic_taus = bool(
            self.cfg.get("include_leptonic_tau_decays", False)
        )
        print("Clustering gen jets ...")
        gen_jets, gen_constituent_indices = cl.GenJetClusterer(
            particles=mc_particles,
            particles_p4=mc_particles_p4,
            drop_lepton_jets=not keep_leptonic_taus,
        ).results
        reco_jets, gen_jets, reco_jet_constituent_indices = m.JetMatcher(
            reco_jets=reco_jets,
            gen_jets=gen_jets,
            reco_jet_constituent_indices=reco_constituent_indices,
            delta_r=0.4,
        ).results
        num_ptcls_per_jet = ak.num(reco_jet_constituent_indices, axis=-1)
        gen_jet_tau_info = self.retrieve_jet_tau_info(
            arrays=arrays, gen_jets=gen_jets, signal_sample=signal_sample
        )

        # =====================================================================
        # Calculate lifetime variables ONCE for all filtered particles
        # (find_all_track_pcas internally filters PDG != 0)
        # =====================================================================
        event_reference = {}
        aleph_lifetime = None
        if self.is_aleph:
            all_particle_lifetime_info, aleph_lifetime, event_reference = aleph.lifetime_columns(
                arrays, self.reco_particles_collection, self.track_collection
            )
        else:
            all_particle_lifetime_info = lt.find_all_track_pcas(
                events=arrays,
                reco_particle_collection=self.reco_particles_collection,
                track_collection=self.track_collection,
                vertex_collection=self.vertex_collection,
                valid_particle_mask=reco_particles["PDG"] != 0,
                debug=self.debug,
            )

        # =====================================================================
        # Assign lifetime variables to jet constituents using indices
        # =====================================================================
        def jet_lifetime(particle_lifetime, sign_impact_parameter=None):
            options = dict(
                all_particle_lifetime_info=particle_lifetime,
                reco_jets=reco_jets,
                lifetime_vars=self.lifetime_vars,
                signed_lifetime_vars=self.signed_lifetime_vars,
                sign_impact_parameter=sign_impact_parameter,
            )
            return (
                lt.assign_lifetime_vars_to_jets(
                    reco_jet_constituent_indices=reco_jet_constituent_indices, **options
                ),
                lt.replicate_lifetime_vars_per_jet(**options),
            )

        lifetime_info, event_lifetime_info = jet_lifetime(all_particle_lifetime_info)
        if aleph_lifetime is not None:
            for output, alternate in zip(
                (lifetime_info, event_lifetime_info),
                jet_lifetime(aleph_lifetime, aleph.sign_impact_parameter),
            ):
                output.update({
                    f"{name}_aleph": values for name, values in alternate.items()
                    if name.startswith(("dxy", "dz", "d3", "pca_", "signed_"))
                })

        # Add event-level reco candidates for each jet, not just its constituents.
        event_reco_cand_p4s = ak.from_iter(
            [
                [reco_particles_p4[j] for _ in range(len(reco_jets[j]))]
                for j in range(len(reco_jets))
            ]
        )

        # Get reco candidate p4s per jet (constituents only)
        reco_cand_p4s = self.get_jet_constituent_property(
            reco_property=reco_particles_p4,
            constituent_idx=reco_jet_constituent_indices,
            num_ptcls_per_jet=num_ptcls_per_jet,
        )
        reco_cand_p4s = g.reinitialize_p4(reco_cand_p4s)

        reco_particles_pdgs = self.get_candid_from_pdg(reco_particles)
        event_reco_cand_pdgs = ak.from_iter(
            [
                [reco_particles_pdgs[j] for _ in range(len(reco_jets[j]))]
                for j in range(len(reco_jets))
            ]
        )

        # Get reco candidate p4s per jet (constituents only)
        reco_cand_pdgs = self.get_jet_constituent_property(
            reco_property=reco_particles_pdgs,
            constituent_idx=reco_jet_constituent_indices,
            num_ptcls_per_jet=num_ptcls_per_jet,
        )

        event_reco_cand_charges = ak.from_iter(
            [
                [reco_particles.charge[j] for _ in range(len(reco_jets[j]))]
                for j in range(len(reco_jets))
            ]
        )

        # Get reco candidate p4s per jet (constituents only)
        reco_cand_charges = self.get_jet_constituent_property(
            reco_property=reco_particles.charge,
            constituent_idx=reco_jet_constituent_indices,
            num_ptcls_per_jet=num_ptcls_per_jet,
        )

        # =====================================================================
        # Combine all variables into a single ak.Array (flattened per jet)
        # =====================================================================
        # Standardise jet p4s to {pt, eta, phi, energy} so they are consistent
        # with reco_cand_p4s and gen_jet_tau_p4 (which go through reinitialize_p4).
        # FastJet returns jets in {energy, x, y, z} Cartesian form.
        reco_jets_p4 = g.reinitialize_p4(reco_jets)
        gen_jets_p4 = g.reinitialize_p4(gen_jets)
        vertex = lt.primary_vertex_positions(arrays, self.vertex_collection)
        event_columns = {"event_has_vertex": ak.values_astype(~ak.is_none(vertex), np.int32)}
        if self.is_aleph:
            event_columns.update(event_reference)
            event_columns.update({
                f"event_vertex_{axis}": aleph.CM_TO_MM * ak.fill_none(vertex[axis], 0.0) for axis in "xyz"
            })
        combined_dict = {
            **{name: ak.broadcast_arrays(values, reco_jets_p4.pt)[0] for name, values in event_columns.items()},
            # Reco jet p4s
            "reco_jet_p4": reco_jets_p4,
            # Gen jet p4s
            "gen_jet_p4": gen_jets_p4,
            # Reco candidate p4s, pdgs and charges (jet constituents)
            "reco_cand_p4s": reco_cand_p4s,
            "reco_cand_pdgs": reco_cand_pdgs,
            "reco_cand_charges": reco_cand_charges,
            # Gen jet tau info
            **gen_jet_tau_info,
            # Lifetime info per jet constituent (reco_cand_*)
            **{f"reco_cand_{k}": v for k, v in lifetime_info.items()},
            # Event-level lifetime info (event_reco_cand_*)
            **{f"event_reco_cand_{k}": v for k, v in event_lifetime_info.items()},
            # Event-level reco cand p4s, pdgs and charges
            "event_reco_cand_p4s": event_reco_cand_p4s,
            "event_reco_cand_pdgs": event_reco_cand_pdgs,
            "event_reco_cand_charges": event_reco_cand_charges,
        }
        if self.is_aleph:
            combined_dict["ClassBitset"] = ak.broadcast_arrays(
                arrays["ClassBitset"][:, None], reco_jets_p4.pt, depth_limit=2
            )[0]
        if self.keep_event_metadata:
            file_ids_per_jet, event_ids_per_jet, _ = ak.broadcast_arrays(
                file_ids, event_ids, reco_jets_p4.pt
            )
            combined_dict.update(
                {
                    "file_id": file_ids_per_jet,
                    "event_id": event_ids_per_jet,
                }
            )

        # Flatten all arrays from [n_events, n_jets, ...] to [n_jets_total, ...]
        data = ak.Array({k: ak.flatten(v, axis=1) for k, v in combined_dict.items()})

        if not keep_leptonic_taus:
            lepton_mask = (
                13 == abs(data.reco_cand_pdgs)) | (
                11 == abs(data.reco_cand_pdgs)
            )
            hadronic_jet_mask = ak.sum(lepton_mask, axis=1) == 0
            data = ak.Array({key: data[key][hadronic_jet_mask] for key in data.fields})
            decaymode = data.gen_jet_tau_decaymode
            removal_mask = (
                  (decaymode != LEPTONIC_DECAY_MODE)
                & (decaymode != MIXED_DECAY_MODE)
            )
        else:
            removal_mask = ak.ones_like(data.gen_jet_tau_decaymode, dtype=bool)
        if signal_sample:
            removal_mask = (data.gen_jet_tau_decaymode != -1) & removal_mask
        print(f"{np.sum(removal_mask)} jets after masking")
        # Keep data as ak.Array (not ak.Record) so that ak.from_parquet reads it
        # back as an ak.Array and ak.concatenate works in the batch-merge step.
        # ak.Record is a single-row wrapper; writing it to parquet produces a
        # file that deserialises as a Record, not an Array, breaking concatenation.
        data = ak.Array({key: data[key][removal_mask] for key in data.fields})
        ak.to_parquet(
            data,
            output_path,
            compression="zstd",
            compression_level=6,
        )


class PodioROOTNtuplelizer(EDM4HEPNtupelizer):
    def __init__(self, cfg: DictConfig):
        super().__init__(cfg=cfg)
        self.idx_map_branch = "idx_mc"  # LCIO and PodioROOT could actually both rename this branch to idx_mc

    def _load_input_file(
        self, path: str, tree_path: str = "events", branches: list = None
    ) -> ak.Array:
        with uproot.open(path) as in_file:
            tree = in_file[tree_path]
            print(f"{path} file has {tree.num_entries} entries")
            arrays = tree.arrays(branches)
            if self.is_aleph:
                if not self.gen_particles_without_parents:
                    status_branch = f"{self.mc_particles_collection}.generatorStatus"
                    event_branch = "EventHeader.eventNumber"
                    event_numbers = ak.firsts(arrays[event_branch]) if event_branch in arrays.fields else None
                    arrays[status_branch] = _decode_aleph_statuses(arrays[status_branch], event_numbers)
                prefix = self.reco_particles_collection
                pid_type = arrays["ParticleID.type"]
                arrays[f"{prefix}.PDG"] = aleph.reco_pdg(pid_type, arrays[f"{prefix}.charge"])
                arrays[f"{prefix}.mass"] = aleph.reco_mass(pid_type, arrays[f"{prefix}.mass"])
                for point in ("vertex", "endpoint"):
                    for axis in "xyz":
                        branch = f"{self.mc_particles_collection}.{point}.{axis}"
                        if branch in arrays.fields:
                            arrays[branch] = aleph.CM_TO_MM * arrays[branch]
            # --- Reco ↔ MC truth indices ---
            arrays["idx_reco"] = arrays["_RecoMCTruthLink_from.index"]
            arrays["idx_mc"] = arrays["_RecoMCTruthLink_to.index"]
            arrays["mc_weight"] = arrays["RecoMCTruthLink.weight"]
            # --- Reco ↔ track indices ---
            arrays["idx_track"] = arrays[f"_{self.reco_particles_collection}_tracks.index"]
        return arrays


class LCIOROOTNtuplelizer(EDM4HEPNtupelizer):
    def __init__(self, cfg: DictConfig):
        super().__init__(cfg=cfg)
        self.idx_map_branch = "idx_mc"  # LCIO and PodioROOT could actually both rename this branch to idx_mc

    def _load_input_file(
        self, path: str, tree_path: str = "events", branches: list = None
    ) -> ak.Array:
        with uproot.open(path) as in_file:
            tree = in_file[tree_path]
            print(f"{path} file has {tree.num_entries} entries")
            arrays = tree.arrays(branches)
            # --- Reco ↔ MC truth indices ---
            arrays["idx_reco"] = arrays["_RecoMCTruthLink_from.index"]
            arrays["idx_mc"] = arrays["_RecoMCTruthLink_to.index"]
            arrays["mc_weight"] = arrays["RecoMCTruthLink.weight"]
            # --- Reco ↔ track indices ---
            arrays["idx_track"] = arrays["_PandoraPFOs_tracks.index"]
        return arrays


class DecayProductNtupelizer(PodioROOTNtuplelizer):
    def __init__(self, cfg: DictConfig):
        super().__init__(cfg=cfg)

    def retrieve_dummy_tau_values(self, gen_jets):
        info = super().retrieve_dummy_tau_values(gen_jets)

        # Add TYPED empty jagged arrays for the three extra daughter properties.
        # Keeping the record/scalar type even when there are zero daughters means
        # the downstream dataloader can read daughter_p4["pt"] on empty lists
        # instead of failing on an `unknown`-type array with no fields.
        def _empty_daughters(template):
            one = ak.Array([[[template] for _ in ev] for ev in gen_jets])
            return one[:, :, 0:0]

        info["gen_jet_tau_vis_daughter_p4s"] = _empty_daughters(
            {"pt": 0.0, "eta": 0.0, "phi": 0.0, "energy": 0.0}
        )
        info["gen_jet_tau_vis_daughter_pdgs"] = _empty_daughters(0)
        info["gen_jet_tau_vis_daughter_pdgs_rare"] = _empty_daughters(0)
        info["gen_jet_tau_decaymode_rare"] = ak.values_astype(
            ak.ones_like(gen_jets.eta) * -1, np.int64
        )
        info["gen_jet_tau_vis_daughter_charges"] = _empty_daughters(0.0)
        return info

    def retrieve_jet_tau_info(
        self, arrays: ak.Array, gen_jets: ak.Array, signal_sample: bool = True
    ):
        if signal_sample:
            matcher = gtim.GenTauInfoMatcherWithDaughters(
                arrays=arrays,
                gen_jets=gen_jets,
                idx_map_branch=self.idx_map_branch,
                replace_intermediate_mesons=self.cfg.get(
                    "replace_intermediate_mesons", True
                ),
            )
            jet_tau_info = matcher.fill_tau_info()
        else:
            jet_tau_info = self.retrieve_dummy_tau_values(gen_jets=gen_jets)
        return jet_tau_info
