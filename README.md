# ml-tau-data

Data processing pipeline for the machine-learned hadronically-decaying tau lepton reconstruction and identification project. Takes EDM4HEP/PodioROOT simulation files and produces flat Parquet ntuples ready for ML training.

## Overview

The workflow is managed by **Snakemake** and consists of four stages:

1. **ntupelize** — process each input ROOT file into a per-file Parquet, then concatenate the batch into one. One SLURM job handles `files_per_job` ROOT files (default 20), processed sequentially
2. **weights** — accumulate the `(p, theta)` reweighting matrices. Only the `gen_jet_p4` column is read, so this runs directly on the ntupelized batches, before any merging
3. **merge\_and\_split** — stream the ntupelized batches of each dataset into `train` / `test` chunk files of `chunk_size` events, weighting them as they are filled
4. **validation** — compare every sample's weighted kinematic shapes, plus detailed signal-versus-each-background plots

Stage 3 reads each event once and writes it once. It pulls one row group at a
time from the batches, assigns each event to train or test, and appends it to
that split's fill buffer; a buffer writes an output file as soon as it holds
`chunk_size` events, and when an input file runs out the next one is opened and
keeps filling the file that is still open. So a split is never materialised as
one big file, never as an unweighted copy, and never as a merged intermediate,
and memory is bounded by one output file (~0.75 GB at 100k jets) rather than by
the size of the sample.

Two consequences of streaming are worth knowing:

- **The shuffle is local.** Events are mixed within a fill buffer, i.e. within
  an output file, not across the whole sample. The inputs are independent
  simulation runs of the same process, so this only matters if the training
  loader relies on the file order itself being random. The train/test
  assignment *is* global: it is drawn so that the test events are a uniformly
  random subset of the whole sample and the split sizes land exactly on
  `train_frac`, which is what the parquet-footer pre-scan at the start is for.
- **The weight histograms cover each whole sample**, not only its train split,
  since they are built before the split exists. The split is random, so the two
  distributions are statistically the same; restricting them to the train split
  would mean materialising that split first.

Weights are computed separately for every background dataset in the workflow
configuration. The signal and every background histogram are normalized to
unit area; their binwise minimum is the shared target distribution. Each
`weights/bkg_<short_name>_weights.npy` and `weights/sig_weights.npy` divides
that target by its own sample's histogram. Within the configured histogram
range, this makes every class have the same weighted `(theta, p)` shape,
whether backgrounds are treated as separate classes or grouped into one
binary background class. Events outside that range are clipped into edge bins
when weights are applied, so they are not covered by the shape guarantee.
Bins absent from any sample get zero weight in every sample, so sparse samples
can reduce the usable phase space. Training still needs separate class
normalization or sampling to choose the relative contribution of each class.
The configured `n_files_per_sample` limits the number of events read **per
dataset** when positive. Every background merge uses its own matrix.

Final outputs land in the `output_dir` set in the selected workflow config:

```
<output_dir>/
  z_train_00000.parquet  # signal train (weighted), <= chunk_size events
  z_train_00001.parquet  # ... as many files as the split needs
  z_test_00000.parquet   # signal test  (weighted)
  qq_train_00000.parquet # background train (weighted)
  qq_test_00000.parquet  # background test  (weighted)
  weights/               # weight matrices and bin edges
  validation/            # validation plots
  .markers/              # Snakemake completion markers (see below)
```

The validation stage uses the first train chunk of every dataset. Its
`all_samples_theta_p.pdf` shows each sample's unweighted and weighted
`(theta, p)` fractions on the weight-matrix bin edges; weighted panels report
their 2D shape difference from signal (zero means identical on this chunk).
`all_samples_weighted_projections.pdf` overlays the weighted theta and p
distributions for all samples. The detailed plots for each background live in
`validation/signal_vs_<short_name>/` (for example `signal_vs_qq/`), so no pair
overwrites another. Events outside the configured bin ranges are not included
in the all-sample shape comparisons.

Every split is a numbered series of files starting at `_00000`. The index is
zero-padded to five digits, so a plain lexicographic listing is already in chunk
order. Set `chunk_size` in your workflow config to change the events per file
(default 100000).

`row_group_size` (default 1024) sets the parquet row group size inside those
files — about 98 row groups per file at the default `chunk_size`. Row groups are
the unit of a partial read, so small ones keep the dataloader's reads cheap. The
trade-off is bulk reads: measured on a 100k-jet file, 1024 rows per group reads
in full 5.4× slower than 20000 rows per group (1.13 s vs 0.21 s), is ~7% bigger
on disk and carries a 375 KB rather than 25 KB footer. Raise it for a dataset
that is mostly read end to end.

Because the number of chunks in a split is only known once the merge has counted
the events, the chunked stages cannot list their output files up front. They
declare a marker file under `<output_dir>/.markers/` instead — for example
`z_train.chunks` — and the downstream stages glob the chunks at run time. The
practical consequence is that deleting a single chunk `.parquet` does not make
Snakemake rebuild it; delete the corresponding marker to force the split to be
rewritten.

The ntupelized per-batch Parquets under `temp_dir` are the pipeline's only
intermediate, and they are kept rather than deleted. They cost about one extra
copy of the dataset, and in exchange stages 2–5 can be re-run on their own: a new
`chunk_size`, a different `train_frac` or recomputed weights all replay from the
batches in minutes instead of re-ntupelizing thousands of ROOT files. Delete
`temp_dir` by hand once a dataset is final.

Note: Input simulation files can be generated using the scripts in the `sim/` directory (see [Simulation](#simulation) below).

## Setup

```bash
git clone https://github.com/HEP-KBFI/ml-tau-data
cd ml-tau-data
git submodule update --init --recursive
```

There are two environments, and the distinction matters:

- **The driver environment** — an ordinary virtualenv on the cluster login node
  holding Snakemake and nothing heavy. This is what you activate, and the only
  thing you install.
- **The Apptainer container** — holds the scientific stack (uproot, awkward,
  vector, fastjet, numba, torch). Every rule enters it for the actual
  processing. You never install into it, and you do not activate it yourself.

So the driver venv needs only the core dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
```

Use `pip install -e ".[full]"` instead only if you also want to run the
ntupelizer scripts by hand on the host, outside the container.

> **Use Python 3.9–3.11.** Snakemake 7 parses the Snakefile with Python's own
> tokeniser, and Python 3.12 changed how f-strings are tokenised (PEP 701). On
> 3.12+ the Snakefile fails to parse with a misleading
> `NameError: name 'dataset' is not defined` (verified on 3.14; 3.11 and the
> cluster's 3.9 are fine). Upgrading Snakemake is not a way out: 8.x replaced
> the `cluster:`/`cluster-status:` profile interface with executor plugins, so
> the SLURM profile here requires 7.x.

> **pulp must stay below 2.8.** Snakemake 7 calls `pulp.list_solvers()`, which
> pulp renamed in 2.8, so a newer pulp makes even `snakemake --help` die with
> `AttributeError: module 'pulp' has no attribute 'list_solvers'`. `setup.py`
> pins this; the note is here in case you install Snakemake by hand.

> **Note:** Use `python3` and **not** `python` to create the venv even if the latter resolves to `python3`.
> The reason is that the former creates the following symlinks in venv:
> ```
> python3 -> python
> python -> /usr/bin/python
> ```
> while a venv `python3` produces these symlinks:
> ```
> python -> python3
> python3 -> /usr/bin/python3
> ```
> This is important because `/usr/bin/python` does not exist on compute nodes, but `/usr/bin/python3` does.
> Even though the jobs are run inside containers, the job orchestration performed by `snakemake` still requires a working installation of Python.

## Configuration

Edit `ntupelizer/config/workflow-fcc.yaml` for FCC, or
`ntupelizer/config/workflow-aleph.yaml` for ALEPH. Both inherit shared settings
from `ntupelizer/config/workflow-base.yaml` via `extends`. Change the base for
both workflows, or set a value in a derived file to override it there only.
Select ALEPH with `--configfile ntupelizer/config/workflow-aleph.yaml`.

Example settings:

```yaml
output_dir: /path/to/output          # where final Parquets are written
temp_dir:   /path/to/tmp             # per-batch Parquets; kept, not scratch
chunk_size: 100000                   # max jets per output Parquet file
row_group_size: 1024                 # rows per parquet row group
split_seed: 12345                    # makes the train/test split reproducible
files_per_job: 20                    # ROOT files per SLURM job in stage 1
include_leptonic_tau_decays: false   # keep tau -> e/mu nu nu in signal only (default: dropped); see Rare decay mode

ntupelizer_class: DecayProductNtupelizer   # adds the gen_jet_tau_vis_daughter_* fields

datasets:
  p8_ee_Z_tautau_ecm91:
    input_dir: /path/to/signal/root/   # or: file_list: /path/to/list.txt
    file_pattern: "*.root"
    short_name: z
    is_signal: true
    train_frac: 0.90

  p8_ee_Z_qq_ecm91:
    input_dir: /path/to/bkg/root/
    file_pattern: "*.root"
    short_name: qq
    is_signal: false
    train_frac: 0.90

weights:
  produce_plots: true
  n_files_per_sample: 100000
```

Exactly one dataset must have `is_signal: true` and one `is_signal: false`; the
weighting stage compares the two.

Inputs are discovered either by globbing `input_dir` with `file_pattern`, or from
a `file_list` text file with one path per line. `file_list` takes priority.
Glob results are cached under `.snakemake_file_lists/`, so delete that directory
after adding input files; `file_list` bypasses the cache entirely.

`split_seed` seeds the train/test assignment and the in-buffer shuffle, so a
rerun over the same inputs with the same `chunk_size` and `train_frac` reproduces
the output byte for byte. Change any of those three and the split is redrawn.

`ntupelizer_class` selects what the ntuples contain: `PodioROOTNtuplelizer` for the
standard jet-level ntuples, or `DecayProductNtupelizer` for the ParTauDETR
(tau daughter) dataset, which additionally fills `gen_jet_tau_vis_daughter_p4s`,
`gen_jet_tau_vis_daughter_pdgs` and `gen_jet_tau_vis_daughter_charges` per gen jet.

Ntupelizer parameters (input collections, branch list, lifetime variables) are in
`ntupelizer/config/podio_root_ntupelizer.yaml` — that is the file `ntupelize.py`
loads. The reader defaults to `edm_source: fcc`. For ALEPH EDM4hep, set
`edm_source: aleph` in the workflow YAML (globally or under a dataset), or
pass `edm_source=aleph` when invoking `ntupelize.py` directly.

Full ALEPH ntuples keep both impact-parameter conventions. At the merge/slim
stage, set `aleph_ip_convention` in the workflow YAML globally or per dataset:
`standard` (default) keeps the unsuffixed values; `aleph` uses the `_aleph`
values for selected features when an alternate exists. FCC and ALEPH use the
same `WANTED_COLUMNS` list, with `ClassBitset` also kept when present. The
convention changes the values, not the unsuffixed output names or the set of
features. Inputs without ALEPH alternates are unaffected.

Note that `ntupelizer/config/ntupelizer.yaml` and
`ntupelizer/config/ntupelizer_base/` are unused legacy configs; `new.yaml` there
is a stale duplicate of the branch list and editing it has no effect.

### Impact parameters: FCC and ALEPH

The transverse plane is the x-y plane, perpendicular to the beam line. The z
axis runs along the beam. FCC and ALEPH use the same distance formulas, but
they can pick different points on the same track, even if given the same
reference point.

| | FCC-style columns (no suffix) | `fm-data` columns (`_aleph`, ALEPH input only) |
|---|---|---|
| Reference point | FCC input uses its reconstructed primary vertex. ALEPH input uses the same beam-spot-based reference as the `_aleph` columns. | Use the beam spot (or a track fit) for x and y, and the median z of selected tracks at their transverse closest approach for z. |
| Point chosen on the track | For `dxy`, `dz`, and `d3`, minimize the full 3D distance to the reference. Fields ending in `_2d` minimize the x-y distance instead. | Minimize the x-y distance, ignoring z when choosing the track point. Both `dxy_aleph` and `dxy_2d_aleph` use this point, as do the corresponding `dz` and `d3` fields. |
| Sign | Compare the displacement from the reference to the closest point in 3D with the jet direction in 3D, including when signing the `_2d` fields. | Compare only the x-y components for `dxy` and `d3`, and only the z components for `dz`. |

For each set of fields, pick one point on the track, then measure all three
distances there: `dxy` is the x-y distance, `dz` is the absolute difference
in z, and `d3` is the full distance between the two points. Neither convention
minimizes `dz` separately. For example, if the track is 1 mm away in x-y and
3 mm away in z at its transverse closest point, the `_aleph` columns report
unsigned values of 1 mm for `dxy` and 3 mm for `dz`. The 3D search can choose a different
point if getting closer in z more than offsets getting farther away in x-y.
Signs are assigned afterward.

For ALEPH input, both definitions are saved for jet constituents and for the
event's reconstructed candidates. For example, `reco_cand_signed_dxy` and
`reco_cand_signed_dxy_aleph` use the same tracks and reference but different
distance and sign rules. The `_aleph` uncertainties also include the
[`fm-data`](https://github.com/HEP-KBFI/fm-data) beam-width correction.
The merge stage keeps one column for each selected feature, as specified by
`aleph_ip_convention`. FCC input does not write any `_aleph` columns.

`event_has_vertex` indicates whether a primary vertex was reconstructed. In
ALEPH Parquet, `event_vertex_*` stores its coordinates (zero when missing),
and `event_ref_*` stores the separate reference used for the impact parameters.
`ClassBitset` copies the event's EDM4hep classification words as a list of
`uint32` values on each jet row. No event selection is applied to these bits.
ALEPH can compute impact parameters without a reconstructed primary vertex.
Positions and distances are in mm.

## Running the workflow

On the cluster the whole pipeline is one command:

```bash
source .venv/bin/activate
snakemake --profile ntupelizer/config/slurm
```

That is the entire operation. Snakemake works backwards from `rule all`, figures
out what is missing and drives it to completion on its own: stage 1 goes to
SLURM as one `sbatch` per batch of `files_per_job` ROOT files, and stages 2–4
run on the login node (they are declared `localrules`, being cheap next to the
ntupelization). Every job enters the container by itself, so there is nothing
else to load or activate.

The driver process must stay alive for the whole run, so start it inside `tmux`
or `screen` on the login node.

Dry-run first — it costs seconds and shows the whole plan:

```bash
snakemake --profile ntupelizer/config/slurm -n      # what would run
snakemake --profile ntupelizer/config/slurm -n -p   # ... and the exact commands
```

The profile in `ntupelizer/config/slurm/config.yaml` submits to partition `main`
with `--mem` and `--time` taken from each rule's `resources:`, retries a failed
job once (`restart-times: 1`), sets no ceiling on concurrent jobs
(`jobs: unlimited`), and polls job state through
`ntupelizer/scripts/slurm_status.py` rather than by parsing `sbatch` output.
Logs land in `logs/slurm/<rule>_<wildcards>_<jobid>.{out,err}`.

**Without SLURM**, everything on the current machine:

```bash
snakemake -j12    # 12 parallel jobs
```

### Resuming and re-running

Re-running the same command resumes: anything whose output already exists is
skipped. Since the per-batch Parquets under `temp_dir` are kept rather than
deleted, an interrupted run picks up at the batch it died on, and stages 2–4 can
be replayed without touching stage 1 at all.

```bash
# after a crash or Ctrl-C, Snakemake leaves the directory locked
snakemake --unlock

# redo the merge/split of one dataset (e.g. after changing chunk_size):
rm <output_dir>/.markers/z_train.chunks <output_dir>/.markers/z_test.chunks
snakemake --profile ntupelizer/config/slurm

# force one rule to re-run regardless of timestamps
snakemake --profile ntupelizer/config/slurm -R compute_weights

# build one target only
snakemake --profile ntupelizer/config/slurm <output_dir>/weights/sig_weights.npy
```

Deleting an individual chunk `.parquet` does *not* trigger a rebuild — the merge
stage declares marker files, not chunks (see above), so delete the marker.

### Test runs on a subset

`ntupelizer/config/workflow_test.yaml` runs the same pipeline over a slice of the
inputs, using the `file_list` input mode and its own `output_dir`/`temp_dir` so
it cannot collide with a production run. Build the lists as described in that
file's header, then:

```bash
snakemake --configfile ntupelizer/config/workflow_test.yaml -n
snakemake --configfile ntupelizer/config/workflow_test.yaml --profile ntupelizer/config/slurm
```

## ALEPH data

This repository can process ALEPH EDM4hep ROOT files into training Parquet
ntuples using the same pipeline as FCC. In
[the ALEPH workflow config](ntupelizer/config/workflow-aleph.yaml), set your input
paths and add `edm_source: aleph` at the top level to select the ALEPH reader.
Select that config with `--configfile ntupelizer/config/workflow-aleph.yaml`.

For the separate ALEPH ntuple production workflow, see
[aleph-sim](https://github.com/HEP-KBFI/aleph-sim).

## Misc

### Rare decay mode

`DecayProductNtupelizer` writes two extra per-jet columns for the tau daughter
(ParTauDETR) dataset, computed during ntupelization like every other column:

- **`gen_jet_tau_vis_daughter_pdgs_rare`** — the visible daughter PDGs, expanded
  the same way as `gen_jet_tau_vis_daughter_pdgs` except that a K⁰_S is kept as
  one daughter (310) instead of being replaced by its pions. A tau decays to the
  flavour state K⁰ (311), which the generator always writes out as either K⁰_S or
  K⁰_L, so with `replace_intermediate_mesons: true` (the default) the list holds
  310 or 130, never 311. With `replace_intermediate_mesons: false` nothing is
  expanded, so the list is the tau's immediate daughters and holds 311, η, ω, …
  as they are. K⁰_S decays inside the tracker (cτ = 26.8 mm) and is
  reconstructible as a V0; K⁰_L is final-state anyway. The list is not
  index-aligned with the daughter p4s/charges.
- **`gen_jet_tau_decaymode_rare`** — the decay mode classified from that list
  into the twelve most common hadronic tau decays, 16 for a leptonic decay, or
  15 ("other"). −1 marks a jet with no matched tau, as for
  `gen_jet_tau_decaymode`. Leptonic taus are dropped from the dataset by default
  and only appear with `include_leptonic_tau_decays: true` (see Configuration).
  That switch acts on the signal sample only: background still loses every jet
  with a gen or reco e/mu, so with it on, "the jet contains a lepton" identifies
  signal outright. Use it for decay-mode studies, not for tau-vs-jet training.

The classifier is `classify_rare_decay_mode` in `ntupelizer/tools/tau_decaymode.py`,
so ml-tau-model can reuse it. The class id is the frequency rank; fractions were
measured on 200k signal jets (with the earlier, K⁰_S-expanding daughter list, so
classes 6 and 10 now gain the K⁰_S decays that used to fall elsewhere):

| class | decay mode | fraction |
|------:|------------|---------:|
| 0  | π⁰ π       | 3.94e-1 |
| 1  | π          | 1.75e-1 |
| 2  | 3π         | 1.41e-1 |
| 3  | 2π⁰ π      | 1.37e-1 |
| 4  | π⁰ 3π      | 6.69e-2 |
| 5  | 3π⁰ π      | 1.50e-2 |
| 6  | π K⁰       | 1.37e-2 |
| 7  | K          | 1.13e-2 |
| 8  | 2π⁰ 3π     | 6.65e-3 |
| 9  | π⁰ K       | 6.46e-3 |
| 10 | π⁰ π K⁰    | 6.16e-3 |
| 11 | 2π K       | 5.43e-3 |
| 15 | other      | 2.22e-2 |

How daughters are counted:

- **Neutral kaons are one species.** 310, 130 and 311 all count as "K⁰", so a
  π K⁰ decay is class 6 whether the K⁰ became a K⁰_S or a K⁰_L. The daughter
  list keeps the S/L distinction for anyone who needs it.
- **Single-kaon modes are the charged kaon**, 321.
- **Photons and neutrinos are ignored**, so a radiative decay (`γ π⁰ π`) lands in
  its parent's class, matching `gen_jet_tau_decaymode` and how PDG treats tau
  radiative modes (indented sub-modes of the parent, defined only relative to a
  photon energy cutoff).
- **Intermediate resonances are counted through their decay products**, since
  the list is expanded before classification: π ω (ω → π⁺π⁻π⁰) is class 4,
  π η (η → 3π⁰) is class 5, and K*⁻ → K⁰ π⁻ is class 6. The exception is
  η → γγ, which the expansion keeps as one 221.
- **Any daughter no target asks for makes the tau "other"** — a surviving η
  (221), an electron next to hadrons, a K K⁰ pair, … — rather than being
  silently skipped. Final states that match no target (e.g. 3π 3π⁰) are
  "other" too.

## Repository structure

```
Snakefile                          # config, includes and `rule all` only
rules/                             # one file per stage, included by the Snakefile
  common.smk                       # shared config, derived constants, path helpers
  ntupelize.smk                    # stage 1
  weights.smk                      # stage 2
  merge_split.smk                  # stage 3 (one rule generated per dataset)
  validation.smk                   # stage 4
ntupelizer/
  config/
    workflow-base.yaml             # shared workflow defaults
    workflow-fcc.yaml              # FCC dataset paths and output dirs
    workflow-aleph.yaml            # ALEPH dataset paths and output dirs
    workflow_test.yaml             # same, for a subset test run
    podio_root_ntupelizer.yaml     # EDM4HEP/PodioROOT ntupelizer config (Hydra)
    weighting.yaml                 # (p, theta) binning for the weight matrices
    slurm/config.yaml              # Snakemake SLURM profile
    slurm/jobscript.sh             # cluster jobscript template
  scripts/
    ntupelize.py                   # stage 1 entry point (Hydra)
    concat_batch.py                # stage 1: concatenate one batch's per-file parquets
    merge_files.py                 # stage 3 entry point (merge/split/weight/chunk)
    compute_weights.py             # stage 2
    apply_weights.py               # standalone: re-weight existing chunks
    validate_ntuples.py            # stage 4
    slurm_status.py                # Snakemake cluster-status helper
  tools/
    ntupelizing.py                 # PodioROOTNtuplelizer / EDM4HEPNtupelizer
    clustering.py                  # reco and gen jet clustering (FastJet)
    matching.py                    # reco↔gen jet matching
    gen_tau_info_matcher.py        # MC tau decay-mode and visible p4 extraction
    particle_filters.py            # reco and MC particle selection
    lifetime.py                    # track impact-parameter / lifetime variables
    tau_decaymode.py               # decay mode classification
    weight_tools.py                # (p, theta) reweighting utilities
    general.py                     # shared helpers and DUMMY_P4_VECTOR
sim/                               # Generation and simulation scripts
  cld/                             # CLD detector simulation (FCC-ee)
    CLDConfig/                     # Submodule for CLD configuration
    run_sim.sh                     # SLURM script for CLD gen-sim-reco
  clic/                            # CLIC detector simulation
    CLICPerformance/               # Submodule for CLIC configuration
    run_sim.sh                     # SLURM script for CLIC gen-sim-reco
```

## Simulation

Standalone scripts for generating EDM4HEP/PodioROOT files using **Key4hep** are provided in the `sim/` directory. These scripts handle the full generation-simulation-reconstruction chain:
1. **Generation** — Pythia8 events
2. **Simulation** — Geant4 via `ddsim`
3. **Reconstruction** — Detector-specific reconstruction (Gaudi-based)

The simulation scripts are designed to run as SLURM jobs and require access to `/cvmfs/sw.hsf.org`.

### CLD Simulation (FCC-ee)
```bash
cd sim/cld
sbatch run_sim.sh <sample_name> <seed>
```
Sample names (e.g., `p8_ee_Z_tautau_ecm91`) correspond to Pythia cards in `sim/cld/CLDConfig/pythia/`.

### CLIC Simulation
```bash
cd sim/clic
sbatch run_sim.sh <sample_name> <seed>
```
Sample names (e.g., `p8_ee_qq_ecm380`) correspond to Pythia cards in `sim/clic/pythia/`.

## Container

All heavy processing runs inside an Apptainer container:

```
/home/software/singularity/pytorch.simg:2025-09-01
```

No manual setup is needed, but it is worth knowing how it is wired, because it is
not Snakemake's built-in container support. There is no `container:` directive
and no `--use-singularity`: `rules/common.smk` builds an `apptainer exec …`
command prefix once, passes it to each rule as `params.container`, and every rule
prefixes its command with it by hand. The container is therefore entered per
*command*, not per job, and Snakemake itself is unaware of it.

On the cluster that makes three layers: `sbatch` runs the jobscript on the host,
the jobscript re-invokes Snakemake in worker mode for that one target, and the
rule's shell block then calls `apptainer exec python …`. This is why the driver
venv lives on the host and needs only Snakemake, while the scientific stack only
ever has to exist inside the image.

`run.sh` in the repository root is a separate manual wrapper around the same
image, for running a script by hand outside the workflow. The
Snakemake workflow does not use it, and the two set different bind mounts.
