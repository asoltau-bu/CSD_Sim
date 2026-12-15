# CSD model: data to pull at home

Nov 30, 2026 · @Alex

## Priority 1: SCN5A vs other Nav α, per cell type

Pull per-cluster expression of SCN5A and the other Nav α genes in human cortex, then compute SCN5A / (SCN1A + SCN2A + SCN3A + SCN8A) for E, PV, SST and VIP. Bulk human cortex SCN5A is only about 0.7–2.3 nTPM, and Protein Atlas lists it as low cell-type specificity, so expect small ratios.

| Dataset | What to download | Why |
| --- | --- | --- |
| [Allen Human MTG, SMART-seq v4](https://knowledge.brain-map.org/data/M3KONFBCWW5CH7QFLFV/summary) | Per-cluster expression table (15,928 nuclei; 45 inhibitory, 24 excitatory types) | Best-annotated human cortical types; full-length reads |
| [Human Cortical Cell Atlas v1.0 (CELLxGENE)](https://data.humancellatlas.org/hca-bio-networks/nervous-system/atlases/cortex-v1-0) | IT-excitatory and MGE-interneuron superclusters, 8 cortical regions | Large cell counts; checks MTG against other areas |
| [Siletti 2023 via Allen ABC Atlas](https://alleninstitute.github.io/abc_atlas_access/descriptions/WHB-10Xv3.html) | Only if the two above are not enough (70 GB) | Same data Protein Atlas uses |
| [Protein Atlas SCN5A brain page](https://www.proteinatlas.org/ENSG00000183873-SCN5A/brain) | Bulk cortical nTPM | Sanity check on absolute level |

- [ ] Genes: SCN5A, SCN1A, SCN2A, SCN3A, SCN8A (optional: SCN1B–SCN4B)
- [ ] Groups: E = L2/3, L4, L5 and L6 excitatory types; PV = PVALB clusters; SST = SST clusters; VIP = VIP clusters
- [ ] Extra: [CGE NDNF SCN5A cluster](<https://www.cell.com/cell-genomics/pdfExtended/S2666-979X(22)00027-1>) named for SCN5A as a marker; check whether it is your VIP or LAMP5 group
- [ ] Per group: mean CPM per gene, % of cells with SCN5A > 0, and the ratio above
- [ ] Excitatory only: repeat per layer, for the layer weighting

RNA ratio is not current ratio, so treat it as an upper-bound prior for the SCN5A share of gNa.&#32;

**Use predicted stand in ratios for now for preliminary data!**

## Priority 2: human cortical connectivity

You need connection probability and unitary synaptic strength for each pre/post pair of layer and cell type (E, PV, SST, VIP), from human tissue where it exists. The citations below are the papers on your slide plus ones I recall from memory, so confirm titles and links when you pull them.

| Source | Pull | Status |
| --- | --- | --- |
| Campagnola et al. 2022 (slide) | Connection probability vs distance, by pre/post class, human and mouse; unitary PSP amplitude, latency, short-term plasticity | On your slide; find the Allen Synaptic Physiology data release |
| Jiang et al. 2015 (slide) | Laminar and cell-type connectivity rules (mouse); use for any pair with no human data | On your slide |
| Seeman et al. 2018 | Human and mouse L2/3 recurrent excitatory connectivity | From memory; confirm |
| Hodge et al. 2019 | Human cell-type taxonomy, to match types to the 4 classes | From memory; confirm |
| Pospischil et al. 2008 (slide) | Not connectivity; the E/PV/SST cell-type definitions (see Priority 4) | On your slide |

- [x] Table: connection probability for each of the 20×20 type-by-layer blocks, or the coarser class blocks you can source

**I HAVE ATTACHED THIER SUPPLEMENT WITH TABLE IN CHAT and the whole paper**

- [ ] Distance falloff: length constant or Gaussian width per class pair (USE difference of gaussians)
- [ ] Unitary EPSP/IPSP amplitude and decay τ per pair, to set AMPA and GABA conductances
- [ ] Short-term plasticity (depressing or facilitating) for E→PV, E→SST, VIP→SST
- [ ] Mark every pair that is mouse-only so the model can flag it

## Priority 3: layer composition (5 layers)

The model's 100 neurons need a per-layer count and an E/PV/SST/VIP split. The placeholders in the plan (L1/2 16, L3 22, L4 18, L5 24, L6 20) are mine, not sourced, so replace them with real proportions.

- [ ] Human cortical layer thickness for L1/2, L3, L4, L5 and L6 (fractions of total depth)**In the study by Demirci and Holland (2022), the average cortical thickness across 501 neurotypical adult human subjects (ages 7–64 from the ABIDE-I dataset) is 2.71 ± 0.8 mm (with literature benchmarks cited around 2.5–3 mm, or 2.44 ± 0.10 mm and 2.6 mm in prior reference studies, and typical non-artifactual limits often cited between 1.6 and 4 mm, broadened to 0.5 and 5 mm in their pipeline).**
- [ ] Neuron density by layer in human cortex (Allen Human Brain Atlas or BigBrain-derived)
- [ ] E vs inhibitory fraction per layer from MTG snRNA-seq counts (same Allen MTG table as Priority 1)
- [ ] PV / SST / VIP / LAMP5 split of the inhibitory cells per layer
- [ ] Check against the spatial data: [VIP and LAMP5/PAX6 peak in supragranular layers; SST and PVALB peak around the granular layer](https://www.nature.com/articles/s42003-021-02517-z)
- [ ] Decide where LAMP5/PAX6 cells go, since the model only has E, PV, SST and VIP

Output: a 5×4 table (layer × E, PV, SST, VIP) of fractions plus a relative-density vector.

## Priority 4: HH and CSD parameters

The HH side comes from Pospischil 2008 and the K⁺ field from Kager, Wadman and Somjen 2000, both on your slide. Targets for the wave come from the migraine literature.

- [ ] Pospischil et al. 2008: parameter tables for RS (E), FS (PV) and LTS (SST) cells: gNa, gK, gM, leak, VT, Cm, area. VIP will be an RS variant
- [ ] Kager, Wadman and Somjen 2000: K⁺ buffer rates k₁ and k₂, buffer capacity, glial uptake, Na/K pump kinetics, extracellular volume fraction, diffusion coefficient
- [ ] Persistent Na and NMDA-type conductances used for ignition in their model, since the point neurons need a positive-feedback route
- [ ] Target front speed: [2–5 mm/min for the migraine aura wave](https://www.jci.org/articles/view/208001)
- [ ] Target \[K⁺\]ₒ peak and duration during spreading depolarization (from the same or a CSD review)
- [ ] Interneuron-initiated CSD precedent: [Nav1.1 gain of function drives CSD through GABAergic interneurons](https://www.jci.org/articles/view/142203/pdf), useful for judging how PV/SST SCN5A changes should behave
- [ ] Per-neuron membrane area vs extracellular volume, to set the K⁺ release scaling

Any number I recall without a page in front of me stays in the parameter file marked as approximate.

## Priority 5: SCN5A mutant biophysics

The loss-of-function and gain-of-function table you wrote gives the direction of each change. Pull published patch-clamp values so the model uses real magnitudes instead of round numbers.

| Parameter | Brugada (LoF) | LQT3-type (GoF) | Pull from papers |
| --- | --- | --- | --- |
| Peak Iₙₐ density | Down | Same or up | % of wild type |
| Activation V½ | Right shift | Left shift | mV shift and slope |
| Inactivation V½ | Left shift | Right shift | mV shift and slope |
| Fast inactivation τ | Faster | Slower | ms at a stated voltage |
| Late / persistent current | Unchanged | Up | % of peak |
| Recovery from inactivation | Slower | Faster | τ in ms |

- [ ] 3–5 well-characterized variants per class, recorded in HEK293 or tsA-201 cells, with the wild-type control in the same paper
- [ ] [Nav1.5 gene and protein review](https://pmc.ncbi.nlm.nih.gov/articles/PMC6636349/) for baseline wild-type kinetics
- [ ] [Brain Nav1.5 splice variants](https://pubmed.ncbi.nlm.nih.gov/29207052/): check whether neonatal-type variants shift the wild-type baseline for neurons
- [ ] [Nav1.5 at the axon initial segment of lateral septum neurons](https://www.nature.com/articles/s41380-026-03453-2): mouse, but it supports putting the SCN5A pool where spikes start
- [ ] Pick which variants map to the migraine question in your title, since the table above is about heart phenotypes

## Where each number goes in the MATLAB file

Every pulled value lands in the parameter block at the top of the model, so you edit numbers there and nothing else.

| Data | Variable | Shape |
| --- | --- | --- |
| Layer cell counts | `P.layerN` | 1×5 (L1/2, L3, L4, L5, L6), sums to 100 |
| E/PV/SST/VIP split per layer | `P.typeFrac` | 5×4 |
| Connection probability | `P.connP` | 20×20 by (layer, type) |
| Distance falloff | `P.connSigma` | 4×4 by (post type, pre type) |
| PSP amplitudes | `P.synW` | 4×4 by type |
| SCN5A share of gNa | `P.scn5aFrac` | 1×4 by type |
| Layer weighting of that share | `P.scn5aLayerW` | 1×5 |
| Fraction of SCN5A pool that is mutant | `P.mutFrac` | scalar |
| Mutant shifts and late current | `P.mut` | struct: peakScale, dVact, dVinact, tauInactScale, lateFrac, recScale |
| HH parameters per type | `P.hh` | struct of 1×4 vectors (E, PV, SST, VIP) |
| K⁺ diffusion, buffer, pump, glia | `P.k` | struct |

The first draft of `csd_hh_model.m` uses placeholder values for all of these, flagged `% PLACEHOLDER`, until the pulls above replace them.

## First runnable draft: parameter choices

`csd_hh_model.m` now runs wild type and a 0.5× peak-Na variant from a one-off K⁺ perturbation, then plots top-down K⁺, excitatory and inhibitory Vm. I tested the same logic in a Python copy, where a wave propagated at 3.9 mm/min; the MATLAB file itself is not yet run.

| Item | Value | Why |
| --- | --- | --- |
| Cortical thickness | 2.71 mm | Demirci and Holland 2022, from your note; used only for layer depth in plots |
| Connection probability | E→E 0.10, E→I 0.25, I→E 0.19, I→I 0.14 | Campagnola supplement, human matrix (Fig S5A); layer pattern from the same matrix |
| SST and VIP connections | Mouse L2/3 pattern rescaled to those human means | No human subclass data, so these pairs are mouse-only |
| Distance falloff | Difference of Gaussians, centre 130 µm, surround 260 µm, surround weight 0.2 | Your pointer; 130 µm is the human fixed σ in the supplement; the surround is my guess |
| Range ×4, amplitude calibrated to in-degree 10 | Mean in-degree 10 | 100 cells on 4 mm² would have almost no connections at 130 µm |
| Synaptic strength | E→E 0.0039, E→I 0.0095, I→E 0.0067, I→I 0.0060 mS/cm² | Human 90th-percentile PSPs (about 0.45, 1.1, 0.55 and 0.5 mV, Fig S5B) converted to conductance; the IPSP driving force is taken at the −55 mV holding potential |
| Short-term plasticity | E→E nearly flat; all other pairs depressing, recovery 500 ms | Paired-pulse indices in Fig S5B |
| Layer counts and E/PV/SST/VIP split | 16/22/18/24/20 and my placeholder fractions | Not pulled yet |
| SCN5A share of gNa | E 2%, PV 2%, SST 3%, VIP 8%, layer weights 1.5, 1, 1, 1.2, 1.2 | Stand-ins per your note; VIP highest because SCN5A marks a CGE NDNF cluster; bulk cortex expression is low |
| Mutation tested | 0.5× peak current on the whole SCN5A pool | Your request; this lowers a cell's total Na⁺ current by only about 1–6% |
| HH parameters | Pospischil-style RS, FS and LTS, approximate | Not pulled yet |
| K⁺ block | Extracellular fraction 0.09, buffer capacity 40 mM, glial uptake 0.002 mM/ms, kernel σ 0.2 mm, D 7.7×10⁻⁷ mm²/ms | Tuned in the Python copy until the front ran at about 4 mm/min; I did not retrieve Kager's published buffer values, so these are not from the paper |
| Perturbation | 50 mM K⁺ disc, radius 0.25 mm, corner (0.2, 0.2) mm, applied once | Your request: no clamp after the start |

**Python-copy results.** Front speed was 3.90 mm/min for wild type and 3.84 with 0.5× Na⁺ on the stand-in shares. A 5× larger SCN5A share gave 3.56 mm/min, about 9% slower, so the effect grows with the share of altered channels. K⁺ stays above 50 mM after the wave passes: recovery is not modelled well yet.
