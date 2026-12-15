# CSD model: data sources, modelling decisions and variables

Dec 14, 2026 · @Alex · replaces "CSD model data to pull at home.md" (Nov 30) as the working reference

The model is 100 Hodgkin–Huxley point neurons in 5 layers (L1/2, L3, L4, L5, L6) and 4 types (E, PV, SST, VIP). The neurons are coupled through synapses and through extracellular K⁺ and Na⁺ on a 2D sheet. Inside the fast Na⁺ current there is an SCN5A (Nav1.5) pool whose properties can be altered. The question is how SCN5A changes affect the front speed of cortical spreading depression (CSD).

Code: `csd_model.py` (model), `csd_gui.py` (GUI) and `tests/` (test scripts). Source data: `data/` (section 2.7). The pre-Kager draft is kept as `csd_model_backup.py` / `csd_gui_backup.py`. Source tags used below and in the code:

| Tag | Source | Used for |
| --- | --- | --- |
| [P] | Pospischil et al. 2008, *Biol Cybern* 99:427–441 (`s00422-008-0263-8.pdf`) | Membrane currents for each cell type |
| [K] | Kager, Wadman & Somjen 2000, *J Neurophysiol* 84:495–512 (PDF in folder) | Ion concentrations, pump, leaks, glial buffer, INa,P, IK,A, NMDA |
| [S] | Campagnola et al. 2022, supplement | Connection probability, PSP sizes, short-term depression |
| [N] | Nicholson & Syková 1998 | Extracellular diffusion and tortuosity |
| [D] | Demirci & Holland 2022 | Cortical thickness, 2.71 mm (used only for layer depth) |
| [H] | [Human Protein Atlas](https://www.proteinatlas.org/humanproteome/single+cell/single+nuclei+brain/data) single-nucleus brain data (Siletti et al. 2023, *Science*), downloaded Dec 14, 2026 | SCN5A share of gNa per type |
| [C] | [CELLxGENE gene expression](https://cellxgene.cziscience.com/gene-expression), human, all datasets, downloaded Dec 14, 2026 | SCN5A cross-check (lower bound) |
| [L] | Fang et al. 2022 ([doi:10.1126/science.abm1741](https://doi.org/10.1126/science.abm1741)); Alonso-Nanclares et al. 2008 ([doi:10.1073/pnas.0803652105](https://doi.org/10.1073/pnas.0803652105)); Choi et al. 2006 ([doi:10.1002/cne.20849](https://doi.org/10.1002/cne.20849)) | Cell-type split; neuron density per layer; layer thickness |
| [T] | [Migraine aura front speed, JCI](https://www.jci.org/articles/view/208001) | Target front speed, 2–5 mm/min |
| [A] | Project choices | SCN5A mutation settings |
| [G] | Guess or calibration, not from a source | Marked so it can be replaced |

## 1. How the model got here

1. **Draft (Nov 30).** The draft was written in MATLAB (`csd_hh_model.m`) and tested in a Python copy. It used approximate Pospischil-style cells and placeholder K⁺ handling: extracellular fraction 0.09, buffer capacity 40 mM, glial uptake 2 mM/s, a bath clearance term and a homeostatic correction. A one-off 50 mM K⁺ disc started a wave at 3.90 mm/min (wild type) and 3.84 mm/min (0.5× SCN5A peak current). **K⁺ stayed above 50 mM behind the front, so the tissue never recovered.**
2. **Infrastructure.** The model moved to Python. The time loop is compiled with numba, and parameter variants run in parallel processes. This gave about a 5× speed-up, with results identical to the original code (front speed 3.225 vs 3.220 mm/min).
3. **External input.** The draft had no input, so no cell fired. Poisson synaptic input was added to L4 E cells (section 2.1).
4. **Diagnosis of the draft wave.** Ignition was positive feedback: [K⁺]ₒ rose, firing increased, more K⁺ was released, and cells ended in depolarization block. Removing either gNa or gNaP abolished the wave. The non-recovery came from bistability. Once the tissue was depolarized, release (4.2 mM/s) exceeded the saturated glial uptake (1.9 mM/s) plus bath clearance (2.4 mM/s), so [K⁺]ₒ settled near 52 mM.
5. **Ground-truth rebuild.** Every neuron was rebuilt as a Pospischil cell type with Kager's ion handling (section 2.2), and the terms that are in neither paper were removed (section 2.3).
6. **Single-cell Kager reproduction (shelved).** A soma+dendrite copy of Kager's cell (`kager_cell.py`, `kager_gui.py`, `kager_script.py`) did not reproduce Kager's Figs 3–9. After a stimulus it stayed depolarized near −50 mV, driven by INa,P in the lumped dendrite. Work stopped there, and the project now uses point neurons only.
7. **The buffer problem and K⁺ clearance** (sections 2.4–2.6). This is still in progress.
8. **SCN5A expression sourced** (section 2.7). The stand-in shares (2–8% of gNa) were replaced by measured values 6–13× lower.
9. **Layer composition sourced** (section 2.8). Neurons per layer and the E/PV/SST/VIP split come from human cortex data in place of placeholders.
10. **Loop-gain fixes (Dec 14; first version, superseded in part by item 11).** Analysis of why the rebuilt model ignited spontaneously and ran fast, compared with the draft: the ECS gain cE (mM/s of [K⁺]ₒ per µA/cm² of net K⁺ efflux) was 2.5 vs the draft's 0.31; nothing damped small [K⁺]ₒ rises (the Kager buffer is off below ~12 mM, Hill-2 uptake has zero slope at rest); and with `fixFrac` 0 the leak was ~75% K⁺, so V tracked [K⁺]ₒ about 2× more than in the draft. Changes:
    - `SVi` = Kager soma S/V, 1586/2160 = 0.734 µm⁻¹ (point neuron = soma), cE 0.51. `Btot` scaled with it, 25 → 5 mM (Btot/cE kept).
    - `fixFrac` per type, Kager's 20/29 for all four (solvable for VIP with current parameters; largest solvable 0.89). K⁺ leak ~25% of gleak; pump ~2.5× weaker.
    - Glial uptake Hill exponent `k.upHill` = 1 (was 2): damping Vup/Kmup = 0.5/s near rest.
    - Front detection: crossings counted only after `stimT0`, and the speed fit uses only crossings connected to the disc. Seeds 2–3's speeds of 0.41 and −0.59 mm/min were artefacts of earlier spontaneous crossings.
    - Not done: balancing leak and pump under the mean drive. With the mean drive conductance included (L4 E: 1000 Hz × 1 nS × 2 ms ≈ 0.017 mS/cm², about gleak), driven E and VIP cells have no rest below threshold, so the algebraic balance has no solution. A calibration run would be needed (drive on, [K⁺]ₒ clamped at 3.5 mM, measure each cell's mean Na⁺/K⁺ flux, set Imax).
11. **Driven pump calibration and Na⁺ slow inactivation (Dec 14, tests t11–t16).**
    - Kager's 0.69 fixed-leak share weakened the pump ~2.5×; invaded cells never recovered and baseline firing drifted to zero (t11). `fixFrac` back to 0.
    - **Pump calibration under drive** [G]: a frozen pre-run (drive on, concentrations and grid at rest) measures each neuron's Na⁺ influx; Imax is solved so the pump carries it at resting [Na⁺]ᵢ (secant, because a larger pump hyperpolarizes the cell and lets less Na⁺ in). Controls are now flat: no [Na⁺]ᵢ drift, no start-up burst, so `rampT` is 0 and the trigger is at 30 s.
    - **Why tissue never recovered**: Pospischil's Traub–Miles INa,T has a window current of about 3% of gNa at −30 mV, so every cell has a second stable state near −22 mV even at resting ion levels. After a wave the cells stay there. The draft's [K⁺]ₒ stuck at 52 mM was probably the same trap.
    - **INa,T slow inactivation** [G] (`naSlow`: V½ −55 mV, k 5 mV, τ 40 s) removes that state. With τ 2–5 s there is no wave; with 20–40 s the wave spreads and the tissue recovers. The literature range (V½ −50 to −65 mV, seconds to tens of seconds) still needs checking. This may also matter for SCN5A: Nav1.5 slow inactivation differs from the neuronal Navs.
    - Kager's NMDA conductance (0.1 mS/cm²) has no visible effect next to Pospischil's currents.
    - Clearance: Vup 0.5 mM/s, tauBath 90 s.
    - **Result (t16, seeds 1–3, NG 64):** no spontaneous waves; a full-sheet wave at 2.0–2.6 mm/min; peak [K⁺]ₒ about 87 mM, cleared about 1.5 min after the wave, undershooting to 2.0 mM; [Na⁺]ᵢ peaks about +20 mM and is +10–12 mM at 300 s; E firing is depressed for the rest of the run.
    - **Open issues:** far tissue (>1.3 mm) ignites almost together because 100 neurons on 4 mm² is coarse; the [K⁺]ₒ undershoot and the firing depression last longer than 4 min; peak [K⁺]ₒ is above the usual 30–60 mM.
12. **Post-wave hyperpolarization outside L4, and a KCC2 change (Dec 15).**
    - **Problem:** after the wave, the mean Vm of every layer except L4 settles well below its pre-stimulus level, and E firing does not come back.
    - **Evidence (already-saved `tests/t16_final.pkl`, analysed Dec 15, no new runs):** KCl runs, pre-stimulus vs last 30 s of 300 s: L1/2, L3, L5, L6 fall 12–15 mV (about −66 → −78 to −81 mV); L4 falls 4–5 mV (−61 → −66). [K⁺]ₒ undershoots to about 2.0 mM from ~150 s and stays there; [Na⁺]ᵢ is 18–22 mM outside L4 and ~13 mM in L4. In the control runs (no wave) no layer falls (all +0.1 to +0.5 mV, L4 +2.7) and [K⁺]ₒ drops only 0.02 mM.
    - **Likely cause:** the Na⁺ loaded during the wave. The pumps (cubic in [Na⁺]ᵢ) run hard, adding outward current and taking K⁺ from the extracellular space faster than the bath (τ 90 s) and the open edges return it; the glial store does not refill below Ko0. [K⁺]ₒ at 2.0 mM makes EK about 15 mV more negative, which through the mostly-K⁺ leak accounts for roughly 11 mV of the drop. L4 is protected because its E cells' drive conductance (about equal to their leak) holds their Vm up, and their pumps, sized for the driven Na⁺ load, clear [Na⁺]ᵢ faster. A [K⁺]ₒ undershoot and post-wave depression are seen experimentally, but here they are larger and longer than expected. Not fixed yet.
    - **KCC2 change [G, not in either paper], made before this evidence was checked:** GABA-A current changes V, but Cl⁻ is not tracked, so at steady state its charge was carried by a net K⁺ uptake into inhibited cells. The kernel now adds `gI (V − Egaba)` to each cell's K⁺ flux (`IK += gI[i] * (vnew - Egaba)` in `_kernel`), as KCC2 extrudes Cl⁻ 1:1 with K⁺ without net charge; V is unchanged. Switch: `kcc2` (1 on, the default; 0 off), also in the GUI under "KCC2 - NOT in Kager/Pospischil". This is physiologically correct, but the control data show the drain it removes is only ~0.02 mM, so **it is not expected to fix the post-wave drop**. Untested.
    - **Glial K⁺ replenishment [G], setting `k.Vrel` (maximum release, mM/s; default 0.5, equal to `Vup`; 0 = off; GUI group "KCC2 and glial K⁺ supply"), Dec 15:** confirmed in the GUI that KCC2 alone leaves non-L4 layers low at ~175 s. The delayed glial uptake was clipped to zero below Ko0, so nothing but the bath refilled the undershoot. Now, below Ko0, the glia release K⁺ at Vrel·|ΔK|/(Kmup+|ΔK|) (same saturation as the uptake), as astrocyte Kir4.1 conducts both ways. The K⁺ comes from the large astrocyte pool (linked to the vasculature), not from the store Gl, so it is a K⁺ source. It acts only below Ko0, so the wave itself should be little affected; baseline [K⁺]ₒ may sit slightly higher.
    - **First check (`tests/q_glRepl0.txt`, `q_glRepl1.txt`; KCC2 on, 32 × 32 grid, 300 s, seeds 1–3):** release 0.5 mM/s (then a 0/1 switch) vs off. No spontaneous waves either way; speed 1.9–2.9 mm/min, reach 97–100%. End [K⁺]ₒ in KCl runs 2.19–2.22 vs 1.93–1.99 mM; non-L4 Vm −66 → −78 to −79 vs −79 to −80 mV; L4 −61.5 → −64 vs −65 mV; controls end at their start (−66 / −61 mV, [K⁺]ₒ 3.45–3.48). E firing back to 80% of control 57–82 s after the wave in both (control E rate only ~0.2 Hz). So at 0.5 mM/s the effect is ~1 mV: the cells' post-wave K⁺ re-uptake (refilling [K⁺]ᵢ lost during the wave) outpaces it. Larger `Vrel` values are to be tested in the GUI.
    - **Not done:** slow inactivation (τ 40 s) is not settled during the 12 s calibration passes, so active cells' pumps are sized slightly too large. This mainly causes a slow drift in L4 E firing. A fix was proposed (fast slow-inactivation time constant during the warm-up, carry the gate between passes and into the run) but not applied.

## 2. Modelling decisions

### 2.1 External drive
- **Input.** Poisson conductance events (rate, weight in nS, decay τ; optional DC in nA) go to L4 E cells by default. The target layers and types can be weighted per run.
- **Unit conversion.** This follows Pospischil, whose cells are cylinders with L = d. nS and nA are converted to per-area units using that membrane area.
- **Calibration.** 1000 Hz × 1 nS gives about 12 Hz in L4 E cells.
- **Background noise.** Separate from this input (`bgRate`, `bgW`).

### 2.2 Joining Pospischil and Kager
The two papers do not overlap, so these choices are documented in the `csd_model.py` docstring:
1. **Spike currents come from Pospischil only.** Kager's INa,T and IK,DR do the same job as Pospischil's per-type fits, and using both would count them twice.
2. **Kager-only currents use Kager's printed gmax as mS/cm².** These are INa,P 0.02, IK,A 0.1 and NMDA 0 (0.1 in Kager's SD runs). Scaling them by Kager's ratio to its own spike current gave gNaP about 1.1 mS/cm², which made SST cells fire with no input, so it was rejected.
3. **Leaks and pump are balanced for each cell type.** Kager says the leaks and pump were "set to achieve a stable membrane potential". The model does this at each Pospischil cell's resting potential:
   - net Na⁺ flux is zero;
   - net K⁺ flux is zero;
   - the total leak equals Pospischil's gleak.

   This gives a pump rate of about 4–13 µA/cm² by type (Kager: 13). As a cross-check, Kager's printed Na⁺:K⁺ leak ratio (2:7) is exactly what this balance gives at −70 mV. The fixed-leak share is `fixFrac` = 0 by default; Kager's printed share has no solution for the VIP cell. A constant term balances the Ca²⁺ current at rest, because neither paper models Ca²⁺ extrusion.
4. **Concentrations come from Kager.** At rest [K⁺]ₒ is 3.5, [K⁺]ᵢ 133.5, [Na⁺]ₒ 140 and [Na⁺]ᵢ 10 mM. This replaces Pospischil's fixed ENa and EK, which now follow the concentrations.
5. **Volumes come from Kager.** The extracellular volume is 0.15 of the cell volume. Concentrations are tracked using Kager's whole-cell surface-to-volume ratio, 3.64 µm⁻¹ (Table 1 totals).
6. **Driving force.** Channel currents are Ohmic with Nernst potentials, so Pospischil's firing is unchanged at rest. GHK can be switched on (`ghk` = 1).
7. **Cation channels carry both ions.** The current through AMPA, the Poisson input and NMDA is split between Na⁺ and K⁺ so that it reverses at 0 mV. GABA-A carries Cl⁻, which is not tracked; its Cl⁻ is taken to leave through KCC2 with an equal K⁺ flux, added to the K⁺ bookkeeping only ([G], section 1, item 12).
8. **Diffusion is the network's only addition to Kager's ion handling.** K⁺ and Na⁺ diffuse on the grid, corrected for tortuosity [N], with no-flux edges.

### 2.3 Removed because they are in neither paper
These were removed: glial Michaelis–Menten uptake, bath K⁺ clearance, the homeostatic intracellular correction, the subtraction of resting K⁺ release, a guessed Cl⁻ leak and a guessed INa,P. The VIP cell was a placeholder copy of the E cell; it is now Pospischil's RS-inhibitory cell (Fig 2b).

### 2.4 Stimulus types
All stimuli are applied in a disc, with radius, position, onset time and duration set by parameters:

| `k.stim` | Stimulus |
| --- | --- |
| −1 | Control: nothing in the disc changes |
| 0 | One-off K⁺ bolus (the draft's trigger) |
| 1 | KCl held at a set level for a set duration |
| 2 | Current injection into the neurons in the disc, as in Kager |
| 3 | Pump block (ouabain-like) |

### 2.5 The buffer problem
With all sourced values, **no stimulus starts a wave**. Kager's glial buffer (500 mM, switching on near 15 mM) takes up K⁺ far faster than the tissue releases it. Kager's single cell gets past it because its small, closed extracellular space saturates the buffer. In a sheet, diffusion and the surrounding tissue keep the buffer from filling.

| Test (40 mM KCl, 10 s, 0.5 mm disc) | Speed (mm/min) | Cells invaded | Recovered |
| --- | --- | --- | --- |
| Sourced values | none | 9% (disc only) | 84% |
| INa,P ×10, NMDA ×5, pump ×0.5, or GHK | none | 9–16% | 61–84% |
| Buffer 100 mM | 0.4, stalls | 18% | 75% |
| Buffer 50 mM | 1.6, stalls | 49% | 45% |
| Buffer 25 mM | 5.2, full sheet | 100% | 0% |
| Buffer off | 20, full sheet | 100% | 0% |

The trade-off with buffer size:
- **Smaller buffer:** the wave returns, but ordinary input-driven firing also starts waves on its own. These are often multifocal and usually begin at the VIP cells, which go into depolarization block at [K⁺]ₒ ≈ 6–7 mM.
- **Larger INa,P in E cells only:** Kager's route, where cells stay depolarized and fill the buffer. It gave no wave between 0.02 and 2 mS/cm². From 0.5 up, 84% of cells depolarized with no trigger, so this approach was dropped.

### 2.6 Optional K⁺ clearance (labelled NOT in either paper, OFF by default)
- **First attempt: the draft's clearance terms.** With buffer 25 mM, bath τ 10 s and uptake 10 mM/s, there were no spontaneous waves and the trigger started a wave at 7.8 mm/min that reached about half the sheet. Firing did not return. The cells had swapped about 9 mM K⁺ for Na⁺ ([Na⁺]ᵢ ≈ 19.5 mM), and the clearance had discarded that K⁺, so the pump held them silent at about −75 mV.
- **Baseline firing depends on [K⁺]ₒ.** In the paper-only model, baseline firing (about 2.8 Hz) relies on [K⁺]ₒ rising to about 9 mM under the input. With clearance on, it drifts towards 0.2 Hz.
- **Current design: delayed glial store.** Kager's buffer stays as the fast local buffer, at reduced capacity. A second store at each grid point takes up excess [K⁺]ₒ (`Vup`, `Kmup`) and returns it with time constant `tauRet`, so the neurons can pump it back in and K⁺ is conserved. The bath term (`tauBath`) stays available.
- **Status:** the sweep over this design (`tests/t4_glia.py`) has not been reported yet.
- **Goal:** no spontaneous waves, a triggered wave at 2–5 mm/min, firing back to normal about 60 s after the wave, and a control run with no change.

### 2.7 SCN5A share of gNa from expression data
The SCN5A share for each type is SCN5A / (SCN1A + SCN2A + SCN3A + SCN8A), taking RNA as a proxy for channel share. RNA is not channel density, so treat each share as an estimate, not a measured current.

**Human Protein Atlas [H], the source for the defaults.**
- **Data:** cerebral cortex clusters, pseudobulk nCPM per cluster.
- **Grouping:** clusters are pooled by HPA cell type: "forebrain excitatory" and "forebrain projection neurons" as E, "MGE derived interneuron" as PV/SST, and "CGE derived interneurons" as VIP.
- **Weighting:** by cluster cell count. HPA caps sampled clusters at 13,800 cells, so the weights are approximate.
- **Excluded:** the two "MSN-like" and "medium spiny" cortical clusters (c-34, c-35), likely contamination from basal ganglia tissue in the dissection.
- **No occipital split:** HPA pools all cortical dissections, visual cortex included. Bulk occipital SCN5A (1.7 nTPM; area striata 1.6) is close to cortex overall (2.3).

| Class | SCN5A (nCPM) | Other Navs (nCPM) | Share | Model type |
| --- | --- | --- | --- | --- |
| Excitatory | 2.5 | 1662 | 0.15% | E |
| MGE interneurons | 5.8 | 1772 | 0.32% | PV, SST |
| CGE interneurons | 13.5 | 1438 | 0.94% | VIP |
| Fibroblasts (not modelled) | 27.5 | 159 | 17% | none |

**Cluster detail.**
- **c-32 (MGE interneuron, 9,880 cells)** has the highest neuronal SCN5A in cortex: 42.8 nCPM, a 2.35% share. The other cortical MGE clusters are mostly below 0.2%.
- **CGE clusters c-3, c-5 and c-16** have shares of 1.4–2.0%.
- **Fibroblasts** have about 34 nCPM (cortex c-16) and 44 nCPM (amygdala c-18). Their share is high only because they make few Nav channels of any kind. They are likely meningeal or perivascular and not excitable. This could be a non-neuronal route for SCN5A in migraine, but it is outside the model.

**CELLxGENE [C], a cross-check.**
- **Measure:** the mean expression among expressing cells multiplied by the fraction of cells expressing the gene.
- **Detection:** SCN5A is detected in at most 0.5% of cells of any cortical neuron class.
- **Shares:** L2/3 IT 0.01%, L4/5 IT 0.11%, "pyramidal neuron" 0.19%, PV 0.02%, SST 0.01%, VIP 0.21%.
- **Positive control:** heart atrial myocytes in the same download have SCN5A at about 27× the other Navs combined, so the method does detect SCN5A where it is present.
- **Relation to HPA:** these values are a few times lower than HPA's, probably because of detection dropout in single cells. Treat them as a lower bound.

**What this means for the study.**
- **Peak current:** at measured shares, a change in SCN5A peak current alters a cell's total Na⁺ current by at most about 1%. CSD front speed is therefore predicted to be insensitive to SCN5A peak-current variants in cortical neurons.
- **Late current:** even a gain-of-function late current is small. At 0.15–0.94% share with 1% late current, it adds about 0.001–0.005 mS/cm², compared with Kager's INa,P of 0.02.
- **Sensitivity cases:** SCN5A effects are tested as sensitivity cases.
  - A share sweep up to the old stand-ins and beyond, to find the share needed for an effect.
  - A c-32-like MGE subgroup at 2.35%.
- **Layer weights:** set flat (1) because there is no layer-resolved data.

Files in `data/`:
- `HPA_brain_cluster_Nav_genes.tsv`: the five Nav genes, all 832 HPA clusters, taken from `rna_single_nuclei_brain_cluster.tsv.zip`.
- `HPA_brain_clusters_annotation.tsv`: cluster ID, cell type and cell count.
- `CELLxGENE_gene_expression_121426.csv`: the CELLxGENE export. The original zip is also in the project folder.

### 2.8 Layer composition
**Sources.** Each was checked against the published paper on Dec 14, 2026.
- **Fang et al. 2022, *Science* 377:56–62, [doi:10.1126/science.abm1741](https://doi.org/10.1126/science.abm1741). Human MTG/STG, MERFISH: the type split.** The paper reports that the human MTG and STG (white matter excluded) are "26% excitatory neurons, 11% inhibitory neurons, and 63% non-neuronal cells", which makes neurons about 70:30 E:I. Inhibitory neurons are "13% LAMP5, 26% PVALB, 30% SST, and 31% VIP".
- **Alonso-Nanclares et al. 2008, *PNAS* 105:14615–14619, [doi:10.1073/pnas.0803652105](https://doi.org/10.1073/pnas.0803652105). Anterior MTG, Brodmann area 21, 8 epilepsy-surgery patients: neuron density.** Table 1, neurons/mm³, women / men. The paper found no significant sex difference.

  | I | II | IIIa | IIIb | IV | V | VI |
  | --- | --- | --- | --- | --- | --- | --- |
  | 11.6k / 11.0k | 54.9k / 49.1k | 18.1k / 17.3k | 15.9k / 15.9k | 49.8k / 47.8k | 26.4k / 24.1k | 16.5k / 16.3k |

- **Choi et al. 2006, *J Comp Neurol* 495:53–69, [doi:10.1002/cne.20849](https://doi.org/10.1002/cne.20849). Parietal area hIP1: layer thickness.** Table 2 gives relative widths of layers II–VI as 8.4, 45.5, 7.4, 19.1 and 19.6% (left hemisphere). Layer I is not measured, so it is assumed to be 9% of the total [G]. The earlier draft of these notes credited this table to Caspers 2006; the table is from Choi 2006.

**How the table was built.**
- **Neurons per layer:** thickness fraction × relative density (density weighted by thickness, normalised to the cortex mean), scaled to 100 and rounded.
- **Inhibitory fraction per layer:** an estimate fitted to Fang's totals [G], with VIP/LAMP5 weighted towards the upper layers. It is highest in L1/2, because L1 is about 20% of those neurons and almost all inhibitory.
- **LAMP5/PAX6 cells are counted as VIP.** They share VIP's CGE origin and its layers. The SCN5A share for VIP (CGE class, section 2.7) already includes LAMP5, so the two parameters are consistent.

| Layer | Thickness fraction (`layerFrac`) | Relative density | Neurons (`layerN`) | E | PV | SST | VIP (+LAMP5) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| L1/2 | 0.166 | 1.33 | 22 | 0.60 | 0.048 | 0.072 | 0.280 |
| L3 | 0.414 | 0.74 | 31 | 0.70 | 0.075 | 0.084 | 0.141 |
| L4 | 0.067 | 2.16 | 15 | 0.75 | 0.095 | 0.095 | 0.060 |
| L5 | 0.174 | 1.12 | 19 | 0.72 | 0.092 | 0.118 | 0.070 |
| L6 | 0.178 | 0.73 | 13 | 0.78 | 0.066 | 0.092 | 0.062 |

**Totals.** The target is 30% inhibitory, split PV 25%, SST 30% and VIP+LAMP5 45% (Fang). At 100 neurons, after rounding in `build_network`, the counts are:

| Layer | E | PV | SST | VIP |
| --- | --- | --- | --- | --- |
| L1/2 | 13 | 1 | 2 | 6 |
| L3 | 22 | 2 | 3 | 4 |
| L4 | 11 | 2 | 1 | 1 |
| L5 | 14 | 1 | 3 | 1 |
| L6 | 10 | 1 | 1 | 1 |
| Total | 70 | 7 | 10 | 13 |

**Caveats.**
- **Thickness source:** the layer thicknesses come from parietal cortex, not temporal, and the L1 thickness is assumed.
- **Per-layer split:** the inhibitory split per layer is a stand-in fitted to whole-cortex totals.
- **Rounding:** at this network size, rows are rounded heavily; most layers have 1–2 cells of each interneuron type.
- **Source region:** the sources are temporal (MTG/BA21) and parietal cortex, not occipital.

## 3. Still to source
- **Per-layer interneuron split:** bin the Fang 2022 MERFISH cells by depth (data: [doi:10.5061/dryad.x3ffbg7mw](https://doi.org/10.5061/dryad.x3ffbg7mw)) to replace the fitted `typeFrac` rows. Temporal-cortex layer thicknesses would replace the parietal widths.
- **SCN5A in the NDNF/LAMP5 cluster:** not resolved in either dataset; the model has no LAMP5 type.
- **Occipital-specific SCN5A:** needs the Siletti 2023 raw data by dissection (HPA pools cortex).
- **Connectivity layer factors:** `conn_tables()` layer matrix is a placeholder.
- **SCN5A mutant biophysics:** patch-clamp shifts, τ and late current for 3–5 LoF and GoF variants, each with a same-paper wild-type control.
- **SST τmax for IM:** Pospischil's Fig 9 gives none, so the model uses 4 s.

## 4. Variable table (`default_params()` in `csd_model.py`)
Per-type arrays are ordered (E, PV, SST, VIP), which maps to Pospischil's RS (Fig 2a), FS (Fig 4), LTS (Fig 9) and RS-inhibitory (Fig 2b) cells. Units are mS/cm², µA/cm², mV, ms, mM and µm unless stated.

### Network and geometry
| Variable | Value | Source |
| --- | --- | --- |
| `L` | 2.0 mm sheet side | [G] |
| `thick` | 2.71 mm | [D] |
| `layerN` | 22, 31, 15, 19, 13 | [L] thickness × density (section 2.8) |
| `layerFrac` | 0.166, 0.414, 0.067, 0.174, 0.178 | [L] Choi 2006; L1 assumed [G] |
| `typeFrac` | 5×4 by layer, columns E, PV, SST, VIP(+LAMP5) (section 2.8) | [L] Fang 2022 totals; per-layer split fitted [G] |
| `conn_tables()` base | E→E 0.10, E→I 0.25, I→E 0.19, I→I 0.14 | [S] human Fig S5A; subclass pattern from mouse L2/3 Fig S1A |
| `conn_tables()` layer | 5×5 factors | [G] placeholder |
| `sigmaC`, `sigmaS`, `wS` | 0.13 mm, 0.26 mm, 0.2 (difference of Gaussians) | [S] centre; surround [G] |
| `connScale`, `targetInDeg` | ×4 range, in-degree 10 | [G] (100 cells on 4 mm²) |
| `wEE`, `wEI`, `wIE`, `wII` | 0.0039, 0.0095, 0.0067, 0.0060 | [S] human 90th-percentile PSPs |
| `Udep`, `tauRec` | 0.08 (E), 0.2 (I); 500 ms | [S] paired-pulse |
| `synTauE`, `synTauI`, `Eampa`, `Egaba` | 2, 6 ms; 0, −75 mV | [G] |
| `bgRate`, `bgW` | 400 Hz, 0.004 | [G] |
| `inp` | rate 1000 Hz, w 1 nS, τ 2 ms, dc 0 | [G], method from [P] |
| `inLayerW`, `inTypeW` | L4 only; E only | [G] |

### Pospischil cell types [P]
| Variable | E | PV | SST | VIP |
| --- | --- | --- | --- | --- |
| `cellD` (µm, L = d) | 61.4 | 56.9 | 89.2 | 61.8 |
| `gleak` | 0.0205 | 0.038 | 0.019 | 0.0133 |
| `Eleak` | −70.3 | −70.4 | −50.0 | −56.2 |
| `gNa` | 56 | 58 | 50 | 10 |
| `VT` | −56.2 | −57.9 | −50.0 | −67.9 |
| `gKd` | 6.0 | 3.9 | 4.0 | 2.1 |
| `gM` | 0.075 | 0.0787 | 0.028 | 0.098 |
| `tauMax` (ms) | 608 | 502 | 4000 [G] | 934 |
| `gT` | 0 | 0 | 0.4 | 0 |
| `Vx` | 2 | 2 | −7 | 2 |

Other Pospischil settings: `Cm` 1 µF/cm², `gL` 0 for all types (IB cells only), `ECa` 120 mV.

### Kager currents, ions and pump [K]
| Variable | Value | Note |
| --- | --- | --- |
| `gNaP` | 0.02 (all types) | printed 2×10⁻⁵ S/cm² |
| `gKA` | 0.1 | printed 10×10⁻⁵ S/cm² |
| `gNMDA` | 0 | 0.1 in Kager's SD runs |
| `Mg` | 1.2 mM | NMDA Mg²⁺ block |
| `nmda` | τact 2, Kha 13.5, Ksa 1.42, τdes 2000, Khi 6.75, Ksi 0.71 | [K]ₒ-gated |
| `KmK`, `KmNa` | 3.5, 10 mM | pump |
| Imax | derived per type, about 4–13 µA/cm² | section 2.2, item 3 |
| `pumpScale` | 1.0 | Kager's Fig 4 uses 0.56 |
| `fixFrac` | 0 | [G], section 2.2 |
| `Ko0`, `Ki0`, `Nao0`, `Nai0` | 3.5, 133.5, 140, 10 mM | |
| `ISVF` | 0.15 | extracellular / cell volume |
| `SVi` | 3.64 µm⁻¹ | Table 1 totals |
| `ghk` | 0 (Nernst) | 1 = GHK |
| RTF | 26.7 mV (37 °C) | |

### Extracellular grid (`k` dict)
| Variable | Value | Source |
| --- | --- | --- |
| `NG` | 64 × 64 grid | [G] |
| `D`, `DNa` | 7.7×10⁻⁷, 5.2×10⁻⁷ mm²/ms | [N], free D / 1.6² |
| `sigma` | 0.2 mm release kernel | [G] |
| `Btot` | 500 mM | [K], fast buffer; 25 mM in wave tests |
| `kb1`, `kb2`, `Kth`, `Kslope` | 0.0008, 0.0008, 15 mM, 1.09 | [K] |
| `stim` | −1 to 3 (section 2.4); default 0 | [G] |
| `bolus`, `stimI`, `stimDur`, `stimT0` | 50 mM, 0.5 nA, 2 s, 0 s | [G] |
| `trigX`, `trigY`, `trigR` | 0.2, 0.2, 0.25 mm | [G] |
| `thr` | 15 mM front threshold | [G] |
| `Vup`, `Kmup` | 0 (off), 10 mM | [G] NOT in papers, delayed glial uptake |
| `tauRet` | 0 (off) | [G] NOT in papers, glial K⁺ return |
| `tauBath` | 0 (off) | [G] NOT in papers, bath / vascular clearance |

### SCN5A pool inside INa,T [H], [A]
| Variable | Value | Note |
| --- | --- | --- |
| `scn5aFrac` | 0.0015, 0.0032, 0.0032, 0.0094 | [H] class means (section 2.7); previous stand-ins 0.02, 0.02, 0.03, 0.08 |
| `scn5aLayerW` | 1, 1, 1, 1, 1 | flat, no layer data (previous stand-ins 1.5, 1, 1, 1.2, 1.2) |
| `scn5aScale` | 1 | |
| `nav15_dVact`, `nav15_dVinact` | 0, 0 mV | wild-type Nav1.5 offset |
| `mutFrac` | 0 | mutant share of the pool |
| `mut` | peakScale 1, dVact 0, dVinact 0, tauInactScale 1, lateFrac 0, recScale 1 | to be set from patch-clamp data |

### Numerics
`dt` 0.05 ms (neurons), `dtK` 1 ms (grid), `tSettle` 0.3 s, `T` 45 s, `recDt` 10 ms, `snapDt` 500 ms, `spkThr` −10 mV, `seed` 1.

## 5. Write-up outline: model iterations, issues and evidence (Dec 15)

Organised by the four stages of the results. **No figures have been saved yet.** The evidence is the one-line summaries in `tests/*.txt` and the run data in `tests/*.pkl`. Each pickle holds, per run: per-cell V, [K⁺]ₒ and [Na⁺]ᵢ every 0.1 s, spike counts, [K⁺]ₒ grid snapshots, front-crossing times, layer and type of each cell. Figures can be made from these without re-running. Test summaries: `tests/README.md`. The model has changed between tests, so each result belongs to the defaults of its date.

### 5.1 First draft: a CSD wave, but no recovery and not based on the papers
- **What it was:** approximate Pospischil-style cells; placeholder K⁺ handling (extracellular fraction 0.09, buffer 40 mM, glial uptake 2 mM/s, bath clearance, homeostatic correction). Section 1, items 1–4.
- **Result:** a K⁺-disc trigger gave a wave at 3.90 mm/min (MATLAB) and 5.14 mm/min (Python copy, `tests/t0_old.py`, 60 s; the number is from the Dec 14 session log, not a saved file). E cells fired ~4 Hz before the wave.
- **Issue:** [K⁺]ₒ stayed at ~52 mM behind the front; the tissue never recovered. Diagnosis: once depolarized, K⁺ release (4.2 mM/s) exceeded saturated glial uptake (1.9) plus bath clearance (2.4), so the tissue was bistable. Most clearance terms were in neither paper.

### 5.2 Rebuilt on Pospischil + Kager: no wave, then spontaneous waves, then the added terms
**Step 1, the paper-only model has no wave.** With Kager's 500 mM glial buffer, no stimulus starts a wave (section 2.5 table: sourced values, INa,P ×10, NMDA ×5, pump ×0.5 or GHK all fail; buffer 25 mM gives 5.2 mm/min with no recovery).
- `t1_nap`: larger INa,P on E cells only (0.02–2 mS/cm²): never a wave; ≥0.5 depolarizes 84% of cells without a stimulus.
- `t2_clear`: restoring the draft's clearance: Btot 500 never a wave; Btot 25 waves arise spontaneously unless uptake is 10 mM/s with a 10 s bath, which gave 7.8 mm/min over half the sheet and no recovery.
- `t3_diag`: why firing does not return: during the wave cells swap ~9 mM K⁺ for Na⁺; the deleted K⁺ cannot come back, [Na⁺]ᵢ stays ~20 mM, V ~ −75 mV.

**Step 2, spontaneous waves started by VIP interneurons.** With a buffer small enough for a wave, ordinary driven firing ignited waves on its own, usually at edges or corners. In every traced case the first cell to depolarize was a VIP cell (Pospischil's RS-inhibitory model, depolarization block at [K⁺]ₒ ≈ 6–7 mM).
- *Evidence (4 traced ignitions, all VIP first):* `t9_seeds.pkl` controls (`onset`, `net.type`, `Ko`, 0.1 s samples), traced Dec 15: seed 2, VIP L5 at 24.9 s then VIP L3 at 25.1 s; seed 3, VIP L1/2 at 20.2 s then VIP L3 at 20.5 s, then 2 more VIP cells before the first E cell (L4, 26.0 s). Local [K⁺]ₒ at those VIP cells was 5.8–6.8 mM 1 s before block and 5.4–6.1 mM 3 s before. The cells then sat at about −33 mV, with [K⁺]ₒ 11–13 mM at onset. `q_sigma025.txt`: seeds 1 and 3, first depolarized VIP/L3 both times.
- `t4_glia`, `t5_ramp`: the delayed glial store (uptake + delayed return, K⁺ conserved) restores K⁺ to cells, but waves ignited from the synchronous burst when the drive switched on, even with a 20 s ramp.
- `t6_long` – `t8_verify` (60 s ramp, trigger at 120 s): settings with no spontaneous wave, 5–7 mm/min, E firing back to 80% of control after ~171 s (bath τ 45 s) to ~232 s (60 s).
- `t9_seeds`: the same defaults on other networks: seed 2 had a 38-point spontaneous event at a corner (26 s), seed 3 a 327-point one (21 s). Not robust.
- `q_sigma025/030/035.txt` (wider K⁺ release kernel, 4 networks each): 0.30–0.35 removes spontaneous ignition but speeds the wave to 10–33 mm/min; 0.25 still ignites on 2 of 4 networks (first cell VIP/L3 both times). Not adopted.

**Step 3, the fixes now in the defaults** (section 1, items 10–11; `tests/t11`–`t16`):
1. **Extracellular gain** (`SVi` = Kager soma surface/volume): the [K⁺]ₒ rise per unit of K⁺ efflux fell 5× (2.5 → 0.51), and the fast buffer was scaled with it (Btot 25 → 5 mM). Hill-1 glial uptake now damps small [K⁺]ₒ rises near rest. (`t11_gain`: slower, 1–1.6 mm/min, but the wave stalled at 13–26% and seed 3 still ignited spontaneously, with `fixFrac` 0.69; `fixFrac` returned to 0.)
2. **Pump calibration under drive** [G]: each neuron's pump is sized to carry its driven Na⁺ influx, so the network starts at its driven steady state. This removed the start-up burst, the drive ramp and the [Na⁺]ᵢ drift (`t12_cal`: controls flat; full-sheet wave 2.0–3.1 mm/min, but cells then locked near −25 mV).
3. **INa,T slow inactivation** [G] (V½ −55 mV, τ 40 s): removes a second stable state near −22 mV caused by the Traub–Miles window current, the reason the tissue never recovered (and probably the draft's stuck 52 mM). `t13_slow` (τ 2 s): no wave. `t14_engine`: τ 5 s → 21 points outside the disc; 10 s → 27% reach; 20 s → 39% at 2.0 mm/min, [K⁺]ₒ recovers. Kager NMDA 0.1 has no effect. `t15_reach`: τ 40 s, uptake 0.5 mM/s, bath 90 s gives a full-sheet wave.

**Current result (`t16_final`, seeds 1–3, 64 × 64 grid, 300 s, KCl 40 mM for 10 s at 30 s):**

| | Seed 1 | Seed 2 | Seed 3 |
| --- | --- | --- | --- |
| Spontaneous events (control and pre-stimulus) | 0 | 0 | 0 |
| Wave reach (grid beyond 0.6 mm) | 86% | 83% | 86% |
| Speed (mm/min; target 2–5) | 2.02 | 2.26 | 2.59 |
| Peak [K⁺]ₒ (mM) | 87.2 | 85.4 | 87.7 |
| End [K⁺]ₒ mean (mM; rest 3.5) | 2.0 | 2.0 | 2.0 |
| [Na⁺]ᵢ excess vs control at 300 s (mM) | +12.0 | +11.9 | +9.7 |
| E firing back to 80% of control | not within run | not within run | 66 s |

Controls: far-field E firing flat at 0.3–0.4 Hz for 300 s, [K⁺]ₒ max 3.6–3.7 mM.

### 5.3 After the wave, every layer except L4 hyperpolarizes
- **Evidence (`t16_final.pkl`, no new runs):** see section 1, item 12. In KCl runs, non-L4 layers fall 12–15 mV below their pre-stimulus Vm (to −78 to −81 mV), L4 only 4–5 mV; [K⁺]ₒ undershoots to ~2.0 mM; [Na⁺]ᵢ 18–22 mM outside L4, ~13 mM in L4. Controls show no drop.

  | Layer | Pre-stimulus Vm (mV) | Last 30 s (mV) | Change (mV) |
  | --- | --- | --- | --- |
  | L1/2 | −65.8 | −77.5 to −77.9 | −11.7 to −12.1 |
  | L3 | −66.0 | −79.2 to −80.6 | −13.2 to −14.6 |
  | L4 | −61.3 to −61.4 | −65.3 to −66.3 | −3.9 to −4.9 |
  | L5 | −65.1 to −65.2 | −79.1 to −79.8 | −14.0 to −14.7 |
  | L6 | −66.4 | −80.6 to −81.1 | −14.2 to −14.6 |

  Non-L4 mean Vm in 30 s bins (seed 1): −65.8 before, −22 to −47 during the wave, −83.4 at 150 s, −79.7 at 300 s. Mean [K⁺]ₒ: 3.5 → 46.7 peak → 2.0.
- **Interpretation:** Na⁺-loaded cells pump hard and drain extracellular K⁺; the 2.0 mM undershoot shifts EK ~15 mV negative. This is also why E firing does not return in `t16_final`. A post-SD [K⁺]ₒ undershoot and depression of activity are reported experimentally, so the direction is plausible; the size and duration are not yet checked against data.
- **KCC2 change** (in the code, untested): physiologically correct, but expected to be too small to fix this (section 1, item 12).
- **Still to do:** a fix for the post-wave undershoot, and a run comparing it with `t16_final`.

### 5.4 SCN5A variant tests (in progress, run manually in the GUI)
- **Expression basis:** SCN5A is 0.15% (E), 0.32% (PV, SST) and 0.94% (VIP) of neuronal Nav RNA (section 2.7). A peak-current change therefore alters a cell's total Na⁺ current by at most ~1%, and front speed is predicted to be insensitive to it.
- **Early GUI comparisons** (wild type vs peak Na⁺ 0.5× on the SCN5A pool) show little change. No variant results have been saved to files yet.
- **Caution on settings:** `lateFrac` is a fraction (0–1); realistic late currents are 0.005–0.05. Values above 1 (e.g. 20) make the altered pool conduct many times its peak conductance without inactivating, mostly in VIP cells, and cause spontaneous waves.
- **Planned sensitivity cases:** a sweep of `scn5aScale` up to the old stand-in shares (2–8%) and beyond, and an MGE subgroup at 2.35% (HPA cluster c-32).

### 5.5 Figures that can be made from saved data
| Figure | Source |
| --- | --- |
| [K⁺]ₒ grid snapshots of the wave, wild type | `t16_final.pkl` (`Ksnap`, `tSnap`) |
| Front radius vs time and speed fit | `t16_final.pkl` (`tcross`) |
| Control vs KCl: far-field E firing, [K⁺]ₒ, [Na⁺]ᵢ over time | `t16_final.pkl` |
| Per-layer mean Vm over time (section 5.3) | `t16_final.pkl` (`V`, `net.layer`) |
| Spontaneous ignition from VIP cells | `t9_seeds.pkl` (seeds 2–3 controls) |
| Effect of slow-inactivation τ on reach and recovery | `t14_engine.pkl`, `t15_reach.pkl` |
| Buffer capacity vs wave (section 2.5) | numbers only, from the Dec 14 log |
