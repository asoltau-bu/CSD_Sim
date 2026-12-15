# Core equations of the CSD model (csd_model.py)

## 1. Membrane potential (each point neuron)

```latex
C_m \frac{dV}{dt} = -\Big( I_{Na,T} + I_{Kd} + I_M + I_T
 + I_{Na,P} + I_{K,A}
 + g_{NaL}(V - E_{Na}) + g_{KL}(V - E_K) + I_{fix} + I_{pump}
 + I_{syn} + I_{input} \Big),
\qquad E_{Na} = \frac{RT}{F}\ln\frac{[Na^+]_o}{[Na^+]_i},\quad
E_K = \frac{RT}{F}\ln\frac{[K^+]_o}{[K^+]_i}
```

| Term | Current | Ion | Source |
|---|---|---|---|
| I_Na,T | Transient (spike) Na+, Traub-Miles m^3 h; split into non-SCN5A / SCN5A WT / SCN5A variant pools, with slow inactivation [G] | Na+ | Pospischil 2008 (per type) |
| I_Kd | Delayed-rectifier K+, n^4 | K+ | Pospischil 2008 |
| I_M | Slow non-inactivating K+ (M-current) | K+ | Pospischil 2008 |
| I_T | Low-threshold T-type Ca2+ (SST/LTS cells only), E_Ca = 120 mV fixed | Ca2+ | Pospischil 2008 |
| I_Na,P | Persistent Na+, m^2 h with ultra-slow inactivation | Na+ | Kager 2000 |
| I_K,A | Transient A-type K+, m^2 h | K+ | Kager 2000 |
| g_NaL(V - E_Na) | Na+ leak | Na+ | Kager 2000 (sized per cell) |
| g_KL(V - E_K) | K+ leak | K+ | Kager 2000 (sized per cell) |
| I_fix | Fixed leak; balances Ca2+ current at rest (default share 0) | - | Kager 2000 |
| I_pump | Na+/K+-ATPase, 3 Na+ out / 2 K+ in (eq. 2) | Na+, K+ | Kager 2000 |
| I_syn | AMPA (cation, 0 mV), GABA-A (Cl-, -75 mV), background 400 Hz; NMDA (Kager, off by default) | Na+, K+, Cl- | Campagnola 2022 [S]; Kager |
| I_input | External Poisson drive to L4 E cells (1000 Hz x 1 nS, cation) | Na+, K+ | [G] |

(I_L, Pospischil's L-type Ca2+, is in the code but g_L = 0.)

## 2. Na+/K+ pump (Kager 2000)

```latex
I_{pump} = I_{max}\left(1 + \frac{K_{m,K}}{[K^+]_o}\right)^{-2}\left(1 + \frac{K_{m,Na}}{[Na^+]_i}\right)^{-3}
```

## 3. Intracellular ion concentrations (each neuron)

Kager 2000 form (current -> concentration via S/V and F); the KCC2 term is NOT from Kager [G].

```latex
\frac{d[Na^+]_i}{dt} = -\frac{S}{V_i F}\Big(I_{Na}^{chan} + 3 I_{pump}\Big)
```

```latex
\frac{d[K^+]_i}{dt} = -\frac{S}{V_i F}\Big(I_{K}^{chan} - 2 I_{pump} + I_{KCC2}\Big),
\qquad I_{KCC2} = g_{GABA}(V - E_{GABA})
```

## 4. Extracellular [K+]o on the 2-D grid

4a. Total change (diffusion + neuronal release - buffer - glial uptake + glial return - bath):

```latex
\frac{\partial [K^+]_o}{\partial t} = D_K \nabla^2 [K^+]_o + R_K - \frac{d[KB]}{dt} - U + \frac{G}{\tau_{ret}} - \frac{[K^+]_o - [K^+]_{o,0}}{\tau_{bath}}
```

4b. Release from neurons onto the grid (Gaussian weights w_j):

```latex
R_K = \frac{S}{\alpha\, V_i F}\sum_j w_j\Big(I_{K,j}^{chan} - 2 I_{pump,j} + I_{KCC2,j}\Big)
```

4c. Kager glial buffer (Kager 2000; B_tot reduced to 5 mM [G]):

```latex
\frac{d[KB]}{dt} = k_2\,[K^+]_o\big(B_{tot} - [KB]\big) - k_1 [KB],
\qquad k_2 = \frac{k_{2,0}}{1 + \exp\!\big(-([K^+]_o - 15)/1.09\big)}
```

4d. Delayed glial store G (NOT from Kager or Pospischil [G]):

```latex
U = V_{up}\,\frac{[K^+]_o - [K^+]_{o,0}}{K_{m,up} + [K^+]_o - [K^+]_{o,0}},
\qquad \frac{dG}{dt} = U - \frac{G}{\tau_{ret}}
```

[Na+]o follows the same form: diffusion with D_Na plus the release term with the Na+ currents (+3 I_pump), and no buffer, glia or bath.

Symbols: S/V_i = 0.734 um^-1 (Kager soma), alpha = ISVF = 0.15, w_j = Gaussian spreading weight of neuron j (sigma 0.2 mm), G = delayed glial K+ store.
Values: B_tot = 5 mM, k_1 = k_2,0 = 0.0008 /ms, V_up = 0.5 mM/s, K_m,up = 10 mM, tau_ret = 30 s, tau_bath = 90 s, D_K = 7.7e-7 mm^2/ms.
