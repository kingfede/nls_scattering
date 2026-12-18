# Scattering for a magnetic NLS with variable coefficients — numerical experiments

Axisymmetric simulations, in PyTorch, of the defocusing nonlinear Schrödinger equation in $\mathbb{R}^3$

$$
i\partial_t u - Hu = |u|^{\alpha-1}u,\qquad
Hu = -\nabla_b\cdot\big(A(x)\nabla_b u\big) + V(x)u,\qquad \nabla_b = \nabla - i\,b(x),
$$

with $\alpha = 3$ (cubic, intercritical in $d=3$), illustrating **Theorem 1.3** of

[> P. D'Ancona, F. Ferri, *Profile theory and scattering for a nonlinear Schrödinger equation with variable coefficients* (preprint).
](https://github.com/kingfede/nls_scattering/blob/main/PROFILE_THEORY_AND_SCATTERING_FOR_A_NONLINEAR_SCHRODINGER_EQUATION_WITH_VARIABLE_COEFFICIENTS%20(19).pdf)

The theorem states that, under the hypotheses (M1)–(M6) on $A$, $b$, $V$, every global $H^1$ solution scatters. Its proof (Kenig–Merle: profile decomposition → critical element with precompact flow → magnetic virial identity) is by contradiction and has no direct numerical counterpart; what can be simulated is the conclusion, together with the quantities the proof is built on (the Strichartz norm $\|u\|_{L^pL^q}$, the localized mass, the virial derivative $\Theta'(t)$).

![evolution](figures/evolution.gif)

*$\log_{10}|u|^2$ in the meridian plane $x_2=0$ for the two coefficient sets described below, same initial datum.*

## What the experiments show

All runs use the vortex-ring datum described under *Numerical method* ($m=1$, amplitude $A_0=4$, strongly nonlinear) and two sets of coefficients.

| | within (M1)–(M6) | beyond (M6) |
|---|---|---|
| $\|A-I\|_\infty = K$ | 0.5 | 2 |
| magnetic strength $\eta$ (curvature $2\eta$ at 0) | 0.0023 (largest admissible) | 0.5 |
| potential height $V_0$ | 5 | 5 |
| $\kappa$, $\sigma$ in (M5) | 3.98, 2.98 | 3.93, 2.94 |
| $\mu$, $\beta$ in (M6) | 0.370, 0.063 | 1.68, 13.7 |
| $(C_H\mu + 4\sqrt{C_H}\beta)/(\kappa/2)$ | **0.995** (holds) | **59** (fails) |

![coefficients](figures/coefficients.png)

*(a) Metric profiles. (b) Strength of the magnetic field along a radius. (c) The smallness condition (M6), computed with autograd on a dense radial grid; it holds left of the dashed line.*

**Remarks on the hypotheses.**
* (M6) is a genuine restriction on the magnetic field: with $b$ supported in $|x|<4$ it allows $\eta \lesssim 2\cdot10^{-3}$ only. The *beyond* case violates (M6) already through the metric ($C_H\mu = 6.7 > \kappa/2$) and much more through the field. (M5) (non-trapping) holds in both cases.
* Checked directly, (M6) is far less restrictive than the explicit sufficient bounds of Section 1: the admissible metric has $\varepsilon_a = \sup_r\sum_{k\le3} r^k|a^{(k)}| = 0.80$, while the explicit bound $\varepsilon_a \le (d-2)^2/(32(d+1)^2\Lambda)$ gives $1.3\cdot10^{-3}$ for $\Lambda = 1.5$. Since $\varepsilon_a \gtrsim K/L$ and the support of $a-1$ is $\sim \ell e^{L}$, a large $\|A-I\|_\infty$ needs a support exponentially large compared with the inner scale $\ell$ (here $\ell e^L \approx 8$ with $\ell = 0.02$).
* $V$ enters (M6) only through $\langle Ax,\nabla V\rangle_+$, which vanishes for a nonincreasing radial $V$: a tall barrier ($V_0 = 5$) is admissible.

### Scattering, seen through the quantities of the proof

![snapshots](figures/snapshots.png)

*$\log_{10}|u|^2$ in the meridian plane (coefficients within (M1)–(M6)). Top: nonlinear solution; bottom: linear flow $e^{-itH}u_0$ from the same datum. The dotted circle is the support of $A-I$. The defocusing nonlinearity pushes the ring out faster.*

![diagnostics](figures/diagnostics.png)

*(a) Mass in the ball $|x|<8$ containing all the coefficients: it decays to $6\cdot10^{-5}$ of the initial mass by $t=24$ (linear flow: $1.4\cdot10^{-4}$); the compactness of the forward orbit, which a critical element would have (Corollary 4.5), fails visibly. (b) The scattering norm $\|u\|_{L^{8/3}([0,t];L^4)}$ (Theorem 3.3, $(p,q)=(8/3,4)$ for $\alpha=3$) saturates after $t\approx 5$. (c) $\|u(t)\|_\infty$ decays like $t^{-3/2}$, the free dispersive rate in $\mathbb{R}^3$. (d) The virial derivative $\Theta'(t)$ of Theorem 6.2 (multiplier $m = R^2\rho(|x|/R)$, $R=8$) is bounded and returns to 0 once the mass has left the ball, instead of growing linearly as it must for a critical element. Solid: nonlinear; dashed: linear flow. The two coefficient sets give almost the same curves.*

![scattering](figures/scattering.png)

*Direct test of scattering. From the nonlinear state $u(T)$, the free flow $e^{-i(t-T)H}u(T)$ is computed and compared with $u(t)$, $t\ge T$. (a) The distance for several branching times $T$ (within (M1)–(M6)). (b) Its supremum over $t\ge T$ tends to 0 as $T$ grows: from 0.18 at $T=1$ to $1.5\cdot10^{-4}$ at $T=16$ within (M1)–(M6), and from 0.18 to $1.8\cdot10^{-4}$ beyond (M6). Norms are taken in the box, so the late-time decrease of the curves in (a) also contains the part of the difference that has left the box; the supremum is not affected.*

### Effect of the magnetic field and of the amplitude

![magnetic](figures/magnetic.png)

*Same datum and metric (beyond case), three field strengths. For $m\neq0$ the effective potential $a(m/s-\eta\rho s)^2$ is not even in $\eta$: when the field is anti-aligned with the angular momentum ($\eta=-0.5$, $m=+1$) the ring is pushed out faster (mass in $|x|<8$ at $t=8$: $1.7\cdot10^{-3}$, against $5.5\cdot10^{-3}$ for $\eta=0$ and $6.5\cdot10^{-3}$ for $\eta=+0.5$). The dots, $(\eta,m) = (+0.5,-1)$, coincide with $(-0.5,+1)$ to machine precision, as the reduction predicts.*

![amplitude](figures/amplitude.png)

*Amplitude scan $A_0\in\{0.5,\dots,5\}$ ($h=0.2$). (a) The global Strichartz norm stays finite at every amplitude, and the nonlinear flow disperses* more *than the linear one (dashed): $\|u\|_{L^{8/3}L^4}/A_0$ decreases from 1.37 to 1.19. (b) Time for 99 % of the mass to leave $|x|<8$.*

### Numerical accuracy

![convergence](figures/convergence.png)

*(a) Local mass for mesh sizes $h = 0.3,\dots,0.1$ and two time steps (beyond case, $t\le8$). (b) Error of the Strichartz norm against its Richardson extrapolation from the two finest meshes: second order. The relative error is 0.3 % at $h=0.15$ (main runs) and 0.6 % at $h=0.2$ (scans); halving $\Delta t$ changes it by $10^{-5}$.*

Other checks: $\|u(t)\|_{L^2(\text{box})}^2 + \text{absorbed}(t) = \|u_0\|^2$ to $3\cdot10^{-13}$ in every run; before the wave reaches the absorber the energy drifts by $2\cdot10^{-4}$ at $\Delta t = 0.02$ and $5\cdot10^{-5}$ at $\Delta t=0.01$ (second order in time); for the free flow, the mass in $|x|<18$ differs from that of a run in a box twice as large by less than $3\cdot10^{-5}$ of the total, so reflections from the absorbing layer are negligible.

**In short:** in every run, including coefficients that violate (M6) by a factor 60, the solutions behave as the theorem predicts: the localized mass decays, the Strichartz norm saturates, the virial derivative stays bounded, and the nonlinear solution becomes indistinguishable from a free one. Within the range explored, (M6) does not show up as a dynamical threshold, which is consistent with it being a condition for the rigidity (virial) argument rather than for scattering itself; simulations of course cannot settle this.

## The model

The coefficients belong to the explicit class of Section 1 of the paper (rescaled by a length $\ell$, which leaves (M1)–(M6) invariant except for the size of $\eta$):

$$
A = a(|x|)\,I,\quad a(r) = 1 + K\,\chi\!\Big(\tfrac{\log\langle r/\ell\rangle}{L}\Big),\qquad
b = \eta\,\rho(|x|)\,(-x_2, x_1, 0),\qquad V = V_0\,\zeta(|x|),
$$

with $\chi,\rho,\zeta$ smooth nonincreasing cut-offs. $A-I$, $b$ and $V$ are supported in $|x|\lesssim 8$, $\|A-I\|_\infty = K$, the magnetic field has curvature $B_{12} = 2\eta$ near the origin, and $V\ge 0$ is a (possibly tall) radial barrier.

### Axisymmetric reduction

In cylindrical coordinates $x = (s\cos\theta, s\sin\theta, z)$ one has $b = \eta\rho(r)\,s\,e_\theta$, and for $u = f(s,z)\,e^{im\theta}$

$$
\nabla_b u = \Big(\partial_s f,\ i\big(\tfrac{m}{s} - \eta\rho s\big)f,\ \partial_z f\Big)e^{im\theta},
$$

$$
Hu = \Big[-\tfrac1s\partial_s(s\,a\,\partial_s f) - \partial_z(a\,\partial_z f) + a\big(\tfrac{m}{s} - \eta\rho(r)\,s\big)^2 f + Vf\Big]e^{im\theta},\qquad r = \sqrt{s^2+z^2}.
$$

Each angular mode $m$ is invariant under the nonlinear flow (the nonlinearity acts on $|u| = |f|$), so the 3D problem reduces exactly to a 2D problem on the half-plane $\{s>0\}$ with the weight $2\pi s\,ds\,dz$. The effective magnetic potential $a(m/s-\eta\rho s)^2$ contains the cross term $-2m\eta\rho a$: for $m\ne0$ the dynamics is **not** symmetric under $\eta\mapsto-\eta$ (only under $(\eta,m)\mapsto(-\eta,-m)$), which the experiments below check.

### Numerical method

* **Space:** finite volumes on a uniform cell-centred grid in $(s,z)$, fluxes on the faces, zero flux through the axis. The discrete operator is symmetric and nonnegative for the weighted inner product $2\pi h^2\sum_i s_i\,\bar f_i g_i$, exactly as $H$ is (checked in the tests). Second order in the weighted $L^2$ norm.
* **Time:** Strang splitting $N(\Delta t/2)\,e^{-i\Delta t H}\,N(\Delta t/2)$; the nonlinear step $f\mapsto e^{-i\tau|f|^{\alpha-1}}f$ is exact, and $e^{-i\Delta tH}$ is applied by a Chebyshev (Jacobi–Anger) expansion truncated at $10^{-14}$, so mass is conserved to round-off.
* **Infinity:** outgoing waves are removed by an absorbing layer of width 12 at the walls of the box $\{s<36,\ |z|<36\}$; the absorbed mass is recorded, and $\|u(t)\|_{L^2(\text{box})}^2 + \text{absorbed}(t) = \|u_0\|_2^2$ holds to $10^{-13}$. Space-time norms are therefore computed on the box (the escaping part of the wave carries a negligible tail).
* **Derivatives of the coefficients** (needed for (M5)–(M6)) are computed by `torch.autograd`, and the formulas of the paper for the eigenvalues of $Q$ and for $\mathcal{L}(\mathcal{L}(|x|^2/2))$ are checked against brute-force 3D autograd in the tests.

Initial datum: $f_0 = A_0\,(s/w)\,e^{-r^2/(2w^2)}$, $m=1$, $w=1.5$ (a smooth vortex ring centred where all three coefficients are active), $A_0 = 4$ unless stated otherwise; at this amplitude the potential energy is about a third of the total, so the run is strongly nonlinear.

## Reproduce

```bash
pip install -r requirements.txt
pytest -q                               # consistency tests (~10 s)
python scripts/run_all.py --quick       # coarse smoke run (~3 min)
python scripts/run_all.py               # all experiments (~1.5 h CPU), results in data/
python scripts/make_figures.py          # figures/ from data/
```

`run_all.py --only main magnetic` runs single groups (`hypotheses, main, magnetic, amplitude, scattering, convergence`); two groups can run in parallel (`--threads 1` each). Everything runs on CPU; on a GPU, move the tensors in `nlsmag/operator.py` to `cuda`.

## Layout

```
nlsmag/
  coefficients.py   A, b, V (paper's example class) + autograd derivatives
  hypotheses.py     numerical check of (M1)-(M6); largest admissible K and eta
  operator.py       axisymmetric reduction, finite-volume discretization of H
  solver.py         Strang splitting, Chebyshev propagator, absorber, diagnostics
  experiments.py    the experiments, save/load
  plotting.py       figures and animation
scripts/
  run_all.py        runs the experiments
  make_figures.py   makes figures/ from data/
tests/              symmetry, positivity, propagator, conservation, paper formulas
figures/            the figures shown here
```

## Limitations

* One angular mode at a time: the data are of the form $f(s,z)e^{im\theta}$. General (non-axisymmetric) data would need the full 3D problem.
* The box is finite: norms "on $[0,\infty)$" are norms on $[0,24]$ inside $\{s<36, |z|<36\}$; the experiments show saturation, not an infinite-time statement.
* A simulation cannot exclude a critical element; it shows what typical solutions do.

## License

MIT (code). The paper is the authors'.
