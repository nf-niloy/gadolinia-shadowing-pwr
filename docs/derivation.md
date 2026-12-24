# Physics Derivation: Two-Group Gadolinia Shadowing Model

This document derives the coupled gadolinia pin shadowing equations, the two-group cosine-mode Green's kernel $H_{ij}$ (including the exact treatment of the $m = n = 0$ flat mode under fixed source normalization), and the linear reactivity-worth relation $k_\infty = k_0 - w\sum_i a_i$ for a 2D reflective PWR assembly.

---

## 1. Clean-Lattice Two-Group Diffusion System

Consider a 2D square reflective PWR assembly occupying $\Omega = [0, L]^2$ (area $A = L^2$) with zero-current (Neumann) boundary conditions $\mathbf{n}\cdot\nabla\phi_g = 0$ on $\partial\Omega$. Partition neutron energy at the thermal cutoff $E_c = 0.625\text{ eV}$ into a fast group ($g=1$, $E > E_c$) and a thermal group ($g=2$, $E < E_c$).

In the homogenized clean (unpoisoned) assembly, the steady-state two-group diffusion equations (retaining thermal-to-fast upscattering $\Sigma_{21}$) are:

$$
-D_1 \nabla^2 \phi_1 + \Sigma_{r1}\phi_1 - \Sigma_{21}\phi_2 = \frac{1}{k_0}\left(\nu\Sigma_{f1}\phi_1 + \nu\Sigma_{f2}\phi_2\right),
$$

$$
-D_2 \nabla^2 \phi_2 + \Sigma_{r2}\phi_2 - \Sigma_{12}\phi_1 = 0,
$$

where:
- $D_1, D_2$ are the fast and thermal diffusion coefficients ($\text{cm}$),
- $\Sigma_{r1} = \Sigma_{a1} + \Sigma_{12}$ and $\Sigma_{r2} = \Sigma_{a2} + \Sigma_{21}$ are the group removal cross sections ($\text{cm}^{-1}$),
- $\Sigma_{12}$ and $\Sigma_{21}$ are the $1\to 2$ downscattering and $2\to 1$ upscattering cross sections ($\text{cm}^{-1}$),
- $\nu\Sigma_{f1}, \nu\Sigma_{f2}$ are the group fission-neutron production cross sections ($\text{cm}^{-1}$).

For the spatially uniform fundamental mode ($\nabla^2\phi_g = 0$), let $\Phi_g^{(0)} = \int_\Omega \phi_g^{(0)}\,d^2\mathbf{r} = A\bar\phi_g$ denote the assembly-integrated clean fluxes. Setting the determinant of the homogeneous $2\times 2$ operator to zero yields the clean two-group infinite multiplication factor:

$$
k_0 = \frac{\nu\Sigma_{f1}\Sigma_{r2} + \nu\Sigma_{f2}\Sigma_{12}}{\Delta_0},
\qquad
\Delta_0 \equiv \Sigma_{r1}\Sigma_{r2} - \Sigma_{12}\Sigma_{21}.
$$

In a Monte Carlo $k$-eigenvalue calculation (such as OpenMC), all reaction rates and fluxes are normalized to **one fission source neutron per generation**:

$$
\int_\Omega \frac{1}{k_0}\left(\nu\Sigma_{f1}\phi_1^{(0)} + \nu\Sigma_{f2}\phi_2^{(0)}\right)d^2\mathbf{r} = 1.
$$

Integrating the clean equations over $\Omega$ under this fixed source normalization gives $\Sigma_{r1}\Phi_1^{(0)} - \Sigma_{21}\Phi_2^{(0)} = 1$ and $-\Sigma_{12}\Phi_1^{(0)} + \Sigma_{r2}\Phi_2^{(0)} = 0$, whence:

$$
\Phi_1^{(0)} = \frac{\Sigma_{r2}}{\Delta_0},
\qquad
\Phi_2^{(0)} = A\bar\phi_2 = \frac{\Sigma_{12}}{\Delta_0}.
$$

---

## 2. Perturbed Assembly, Exact Flat Mode ($m = n = 0$), and $k_\infty = k_0 - w\sum_i a_i$

Now introduce $N$ gadolinia-doped pins at positions $\mathbf{r}_1, \dots, \mathbf{r}_N \in \Omega$, where pin $j$ absorbs $a_j$ neutrons per source neutron. Treating gadolinium as a localized thermal sink $-\sum_{j=1}^N a_j\,\delta(\mathbf{r} - \mathbf{r}_j)$ in group 2, the perturbed equations with multiplication factor $k_\infty$ are:

$$
-D_1 \nabla^2 \phi_1 + \Sigma_{r1}\phi_1 - \Sigma_{21}\phi_2 = \frac{1}{k_\infty}\left(\nu\Sigma_{f1}\phi_1 + \nu\Sigma_{f2}\phi_2\right),
$$

$$
-D_2 \nabla^2 \phi_2 + \Sigma_{r2}\phi_2 - \Sigma_{12}\phi_1 = -\sum_{j=1}^N a_j\,\delta(\mathbf{r} - \mathbf{r}_j),
$$

subject to the **same fixed source normalization** (one fission neutron per generation):

$$
\int_\Omega \frac{1}{k_\infty}\left(\nu\Sigma_{f1}\phi_1(\mathbf{r}) + \nu\Sigma_{f2}\phi_2(\mathbf{r})\right)d^2\mathbf{r} = 1.
$$

### 2.1 Why the $m = n = 0$ Mode Requires Separate Care

Integrating both PDEs over $\Omega$ eliminates the diffusion terms ($\int_\Omega \nabla^2\phi_g\,d^2\mathbf{r} = 0$ by reflective boundary conditions) and projects directly onto the flat ($m = n = 0$) mode $\Phi_g = \int_\Omega \phi_g\,d^2\mathbf{r}$.

If one naively evaluated the non-flat Green's function $G(q)$ (derived in Section 3) at $q = 0$ with $k = k_0$, its denominator would vanish identically because the clean critical operator has a zero eigenvalue on the uniform mode. However, because the fission source integral is **clamped to $1$** rather than varying linearly with $(\Phi_1, \Phi_2)$, the integrated equations form a strictly nonsingular $2\times 2$ linear system with $a_{\text{tot}} \equiv \sum_{j=1}^N a_j$:

$$
\begin{pmatrix}
\Sigma_{r1} & -\Sigma_{21} \\
-\Sigma_{12} & \Sigma_{r2}
\end{pmatrix}
\begin{pmatrix}
\Phi_1 \\
\Phi_2
\end{pmatrix}
=
\begin{pmatrix}
1 \\
-a_{\text{tot}}
\end{pmatrix}.
$$

Inverting this matrix directly yields the exact assembly-integrated fluxes:

$$
\begin{pmatrix}
\Phi_1 \\
\Phi_2
\end{pmatrix}
=
\begin{pmatrix}
\Phi_1^{(0)} \\
\Phi_2^{(0)}
\end{pmatrix}
-
\frac{a_{\text{tot}}}{\Delta_0}
\begin{pmatrix}
\Sigma_{21} \\
\Sigma_{r1}
\end{pmatrix}.
$$

Thus the flat-mode thermal flux depression is:

$$
\delta\phi_2^{(0,0)} = \frac{\Phi_2 - \Phi_2^{(0)}}{A} = -\underbrace{\frac{\Sigma_{r1}}{\Sigma_{r1}\Sigma_{r2} - \Sigma_{12}\Sigma_{21}}}_{G_{00}}\,\frac{1}{A}\sum_{j=1}^N a_j.
$$

Equivalently, the exact flat-mode Green's function under fixed source normalization is

$$
G_{00} = \frac{\Sigma_{r1}}{\Sigma_{r1}\Sigma_{r2} - \Sigma_{12}\Sigma_{21}},
$$

which equals $G(q = 0)$ with fission-feedback terms suppressed ($\nu\Sigma_{f1}/k, \nu\Sigma_{f2}/k \to 0$) because global fission production is fixed by source normalization while $k_\infty$ absorbs the reactivity shift. Dividing $\delta\phi_2^{(0,0)}$ by $\bar\phi_2 = \Phi_2^{(0)}/A = \Sigma_{12}/(A\Delta_0)$ gives the exact flat-mode contribution to the normalized shadowing kernel:

$$
H_{ij}^{(0,0)} = \frac{1}{\bar\phi_2} G_{00}\,\psi_{00}(\mathbf{r}_i)\psi_{00}(\mathbf{r}_j)
= \frac{A\Delta_0}{\Sigma_{12}} \cdot \frac{\Sigma_{r1}}{\Delta_0} \cdot \frac{1}{A}
= \frac{\Sigma_{r1}}{\Sigma_{12}}.
$$

Physically, $\Sigma_{12}/\Sigma_{r1}$ is the resonance escape probability (the fraction of fast source neutrons that reach the thermal group), so absorbing $a_{\text{tot}}$ thermal neutrons reduces the global thermal flux by the exact fractional amount $(\Sigma_{r1}/\Sigma_{12})\,a_{\text{tot}}$.

### 2.2 Exact Reactivity-Worth Formula $k_\infty = k_0 - w\sum_i a_i$

By the fixed source normalization, $k_\infty = \nu\Sigma_{f1}\Phi_1 + \nu\Sigma_{f2}\Phi_2$. Substituting the exact integrated fluxes from Section 2.1 immediately yields:

$$
k_\infty = \underbrace{\left(\nu\Sigma_{f1}\Phi_1^{(0)} + \nu\Sigma_{f2}\Phi_2^{(0)}\right)}_{k_0}
- \underbrace{\left(\frac{\nu\Sigma_{f2}\Sigma_{r1} + \nu\Sigma_{f1}\Sigma_{21}}{\Sigma_{r1}\Sigma_{r2} - \Sigma_{12}\Sigma_{21}}\right)}_{w}
\sum_{i=1}^N a_i.
$$

Each absorbed thermal neutron therefore carries an exact, parameter-free importance weight $w$ determined solely by the clean-lattice two-group constants.

---

## 3. Non-Flat Cosine Modes and the Shadowing Kernel $H_{ij}$

The orthonormal eigenfunctions of $-\nabla^2$ on $\Omega = [0, L]^2$ satisfying reflective (Neumann) boundary conditions are:

$$
\psi_{mn}(x, y) = \frac{\sqrt{\epsilon_m\epsilon_n}}{L}\cos\!\left(\frac{m\pi x}{L}\right)\cos\!\left(\frac{n\pi y}{L}\right),
\qquad
\epsilon_0 = 1, \quad \epsilon_{m\ge 1} = 2,
$$

with eigenvalues $q_{mn}^2 = (m\pi/L)^2 + (n\pi/L)^2$ for integers $m, n \ge 0$.

For every non-flat mode $(m, n) \ne (0, 0)$, the eigenfunction has zero spatial mean ($\int_\Omega \psi_{mn}\,d^2\mathbf{r} = 0$), so the clean uniform flux does not enter. Projecting the perturbed two-group PDEs onto $\psi_{mn}$ (linearizing the clean-lattice Green's operator at $k = k_0$ so that $\mathbf{H}$ is a fixed property of the clean lattice) yields:

$$
\begin{pmatrix}
D_1 q_{mn}^2 + \Sigma_{r1} - \nu\Sigma_{f1}/k_0 & -\left(\nu\Sigma_{f2}/k_0 + \Sigma_{21}\right) \\
-\Sigma_{12} & D_2 q_{mn}^2 + \Sigma_{r2}
\end{pmatrix}
\begin{pmatrix}
\hat\phi_{1,mn} \\
\hat\phi_{2,mn}
\end{pmatrix}
=
\begin{pmatrix}
0 \\
-\sum_{j=1}^N a_j\,\psi_{mn}(\mathbf{r}_j)
\end{pmatrix}.
$$

Solving for the thermal mode amplitude gives $\hat\phi_{2,mn} = -G(q_{mn})\sum_{j=1}^N a_j\,\psi_{mn}(\mathbf{r}_j)$, where:

$$
G(q) = \frac{D_1 q^2 + \Sigma_{r1} - \nu\Sigma_{f1}/k_0}{\left(D_1 q^2 + \Sigma_{r1} - \nu\Sigma_{f1}/k_0\right)\left(D_2 q^2 + \Sigma_{r2}\right) - \Sigma_{12}\left(\nu\Sigma_{f2}/k_0 + \Sigma_{21}\right)}.
$$

Because $k_0$ satisfies the clean criticality condition, the denominator vanishes at $q = 0$ and is strictly positive for all $q > 0$ (since $D_1, D_2 > 0$ and $\Sigma_{r1} - \nu\Sigma_{f1}/k_0 > 0$).

### 3.1 Full Kernel, Finite-Pin Regularization, and Diagonal-Shift Invariance

Reconstructing the thermal flux drop $\delta\phi_2(\mathbf{r}_i)/\bar\phi_2 = -\sum_j H_{ij} a_j$ combines the flat mode and all non-flat modes:

$$
H_{ij} = \frac{1}{\bar\phi_2}\left[
G_{00}\,\psi_{00}(\mathbf{r}_i)\psi_{00}(\mathbf{r}_j)
+ \sum_{(m,n)\ne(0,0)} G(q_{mn})\,F^2(q_{mn})\,\psi_{mn}(\mathbf{r}_i)\psi_{mn}(\mathbf{r}_j)
\right] - c_{\text{self}}\,\delta_{ij}.
$$

Two practical details ensure exact numerical convergence and physical consistency on the diagonal $i = j$:

1. **Finite-pin form factor $F(q)$:** For point sinks ($F = 1$), $G(q) \sim (D_2 q^2)^{-1}$ at large $q$, making the 2D self-sum logarithmically divergent. Averaging the sink and flux over the circular fuel pellet of radius $r_f$ inserts $F(q) = 2 J_1(q r_f)/(q r_f)$, so $G(q) F^2(q) \sim q^{-5}$ converges rapidly and absolutely even for $i = j$.
2. **Self-depression subtraction $c_{\text{self}}$:** A lone gadolinia pin's own local flux depression is already encoded in the lone-pin strength $s_0$. Subtracting the infinite-medium self-Green's function

$$
c_{\text{self}} = \frac{1}{2\pi\bar\phi_2}\int_0^\infty G(q)\,F^2(q)\,q\,dq
$$

from $H_{ii}$ removes the pin's own free-space self-depression while **preserving** both the flat-mode global depletion and the real physical shadowing from mirror images of pin $i$ across reflective assembly boundaries (critical for edge and corner pins such as `(16, 16)`).

Moreover, for uniform clean pin powers ($p_i \equiv 1$), any constant diagonal shift $\tilde{\mathbf{H}} = \mathbf{H} + c\mathbf{I}$ leaves $\lambda$ **strictly invariant** and merely renormalizes $s_0$:

$$
\left(\mathbf{I} + \lambda \tilde s_0 (\mathbf{H} + c\mathbf{I})\right)^{-1}\tilde s_0\mathbf{1}
= \left(\mathbf{I} + \lambda s_0 \mathbf{H}\right)^{-1} s_0\mathbf{1},
\qquad
s_0 = \frac{\tilde s_0}{1 + \lambda \tilde s_0 c}.
$$

---

## 4. Coupled Shadowing System $\mathbf{a} = (\mathbf{I} + \lambda \mathbf{S}\mathbf{H})^{-1}\mathbf{s}$

In the absence of mutual shadowing, a lone gadolinia pin at site $i$ absorbs in proportion to the clean-lattice local pin power $p_i$ (normalized so $\langle p \rangle = 1$ over fuel pins):

$$
s_i = s_0\,p_i, \qquad \mathbf{S} = \mathrm{diag}(\mathbf{s}),
$$

where $s_0$ is the absorption strength of a lone gadolinia pin per source neutron.

When $N$ gadolinia pins are present simultaneously, the thermal flux seen by pin $i$ is reduced by the factor $1 - \lambda\sum_{j=1}^N H_{ij} a_j$, yielding the self-consistent linear closure:

$$
a_i = s_i\left(1 - \lambda\sum_{j=1}^N H_{ij} a_j\right)
\quad\Longleftrightarrow\quad
\left(\mathbf{I} + \lambda\mathbf{S}\mathbf{H}\right)\mathbf{a} = \mathbf{s}
\quad\Longleftrightarrow\quad
\mathbf{a} = \left(\mathbf{I} + \lambda\mathbf{S}\mathbf{H}\right)^{-1}\mathbf{s}.
$$

### 4.1 Physical Origin of the Strength Factor $\lambda$

Gadolinium absorbs predominantly in the thermal group ($E < 0.625\text{ eV}$), but a nonzero fraction $f$ of its total absorption occurs in epithermal resonances ($E > 0.625\text{ eV}$):

- Only the thermal share $(1 - f)$ of pin $j$'s absorption creates a thermal diffusion sink driving $\delta\phi_2$.
- Only the thermal share $(1 - f)$ of pin $i$'s absorption responds linearly to the depressed thermal flux $\phi_2(\mathbf{r}_i)$ (epithermal resonance absorption is governed by the much flatter fast/epithermal flux).

Combining both factors gives the leading physical scaling $\lambda \propto (1 - f)^2$, empirically calibrated across lattice conditions in the blueprint as $\lambda \approx 0.93\,(1 - f)^2$.

Expanding the matrix inverse as a Neumann series,

$$
\mathbf{a} = \mathbf{s} - \lambda\mathbf{S}\mathbf{H}\mathbf{s} + \lambda^2 (\mathbf{S}\mathbf{H})^2\mathbf{s} - \cdots,
$$

shows explicitly how the full linear solve resums all orders of mutual shadowing (pins shadow neighbors, which therefore absorb less and cast weaker shadows in turn).
