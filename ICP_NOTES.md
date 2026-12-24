# Projective Point-to-Plane ICP & Normal Equations (`H`, `b`) Notes

**Target Implementation:** [`app/src/main/cpp/src/pose_graph_optimizer.cpp`](file:///home/kiddos/projects/android/PocketScan/app/src/main/cpp/src/pose_graph_optimizer.cpp)  
**Key Functions:** `AccumulatePointToPlaneSystem` ([`#L1323-L1416`](file:///home/kiddos/projects/android/PocketScan/app/src/main/cpp/src/pose_graph_optimizer.cpp#L1323-L1416)) and `RefineRelativePoseProjectiveIcp`

---

## 1. What `AccumulatePointToPlaneSystem` Does

`AccumulatePointToPlaneSystem` builds the **linearized `6×6` Gauss–Newton normal equations** $H\,\Delta\xi = b$ for one iteration of **projective point-to-plane ICP** aligning `source_j` into `target_i`.

For every sampled pixel `(su, sv)` in `source_j` (spaced by `step`):

1. **Project into `target_i`:**  
   Transforms source 3D point $p_j$ and normal $n_j$ into `target_i`'s camera frame using the current pose estimate $T_{ij} = (R_{ij}, t_{ij})$:
   $$p = R_{ij} p_j + t_{ij}, \qquad n = R_{ij} n_j$$
   Projects $p$ onto pixel $(iu, iv)$ using `target_i`'s intrinsics $(f_x, f_y, c_x, c_y)$.

2. **Correspondence gating:**  
   Skips the point if it falls outside image bounds or `[kMinIcpDepthM, kMaxValidDepthM]`, or fails any of:
   - Normal agreement: $n \cdot m_i \ge \text{min\_normal\_dot}$ (default `0.65`)
   - 3D Euclidean distance: $\|p - q_i\| \le \text{max\_dist\_m}$
   - Plane distance: $|m_i \cdot (p - q_i)| \le \text{max\_dist\_m} \times \text{max\_plane\_err\_ratio}$ (default `0.85`)

3. **Signed point-to-plane residual & Huber IRLS weight:**
   $$r = m_i \cdot (p - q_i), \qquad w = \begin{cases} 1 & |r| \le \delta \\ \delta / |r| & |r| > \delta \end{cases}$$

4. **Accumulate normal equations:**
   ```cpp
   Vector6d J;
   J.head<3>() = m;
   J.tail<3>() = p.cross(m);

   out_H += w * (J * J.transpose());
   out_b -= (w * r) * J;
   ```

It also outputs `out_inliers`, `out_sum_sq_err` (for RMSE and `same_gate_rmse_ratio` verification), and `out_sum_sq_range` (used to compute the characteristic range scale $L$ for Hessian normalization).

---

## 2. Derivation of $J$, $H$, and $b$

### Goal
Find a small SE(3) pose update $\Delta\xi \in \mathbb{R}^6$ that minimizes the total Huber-weighted squared point-to-plane error across all valid correspondences $k = 1, \dots, N$:
$$E(\Delta\xi) = \frac{1}{2} \sum_{k=1}^{N} w_k \, r_k(\Delta\xi)^2$$

### Step 1: Left-SE(3) Perturbation
We parameterize the update as a **left-multiplied twist** $\Delta\xi = [\Delta v^T,\, \Delta\omega^T]^T$ (matching `PoseGraphOptimizer::ExpSe3`):
$$T_{ij}^{\text{new}} = \exp(\Delta\xi^\wedge)\, T_{ij}$$

For small $\Delta\xi$, first-order Taylor expansion gives:
$$\exp(\Delta\xi^\wedge) \approx \begin{bmatrix} I + [\Delta\omega]_\times & \Delta v \\ 0 & 1 \end{bmatrix}$$

Applying this to the transformed source point $p = R_{ij} p_j + t_{ij}$:
$$p(\Delta\xi) = \exp(\Delta\xi^\wedge)\, p \approx p + \Delta v + \Delta\omega \times p$$

### Step 2: Linearize the Residual to Get $J_k$
Plug $p(\Delta\xi)$ into the signed point-to-plane distance $r_k(\Delta\xi) = m_i^T (p(\Delta\xi) - q_i)$:
$$r_k(\Delta\xi) \approx \underbrace{m_i^T (p - q_i)}_{r_k} + m_i^T \Delta v + m_i^T (\Delta\omega \times p)$$

Apply the scalar triple product identity $a^T (b \times c) = b^T (c \times a)$ to isolate $\Delta\omega$:
$$m_i^T (\Delta\omega \times p) = \Delta\omega^T (p \times m_i) = (p \times m_i)^T \Delta\omega$$

So the linearized residual is:
$$r_k(\Delta\xi) \approx r_k + \underbrace{\begin{bmatrix} m_i^T & (p \times m_i)^T \end{bmatrix}}_{J_k^T} \Delta\xi = r_k + J_k^T \Delta\xi$$

Hence the `6×1` Jacobian vector (gradient of $r_k$ w.r.t. $\Delta\xi$) is:
$$J_k = \begin{bmatrix} m_i \\ p \times m_i \end{bmatrix}$$

### Step 3: Minimize the Quadratic Cost to Get $H$ and $b$
Substitute $r_k(\Delta\xi) \approx r_k + J_k^T \Delta\xi$ into $E(\Delta\xi)$:
$$E(\Delta\xi) \approx \frac{1}{2} \sum_{k=1}^{N} w_k \left( r_k^2 + 2 r_k J_k^T \Delta\xi + \Delta\xi^T J_k J_k^T \Delta\xi \right)$$

Take the gradient with respect to $\Delta\xi$ and set it to zero to find the minimum:
$$\nabla_{\Delta\xi} E(\Delta\xi) = \sum_{k=1}^{N} w_k r_k J_k + \left(\sum_{k=1}^{N} w_k J_k J_k^T\right) \Delta\xi = 0$$

Move the constant term to the right-hand side:
$$\underbrace{\left(\sum_{k=1}^{N} w_k J_k J_k^T\right)}_{H \in \mathbb{R}^{6\times 6}} \Delta\xi = \underbrace{-\sum_{k=1}^{N} w_k r_k J_k}_{b \in \mathbb{R}^{6\times 1}}$$

- **`H` (Gauss–Newton Hessian approximation):** Encodes how strongly the data constrains each 6-DOF pose direction (curvature of the cost surface).
- **`b` (Negative weighted gradient):** Points downhill toward the pose update that reduces the residuals.
- **Solve & update:** Solving $H\,\Delta\xi = b$ gives the optimal small twist step, applied via `T_ij = ExpSe3(delta_xi) * T_ij`.

---

## 3. Why Do This Math?

1. **No closed-form solution for robust point-to-plane ICP:**  
   Unlike unweighted point-to-point ICP (which has a closed-form Kabsch SVD solution), point-to-plane residuals with Huber weights cannot be solved directly in one shot. Linearizing around the current pose turns a nonlinear problem into a tiny `6×6` linear system solved in microseconds via `Eigen::LDLT` with **zero heap allocations**.

2. **Guaranteed descent & speed (Gauss–Newton vs. full Newton):**  
   A full Newton Hessian adds second-order curvature terms $\sum w_k r_k \nabla^2 r_k$, which are expensive to compute and can make the matrix indefinite (pushing steps uphill) when far from the minimum. Dropping them leaves $H = \sum w_k J_k J_k^T$, which is **always symmetric positive semi-definite (SPD)** and converges quickly near the solution.

3. **Seamless multi-modal sensor fusion:**  
   Because $H$ and $b$ are sums of weighted quadratic forms in the same 6-DOF tangent space, combining depth ICP, 2D SIFT reprojection (`AccumulateSiftReprojectionSystem`), and the ARCore VIO prior is just matrix/vector addition:
   $$H_{\text{total}} = H_{\text{depth}} + w_{\text{vis}}\, H_{\text{SIFT}} + P_{\text{degen}} + P_{\text{VIO}} + \epsilon I$$
   $$b_{\text{total}} = b_{\text{depth}} + w_{\text{vis}}\, b_{\text{SIFT}} - (P_{\text{degen}} + P_{\text{VIO}})\,\xi_{\text{err}}$$

4. **Directional degeneracy / observability detection:**  
   The eigendecomposition of the range-normalized Hessian $H_s$ directly reveals *which* geometric directions are constrained:
   - **Large eigenvalues ($\lambda \ge 0.04$):** Well-constrained axes (e.g., surface-normal depth, pitch/roll).
   - **Small eigenvalues ($\lambda < 0.04$):** Degenerate axes (e.g., sliding parallel to a flat table or wall).  
   PocketScan counts `well_constrained_dofs` and injects the VIO prior `P_degen` **only along the weak eigenvectors**, preventing planar-sliding drift while still refining the observable axes.

---

## 4. Mapping Between Math and Code

| Math | Code in [`pose_graph_optimizer.cpp`](file:///home/kiddos/projects/android/PocketScan/app/src/main/cpp/src/pose_graph_optimizer.cpp) |
| :--- | :--- |
| $p = R_{ij} p_j + t_{ij}$ | `const Eigen::Vector3d p = R_ij * pj_f.cast<double>() + t_ij;` |
| $r = m_i^T (p - q_i)$ | `const double r = m.dot(diff);` |
| $w = \min(1, \delta / \|r\|)$ | `const double w = (abs_r <= huber_delta_m) ? 1.0 : (huber_delta_m / abs_r);` |
| $J = [m_i^T,\; (p \times m_i)^T]^T$ | `J.head<3>() = m; J.tail<3>() = p.cross(m);` |
| $H \mathrel{+}= w J J^T$ | `out_H += w * (J * J.transpose());` |
| $b \mathrel{-}= w r J$ | `out_b -= (w * r) * J;` |
| Solve $H\,\Delta\xi = b$ | `const Vector6d delta_xi_s = H_total_s.ldlt().solve(b_total_s);` |
| $T_{ij} \leftarrow \exp(\Delta\xi^\wedge)\, T_{ij}$ | `T_ij = ExpSe3(delta_xi) * T_ij;` |
