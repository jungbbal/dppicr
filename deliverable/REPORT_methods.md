# Methods as actually run (dp_picr, 2026-12-20/21)

## Plant and task
- 2-D point mass, m ẍ = u − b ẋ − m g ŷ with g = 9.81, b = 0.5 (known), dt = 0.05 s, exact zero-order-hold discretisation; input saturation |u_i| ≤ 50 N.
- Reach (0, 2) from (0, 0) + N(0, 0.05²) with zero velocity; circular obstacle at (0, 1), r = 0.3; episode = 12 warm-up steps + 100 policy steps (5.6 s). Observation = (x, y, ẋ, ẏ) with noise σ = 1 mm / 1 cm/s.
- Warm-up (identical for every row, model-free): a nominal-mass hold u = 1.25 (g ŷ + 30 (p₀ − p) − 10 v) + N(0, 2²) for 0.6 s. It fills the first 12-transition context window; its drift (≤ 0.2 m in range, 0.57 m at 4 kg) is the first thing the context sees.
- Success: ‖p_T − goal‖ < 0.1 m, ‖v_T‖ < 0.1 m/s, no collision (loose: 0.2 m, 0.2 m/s). An episode freezes at its collision.
- Masses: train U[0.5, 2]; ID eval U[0.5, 2]; OOD eval U[2, 4]; jump 1 → 3 kg at t = 1.0 s of the policy phase.

## Expert and data
- NMPC (casadi/ipopt), horizon 30, exact dynamics with the true m, input box, speed box |v_i| ≤ 3 m/s, obstacle inflated to r + 0.12, cost Σ‖p − goal‖² + 0.1‖v‖² + 1e-3‖u‖² + 0.05‖Δu‖² (+10× terminal). Left/right chosen by a coin flip per episode; it enters only through the first warm start.
- The first expert (no Δu penalty) launched with a 50 N, 0.3 s impulse that one in a thousand actions reached; a 10k-step diffusion policy could not reproduce it and clipped the obstacle. The Δu-penalised expert (max u_y 24 N, |Δu| p99 2.4 N) is the one imitated. Both pass G0/G1 (tables in results/).
- demos.npz: 1,000 episodes, m ~ U[0.5, 2], 100 % success, 0 collisions, 49.7 % left.
- excite.npz (PICR pretraining only): 1,000 episodes, m ~ U[0.5, 2]; input = a regulator toward random waypoints with a random mass belief U[0.3, 3] and random gains, all resampled every 20 steps, plus N(0, 3²) noise; m is the only per-episode constant. excite_ood.npz: 300 episodes, m ~ U[2, 4.5].
- RMA phase-2 data: 1,000 on-policy episodes of the phase-1 (oracle-z) policy with N(0, 2²) action noise, per seed and per injection route.

## Context estimators (window = last 12 transitions of (v, u, Δv/dt), 72-d)
- PICR: cdelan ContextEncoder (MLP 256×3 → μ, log σ², latent 4) + cdelan DeLaNCore (dof 2, hidden 128, FiLM depth 2) evaluated at q = 0, so H(z), g(z) are functions of z alone and m is readable as tr H/2 (or g_y/g). ẍ = H⁻¹(u − b v − g − c). Loss: 8-step RK4 rollout (normalised) + 0.1·InfoNCE with same-episode positives (two views ≥ 12 frames apart, τ 0.1) + 1e-4 KL. 30 epochs on excite.npz, 260 k parameters. Frozen; z = μ. Variants (FiLM limit, temperature) and an InfoNCE-off ablation were trained as diagnostics and selected by ID validation only.
- RMA-style: rma_baseline RmaPredAdapter (Linear embed → Conv1d (4,2),(3,1) → Linear, LeakyReLU, width 150, 160 k parameters) regressing μ_ψ(m) ∈ R⁴ by MSE on the phase-2 windows (30 epochs). Frozen at test.
- Oracle: μ_ψ(m), a 1→64→4 MLP learned jointly with the policy (RMA phase 1); at test it receives the true current m.

## Policies
- Diffusion Policy (Chi et al. 2023, CNN): T_o 2, T_p 16, T_a 8; ConditionalUnet1D down dims (48, 96, 192), kernel 5, GroupNorm 8, ~2.4 M parameters; DDPM 100 steps, squared-cosine schedule, ε-prediction, EMA 0.999; DDIM 10 steps at test. Observations and actions normalised to [−1, 1] by data min/max. AdamW 1e-4, batch 256, 60 k steps (≈ 150 epochs), 3 seeds.
- Injection: concat = z appended to the observation condition (which Chi's blocks FiLM into every layer); film = z gets its own zero-initialised, tanh-bounded FiLM in every residual block on top of that.
- MSE-BC: MLP 3×512 on the same inputs regressing the 16-step chunk, 15 k steps.
- Rows: None; Oracle (concat, FiLM); PICR (concat, FiLM); RMA (concat, FiLM) = the Oracle policies with the adapter's ẑ swapped in at test (RMA's own deployment scheme, no retraining).
- Follow-up rows (added 2026-12-21 after the pre-registered variant selection): PICR InfoNCE-off (concat, FiLM) = the same policy recipe with the selected InfoNCE-off encoder; RMA-z frozen regressor (concat, FiLM) = the RmaPredAdapter trunk plus a linear head regressing m, trained on the same excite windows as PICR, then frozen and used exactly like PICR's z (the structure-free counterpart of the PICR row under an identical training/deployment scheme).

## Evaluation
- 100 episodes per condition with identical episode seeds across rows; 3 seeds; mean ± std over seeds.
- Metrics: success, final error, collision, left/right ratio; latent adaptation time after the jump (steps until |m̂ − 3| < 0.3 kg for 5 consecutive steps); m̂ vs m (Spearman, slope, MAE) on ID and OOD; PCA of z on the ID cloud, OOD projected on ID-PC1 (z_ood_sep protocol); stale-z control (z frozen at the jump).
- Context statistics (Tables 3, 5 and the m̂/PCA figures) use only the steps before an episode's collision: the simulator freezes a collided episode, and a frozen state with non-zero commanded force reads as an ever heavier mass, which contaminated the first version of these tables (m̂ after the jump appeared to climb to 4 kg). Per-episode m̂ = mean over settled, pre-collision steps (t ≥ 20).

## Pre-registered selection rule for the PICR variant (written 2026-12-21 00:05, before any variant finished)
Candidates: FiLM (limit, T) ∈ {(1.0, 1.0) default, (0.3, 3.0) the Franka paper's gate, (1.0, 3.0)} and an InfoNCE-off ablation, 3 seeds each, all trained on excite.npz only.
The PICR used by the policies is chosen by the **mean ID validation 8-step rollout error** over seeds; a difference under 5 % relative is a tie and keeps the default. OOD numbers (excite_ood, 2–4.5 kg) are reported for every candidate but never used for the choice.
