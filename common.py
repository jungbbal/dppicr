"""Constants shared by every script. Changing a number here changes the experiment; log it."""
import os
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
RUNS = os.path.join(ROOT, "runs")
RESULTS = os.path.join(ROOT, "results")
FIGS = os.path.join(ROOT, "figs")

# ---- plant:  m a = u - b v - m g yhat,   |u_i| <= U_MAX
DT = 0.05
G = 9.81
B = 0.5
U_MAX = 50.0
GVEC = np.array([0.0, G])

# ---- task
GOAL = np.array([0.0, 2.0])
START = np.array([0.0, 0.0])
START_STD = 0.05
OBS_C = np.array([0.0, 1.0])
OBS_R = 0.3
OBS_MARGIN = 0.12          # the expert plans at r + margin (covers inter-node motion at 3 m/s)
NOISE_POS = 1e-3
NOISE_VEL = 1e-2
WARMUP = 12                # model-free probe steps, u = (0, M_NOM g), identical for every row
M_NOM = 1.25
T_POLICY = 100             # policy steps after the warm-up
T_TOTAL = WARMUP + T_POLICY
SUCC_POS = 0.10
SUCC_VEL = 0.10
SUCC_POS_LOOSE = 0.20

# ---- masses
M_TRAIN = (0.5, 2.0)
M_OOD = (2.0, 4.0)
JUMP_FROM, JUMP_TO = 1.0, 3.0
JUMP_STEP = WARMUP + 20    # t = 1.0 s into the policy phase, before the obstacle

# ---- context window / policy horizons
HIST = 12                  # transitions in the context window
LATENT = 4
T_OBS, T_PRED, T_ACT = 2, 16, 8
