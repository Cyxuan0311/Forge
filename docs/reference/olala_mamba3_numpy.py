import gguf, numpy as np, struct

exec(open("/tmp/verify_olala_proj.py").read().split("# compare against dumps")[0])

# weights
mimo_o = deq("blk.0.ssm_mimo_o").reshape(H, R, Dv)  # [48,4,64]
dt_bias = deq("blk.0.ssm_dt_bias")  # [48]
D_skip = deq("blk.0.ssm_d")  # [48]

# recompute projections (from verify script logic)
ssm_in = deq("blk.0.ssm_in.weight")
proj_static = cur.astype(np.float32) @ ssm_in.T.astype(np.float32)
per = proj_static.reshape(L, H, 2 * Dv + 3)
x_in = per[:, :, Dv : 2 * Dv]
z_in = per[:, :, :Dv]
dt_raw = per[:, :, 2 * Dv]
A_raw = per[:, :, 2 * Dv + 1]
trap_raw = per[:, :, 2 * Dv + 2]
ssm_dyn = deq("blk.0.ssm_in_dyn.weight")
proj_dyn = cur.astype(np.float32) @ ssm_dyn.T.astype(np.float32)
BC = R * Dqk
B = proj_dyn[:, :BC].reshape(L, R, Dqk)
C = proj_dyn[:, BC : 2 * BC].reshape(L, R, Dqk)
ang_raw = proj_dyn[:, 2 * BC :]  # [5,32]

bn = deq("blk.0.ssm_b_norm.weight")
cn = deq("blk.0.ssm_c_norm.weight")
bb = deq("blk.0.ssm_b_bias").reshape(H, R, Dqk)
cb = deq("blk.0.ssm_c_bias").reshape(H, R, Dqk)
Bn = rms_last(B) * bn
Cn = rms_last(C) * cn
kf = Bn[:, None, :, :] + bb[None, :, :, :]  # [5,48,4,128]
qf = Cn[:, None, :, :] + cb[None, :, :, :]
mx = deq("blk.0.ssm_mimo_x").reshape(H, R, Dv)
mz = deq("blk.0.ssm_mimo_z").reshape(H, R, Dv)
vf = x_in[:, :, None, :] * mx[None, :, :, :]  # [5,48,4,64]
zf = z_in[:, :, None, :] * mz[None, :, :, :]


def sp(x):
    pos = np.maximum(x, 0)
    return pos + np.log1p(np.exp(-np.abs(x)))


# discretisation: [5,48]
dt = sp(dt_raw + dt_bias[None, :])
a_neg = np.minimum(-sp(A_raw), -1e-4)
alpha = np.exp(a_neg * dt)
trap = 1 / (1 + np.exp(-trap_raw))
beta = (1 - trap) * dt * alpha
gamma = trap * dt

# angle state (start zero), wrap
quarter = Dqk // 4  # 32 = num_angles
ang_state = np.zeros((H, angles), dtype=np.float32)
# v/w per head: w = silu(zf)*mimo_o  (zf already z*mimo_z)
w = (zf / (1 + np.exp(-zf))) * mimo_o[None, :, :, :]  # [5,48,4,64]
# D skip seed: y = D*w*v
# state S [H,Dv,Dqk], K_state [H,R,Dqk], V_state [H,R,Dv]
S = np.zeros((H, Dv, Dqk), dtype=np.float32)
Kst = np.zeros((H, R, Dqk), dtype=np.float32)
Vst = np.zeros((H, R, Dv), dtype=np.float32)
y = np.zeros((L, Dv, H), dtype=np.float32)  # [token, Dv, H]

for t in range(L):
    # angle update
    tan_ang = np.tanh(ang_raw[t]) * np.pi  # [32]
    ang_state = ang_state + tan_ang[None, :] * dt[t, :, None]
    ang_state = ang_state - 2 * np.pi * np.round(ang_state / (2 * np.pi))
    cs = np.cos(ang_state)
    sn = np.sin(ang_state)  # [48,32]
    # rotary on qf/kf: pair (i, i+quarter) for i in 0..quarter-1
    qr = qf[t].copy()
    kr = kf[t].copy()  # [48,4,128]
    for rr in range(R):
        q = qr[:, rr, :]
        k = kr[:, rr, :]
        q0 = q[:, :quarter].copy()
        q2 = q[:, quarter : 2 * quarter].copy()
        k0 = k[:, :quarter].copy()
        k2 = k[:, quarter : 2 * quarter].copy()
        q[:, :quarter] = q0 * cs - q2 * sn
        q[:, quarter : 2 * quarter] = q0 * sn + q2 * cs
        k[:, :quarter] = k0 * cs - k2 * sn
        k[:, quarter : 2 * quarter] = k0 * sn + k2 * cs
    # D skip: y[t] = sum_r D*w*v
    y[t] += np.sum(D_skip[:, None, None] * w[t] * vf[t], axis=1).T  # [H,Dv]->[Dv,H]
    # state sweep using olala_step_v2 with TB=1, R=4
    for h in range(H):
        for p in range(Dv):
            s = S[h, p].copy()  # [Dqk]
            kv_prev = np.sum(Vst[h, :, p][:, None] * Kst[h, :, :], axis=0)  # [Dqk]
            kv = np.sum(vf[t, h, :, p][:, None] * kr[h, :, :], axis=0)  # [Dqk]
            qw = np.sum(w[t, h, :, p][:, None] * qr[h, :, :], axis=0)  # [Dqk]
            s = alpha[t, h] * s + beta[t, h] * kv_prev + gamma[t, h] * kv
            y[t, p, h] += np.sum(s * qw)
            S[h, p] = s
        Kst[h] = kr[h]
        Vst[h] = vf[t, h]

# kernel_out dump shape (64,48,5,1) -> [L,Dv,H]
ref = dump("m_00_06_kernel_out")  # reshape(1,5,48,64) then squeeze -> [5,48,64]
print("y mine", y.shape, "ref", ref.shape)
# y is [L,Dv,H]; ref is [L,H,Dv]? check
if ref.shape == (L, Dv, H):
    mine = y
elif ref.shape == (L, H, Dv):
    mine = y.transpose(0, 2, 1)
else:
    mine = y
print(
    "corr",
    np.corrcoef(mine.ravel(), ref.ravel())[0, 1],
    "rms",
    np.sqrt(np.mean(mine**2)),
    np.sqrt(np.mean(ref**2)),
)
