import gguf, numpy as np, struct

MODEL = "/mnt/g/AI/Olala-v1.0-mini-7A1B-GGUF/Olala-v1.0-mini-7A1B-q5_k_m.gguf"
r = gguf.GGUFReader(MODEL)
td = {t.name: t for t in r.tensors}


def deq(n):
    return gguf.dequantize(np.array(td[n].data), td[n].tensor_type)


def dump(name):
    raw = open(f"/tmp/ol_dump2/{name}.bin", "rb").read()
    hdr = struct.unpack("iiii", raw[:16])
    a = np.frombuffer(raw[16:], dtype=np.float32)
    # hdr = (ne0,ne1,ne2,ne3); ggml row-major flatten: reshape(ne3,ne2,ne1,ne0)
    return a.reshape(hdr[3], hdr[2], hdr[1], hdr[0]).squeeze()


H = 48
Dqk = 128
Dv = 64
R = 4
angles = 32
eps = 1e-6
cur = dump("m_00_00_in")  # [5,1536]
L = cur.shape[0]
print("cur", cur.shape)

# ---- static projection ----
ssm_in = deq("blk.0.ssm_in.weight")  # [6288,1536]
proj_static = cur.astype(np.float32) @ ssm_in.T.astype(np.float32)  # [5,6288]
per = proj_static.reshape(L, H, 2 * Dv + 3)  # [5,48,131]
z_in = per[:, :, :Dv]
x_in = per[:, :, Dv : 2 * Dv]
dt_raw = per[:, :, 2 * Dv]
A_raw = per[:, :, 2 * Dv + 1]
trap_raw = per[:, :, 2 * Dv + 2]

# ---- dynamic projection ----
ssm_dyn = deq("blk.0.ssm_in_dyn.weight")  # [1056,1536]
proj_dyn = cur.astype(np.float32) @ ssm_dyn.T.astype(np.float32)  # [5,1056]
BC = R * Dqk  # 512
B = proj_dyn[:, :BC].reshape(L, R, Dqk)
C = proj_dyn[:, BC : 2 * BC].reshape(L, R, Dqk)
ang = proj_dyn[:, 2 * BC :]


# RMSNorm over Dqk (last dim) then * norm_w, then + bias[H,R,Dqk]
def rms_last(x, eps=1e-6):
    ss = np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True)
    return (x / np.sqrt(ss + eps)).astype(np.float32)


bn = deq("blk.0.ssm_b_norm.weight")
cn = deq("blk.0.ssm_c_norm.weight")
bb = deq("blk.0.ssm_b_bias").reshape(H, R, Dqk)  # [48,4,128]
cb = deq("blk.0.ssm_c_bias").reshape(H, R, Dqk)
Bn = rms_last(B) * bn  # [5,4,128]
Cn = rms_last(C) * cn
# broadcast head: [5,4,128] -> [5,48,4,128]
kf = Bn[:, None, :, :] + bb[None, :, :, :]  # [5,48,4,128]
qf = Cn[:, None, :, :] + cb[None, :, :, :]

# ---- MIMO v/z ----
mx = deq("blk.0.ssm_mimo_x").reshape(H, R, Dv)  # [48,4,64]
mz = deq("blk.0.ssm_mimo_z").reshape(H, R, Dv)
vf = x_in[:, :, None, :] * mx[None, :, :, :]  # [5,48,4,64]
zf = z_in[:, :, None, :] * mz[None, :, :, :]

# compare against dumps (dump reshape [5,48,4,128] for qf/kf, [5,48,4,64] vf/zf)
for name, mine in [("m_00_01_qf", qf), ("m_00_02_kf", kf), ("m_00_03_vf", vf), ("m_00_04_zf", zf)]:
    ref = dump(name)
    print(
        f"{name}: mine.shape={mine.shape} ref.shape={ref.shape} corr={np.corrcoef(mine.ravel(), ref.ravel())[0, 1]:.6f} rms={np.sqrt(np.mean(mine**2)):.5f}/{np.sqrt(np.mean(ref**2)):.5f}"
    )
