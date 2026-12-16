import gguf, numpy as np, struct

MODEL = "/mnt/g/AI/Olala-v1.0-mini-7A1B-GGUF/Olala-v1.0-mini-7A1B-q5_k_m.gguf"
r = gguf.GGUFReader(MODEL)
td = {t.name: t for t in r.tensors}


def deq(n):
    return gguf.dequantize(np.array(td[n].data), td[n].tensor_type)


def dump(p):
    raw = open(p, "rb").read()
    h = struct.unpack("iiii", raw[:16])
    return np.frombuffer(raw[16:], dtype=np.float32).reshape(h[3], h[2], h[1], h[0]).squeeze()


raw = open("/tmp/ol_blocks/block_04_in.bin", "rb").read()
h = struct.unpack("iiii", raw[:16])
cur = np.frombuffer(raw[16:], dtype=np.float32).reshape(h[1], h[0])  # [L,1536]
L = cur.shape[0]
H = 48
Hn = 12
R = 4
Dh = 128
Hs = 36
snr = 3
eps = 1e-6
gate_b = 1.15
softcap = 150.0

# dump refs
ref_qproj = dump("/tmp/ol_vdump2/v_04_01_qproj.bin")  # [L,6144]
ref_k = dump("/tmp/ol_vdump2/v_04_02_k.bin")  # [L,Hn,Dh] (raw TPA, pre-shift)
ref_v = dump("/tmp/ol_vdump2/v_04_03_v.bin")
ref_diff = dump("/tmp/ol_vdump2/v_04_07_diff.bin")  # [L,Hs*Dh]
ref_yattn = dump("/tmp/ol_vdump2/v_04_08_yattn.bin")

# Q projection
wq = deq("blk.4.attn_q.weight")
Q = cur.astype(np.float32) @ wq.T.astype(np.float32)  # [L,6144] = [L,H*Dh]
print("qproj corr", np.corrcoef(Q.ravel(), ref_qproj.ravel())[0, 1])

# TPA K/V raw
wa_k = deq("blk.4.attn_wa_k.weight")
wb_k = deq("blk.4.attn_wb_k.weight")
wa_v = deq("blk.4.attn_wa_v.weight")
wb_v = deq("blk.4.attn_wb_v.weight")


def tpa(wa, wb):
    A = (cur.astype(np.float32) @ wa.T.astype(np.float32)).reshape(L, Hn, R)
    B = (cur.astype(np.float32) @ wb.T.astype(np.float32)).reshape(L, R, Dh)
    K = np.zeros((L, Hn, Dh), dtype=np.float32)
    for t in range(L):
        for hn in range(Hn):
            for d in range(Dh):
                K[t, hn, d] = sum(B[t, rr, d] * A[t, hn, rr] for rr in range(R)) / R
    return K


Kraw = tpa(wa_k, wb_k)
Vraw = tpa(wa_v, wb_v)
print("Kraw corr", np.corrcoef(Kraw.ravel(), ref_k.ravel())[0, 1])
print("Vraw corr", np.corrcoef(Vraw.ravel(), ref_v.ravel())[0, 1])

# QK norm
qn = deq("blk.4.attn_q_norm.weight")
kn = deq("blk.4.attn_k_norm.weight")
Qn = Q.reshape(L, H, Dh).copy()
for t in range(L):
    for hh in range(H):
        q = Qn[t, hh]
        ss = np.mean(q.astype(np.float64) ** 2)
        rs = 1 / np.sqrt(ss + eps)
        Qn[t, hh] = q * rs * qn
# K raw shift first: pos mask
shift_k = deq("blk.4.attn_shift_k.weight")
shift_v = deq("blk.4.attn_shift_v.weight")
ak = 1 / (1 + np.exp(-(cur.astype(np.float32) @ shift_k.T.astype(np.float32))))  # [L,Hn]
av = 1 / (1 + np.exp(-(cur.astype(np.float32) @ shift_v.T.astype(np.float32))))
pos = np.arange(L, dtype=np.float32)
pmask = np.clip(pos, 0, 1)  # first token 0
ak = ak * pmask[:, None]
av = av * pmask[:, None]
# Kprev: prev token, first token 0
Kshift = np.zeros_like(Kraw)
Vshift = np.zeros_like(Vraw)
Kshift[0] = Kraw[0] * (1 - ak[0])[:, None]  # prev=0
Vshift[0] = Vraw[0] * (1 - av[0])[:, None]
for t in range(1, L):
    Kshift[t] = Kraw[t - 1] * ak[t][:, None] + Kraw[t] * (1 - ak[t])[:, None]
    Vshift[t] = Vraw[t - 1] * av[t][:, None] + Vraw[t] * (1 - av[t])[:, None]
Kn = Kshift.copy()
for t in range(L):
    for hn in range(Hn):
        k = Kn[t, hn]
        ss = np.mean(k.astype(np.float64) ** 2)
        rs = 1 / np.sqrt(ss + eps)
        Kn[t, hn] = k * rs * kn

# scalable softmax: Q *= scaler[h]*log(min(pos+1,wsize)), wsize=32768
scaler = deq("blk.4.attn_softmax_scaler")
lp = np.log(np.minimum(pos + 1, 32768))
Qn = Qn * (lp[:, None, None]) * (scaler[None, :, None])
# attention: Q[H] attend K[V heads], GQA: signal heads share noise KV. head h -> kv head h//(H/Hn)=h//4
# Actually n_head=48, n_kv=12, G=4. head h -> kv h//G.
# scaled dot product, causal mask, softcap, softmax, @V
kq_scale = 1.0 / Dh
attn = np.zeros((L, H, Dh), dtype=np.float32)
for t in range(L):
    for hh in range(H):
        kvhh = hh // (H // Hn)  # = hh//4
        q = Qn[t, hh]  # [Dh]
        scores = np.zeros(t + 1, dtype=np.float32)
        for s in range(t + 1):
            dot = float(np.dot(q, Kn[s, kvhh])) * kq_scale
            if softcap > 0:
                dot = softcap * np.tanh(dot / softcap)
            scores[s] = dot
        mx = scores.max()
        ex = np.exp(scores - mx)
        p = ex / ex.sum()
        o = np.zeros(Dh, dtype=np.float32)
        for s in range(t + 1):
            o += p[s] * Vshift[s, kvhh]
        attn[t, hh] = o

# diff combine: attn reshape [Dh, snr+1, Hn, L] -> signal first snr, noise last
diff = np.zeros((L, Hs, Dh), dtype=np.float32)
lam = 1 / (
    1 + np.exp(-(cur.astype(np.float32) @ deq("blk.4.attn_lambda.weight").T.astype(np.float32)))
)  # [L,Hn]
for t in range(L):
    for hn in range(Hn):
        noise = attn[t, hn * (snr + 1) + snr]  # noise head
        for k in range(snr):
            sig = attn[t, hn * (snr + 1) + k]
            diff[t, hn * snr + k] = sig - noise * lam[t, hn]
print(
    "diff corr",
    np.corrcoef(diff.ravel(), ref_diff.ravel())[0, 1],
    "rms",
    np.sqrt(np.mean(diff**2)),
    np.sqrt(np.mean(ref_diff**2)),
)

# gate
gate = deq("blk.4.attn_gate.weight")
g = cur.astype(np.float32) @ gate.T.astype(np.float32) + gate_b  # [L,Hs*Dh]
g = g / (1 + np.exp(-g))
yattn = diff.reshape(L, Hs * Dh) * g
print(
    "yattn corr",
    np.corrcoef(yattn.ravel(), ref_yattn.ravel())[0, 1],
    "rms",
    np.sqrt(np.mean(yattn**2)),
    np.sqrt(np.mean(ref_yattn**2)),
)
