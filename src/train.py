import csv, glob, os, pickle, re, numpy as np
X, y = [], []
labels = sorted(d for d in os.listdir("data") if os.path.isdir(os.path.join("data", d)))
num_re = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$")
for lbl in labels:
    for p in sorted(glob.glob(os.path.join("data", lbl, "*.csv"))):
        with open(p, encoding="utf-8", errors="ignore") as f:
            delim = ";" if ";" in f.readline() else ","
            f.seek(0)
            for r in csv.reader(f, delimiter=delim):
                vals = [float(c.strip()) for c in r if num_re.match(c.strip())]
                if len(vals) >= 10:
                    X.append(vals); y.append(lbl)
if len(X) < 10 or len(set(y)) < 2: raise SystemExit(f"Not enough data: {len(X)}")
lens = {len(v) for v in X}
common_len = max(lens, key=lambda k: sum(1 for v in X if len(v) == k))
pairs = [(v, l) for v, l in zip(X, y) if len(v) == common_len]
X, y = np.array([p[0] for p in pairs], dtype=np.float32), np.array([p[1] for p in pairs])
mean, std = X.mean(axis=0), X.std(axis=0) + 1e-6
Xn = (X - mean) / std
rng = np.random.default_rng(42)
tr, te = [], []
for lbl in labels:
    idx = np.arange(len(Xn))[y == lbl]; rng.shuffle(idx); s = max(1, int(0.8 * len(idx)))
    tr.extend(idx[:s]); te.extend(idx[s:])
X_tr, y_tr, X_te, y_te = Xn[tr], y[tr], Xn[te], y[te]
protos = {lbl: X_tr[y_tr == lbl].mean(axis=0) for lbl in labels}
preds = np.array([min(protos, key=lambda l: np.linalg.norm(row - protos[l])) for row in X_te])
print(f"Total: {len(X)} | Train: {len(X_tr)} | Test: {len(X_te)} | Acc: {(preds == y_te).mean()*100:.2f}%")
li = {l: i for i, l in enumerate(labels)}
cm = np.zeros((len(labels), len(labels)), dtype=int)
for t, p in zip(y_te, preds): cm[li[t], li[p]] += 1
print("Confusion Matrix (rows=true, cols=pred) | Labels:", " ".join(labels))
for lbl, row in zip(labels, cm): print(f"{lbl}: " + " ".join(str(v) for v in row))
with open("models/sign_model.pkl", "wb") as f: pickle.dump({"labels": labels, "mean": mean, "std": std, "prototypes": protos}, f)
