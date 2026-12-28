"""Ek ödülün grup içi varyansını gerçek sinyal ve örnekleme gürültüsü olarak ayırır.

b_i, K denemenin ortalamasıdır: Var(b_i) = Var(p_i) + E[p_i(1-p_i)]/K. İkinci terim, denemelerin
yansız örneklem varyansından kestirilip çıkarılır. Güvenilirlik = sinyal / toplam.
"""
import numpy as np, pandas as pd
from ortak import *

rng = np.random.default_rng(TOHUM)
sat = []
for v in ("gsm8k", "math"):
    df = pd.DataFrame(oku(HAM / f"onolcum_{v}_ogrenci_onek.jsonl"))
    df["b"] = df.basari.map(np.mean)
    K = len(df.basari[0])
    df["g"] = df.b * (1 - df.b) / (K - 1)          # ortalamanın gürültü varyansı (yansız)
    for T, d in df.groupby("T"):
        ham = d[d.kip == "ham"]
        for ad, k in (("ham", ham), ("cevap_oncesi", pd.concat([ham[~ham.sizdi], d[d.kip == "cevap_oncesi"]]))):
            q = k.groupby("id").agg(top=("b", lambda s: s.var(ddof=1)), gur=("g", "mean"))
            sinyal = q.top - q.gur
            idx = rng.integers(0, len(q), (4000, len(q)))
            boot = sinyal.values[idx].mean(1) / q.top.values[idx].mean(1)
            bm = k.b - k.groupby("id").b.transform("mean")
            dm = k.uretici_dogru.astype(float); dm = dm - dm.groupby(k.id).transform("mean")
            r = sinyal.mean() / q.top.mean()
            sat.append({"veri": v, "T": T, "önek": ad, "sinyal_std": round(max(sinyal.mean(), 0) ** .5, 3), "gürültü_std": round(q.gur.mean() ** .5, 3),
                        "güvenilirlik_K4": round(r, 2), "GA95": f"{np.quantile(boot, .025):.2f}..{np.quantile(boot, .975):.2f}",
                        "güvenilirlik_K8": round(sinyal.mean() / (sinyal.mean() + q.gur.mean() / 2), 2),
                        "r_üretici_doğru": round(np.corrcoef(bm, dm)[0, 1], 2)})
t = pd.DataFrame(sat)
t.to_csv(TABLO / "tablo03_onolcum_sinyal_gurultu.csv", index=False)
print(t.to_string(index=False))
