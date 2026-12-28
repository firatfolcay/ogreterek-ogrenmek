"""Sızıntı kurallarının (sıfırla / cevaptan önce kes) aynı üretici çıktılarına verdiği ödülü karşılaştırır.
Yalnızca DOĞRU üretici çıktıları kullanılır: aralarındaki fark tamamen ek ödülden gelir."""
import numpy as np, pandas as pd
from ortak import *

sat = []
for v in ("gsm8k", "math"):
    df = pd.DataFrame(oku(HAM / f"onolcum_{v}_ogrenci_onek.jsonl"))
    df["b"] = df.basari.map(np.mean)
    for T, d in df.groupby("T"):
        a = ["id", "ornek"]
        k = d[d.kip == "ham"].set_index(a)[["sizdi", "uzunluk", "uretici_dogru", "b"]]
        k["kes"] = d[d.kip == "cevap_oncesi"].set_index(a).b
        k["kes"] = k.kes.fillna(k.b)
        k["sifirla"] = np.where(k.sizdi, 0.0, k.b)
        k = k[k.uretici_dogru].reset_index()
        kar = k.groupby("id").filter(lambda g: g.sizdi.nunique() == 2)   # iki türü de içeren sorular
        if kar.id.nunique() < 5:
            continue
        o = kar.groupby(["id", "sizdi"])[["uzunluk", "sifirla", "kes"]].mean().unstack()
        f = lambda s: (o[s][True] - o[s][False])
        se = lambda x: x.std(ddof=1) / len(x) ** .5
        sat.append({"veri": v, "T": T, "soru": len(o), "uzunluk_sızan": round(o.uzunluk[True].mean()), "uzunluk_sızmayan": round(o.uzunluk[False].mean()),
                    "öğrenci_sızan_kesilmiş_%": round(100*o.kes[True].mean(), 1), "öğrenci_sızmayan_%": round(100*o.kes[False].mean(), 1),
                    "ödül_farkı_kes": f"{f('kes').mean():+.2f}±{1.96*se(f('kes')):.2f}", "ödül_farkı_sıfırla": f"{f('sifirla').mean():+.2f}±{1.96*se(f('sifirla')):.2f}"})
t = pd.DataFrame(sat); t.to_csv(TABLO / "tablo04_onolcum_sizinti_kurali.csv", index=False)
print(t.to_string(index=False))
