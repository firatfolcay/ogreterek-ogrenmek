"""Ön ölçümün ham çıktılarından tablo ve grafik üretir (GPU gerektirmez)."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ortak import *

MAVI, TURUNCU, TURKUAZ, METIN, SOLUK = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#cccccc", "axes.grid": True, "axes.axisbelow": True, "grid.color": "#ececec",
                     "text.color": METIN, "axes.labelcolor": SOLUK, "xtick.color": SOLUK, "ytick.color": SOLUK,
                     "axes.titlelocation": "left", "axes.titleweight": "bold", "legend.frameon": False})
ADLAR = {"gsm8k": "GSM8K", "math": "MATH (zorluk 3-5)"}
rng = np.random.default_rng(TOHUM)


def guven(soru_ort, B=5000):
    """Sorular üzerinden bootstrap %95 güven aralığı (yüzde)."""
    a = np.asarray(soru_ort, float)
    o = a[rng.integers(0, len(a), (B, len(a)))].mean(1)
    return f"{100*np.quantile(o, .025):.1f}-{100*np.quantile(o, .975):.1f}"


def kaydet(df, ad, baslik):
    df.to_csv(TABLO / f"{ad}.csv", index=False)
    print(f"\n### {baslik}\n{df.to_string(index=False)}")


def kaydet_grafik(fig, ad):
    for u in ("png", "pdf"):
        fig.savefig(GRAFIK / f"{ad}.{u}", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


taban, onekler, uzunluk = [], {}, {}
for v in ADLAR:
    for mod in ("dusunmesiz", "dusunmeli"):
        d = oku(HAM / f"onolcum_{v}_uretici_{mod}.jsonl")
        so = [np.mean([c["dogru"] for c in x["ciktilar"]]) for x in d]
        L = [len(c["ids"]) for x in d for c in x["ciktilar"]]
        if mod == "dusunmesiz":
            uzunluk[v] = L
        taban.append({"veri": ADLAR[v], "model": "Qwen3-1.7B (üretici)", "mod": mod, "soru": len(d),
                      "örnek/soru": len(d[0]["ciktilar"]), "doğruluk_%": round(100*np.mean(so), 1), "GA95": guven(so),
                      "karışık_soru_%": round(100*np.mean([0 < s < 1 for s in so]), 1) if len(d[0]["ciktilar"]) > 1 else None,
                      "token_medyan": int(np.median(L)), "token_p90": int(np.quantile(L, .9)),
                      "tamamlanmayan_%": round(100*np.mean([not c["bitti"] for x in d for c in x["ciktilar"]]), 1)})
    d = oku(HAM / f"onolcum_{v}_ogrenci_tek.jsonl")
    so = [np.mean(x["dogru"]) for x in d]
    L = [u for x in d for u in x["uzunluk"]]
    taban.append({"veri": ADLAR[v], "model": "Qwen3-0.6B (öğrenci)", "mod": "dusunmesiz", "soru": len(d), "örnek/soru": 4,
                  "doğruluk_%": round(100*np.mean(so), 1), "GA95": guven(so),
                  "karışık_soru_%": round(100*np.mean([0 < s < 1 for s in so]), 1),
                  "token_medyan": int(np.median(L)), "token_p90": int(np.quantile(L, .9))})
    onekler[v] = (pd.DataFrame(oku(HAM / f"onolcum_{v}_ogrenci_onek.jsonl")), {x["id"]: np.mean(x["dogru"]) for x in d})
kaydet(pd.DataFrame(taban), "tablo01_onolcum_temel_dogruluk", "Tablo 1. Eğitimsiz modellerin doğrulama başarısı")

ozet = []
for v, (df, tek) in onekler.items():
    df["b"] = df.basari.map(np.mean)
    for T, g in df.groupby("T"):
        ham = g[g.kip == "ham"]
        kes = pd.concat([ham[~ham.sizdi], g[g.kip == "cevap_oncesi"]])
        sifir = ham.assign(b=np.where(ham.sizdi, 0.0, ham.b))
        s = {"veri": ADLAR[v], "T": T, "öğrenci_tek_%": round(100*np.mean([tek[i] for i in ham.id.unique()]), 1),
             "sızıntı_%": round(100*ham.sizdi.mean(), 1)}
        for ad, k in (("ham", ham), ("sıfırla", sifir), ("cevap_öncesi", kes)):
            s[f"{ad}_başarı_%"] = round(100*k.b.mean(), 1)
            s[f"{ad}_grupiçi_std"] = round(k.groupby("id").b.std(ddof=0).mean(), 3)
            # Üretici doğruluğundan bağımsız ek sinyal: yalnız doğru üretici çıktıları içinde değişim
            s[f"{ad}_doğrularda_std"] = round(k[k.uretici_dogru].groupby("id").b.std(ddof=0).mean(), 3)
            s[f"{ad}_r_uzunluk"] = round(k.b.sub(k.groupby("id").b.transform("mean")).corr(
                k.uzunluk.sub(k.groupby("id").uzunluk.transform("mean"))), 2)
        ozet.append(s)
oz = pd.DataFrame(ozet)
kaydet(oz, "tablo02_onolcum_onek_analizi", "Tablo 2. Önek uzunluğuna göre öğrenci başarısı ve sızıntı")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, constrained_layout=True)
for a, v in zip(ax, ADLAR):
    k = oz[oz.veri == ADLAR[v]]
    a.plot(k["T"], k["ham_başarı_%"], color=MAVI, lw=2, marker="o", ms=7, label="Öğrenci, ham önekten")
    a.plot(k["T"], k["cevap_öncesi_başarı_%"], color=TURUNCU, lw=2, marker="s", ms=7, label="Öğrenci, cevaptan önce kesilen önekten")
    a.plot(k["T"], k["sızıntı_%"], color=TURKUAZ, lw=2, marker="^", ms=7, label="Cevabı içeren önek oranı")
    a.axhline(k["öğrenci_tek_%"].iloc[0], color=SOLUK, lw=1.2, ls=(0, (4, 3)), label="Öğrenci tek başına")
    a.set(title=ADLAR[v], xlabel="Önek uzunluğu T (token)", xticks=k["T"], ylim=(0, 100))
ax[0].set_ylabel("Oran (%)")
fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=4, fontsize=9)
kaydet_grafik(fig, "sekil01_onolcum_onek_uzunlugu")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.2), constrained_layout=True)
for a, v in zip(ax, ADLAR):
    a.hist(np.clip(uzunluk[v], 0, 1500), bins=40, color=MAVI, edgecolor="white", lw=.8)
    m = np.median(uzunluk[v])
    a.axvline(m, color=METIN, lw=1.2, ls=(0, (4, 3)))
    a.text(m + 25, a.get_ylim()[1]*.93, f"medyan {m:.0f}", fontsize=9)
    a.set(title=ADLAR[v], xlabel="Üretici çıktı uzunluğu (token, 1500'de kırpıldı)", ylabel="Çıktı sayısı")
kaydet_grafik(fig, "sekil02_onolcum_cikti_uzunlugu")
