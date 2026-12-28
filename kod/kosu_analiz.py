"""Koşuların tablo ve grafikleri: python kosu_analiz.py --onek tablo05_ilk_taban gsm8k_grpo_ilk [diğer koşular] [--bolme dogrulama]"""
import argparse, json
from collections import Counter
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ayarlar import KOSULAR
from ortak import *

RENK = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#cccccc", "axes.grid": True,
                     "axes.axisbelow": True, "grid.color": "#ececec", "axes.titlelocation": "left", "axes.titleweight": "bold", "legend.frameon": False})
rng = np.random.default_rng(TOHUM)
DUSUNME = 151668  # Qwen3 </think>: düşünme modu kapalıyken kendiliğinden ortaya çıkarsa izlenir


def aralik(a, B=5000):
    a = np.asarray(a, float)
    o = 100 * a[rng.integers(0, len(a), (B, len(a)))].mean(1)
    return np.quantile(o, .025), np.quantile(o, .975)


def cogunluk(x):
    """Çoğunluk oyu: en sık kutu cevabı doğru mu (eşitlikte ilk görülen)."""
    k = [c["kutu"] for c in x["ciktilar"] if c["kutu"] is not None]
    if not k: return False
    en = Counter(k).most_common(1)[0][0]
    return next(c["dogru"] for c in x["ciktilar"] if c["kutu"] == en)


def olcumler(kosu, veri, bolme):
    s = {}
    for kok in (KOSULAR / "_temel", KOSULAR / kosu):
        for f in kok.glob(f"olcum_{veri}_{bolme}_adim*_uretici.jsonl"):
            a = int(f.name.split("_adim")[1].split("_")[0])
            d = oku(f)
            r = {"dogru": np.array([np.mean([c["dogru"] for c in x["ciktilar"]]) for x in d]), "maj": np.array([cogunluk(x) for x in d]),
                 "uz": np.mean([len(c["ids"]) for x in d for c in x["ciktilar"]]), "dus": np.mean([DUSUNME in c["ids"] for x in d for c in x["ciktilar"]]), "bit": np.mean([not c["bitti"] for x in d for c in x["ciktilar"]])}
            for g in sorted(kok.glob(f"olcum_{veri}_{bolme}_adim{a}_ogrenci_*.jsonl")):
                o = pd.DataFrame(oku(g)); e = g.stem.split("ogrenci_")[1]   # T128 (sabit önek) ya da R70 (oran)
                r["ogr_" + e] = o.assign(b=o.basari).groupby("id", sort=False).b.mean().values
                r["siz_" + e] = o.sizdi.mean()
                if e.startswith("T"):
                    r["ogr"], r["siz"] = r["ogr_" + e], r["siz_" + e]
            s[a] = r
    return dict(sorted(s.items()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("kosular", nargs="+"); p.add_argument("--onek", required=True); p.add_argument("--bolme", default="dogrulama")
    p.add_argument("--sekil", required=True); p = p.parse_args()
    sat = []
    fig, ax = plt.subplots(2, 2, figsize=(10, 6.2), constrained_layout=True)
    for renk, k in zip(RENK, p.kosular):
        ayar = json.loads((KOSULAR / k / "ayar.json").read_text())
        g = [x for x in json.loads((KOSULAR / k / "gunluk.json").read_text())["adimlar"] if "rewards/dogruluk/mean" in x]
        adim = [x["step"] for x in g]
        duz = lambda a: pd.Series([float(x[a]) for x in g]).rolling(20, min_periods=5).mean()
        ax[0, 0].plot(adim, 100 * duz("rewards/dogruluk/mean"), color=renk, lw=2, label=k)
        ax[0, 1].plot(adim, 100 * duz("frac_reward_zero_std"), color=renk, lw=2, label=k)
        m = olcumler(k, ayar["veri"], p.bolme)
        t = m[0]
        for a, r in m.items():
            ga = aralik(r["dogru"]); s = {"koşu": k, "adım": a, "doğruluk_%": round(100 * r["dogru"].mean(), 1), "GA95": f"{ga[0]:.1f}-{ga[1]:.1f}"}
            f = aralik(r["dogru"] - t["dogru"])
            s["fark_puan"] = round(100 * (r["dogru"] - t["dogru"]).mean(), 1); s["fark_GA95"] = f"{f[0]:+.1f}..{f[1]:+.1f}" if a else ""
            s["maj@8_%"] = round(100 * r["maj"].mean(), 1)
            if "ogr" in r: s["öğrenci_önekten_%"] = round(100 * r["ogr"].mean(), 1); s["sızıntı_%"] = round(100 * r["siz"], 1)
            s["ort_token"] = round(r["uz"]); s["bitmeyen_%"] = round(100 * r["bit"], 1); sat.append(s)
        x = list(m); y = [100 * r["dogru"].mean() for r in m.values()]; ga = [aralik(r["dogru"]) for r in m.values()]
        ax[1, 0].errorbar(x, y, yerr=[[b - g[0] for b, g in zip(y, ga)], [g[1] - b for b, g in zip(y, ga)]], color=renk, lw=2, marker="o", ms=6, capsize=3, elinewidth=1, label=k)
        if all("ogr" in r for r in m.values()):
            ax[1, 1].plot(x, [100 * r["ogr"].mean() for r in m.values()], color=renk, lw=2, marker="o", ms=6, label=k)
    for a, b, yl in ((ax[0, 0], "Eğitim ödülü: doğruluk", "% (20 adım ort.)"), (ax[0, 1], "Tüm çıktıları aynı ödülü alan soru", "% (20 adım ort.)"),
                     (ax[1, 0], f"{ {"dogrulama": "Doğrulama", "test": "Test"}.get(p.bolme, p.bolme)} doğruluğu (%95 GA)", "%"), (ax[1, 1], "Öğrencinin önekten başarısı", "%")):
        a.set(title=b, xlabel="Eğitim adımı", ylabel=yl)
    if len(p.kosular) > 1:
        fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=len(p.kosular))
    for u in ("png", "pdf"): fig.savefig(GRAFIK / f"{p.sekil}.{u}", dpi=200, bbox_inches="tight", facecolor="white")
    t = pd.DataFrame(sat); t.to_csv(TABLO / f"{p.onek}.csv", index=False); print(t.to_string(index=False))
