"""Arama ve asıl eğitimin özet tablo/grafikleri.

    python ozet.py hpo    -> tablo06_hpo_gsm8k.csv, sekil04_hpo_gsm8k.{png,pdf}
    python ozet.py asil   -> tablo07_asil_gsm8k_dogrulama.csv, tablo08_asil_gsm8k_test.csv, sekil05_asil_gsm8k.{png,pdf}
    python ozet.py mathlr -> tablo09_math_lr_arama.csv, sekil06_math_lr_arama.{png,pdf}
    python ozet.py mathkol -> tablo10_math_kollar_dogrulama.csv, sekil07_math_kollar.{png,pdf}
"""
import json, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ayarlar import KOSULAR
from ortak import TABLO, GRAFIK
from kosu_analiz import olcumler, aralik, RENK
from arama import fark, TOHUMLAR


def ayar(ad):
    return json.loads((KOSULAR / ad / "ayar.json").read_text())


def hiz(ad):
    g = json.loads((KOSULAR / ad / "gunluk.json").read_text())
    return g["sure_sn"] / ayar(ad)["adim"]


def hpo():
    adlar = sorted(k.name for k in KOSULAR.glob("hpo_*") if (k / "gunluk.json").exists())
    sat = []
    for ad in adlar:
        a, o = ayar(ad), olcumler(ad, "gsm8k", "dogrulama")
        son = max(o)
        f = fark(o[son]["dogru"], o[0]["dogru"])
        sat.append({"koşu": ad, "kol": "standart" if a["kol"] == "grpo" else "öğrenci ödüllü", "lr": a["lr"],
                    "λ": a["lam"] if a["kol"] != "grpo" else "", "T": a["T"] if a["kol"] != "grpo" else "", "ölçek": a["olcek"],
                    "doğruluk_50_%": round(100 * o[50]["dogru"].mean(), 1) if 50 in o else "",
                    f"doğruluk_{son}_%": round(100 * o[son]["dogru"].mean(), 1),
                    "fark_adım0": f"{f[0]:+.1f} ({f[1]:+.1f}..{f[2]:+.1f})",
                    "öğrenci_önekten_%": round(100 * o[son]["ogr"].mean(), 1) if "ogr" in o[son] else "",
                    "ort_token": round(o[son]["uz"]), "düşünme_%": round(100 * o[son]["dus"], 1), "sn/adım": round(hiz(ad), 1)})
    d = pd.DataFrame(sat)
    d.to_csv(TABLO / "tablo06_hpo_gsm8k.csv", index=False)
    print(d.to_string(index=False))
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(d) + 1.2))
    y = np.arange(len(d))[::-1]
    for i, ad in enumerate(d["koşu"]):
        o = olcumler(ad, "gsm8k", "dogrulama"); son = max(o)
        m, (l, h) = 100 * o[son]["dogru"].mean(), aralik(o[son]["dogru"])
        r = RENK[0] if d["kol"][i] == "standart" else RENK[1]
        ax.errorbar(m, y[i], xerr=[[m - l], [h - m]], fmt="o", color=r, ms=7, capsize=3, lw=2)
    ax.axvline(100 * olcumler(adlar[0], "gsm8k", "dogrulama")[0]["dogru"].mean(), color="#888888", ls="--", lw=1)
    ax.set_yticks(y, d["koşu"]); ax.set_xlabel("Doğrulama doğruluğu, %95 GA (100. adım; kesikli çizgi: eğitimsiz)")
    ax.set_title("Hiperparametre araması (GSM8K)")
    ax.plot([], [], "o", color=RENK[0], label="GRPO"); ax.plot([], [], "o", color=RENK[1], label="GRPO-TR")
    fig.legend(loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    for u in ("png", "pdf"):
        fig.savefig(GRAFIK / f"sekil04_hpo_gsm8k.{u}", dpi=200)


def asil():
    kol = {"grpo": "standart", "ogr": "öğrenci ödüllü"}
    for bolme, ad_t in (("dogrulama", "tablo07_asil_gsm8k_dogrulama"), ("test", "tablo08_asil_gsm8k_test")):
        sat, son_d = [], {}
        for k in kol:
            for t in TOHUMLAR:
                ad = f"ana_{k}_t{t}"
                if not (KOSULAR / ad / "gunluk.json").exists():
                    continue
                o = olcumler(ad, "gsm8k", bolme)
                son = max(o)
                if son == 0:
                    continue
                son_d[(k, t)] = o[son]
                f = fark(o[son]["dogru"], o[0]["dogru"])
                sat.append({"kol": kol[k], "tohum": t, "adım": son, "doğruluk_%": round(100 * o[son]["dogru"].mean(), 1),
                            "fark_adım0": f"{f[0]:+.1f} ({f[1]:+.1f}..{f[2]:+.1f})", "maj@8_%": round(100 * o[son]["maj"].mean(), 1),
                            "öğrenci_önekten_%": round(100 * o[son]["ogr"].mean(), 1) if "ogr" in o[son] else "",
                            "ort_token": round(o[son]["uz"]), "düşünme_%": round(100 * o[son]["dus"], 1), "bitmeyen_%": round(100 * o[son]["bit"], 1), "eğitimsiz_%": round(100 * o[0]["dogru"].mean(), 1)})
        if not sat:
            continue
        d = pd.DataFrame(sat)
        # kol ortalamaları ve kollar arası fark (tohumlar ortalaması, soru düzeyinde eşleştirilmiş bootstrap)
        for k in kol:
            s = [v for (kk, _), v in son_d.items() if kk == k]
            if s:
                sat.append({"kol": kol[k], "tohum": "ort ± ss", "doğruluk_%": f"{np.mean([100*v['dogru'].mean() for v in s]):.1f} ± {np.std([100*v['dogru'].mean() for v in s], ddof=1) if len(s)>1 else 0:.1f}",
                            "öğrenci_önekten_%": f"{np.mean([100*v['ogr'].mean() for v in s if 'ogr' in v]):.1f}"})
        g = [v for (k, _), v in son_d.items() if k == "grpo"]; o_ = [v for (k, _), v in son_d.items() if k == "ogr"]
        if g and o_:
            f = fark(np.mean([v["dogru"] for v in o_], 0), np.mean([v["dogru"] for v in g], 0))
            sat.append({"kol": "öğrenci ödüllü − standart", "tohum": "soru düzeyi eşl. %95 GA", "doğruluk_%": f"{f[0]:+.2f} ({f[1]:+.2f}..{f[2]:+.2f})"})
            if all("ogr" in v for v in g + o_):
                f = fark(np.mean([v["ogr"] for v in o_], 0), np.mean([v["ogr"] for v in g], 0))
                sat[-1]["öğrenci_önekten_%"] = f"{f[0]:+.2f} ({f[1]:+.2f}..{f[2]:+.2f})"
        d = pd.DataFrame(sat)
        d.to_csv(TABLO / f"{ad_t}.csv", index=False)
        print(bolme); print(d.to_string(index=False))
    # Şekil: doğrulama eğrileri, tohum ortalaması ± aralık
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for j, k in enumerate(kol):
        egri = {}
        for t in TOHUMLAR:
            ad = f"ana_{k}_t{t}"
            if (KOSULAR / ad / "gunluk.json").exists():
                for a, r in olcumler(ad, "gsm8k", "dogrulama").items():
                    egri.setdefault(a, []).append((100 * r["dogru"].mean(), 100 * r["ogr"].mean() if "ogr" in r else np.nan))
        if not egri:
            continue
        A = sorted(egri)
        for i in range(2):
            v = [np.array([x[i] for x in egri[a]]) for a in A]
            m = [x.mean() for x in v]
            ax[i].plot(A, m, "-o", color=RENK[j], lw=2, ms=6, label={"grpo": "GRPO", "ogr": "GRPO-TR"}[k])
            ax[i].fill_between(A, [x.min() for x in v], [x.max() for x in v], color=RENK[j], alpha=.15, lw=0)
    ax[0].set_title("Doğrulama doğruluğu"); ax[1].set_title("Öğrencinin önekten başarısı (T = 128)")
    for a in ax:
        a.set_xlabel("Eğitim adımı"); a.set_ylabel("%")
    ax[0].legend(); fig.text(0.5, -0.02, "Çizgi: 3 tohum ortalaması; gölge: en düşük–en yüksek tohum", ha="center", fontsize=9)
    fig.tight_layout()
    for u in ("png", "pdf"):
        fig.savefig(GRAFIK / f"sekil05_asil_gsm8k.{u}", dpi=200, bbox_inches="tight")


def mathlr():
    from arama import MATH_LR
    sat, fig_v = [], []
    for lr in MATH_LR:
        ad = f"m_grpo_lr{lr}_t42"
        if not (KOSULAR / ad / "gunluk.json").exists():
            continue
        o = olcumler(ad, "math", "dogrulama")
        g = [x for x in json.loads((KOSULAR / ad / "gunluk.json").read_text())["adimlar"] if "rewards/dogruluk/mean" in x]
        fig_v.append((lr, o, g))
        for a, r in o.items():
            f = fark(r["dogru"], o[0]["dogru"]) if a else None
            s = {"lr": lr if a else "— (eğitimsiz)", "adım": a, "doğruluk_%": round(100 * r["dogru"].mean(), 1),
                 "fark_adım0": f"{f[0]:+.1f} ({f[1]:+.1f}..{f[2]:+.1f})" if f else "", "maj@4_%": round(100 * r["maj"].mean(), 1),
                 "ort_token": round(r["uz"]), "bitmeyen_%": round(100 * r["bit"], 1)}
            for e in ("R70", "T384"):
                if "ogr_" + e in r:
                    s[f"öğrenci_{e}_%"] = round(100 * r["ogr_" + e].mean(), 1); s[f"sızıntı_{e}_%"] = round(100 * r["siz_" + e], 1)
            if a or not sat:
                sat.append(s)
    d = pd.DataFrame(sat).fillna("")
    d.to_csv(TABLO / "tablo09_math_lr_arama.csv", index=False)
    print(d.to_string(index=False))
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
    for j, (lr, o, g) in enumerate(fig_v):
        r = RENK[j]; et = f"lr = {lr}"
        A = list(o); y = [100 * o[a]["dogru"].mean() for a in A]; ga = [aralik(o[a]["dogru"]) for a in A]
        ax[0].errorbar(A, y, yerr=[[v - q[0] for v, q in zip(y, ga)], [q[1] - v for v, q in zip(y, ga)]], color=r, lw=2, marker="o", ms=6, capsize=3, label=et)
        adim = [x["step"] for x in g]
        duz = lambda k: pd.Series([float(x[k]) for x in g]).rolling(15, min_periods=5).mean()
        ax[1].plot(adim, 100 * duz("rewards/dogruluk/mean"), color=r, lw=2, label=et)
        ax[2].plot(adim, duz("completions/mean_length"), color=r, lw=2, label=et)
    ax[0].set_title("Doğrulama doğruluğu (%95 GA)"); ax[0].set_ylabel("%"); ax[0].set_ylim(bottom=0)
    ax[1].set_title("Eğitim doğruluk ödülü (15 adım ort.)"); ax[1].set_ylabel("%")
    ax[2].set_title("Ortalama çıktı uzunluğu (token)")
    for a in ax:
        a.set_xlabel("Eğitim adımı"); a.grid(alpha=.25, lw=.6)
    h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=len(l) if len(l) <= 4 else 3)
    fig.suptitle("Öğrenme oranı araması: GRPO, MATH, tohum 42")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for u in ("png", "pdf"):
        fig.savefig(GRAFIK / f"sekil06_math_lr_arama.{u}", dpi=200)


def mathkol():
    from arama import MATH_KOLLAR, math_ad, SECIM_MATH
    lr = json.loads(SECIM_MATH.read_text())["lr"]
    ad_k = {"grpo": "GRPO", "rltr": "RLTR", "sabit": "RLTR-Fixed", "oneri": "CLTR-α0.1", "oneri_a1": "CLTR", "kismi": "CLTR-PC"}
    sat, veri = [], {}
    for kol in MATH_KOLLAR:
        for t in TOHUMLAR:
            ad = math_ad(kol, t, lr)
            if not (KOSULAR / ad / "gunluk.json").exists():
                continue
            o = olcumler(ad, "math", "dogrulama")
            if 150 not in o or "ogr_R70" not in o[150]:
                continue
            g = [x for x in json.loads((KOSULAR / ad / "gunluk.json").read_text())["adimlar"] if "rewards/dogruluk/mean" in x]
            veri[(kol, t)] = (o, g)
            r, b = o[150], o[0]
            f = fark(r["dogru"], b["dogru"])
            sat.append({"kol": ad_k[kol], "tohum": t, "doğruluk_%": round(100 * r["dogru"].mean(), 1),
                        "fark_eğitimsiz": f"{f[0]:+.1f} ({f[1]:+.1f}..{f[2]:+.1f})", "maj@4_%": round(100 * r["maj"].mean(), 1),
                        "öğrenci_R70_%": round(100 * r["ogr_R70"].mean(), 1), "sızıntı_R70_%": round(100 * r["siz_R70"], 1),
                        "öğrenci_T384_%": round(100 * r["ogr_T384"].mean(), 1), "sızıntı_T384_%": round(100 * r["siz_T384"], 1),
                        "ort_token": round(r["uz"]), "bitmeyen_%": round(100 * r["bit"], 1)})
    b = next(iter(veri.values()))[0][0]
    sat.insert(0, {"kol": "eğitimsiz", "tohum": "", "doğruluk_%": round(100 * b["dogru"].mean(), 1), "maj@4_%": round(100 * b["maj"].mean(), 1),
                   "öğrenci_R70_%": round(100 * b["ogr_R70"].mean(), 1), "sızıntı_R70_%": round(100 * b["siz_R70"], 1),
                   "öğrenci_T384_%": round(100 * b["ogr_T384"].mean(), 1), "sızıntı_T384_%": round(100 * b["siz_T384"], 1),
                   "ort_token": round(b["uz"]), "bitmeyen_%": round(100 * b["bit"], 1)})
    d = pd.DataFrame(sat).fillna("")
    d.to_csv(TABLO / "tablo10_math_kollar_dogrulama.csv", index=False)
    print(d.to_string(index=False))
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
    for j, kol in enumerate(MATH_KOLLAR):
        tt = [t for (k, t) in veri if k == kol]
        if not tt:
            continue
        A = sorted(veri[(kol, tt[0])][0])
        v = np.array([[100 * veri[(kol, t)][0][a]["dogru"].mean() for a in A] for t in tt])
        ax[0].plot(A, v.mean(0), "-o", color=RENK[j], lw=2, ms=6, label=ad_k[kol])
        if len(tt) > 1:
            ax[0].fill_between(A, v.min(0), v.max(0), color=RENK[j], alpha=.15, lw=0)
        for t in tt:
            g = veri[(kol, t)][1]; adim = [x["step"] for x in g]
            duz = lambda k: pd.Series([float(x[k]) for x in g]).rolling(15, min_periods=5).mean()
            ax[1].plot(adim, duz("completions/mean_length"), color=RENK[j], lw=2, alpha=1 if t == tt[0] else .5)
            if "ogrenci/sizinti_orani" in g[0]:
                ax[2].plot(adim, 100 * duz("ogrenci/sizinti_orani"), color=RENK[j], lw=2, alpha=1 if t == tt[0] else .5)
    ax[0].set_title("Doğrulama doğruluğu"); ax[0].set_ylabel("%")
    ax[1].set_title("Ortalama çıktı uzunluğu (eğitim, token)")
    ax[2].set_title("Eğitimde sızıntı oranı"); ax[2].set_ylabel("%")
    for a in ax:
        a.set_xlabel("Eğitim adımı"); a.grid(alpha=.25, lw=.6)
    h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=len(l) if len(l) <= 4 else 3)
    n = len({t for _, t in veri})
    fig.suptitle(f"MATH, {n} tohum" + ("; gölge: en düşük ve en yüksek tohum" if n > 1 else ""))
    fig.tight_layout(rect=(0, 0.07 if len(l) <= 4 else 0.13, 1, 1))
    for u in ("png", "pdf"):
        fig.savefig(GRAFIK / f"sekil07_math_kollar.{u}", dpi=200)


if __name__ == "__main__":
    {"hpo": hpo, "asil": asil, "mathlr": mathlr, "mathkol": mathkol}[sys.argv[1]]()
