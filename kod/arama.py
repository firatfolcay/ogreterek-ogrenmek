"""Hiperparametre araması, asıl eğitim ve test ölçümünü sırayla, gözetimsiz yürütür.

    python arama.py hpo     # iki turlu arama (100 adım, doğrulama), kararları kendisi verir
    python arama.py asil    # seçilen ayarlarla 3 tohum × 250 adım, iki kol
    python arama.py test    # asıl koşuların son kontrol noktası ve eğitimsiz model test kümesinde

Bitmiş koşu ve ölçümler atlanır; betik yarıda kalırsa aynı komutla sürdürülür.
Seçim kuralı (deneyden önce belirlendi): doğrulama doğruluğu en yüksek aday, o ana kadarki seçime göre
eşleştirilmiş bootstrap %95 GA'nın alt sınırı 0'ın üstündeyse seçilir; değilse önceki seçim korunur.
Kararlar kosular/kararlar.jsonl dosyasına yazılır.
"""
import json, subprocess, sys, time
import numpy as np
from ayarlar import KOSULAR
from ortak import KOK, oku

PY = str(KOK / ".venv/bin/python")
GUNLUK = KOSULAR / "gunlukler"
KARAR = KOSULAR / "kararlar.jsonl"
TOHUMLAR = [42, 43, 44]


def calistir(args, log):
    GUNLUK.mkdir(exist_ok=True)
    t = time.time()
    with open(GUNLUK / log, "a") as f:
        r = subprocess.run([PY, *args], cwd=KOK / "kod", stdout=f, stderr=subprocess.STDOUT)
    print(f"[{time.strftime('%H:%M')}] {' '.join(args[:2])} ... {(time.time()-t)/60:.0f} dk, çıkış {r.returncode}", flush=True)
    if r.returncode:
        sys.exit(f"HATA: {args} başarısız, günlük: {GUNLUK / log}")


def kosu(ad, adim, ogrenci_olc=True, **ayar):
    k = KOSULAR / ad
    if not (k / "gunluk.json").exists():   # yarıda kalmışsa egit.py son kontrol noktasından sürdürür
        arg = ["egit.py", "--ad", ad, "--adim", str(adim)]
        for a, v in ayar.items():
            arg += [f"--{a}", str(v)]
        calistir(arg, f"{ad}.log")
    calistir(["degerlendir.py", ad] + (["--ogrenci"] if ogrenci_olc else []), f"{ad}_olcum.log")
    return ad


def dogruluk(ad, adim, bolme="dogrulama", veri="gsm8k"):
    """Soru başına doğru çıktı oranı (soru sırası tüm koşularda aynı)."""
    k = KOSULAR / ("_temel" if adim == 0 else ad)
    return np.array([np.mean([c["dogru"] for c in x["ciktilar"]]) for x in oku(k / f"olcum_{veri}_{bolme}_adim{adim}_uretici.jsonl")])


def fark(a, b, B=10000):
    rng = np.random.default_rng(0)
    d = a - b
    o = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    return 100 * d.mean(), 100 * np.quantile(o, .025), 100 * np.quantile(o, .975)


def sec(tur, secili, adaylar, adim):
    """secili: (ad, ayar) — o ana kadarki seçim; adaylar: [(ad, ayar)]."""
    s = dogruluk(secili[0], adim)
    kayit = {"tur": tur, "onceki": secili[0], "onceki_dogruluk": round(100 * s.mean(), 2), "adaylar": []}
    en = None
    for ad, ay in adaylar:
        if ad == secili[0]:
            continue
        f = fark(dogruluk(ad, adim), s)
        kayit["adaylar"].append({"ad": ad, "dogruluk": round(100 * dogruluk(ad, adim).mean(), 2), "fark": [round(x, 2) for x in f]})
        if f[1] > 0 and (en is None or f[0] > en[1][0]):
            en = ((ad, ay), f)
    yeni = en[0] if en else secili
    kayit["secilen"] = yeni[0]
    kayit["gerekce"] = "anlamlı üstünlük" if en else "hiçbir aday anlamlı biçimde üstün değil; önceki seçim korundu"
    kayit["zaman"] = time.strftime("%Y-%m-%d %H:%M")
    with open(KARAR, "a") as f:
        f.write(json.dumps(kayit, ensure_ascii=False) + "\n")
    print("KARAR", json.dumps(kayit, ensure_ascii=False), flush=True)
    return yeni


def hpo(A=100):
    # Tur 1, standart GRPO: öğrenme oranı (varsayılan 5e-5)
    lr = {v: kosu(f"hpo_grpo_lr{v}", A, lr=v) for v in ["2e-5", "5e-5", "1e-4"]}
    g = sec("grpo_lr", (lr["5e-5"], {"lr": "5e-5"}), [(a, {"lr": v}) for v, a in lr.items()], A)
    # Tur 1, öğrenci ödüllü: λ (öğrenme oranı GRPO'dan devralınır, T = 128)
    LR = g[1]["lr"]
    lam = {v: kosu(f"hpo_ogr_lam{v}", A, kol="ogretmen", lr=LR, lam=v) for v in ["0.25", "0.5", "1.0"]}
    o = sec("ogr_lam", (lam["0.5"], {"lr": LR, "lam": "0.5"}), [(a, {"lr": LR, "lam": v}) for v, a in lam.items()], A)
    # Tur 2, standart GRPO: ödül ölçekleme
    ad = [(kosu(f"hpo_grpo_olcek{v}", A, lr=LR, olcek=v), {"lr": LR, "olcek": v}) for v in ["batch", "none"]]
    g = sec("grpo_olcek", g, ad, A)
    # Tur 2, öğrenci ödüllü: T, sonra ölçekleme
    t = (kosu(f"hpo_ogr_T192", A, kol="ogretmen", **o[1], T=192), {**o[1], "T": 192})
    o = sec("ogr_T", o, [t], A)
    b = (kosu(f"hpo_ogr_olcekbatch", A, kol="ogretmen", **o[1], olcek="batch"), {**o[1], "olcek": "batch"})
    o = sec("ogr_olcek", o, [b], A)
    (KOSULAR / "secim.json").write_text(json.dumps({"grpo": g[1], "ogretmen": o[1]}, indent=1))
    print("SECIM", g, o, flush=True)


def asil_adlar():
    return [f"ana_{k}_t{t}" for t in TOHUMLAR for k in ("grpo", "ogr")]


def asil(A=250):
    s = json.loads((KOSULAR / "secim.json").read_text())
    for t in TOHUMLAR:  # tohum sırasıyla: erken durulsa bile her tohumda iki kol olur
        kosu(f"ana_grpo_t{t}", A, tohum=t, **s["grpo"])
        kosu(f"ana_ogr_t{t}", A, kol="ogretmen", tohum=t, **s["ogretmen"])


def test(A=250):
    for ad in asil_adlar():
        calistir(["degerlendir.py", ad, "--bolme", "test", "--adimlar", f"0,{A}", "--ogrenci"], f"{ad}_test.log")


# ---- Deney 2: MATH üzerinde standart GRPO, RLTR ve ödevin sabit-T tanımı (ayarlar deneyden önce sabitlendi) ----
# Hız ölçümü (22.12.2026): uyku modu ve KL'siz eğitimde standart ~62 sn/adım, öğrenci ödüllü ~103 sn/adım.
MATH_ORT = dict(veri="math", adim=150, soru=16, grup=8, mikro=2, beta=0, olcek="group", kayit=50, uyku=1, vllm_pay=0.55)
MATH_OGR = dict(kol="ogretmen", a_dogruluk=0.1, lam=1.0, deneme=4, sizinti="ham", vllm_pay=0.50, ogrenci_pay=0.40,
                ogrenci_uyku=1, ogrenci_azami=1024)
MATH_KOLLAR = {"grpo": {}, "rltr": dict(MATH_OGR, onek="oran"), "sabit": dict(MATH_OGR, onek="sabit", T=384),
               # Önerilen yöntem (25.12.2026, kullanıcı kararı ve ders hocasının onayı): RLTR ile aynı, iki fark:
               # öğrenci ödülü yalnızca doğru çözümlere verilir; önekte cevap görünüyorsa öğrenci ödülü 0.
               "oneri": dict(MATH_OGR, onek="oran", sizinti="sifirla", kosul=1),
               # Varyant (26.12.2026, kullanıcı kararı): oneri tohum 43'te çözümleri sıkıştırıp doğruluk kaybetti;
               # doğruluk ağırlığı 0,1 → 1,0 (öğrenci ödülü yalnızca doğru çözümler arasında sıralamaya katkı versin).
               "oneri_a1": dict(MATH_OGR, onek="oran", sizinti="sifirla", kosul=1, a_dogruluk=1.0),
               # Kısmi kredi (27.12.2026, kullanıcı kararı): oneri_a1 + bitmiş yanlış çözümler de öğrenciye gider, ödül×0,5.
               # Amaç: GRPO'nun sinyal üretmediği tümü-yanlış gruplarda, öğrenciyi doğruya götüren öneklere sinyal vermek.
               "kismi": dict(MATH_OGR, onek="oran", sizinti="sifirla", kosul=1, a_dogruluk=1.0, yanlis_agirlik=0.5)}
MATH_LR = ["1e-5", "3e-5", "1e-4"]
SECIM_MATH = KOSULAR / "secim_math.json"
N_DOGRULAMA = 4   # doğrulamada soru başına çıktı (süre için); testte 16


def math_olc(ad, son=True):
    """Üretici tüm kontrol noktalarında; öğrenci (oran 0,7 ve T 384) yalnızca adım 0 ve son adımda."""
    calistir(["degerlendir.py", ad, "--n", str(N_DOGRULAMA)], f"{ad}_olcum.log")
    if son:
        for ek in (["--oran", "0.7"], ["--T", "384"]):
            calistir(["degerlendir.py", ad, "--asama", "ogrenci", "--adimlar", f"0,{MATH_ORT['adim']}", *ek], f"{ad}_olcum.log")


def math_egit(ad, kol, tohum, lr):
    k = KOSULAR / ad
    if not (k / "gunluk.json").exists():
        ayar = {**{a: v for a, v in MATH_ORT.items() if a != "adim"}, **MATH_KOLLAR[kol], "tohum": tohum, "lr": lr}
        arg = ["egit.py", "--ad", ad, "--adim", str(MATH_ORT["adim"])]
        for a, v in ayar.items():
            arg += [f"--{a}", str(v)]
        calistir(arg, f"{ad}.log")
    return ad


def math_lr():
    """Öğrenme oranı yalnızca standart GRPO'da, tek tohumla ve tam uzunlukta seçilir; seçilen oran üç kola da uygulanır.
    Kural (önceden yazıldı): kararlı koşular arasında son adımda doğrulama doğruluğu en yüksek olan; eşleştirilmiş
    %95 GA'da bir alttaki orandan ayrışmıyorsa daha düşük oran (3 tohumda çökme riski daha az)."""
    if SECIM_MATH.exists():
        return json.loads(SECIM_MATH.read_text())["lr"]
    A = MATH_ORT["adim"]
    for lr in MATH_LR:
        math_olc(math_egit(f"m_grpo_lr{lr}_t42", "grpo", 42, lr), son=False)
    taban = dogruluk(None, 0, veri="math")
    kayit, kararli = {"tur": "math_lr", "adaylar": []}, []
    for lr in MATH_LR:
        ad = f"m_grpo_lr{lr}_t42"
        e = {a: dogruluk(ad, a, veri="math").mean() for a in (50, 100, A)}
        f = fark(dogruluk(ad, A, veri="math"), taban)
        # kararsızlık: son adımda en iyi ara adımın 2 puandan fazla altına düşmek
        ok = bool(100 * (max(e.values()) - e[A]) <= 2)
        kayit["adaylar"].append({"lr": lr, "dogruluk": {k: round(100 * v, 2) for k, v in e.items()}, "fark_taban": [round(float(x), 2) for x in f], "kararli": ok})
        if ok: kararli.append(lr)
    if not kararli:
        sys.exit("HATA: hiçbir öğrenme oranı kararlı değil; durup düşünmek gerek")
    en = max(kararli, key=lambda lr: dogruluk(f"m_grpo_lr{lr}_t42", A, veri="math").mean())
    sec = en
    for alt in reversed(kararli[:kararli.index(en)]):   # en iyiden anlamlı biçimde kötü olmayan en düşük oran
        f = fark(dogruluk(f"m_grpo_lr{en}_t42", A, veri="math"), dogruluk(f"m_grpo_lr{alt}_t42", A, veri="math"))
        if f[1] <= 0: sec = alt
        else: break
    kayit.update(secilen=sec, en_yuksek=en, zaman=time.strftime("%Y-%m-%d %H:%M"))
    with open(KARAR, "a") as f: f.write(json.dumps(kayit, ensure_ascii=False) + "\n")
    print("KARAR", json.dumps(kayit, ensure_ascii=False), flush=True)
    SECIM_MATH.write_text(json.dumps({"lr": sec}))
    return sec


def math_ad(kol, tohum, lr):
    # tohum 42'nin standart koşusu öğrenme oranı aramasından devralınır (yanlılık yalnızca taban lehine)
    return f"m_grpo_lr{lr}_t42" if kol == "grpo" and tohum == 42 else f"m_{kol}_t{tohum}"


def math(tohumlar):
    lr = math_lr()
    for t in tohumlar:
        for kol in MATH_KOLLAR:
            math_olc(math_egit(math_ad(kol, t, lr), kol, t, lr))


def math_test(tohumlar=(42, 43, 44)):
    lr = json.loads(SECIM_MATH.read_text())["lr"]
    for t in tohumlar:
        for kol in MATH_KOLLAR:
            ad = math_ad(kol, t, lr)
            if not (KOSULAR / ad / "gunluk.json").exists():
                print(f"ATLANDI (eğitilmemiş): {ad}", flush=True); continue
            for ek in (["--oran", "0.7"], ["--T", "384"]):
                calistir(["degerlendir.py", ad, "--bolme", "test", "--n", "16", "--adimlar", f"0,{MATH_ORT['adim']}", "--ogrenci", *ek], f"{ad}_test.log")


if __name__ == "__main__":
    k = sys.argv[1]
    if k == "math":
        math([int(x) for x in sys.argv[2].split(",")])
    elif k == "mathkol":   # tek kol: arama.py mathkol <kol> <tohumlar>
        lr = math_lr()
        for t in [int(x) for x in sys.argv[3].split(",")]:
            math_olc(math_egit(math_ad(sys.argv[2], t, lr), sys.argv[2], t, lr))
    elif k == "mathlr":
        math_lr()
    else:
        {"hpo": hpo, "asil": asil, "test": test, "mathtest": math_test}[k]()
