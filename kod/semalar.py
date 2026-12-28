"""Yöntem şemaları (rapor ve sunum için): sekil10–sekil13.
Çalıştırma: ../.venv/bin/python semalar.py  →  sonuclar/grafikler/sekil1{0..3}_*.{png,pdf}"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

CIKTI = Path(__file__).resolve().parent.parent / "sonuclar" / "grafikler"
MAVI, TURUNCU, CAMGOBEGI, SARI, PEMBE, YESIL = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
KIRMIZI, GRI, KOYU, ACIK = "#ec4647", "#9c9c9c", "#1f1f1f", "#f4f4f4"
import os
BASLIK = os.environ.get("BASLIK") == "1"   # sunum için başlıklı: BASLIK=1
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})


def kutu(ax, x, y, w, h, metin, renk=GRI, dolgu=None, kalin=False, boyut=10, hiza="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", lw=1.6 if kalin else 1.1,
                                ec=renk, fc=dolgu or "white"))
    tx = x + w / 2 if hiza == "center" else x + 0.15
    ax.text(tx, y + h / 2, metin, ha=hiza, va="center", fontsize=boyut, color=KOYU, linespacing=1.35)


def ok(ax, x1, y1, x2, y2, metin=None, renk=KOYU, ofs=(0, 0.12), boyut=8.5):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=renk, lw=1.3, shrinkA=2, shrinkB=2))
    if metin:
        ax.text((x1 + x2) / 2 + ofs[0], (y1 + y2) / 2 + ofs[1], metin, ha="center", va="bottom", fontsize=boyut, color="#555")


def kaydet(fig, ad):
    for uz in ("png", "pdf"):
        fig.savefig(CIKTI / f"{ad}.{uz}", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def sekil10_akis():
    """Genel akış: üretici → G çıktı → doğruluk + öğrenci ödülü → GRPO."""
    fig, ax = plt.subplots(figsize=(12.5, 5.6)); ax.set_xlim(0, 12.6); ax.set_ylim(-0.45, 5.4); ax.axis("off")
    kutu(ax, 0.1, 2.3, 1.7, 1.0, "MATH sorusu\n(eğitim: 2000)")
    kutu(ax, 2.3, 2.15, 2.0, 1.3, "Üretici (öğretmen)\nQwen3-1.7B + LoRA\n(eğitilen)", MAVI, "#e8f1fc", kalin=True)
    ok(ax, 1.8, 2.8, 2.3, 2.8)
    for i, (s_, d) in enumerate([("çıktı 1", "✓"), ("çıktı 2", "✗"), ("…", ""), ("çıktı 8", "✓")]):
        kutu(ax, 4.9, 4.2 - i * 1.0, 1.4, 0.7, f"{s_} {d}", boyut=9)
    ok(ax, 4.3, 2.8, 4.9, 2.8, "G = 8")
    kutu(ax, 7.0, 4.15, 2.9, 0.85, "Doğruluk ödülü\nd = 1 (doğru) / 0", MAVI)
    ok(ax, 6.3, 4.55, 7.0, 4.55)
    kutu(ax, 7.0, 0.35, 2.9, 3.35, "", TURUNCU, "#fef1ea", kalin=True)
    ax.text(8.45, 3.45, "Öğrenci ödülü s", ha="center", fontsize=10, weight="bold", color=KOYU)
    ax.text(8.45, 3.12, "öğrenci: Qwen3-0.6B (donuk)", ha="center", fontsize=8.5, color="#555")
    for j, t in enumerate(["1) Önek: çıktının ilk τ·|çıktı|\n    tokeni, τ ~ U[0,3; 0,9]",
                           "2) Sızıntı denetimi: önekte\n    cevap varsa → s = 0",
                           "3) Öğrenci önekten devam\n    eder (K = 4 deneme)",
                           "4) s = doğru deneme oranı"]):
        ax.text(7.15, 2.6 - j * 0.6, t, fontsize=8.6, va="center", color=KOYU, linespacing=1.25)
    ok(ax, 6.3, 1.9, 7.0, 1.9)
    kutu(ax, 10.45, 2.2, 2.05, 1.3, "Toplam ödül\nr = a·d + λ·s\n(kola göre değişir)", KOYU, ACIK, boyut=9.5)
    ok(ax, 9.9, 4.55, 10.9, 3.5); ok(ax, 9.9, 1.9, 10.9, 2.2)
    kutu(ax, 10.45, 0.35, 2.05, 1.2, "GRPO: grup içi\navantaj (r − ort.)/std\n→ LoRA güncelle", MAVI, "#e8f1fc", boyut=9)
    ok(ax, 11.47, 2.2, 11.47, 1.55)
    ax.plot([11.47, 11.47, 3.3], [0.35, -0.15, -0.15], color=MAVI, lw=1.2, ls="--")
    ax.annotate("", (3.3, 2.15), (3.3, -0.15), arrowprops=dict(arrowstyle="-|>", color=MAVI, lw=1.2, ls="--"))
    ax.text(5.6, -0.08, "güncellenen üretici bir sonraki adımda yeniden üretir", fontsize=8.5, color=MAVI, ha="center", va="bottom")
    if BASLIK: ax.set_title("Şekil 10. Öğreterek öğrenme: bir eğitim adımının akışı", fontsize=12, weight="bold", loc="left")
    kaydet(fig, "sekil10_yontem_akisi")


def sekil11_onek():
    """Önek ve sızıntı: oran öneki ile sabit T'nin farkı."""
    fig, ax = plt.subplots(figsize=(12, 4.6)); ax.set_xlim(-2.9, 10.6); ax.set_ylim(0, 4.6); ax.axis("off")
    olcek = 9.5 / 1000      # 1000 token = 9,5 birim
    satirlar = [  # (etiket, uzunluk, önek uzunluğu, cevap konumu, açıklama, sızdı mı)
        ("Oran öneki (τ = 0,7)\nnormal çözüm", 850, 595, 800, "önek akıl yürütmenin başını verir;\ncevap önekin dışında → geçerli ölçüm", False),
        ("Sabit T = 384\nnormal çözüm", 850, 384, 800, "önek kısa ve cevapsız → geçerli ölçüm", False),
        ("Sabit T = 384\nkısaltılmış çözüm", 360, 384, 330, "model çözümü kısaltınca cevap\nönekin içine girer → SIZINTI", True),
        ("Oran öneki (τ = 0,9)\ncevabı erken yazan çözüm", 850, 765, 560, "cevap yazılıp ardından kontrol\nediliyor → SIZINTI", True),
    ]
    for i, (et, L, T, c, ac, sz) in enumerate(satirlar):
        y = 3.75 - i * 1.05
        ax.text(-0.15, y + 0.2, et, ha="right", va="center", fontsize=9, color=KOYU)
        ax.add_patch(Rectangle((0, y), L * olcek, 0.4, fc="#e6e6e6", ec="none"))
        ax.add_patch(Rectangle((0, y), min(T, L) * olcek, 0.4, fc=TURUNCU if not sz else KIRMIZI, alpha=0.35, ec="none"))
        ax.plot([min(T, L) * olcek] * 2, [y - 0.07, y + 0.47], color=TURUNCU if not sz else KIRMIZI, lw=2)
        ax.add_patch(Rectangle((c * olcek, y), 0.22, 0.4, fc=MAVI, ec="none"))
        ax.text(c * olcek + 0.11, y + 0.2, "C", ha="center", va="center", fontsize=8, color="white", weight="bold")
        ax.text(L * olcek + 0.15, y + 0.2, ac, va="center", fontsize=8.5, color=KIRMIZI if sz else "#444")
    ax.add_patch(Rectangle((-2.6, 0.05), 0.3, 0.2, fc=TURUNCU, alpha=0.35)); ax.text(-2.2, 0.15, "öğrenciye verilen önek", va="center", fontsize=8.5)
    ax.add_patch(Rectangle((0.3, 0.05), 0.3, 0.2, fc=KIRMIZI, alpha=0.35)); ax.text(0.7, 0.15, "sızıntılı önek (ödül 0)", va="center", fontsize=8.5)
    ax.add_patch(Rectangle((3.0, 0.05), 0.3, 0.2, fc="#e6e6e6")); ax.text(3.4, 0.15, "çıktının geri kalanı (öğrenci görmez)", va="center", fontsize=8.5)
    ax.add_patch(Rectangle((6.85, 0.05), 0.2, 0.2, fc=MAVI)); ax.text(7.15, 0.15, "C: cevap (\\boxed{…} ya da cevap değeri)", va="center", fontsize=8.5)
    if BASLIK: ax.set_title("Şekil 11. Önek ve sızıntı: öğrenci yalnızca öneki görür; önekte cevap varsa öğrenci kopyalar (sızıntı)",
                 fontsize=12, weight="bold", loc="left")
    kaydet(fig, "sekil11_onek_sizinti")


def sekil12_kollar():
    """Kolların ödül kuralları ve gözlenen davranış (tablo biçiminde şema)."""
    sut = ["Doğru,\nönekte cevap yok", "Doğru,\nönekte cevap var", "Yanlış,\nbitmiş", "Yanlış,\nkesilmiş", "Gözlenen davranış (MATH-500 test)"]
    kol = [("GRPO", MAVI, ["1", "1", "0", "0", "referans; doğruluk 74,0"]),
           ("RLTR", TURUNCU, ["0,1 + s", "0,1 + s", "s", "s", "çıktıyı uzatma, kesilme ↑ (%9,5 → %18)\ndoğruluk 73,1; sızıntısız aktarım ↓"]),
           ("RLTR-Fixed", CAMGOBEGI, ["0,1 + s", "0,1 + s", "s", "s", "çözümü kısaltıp cevabı öneke taşıma\ndoğruluk 66,9 (eğitimsizden düşük)"]),
           ("CLTR-α0.1", SARI, ["0,1 + s", "0,1", "0", "0", "bir tohumda çözümü sıkıştırma\ndoğruluk 71,5 (eğitimsiz düzeyi)"]),
           ("CLTR", PEMBE, ["1 + s", "1", "0", "0", "sömürü yok; GRPO'ya çok yakın\ndoğruluk 73,3"]),
           ("CLTR-PC", YESIL, ["1 + s", "1", "0,5·s*", "0", "sömürü yok; doğruluk 72,9\nT384 sızıntısız aktarım GRPO'dan +2,4"])]
    W = [2.1, 1.75, 1.75, 1.15, 1.15, 3.7]; H = 0.72
    fig, ax = plt.subplots(figsize=(12, 5.9)); ax.set_xlim(0, sum(W)); ax.set_ylim(-0.9, (len(kol) + 1) * H + 0.1); ax.axis("off")
    x = [sum(W[:i]) for i in range(len(W))]
    ytop = len(kol) * H
    for j, s in enumerate(sut):
        ax.text(x[j + 1] + W[j + 1] / 2, ytop + H / 2, s, ha="center", va="center", fontsize=9, weight="bold", color=KOYU)
    ax.text(x[0] + 0.1, ytop + H / 2, "Kol", va="center", fontsize=9, weight="bold")
    ax.plot([0, sum(W)], [ytop, ytop], color=KOYU, lw=1)
    for i, (ad, renk, h) in enumerate(kol):
        y = ytop - (i + 1) * H
        if i % 2 == 0: ax.add_patch(Rectangle((0, y), sum(W), H, fc="#f7f7f7", ec="none"))
        ax.add_patch(Rectangle((0.08, y + 0.2), 0.12, H - 0.4, fc=renk, ec="none"))
        ax.text(0.3, y + H / 2, ad, va="center", fontsize=9.5, color=KOYU)
        for j, v in enumerate(h):
            cx = x[j + 1] + (W[j + 1] / 2 if j < 4 else 0.1)
            sifir = v in ("0",)
            kotu = (j in (1, 2, 3) and v not in ("0", "1") and i in (1, 2))   # sömürüye açık hücre
            ax.text(cx, y + H / 2, v, ha="center" if j < 4 else "left", va="center", fontsize=9.5 if j < 4 else 8.6,
                    color=GRI if sifir else (KIRMIZI if kotu else KOYU), weight="bold" if kotu else None)
    ax.text(0, -0.35, "s: öğrencinin önekten doğru cevaba ulaşma oranı (K = 4 deneme). Kırmızı hücreler, çıktı biçimiyle ucuzca "
            "yükseltilebilen (sömürüye açık) ödüllerdir.\n* önekte cevap varsa 0. Önek: oran kollarında ilk τ·|çıktı| token "
            "(τ ~ U[0,3; 0,9]); RLTR-Fixed kolunda ilk 384 token.", fontsize=8.5, color="#444", va="center")
    if BASLIK: ax.set_title("Şekil 12. Kolların ödül kuralları (çıktı türüne göre toplam ödül) ve gözlenen davranış",
                 fontsize=12, weight="bold", loc="left")
    kaydet(fig, "sekil12_kol_odulleri")


def sekil13_gruplar():
    """GRPO grup sinyali: hangi grupta hangi ödül sinyal üretir."""
    fig, ax = plt.subplots(figsize=(12, 4.8)); ax.set_xlim(0, 12); ax.set_ylim(0, 4.8); ax.axis("off")
    gruplar = [("Tümü doğru (kolay soru)", "✓" * 8, "GRPO: sinyal YOK (herkes 1)\nCLTR: doğrular öğrenci\nbaşarısına göre sıralanır",
                "öğretilebilirlik, doğruluğun zaten\nçözüldüğü yerde optimize edilir"),
               ("Karışık", "✓✗✓✓✗✗✓✗", "GRPO: doğrular ↑, yanlışlar ↓\nCLTR: aynı + doğrular\narasında küçük sıralama",
                "asıl öğrenme burada;\nöğrenci ödülü az şey ekler"),
               ("Tümü yanlış (zor soru)", "✗" * 8, "GRPO, CLTR: sinyal YOK\nCLTR-PC: öğrenciyi doğruya\ngötüren yanlışlar ↑",
                "öğrenci bu öneklerden yalnızca\n%6–11 başarılı → sinyal gürültülü")]
    for i, (ad, isaret, ne, sonuc) in enumerate(gruplar):
        y = 3.55 - i * 1.45
        ax.text(0.1, y + 0.55, ad, fontsize=10, weight="bold", color=KOYU)
        for k, c in enumerate(isaret):
            ax.add_patch(FancyBboxPatch((0.1 + k * 0.42, y), 0.34, 0.38, boxstyle="round,pad=0,rounding_size=0.06",
                                        fc="#e2f4ea" if c == "✓" else "#fde4e4", ec="none"))
            ax.text(0.27 + k * 0.42, y + 0.19, c, ha="center", va="center", fontsize=11, color=YESIL if c == "✓" else KIRMIZI)
        kutu(ax, 3.75, y - 0.3, 3.6, 1.0, ne, MAVI, boyut=9, hiza="left")
        ok(ax, 7.4, y + 0.2, 7.9, y + 0.2)
        kutu(ax, 7.9, y - 0.3, 3.9, 1.0, sonuc, GRI, ACIK, boyut=9, hiza="left")
    ax.text(0.1, -0.05, "Eğitimde sıfır varyanslı (sinyalsiz) grup oranı: GRPO %59, CLTR %28, CLTR-PC %26–28. "
            "Ek sinyalin büyük kısmı kolay sorulardan gelir.", fontsize=8.8, color="#444")
    if BASLIK: ax.set_title("Şekil 13. Neden GRPO geçilemedi: öğrenci ödülünün sinyali hangi gruplara gidiyor?",
                 fontsize=12, weight="bold", loc="left")
    kaydet(fig, "sekil13_grup_sinyali")


if __name__ == "__main__":
    sekil10_akis(); sekil11_onek(); sekil12_kollar(); sekil13_gruplar()
    print("şemalar yazıldı:", CIKTI)


# ---------------------------------------------------------------- yöntem başına akış şemaları (sekil14–19)
import numpy as np

ORNEK = [  # (açıklama, doğru mu, önekte cevap var mı, bitti mi, s)
    ("o₁ doğru, önekte cevap yok", 1, 0, 1, 0.75),
    ("o₂ doğru, önekte cevap var", 1, 1, 1, 1.00),
    ("o₃ yanlış, bitmiş", 0, 0, 1, 0.25),
    ("o₄ yanlış, kesilmiş", 0, 0, 0, 0.50)]

YONTEMLER = [
    dict(ad="GRPO  ·  grup göreli politika optimizasyonu", dosya="sekil14_yontem_grpo", renk=MAVI, ogrenci=False,
         odul="rᵢ = dᵢ", kural=lambda d, z, b, s: d,
         fark="Referans yöntem. Öğrenci kullanılmaz; ödül yalnızca cevabın doğruluğudur.",
         sonuc="MATH-500: 74,0 (eğitimsiz 71,6; +2,4, anlamlı)"),
    dict(ad="RLTR  ·  öğretilebilirlik ödülü, oransal önek", dosya="sekil15_yontem_rltr", renk=TURUNCU, ogrenci=True,
         filtre="tüm çıktılar\n(kesilenler\ndahil)", onek="ilk ⌊τ·|o|⌋ token\nτ ~ U[0,3; 0,9]", sizinti="denetim yok\n(ham)",
         odul="rᵢ = 0,1·dᵢ + 1,0·sᵢ", kural=lambda d, z, b, s: 0.1 * d + s,
         fark="Ödüle öğrenci başarısı s eklenir ve baskındır (ağırlık 1,0; doğruluk 0,1). Yanlış ve kesilmiş çıktılar da "
              "s alır; önekte cevap görünse de ödül verilir.",
         sonuc="MATH-500: 73,1 (+1,5). Çıktıyı uzatma/kesilme sömürüsü; sızıntısız aktarım GRPO'dan düşük."),
    dict(ad="RLTR-Fixed  ·  sabit uzunluklu önek, T = 384", dosya="sekil16_yontem_sabit", renk=CAMGOBEGI, ogrenci=True,
         filtre="tüm çıktılar\n(kesilenler\ndahil)", onek="ilk 384 token\n(sabit)", sizinti="denetim yok\n(ham)",
         odul="rᵢ = 0,1·dᵢ + 1,0·sᵢ", kural=lambda d, z, b, s: 0.1 * d + s, fark_onek=True, yildiz=True,
         fark="RLTR ile aynı ödül; tek fark önek uzunluğunun sabit olmasıdır (ilk T = 384 token). Kısa çözümde cevap "
              "öneke girer ve s bedavaya gelir.",
         sonuc="MATH-500: 66,9 (−4,8). Çözümü kısaltıp cevabı öneke taşıma sömürüsü."),
    dict(ad="CLTR-α0.1  ·  düşük doğruluk ağırlıklı CLTR", dosya="sekil17_yontem_onerilen", renk=SARI, ogrenci=True,
         filtre="yalnızca doğru\nçözümler", onek="ilk ⌊τ·|o|⌋ token\nτ ~ U[0,3; 0,9]", sizinti="önekte cevap\nvarsa s = 0",
         odul="rᵢ = 0,1·dᵢ + 1,0·sᵢ·dᵢ", kural=lambda d, z, b, s: 0.1 * d + (s if d and not z else 0),
         fark_filtre=True, fark_sizinti=True, yildiz=True,
         fark="RLTR'ye iki kural eklenir: (1) öğrenciye yalnızca doğru çözümler gider; (2) önekte cevap görünürse "
              "öğrenci ödülü 0 olur. Ağırlıklar RLTR ile aynı.",
         sonuc="MATH-500: 71,5 (−0,1). Bir tohumda çözümü sıkıştırma; doğruluk eğitimsiz düzeyinde."),
    dict(ad="CLTR  ·  koşullu sızıntısız öğretim ödülü", dosya="sekil18_yontem_varyant", renk=PEMBE, ogrenci=True,
         filtre="yalnızca doğru\nçözümler", onek="ilk ⌊τ·|o|⌋ token\nτ ~ U[0,3; 0,9]", sizinti="önekte cevap\nvarsa s = 0",
         odul="rᵢ = 1,0·dᵢ + 1,0·sᵢ·dᵢ", kural=lambda d, z, b, s: d + (s if d and not z else 0),
         fark_filtre=True, fark_sizinti=True, fark_odul=True, yildiz=True,
         fark="CLTR-α0.1 ile aynı; yalnızca doğruluk ağırlığı 0,1'den 1,0'a çıkarılır. Her doğru çözüm her "
              "yanlıştan yüksek ödül alır; s yalnızca doğrular arasında sıralama yapar.",
         sonuc="MATH-500: 73,3 (+1,7). Sömürü yok; GRPO'dan −0,7 (küçük ama anlamlı)."),
    dict(ad="CLTR-PC  ·  kısmi kredili CLTR", dosya="sekil19_yontem_kismi", renk=YESIL, ogrenci=True,
         filtre="doğrular +\nbitmiş yanlışlar", onek="ilk ⌊τ·|o|⌋ token\nτ ~ U[0,3; 0,9]", sizinti="önekte cevap\nvarsa s = 0",
         odul="rᵢ = dᵢ + sᵢ (doğru)\nrᵢ = 0,5·sᵢ (bitmiş yanlış)",
         kural=lambda d, z, b, s: (d + (s if not z else 0)) if d else (0.5 * s if b and not z else 0),
         fark_filtre=True, fark_sizinti=True, fark_odul=True, yildiz=True,
         fark="CLTR'ye ek: bitmiş (kesilmemiş) yanlış çözümler de öğrenciye gider, s'nin yarısını alır. Amaç, "
              "tümü yanlış gruplarda (GRPO'nun sinyal üretmediği zor sorular) sinyal üretmek.",
         sonuc="MATH-500: 72,9 (+1,3). Sömürü yok; GRPO'dan −1,1 (anlamlı). T = 384 sızıntısız aktarımda GRPO'dan +2,4 (anlamlı)."),
]


def _yontem(y):
    import textwrap
    fig, ax = plt.subplots(figsize=(13, 7.4)); ax.set_xlim(0, 14.8); ax.set_ylim(0.2, 8.4); ax.axis("off")
    R, F = y["renk"], TURUNCU
    ax.add_patch(Rectangle((0, 7.8), 14.8, 0.55, fc=R, alpha=0.15, ec="none"))
    ax.add_patch(Rectangle((0, 7.8), 0.12, 0.55, fc=R, ec="none"))
    ax.text(0.3, 8.07, y["ad"], fontsize=13, weight="bold", va="center", color=KOYU)
    lej = "turuncu çerçeve: GRPO'dan farklı adım" + ("     ★: RLTR'den farklı adım" if y.get("yildiz") else "")
    ax.text(14.7, 8.07, lej, fontsize=8.5, va="center", ha="right", color=F)

    def adim(x, yy, w, h, no, baslik, metin, fark=False, yildiz=False):
        ax.add_patch(FancyBboxPatch((x, yy), w, h, boxstyle="round,pad=0,rounding_size=0.1",
                                    lw=2.2 if fark else 1.1, ec=F if fark else KOYU, fc="#fef1ea" if fark else "white"))
        ax.text(x + 0.1, yy + h - 0.13, f"{no}  {baslik}" + ("  ★" if yildiz else ""), fontsize=8.6, weight="bold",
                va="top", color=KOYU)
        ax.text(x + 0.1, yy + h - 0.47, metin, fontsize=8.2, va="top", color="#333", linespacing=1.3)

    yy, h = 5.4, 1.85
    adim(0.1, yy, 2.05, h, "1", "Veri", "MATH eğitim sorusu q\n+ doğru cevap a\n(2000 soru;\nadımda 16 soru)")
    adim(2.45, yy, 2.35, h, "2", "Üretim (rollout)", "üretici π_θ: Qwen3-1.7B\n+ LoRA (r = 32)\nsoru başına G = 8 çıktı oᵢ\nsıcaklık 1,0; en çok\n1536 token")
    adim(5.1, yy, 2.05, h, "3", "Doğruluk", "dᵢ = 1 eğer \\boxed{}\niçindeki cevap = a\naksi halde dᵢ = 0")
    adim(7.95, yy, 2.4, h, "5", "Toplam ödül", y["odul"], fark=y["ogrenci"], yildiz=y.get("fark_odul", False))
    adim(10.65, yy, 1.95, h, "6", "Grup avantajı", "Aᵢ = (rᵢ − ort(r))\n      / std(r)\naynı sorunun 8\nçıktısı içinde")
    adim(12.9, yy, 1.85, h, "7", "Güncelleme", "politika gradyanı\n(DAPO kaybı, β = 0,\nKL yok); lr 3·10⁻⁵\n150 adım")
    for x1, x2 in [(2.15, 2.45), (4.8, 5.1), (7.15, 7.95), (10.35, 10.65), (12.6, 12.9)]:
        ok(ax, x1, yy + h / 2, x2, yy + h / 2)
    ax.plot([13.8, 13.8, 3.6], [yy + h, 7.55, 7.55], color=MAVI, lw=1, ls="--")
    ax.annotate("", (3.6, yy + h), (3.6, 7.55), arrowprops=dict(arrowstyle="-|>", color=MAVI, lw=1))
    ax.text(8.7, 7.58, "güncellenen π_θ bir sonraki adımda yeniden üretir", fontsize=7.8, color=MAVI, ha="center", va="bottom")

    # 4: öğrenci dalı
    cy, ch = 2.95, 2.05
    ax.add_patch(FancyBboxPatch((2.45, cy), 7.9, ch, boxstyle="round,pad=0,rounding_size=0.1", lw=1,
                                ec=F if y["ogrenci"] else GRI, fc="none", ls="--"))
    if not y["ogrenci"]:
        ax.text(6.4, cy + ch / 2, "4  Öğrenci ödülü: bu yöntemde KULLANILMAZ\n(ödül yalnızca doğruluktur: adım 3 → 5)",
                ha="center", va="center", fontsize=9.5, color=GRI, weight="bold", linespacing=1.5)
    else:
        ax.text(2.55, cy + 0.17, "4  Öğrenci ödülü sᵢ   (öğrenci: Qwen3-0.6B, donuk; eğitilmez)", fontsize=8.6,
                weight="bold", va="center", color=KOYU)
        alt = [("4a", "Seçim", y["filtre"], y.get("fark_filtre")), ("4b", "Önek", y["onek"], y.get("fark_onek")),
               ("4c", "Sızıntı", y["sizinti"], y.get("fark_sizinti")),
               ("4d", "Öğrenci", "önekten devam\neder; K = 4\ndeneme; sᵢ =\ndoğru oranı", False)]
        W = 1.75
        for k, (no, b, m, yl) in enumerate(alt):
            adim(2.55 + k * (W + 0.23), cy + 0.4, W, 1.55, no, b, m, fark=True, yildiz=bool(yl))
        for k in range(3):
            ok(ax, 2.55 + W + k * (W + 0.23), cy + 1.1, 2.55 + (k + 1) * (W + 0.23), cy + 1.1)
        x4a, x4d = 2.55 + W / 2, 2.55 + 3 * (W + 0.23) + W / 2
        ok(ax, 3.2, yy, 3.2, cy + 1.95, renk=F); ax.text(3.28, yy - 0.3, "oᵢ", fontsize=9, color=F, weight="bold")
        ok(ax, 5.6, yy, 4.0, cy + 1.95, renk=F); ax.text(5.05, yy - 0.3, "dᵢ", fontsize=9, color=F, weight="bold")
        ok(ax, x4d, cy + 1.95, x4d, yy, renk=F); ax.text(x4d + 0.08, yy - 0.3, "sᵢ", fontsize=9, color=F, weight="bold")

    # örnek grup
    ax.text(0.1, 2.55, "Örnek: aynı soruya 4 çıktı (s değerleri örnektir)", fontsize=9, weight="bold", color=KOYU)
    r = np.array([y["kural"](d, z, b, s) for _, d, z, b, s in ORNEK], float)
    A = (r - r.mean()) / (r.std(ddof=1) + 1e-4)
    kx = [0.1, 3.3, 3.85, 4.55, 5.3]; eks = 6.85
    for j, t in enumerate(["çıktı", "dᵢ", "sᵢ", "rᵢ", "Aᵢ"]):
        ax.text(kx[j], 2.2, t, fontsize=8.5, weight="bold", color="#555")
    for i, ((ac, d, z, b, s), ri, ai) in enumerate(zip(ORNEK, r, A)):
        yv = 1.8 - i * 0.4
        ax.text(kx[0], yv, ac, fontsize=8.5, color=KOYU)
        ax.text(kx[1], yv, str(d), fontsize=8.5)
        ax.text(kx[2], yv, f"{s:.2f}".replace(".", ",") if y["ogrenci"] else "—", fontsize=8.5)
        ax.text(kx[3], yv, f"{ri:.2f}".replace(".", ","), fontsize=8.5, weight="bold")
        ax.text(kx[4], yv, f"{ai:+.2f}".replace(".", ",").replace("-", "−"), fontsize=8.5)
        ax.add_patch(Rectangle((eks, yv - 0.02), 0.5 * ai, 0.2, fc=YESIL if ai > 0 else KIRMIZI, alpha=0.6, ec="none"))
    ax.plot([eks] * 2, [0.5, 2.1], color=GRI, lw=0.8)
    ax.text(0.1, 0.35, "rᵢ: toplam ödül; Aᵢ: grup avantajı (pozitifse çıktının olasılığı artırılır, negatifse azaltılır)",
            fontsize=7.8, color="#555")

    kutu(ax, 7.95, 0.3, 6.8, 2.45, "", R, "white")
    ax.text(8.1, 2.6, "GRPO'dan farkı" if y["ogrenci"] else "Yöntem", fontsize=9, weight="bold", va="top")
    ax.text(8.1, 2.28, textwrap.fill(y["fark"], 78), fontsize=8.4, va="top", color="#333", linespacing=1.3)
    ax.text(8.1, 1.15, "Sonuç", fontsize=9, weight="bold", va="top")
    ax.text(8.1, 0.85, textwrap.fill(y["sonuc"], 70), fontsize=8.4, va="top", color="#333", linespacing=1.3)
    kaydet(fig, y["dosya"])


def yontem_semalari():
    for y in YONTEMLER:
        _yontem(y)


if __name__ == "__main__":
    yontem_semalari()
