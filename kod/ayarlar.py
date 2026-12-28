"""Deney ayarları. Yeni veri seti için VERILER'e bir satır eklemek ve veri_hazirla.py ile
veri/<ad>_{egitim,dogrulama,test}.jsonl üretmek yeterlidir; diğer dosyalar değişmez."""
import argparse, dataclasses, json
from dataclasses import dataclass
from ortak import KOK, URETICI, OGRENCI, TOHUM

# azami: üretilecek en fazla token; istem: en uzun istem için ayrılan pay
VERILER = {"gsm8k": dict(azami=768, istem=512, T=128), "math": dict(azami=1536, istem=1024, T=384)}
KOSULAR = KOK / "kosular"


@dataclass
class Ayar:
    ad: str = "deneme"
    veri: str = "gsm8k"
    kol: str = "grpo"            # grpo | ogretmen (öğrenci ödüllü GRPO)
    uretici: str = URETICI
    ogrenci: str = OGRENCI
    tohum: int = TOHUM
    # GRPO
    adim: int = 250
    soru: int = 8                # adım başına soru
    grup: int = 8                # soru başına çıktı (G)
    mikro: int = 4               # aynı anda geri yayılan çıktı
    lr: float = 5e-5
    isinma: int = 10
    beta: float = 0.0
    sicaklik: float = 1.0
    lora_r: int = 32
    olcek: str = "group"         # ödül ölçekleme: group | batch | none
    kayit: int = 50              # kaç adımda bir kontrol noktası
    oo: str = "kapali"           # vLLM önem örneklemesi düzeltmesi: kapali | sequence_mask | token_truncate
    # Öğrenci ödülü
    a_dogruluk: float = 1.0      # doğruluk ödülünün ağırlığı (RLTR: 0.1)
    lam: float = 0.5             # öğrenci ödülünün ağırlığı (RLTR: t = 1.0)
    onek: str = "sabit"          # sabit: ilk T token (ödev tanımı) | oran: ilk ⌊τ·|çıktı|⌋ token, τ ~ U[tau_alt, tau_ust] (RLTR)
    tau_alt: float = 0.3
    tau_ust: float = 0.9
    T: int = 0                   # 0: veri setinin varsayılanı
    deneme: int = 4              # öğrencinin devam sayısı (K)
    ogrenci_azami: int = 0       # öğrencinin en fazla devam uzunluğu; 0: azami
    sizinti: str = "kes"         # kes | sifirla | ham
    yanlis_agirlik: float = 0.0  # kosul=1 iken: >0 ise bitmiş yanlış çözümler de öğrenciye gönderilir, ödülleri bu katsayıyla çarpılır (kısmi kredi)
    kosul: int = 0               # 1: öğrenci ödülü yalnızca doğru çözümlere verilir (önerilen yöntem); yanlışlar öğrenciye gönderilmez
    azami_egitim: int = 0        # 0: veri setinin azami çıktı uzunluğu; değilse eğitimde bu kullanılır (hız için)
    # Bellek
    vllm_pay: float = 0.28
    uyku: int = 0                # 1: eğitim adımı sırasında vLLM belleğini boşalt (daha büyük vllm_pay mümkün olur)
    ogrenci_pay: float = 0.17
    ogrenci_uyku: int = 0        # 1: öğrenci sunucusu yalnızca ödül hesaplanırken uyanır

    def __post_init__(self):
        assert self.veri in VERILER and self.kol in ("grpo", "ogretmen") and self.sizinti in ("kes", "sifirla", "ham") and self.kosul in (0, 1) and 0 <= self.yanlis_agirlik < 1
        assert self.onek in ("sabit", "oran") and 0 < self.tau_alt <= self.tau_ust <= 1
        self.T = self.T or VERILER[self.veri]["T"]

    @property
    def azami(self): return self.azami_egitim or VERILER[self.veri]["azami"]
    @property
    def baglam(self): return self.azami + VERILER[self.veri]["istem"]
    @property
    def onek_azami(self):
        """Öğrenci sunucusunun bağlamı için en uzun önek."""
        return self.T if self.onek == "sabit" else self.azami
    @property
    def klasor(self): return KOSULAR / self.ad

    def kaydet(self):
        self.klasor.mkdir(parents=True, exist_ok=True)
        (self.klasor / "ayar.json").write_text(json.dumps(dataclasses.asdict(self), indent=1, ensure_ascii=False))


def komut_satirindan():
    p = argparse.ArgumentParser()
    for f in dataclasses.fields(Ayar):
        p.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    return Ayar(**vars(p.parse_args()))
