"""Ödül fonksiyonları (TRL arayüzü). Yeni bir kol eklemek için odulleri_kur'a dal eklenir."""
import time
from ortak import dogru_mu
from ogrenci import OgrenciSunucusu, onek_basarisi, oran_uzunluklari


def odulleri_kur(ayar, tok):
    def dogruluk(completion_ids, cevap, **_):
        return [float(dogru_mu(tok.decode(c, skip_special_tokens=True), a)) for c, a in zip(completion_ids, cevap)]

    if ayar.kol == "grpo":
        return [dogruluk], [ayar.a_dogruluk], None

    sunucu = OgrenciSunucusu(ayar.ogrenci, ayar.baglam + ayar.onek_azami, ayar.ogrenci_pay, ayar.klasor / "ogrenci.log", uyku=bool(ayar.ogrenci_uyku))

    def ogrenci(completion_ids, soru, cevap, trainer_state=None, log_metric=None, **_):
        t = time.time()
        tohum = ayar.tohum * 100003 + (trainer_state.global_step if trainer_state else 0)
        T = ayar.T if ayar.onek == "sabit" else oran_uzunluklari(tok, completion_ids, (ayar.tau_alt, ayar.tau_ust), tohum)
        # Önerilen yöntem: öğrenci ödülü yalnızca doğru çözümlere (yanlış/kesilmiş çıktı öğrenciye gönderilmez, ödülü 0)
        dogru = [dogru_mu(tok.decode(c, skip_special_tokens=True), a) for c, a in zip(completion_ids, cevap)] if ayar.kosul else None
        # Kısmi kredi (27.12.2026): bitmiş (kesilmemiş) yanlış çözümler de gönderilir; ödülleri yanlis_agirlik ile çarpılır.
        # yanlis_agirlik < a_dogruluk olduğundan her doğru çözüm her yanlış çözümden yüksek ödül alır; kesilen çıktı 0 alır.
        bitti = [len(c) < ayar.azami for c in completion_ids]
        secili = [d or (ayar.yanlis_agirlik > 0 and b) for d, b in zip(dogru, bitti)] if ayar.kosul else None
        odul, sizinti = onek_basarisi(sunucu, tok, soru, cevap, completion_ids, T, ayar.sizinti, ayar.deneme, ayar.ogrenci_azami or ayar.azami, tohum, secili)
        if ayar.kosul and ayar.yanlis_agirlik > 0:
            yanlis = [s and not d for s, d in zip(secili, dogru)]
            if log_metric and any(yanlis):
                log_metric("ogrenci/yanlis_gonderilen_orani", sum(yanlis) / len(yanlis))
                log_metric("ogrenci/yanlis_ogrenci_basari", sum(o for o, y in zip(odul, yanlis) if y) / sum(yanlis))
            odul = [o if d else ayar.yanlis_agirlik * o for o, d in zip(odul, dogru)]
        if log_metric:
            if secili is not None:
                log_metric("ogrenci/gonderilen_orani", sum(secili) / len(secili))
                # sızıntı yüzünden sıfırlanan doğru çözümlerin oranı
                log_metric("ogrenci/dogru_sizinti_orani", sum(d and z for d, z in zip(dogru, sizinti)) / max(1, sum(dogru)))
            log_metric("ogrenci/sizinti_orani", sum(sizinti) / len(sizinti))
            log_metric("ogrenci/sure_sn", time.time() - t)
            log_metric("ogrenci/onek_ort", sum(T) / len(T) if isinstance(T, list) else T)
        return odul

    return [dogruluk, ogrenci], [ayar.a_dogruluk, ayar.lam], sunucu
