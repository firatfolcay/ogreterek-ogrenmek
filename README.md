# Öğreterek Öğrenmek: Öğretilebilirlik Ödüllü GRPO

Kolektif Öğrenme (2026/1, YTÜ) dönem projesi.

Bu projede bir dil modelini GRPO ile eğitirken ek bir "öğretilebilirlik" ödülü kullanılır. Eğitilen üretici modelin çıktısının ilk kısmı (önek) dondurulmuş, küçük bir öğrenci modele verilir. Öğrenci bu önekten devam ederek doğru cevaba ulaşırsa çıktı ek ödül alır. Bu yöntem standart GRPO ile karşılaştırılmıştır.

- **Üretici:** Qwen3-1.7B, düşünme modu kapalı, LoRA r = 32
- **Öğrenci:** Qwen3-0.6B, eğitilmez
- **Veri:** GSM8K ön deneyi; ana deney MATH (zorluk 3–5) üzerinde, 2400 eğitim sorusu, 500 doğrulama sorusu, MATH-500 test kümesi
- **Donanım:** tek RTX 5070 Ti (16 GB). TRL `GRPOTrainer` ile vLLM, colocate modunda çalıştırıldı.

Rapor: [`rapor/ieee/main.pdf`](rapor/ieee/main.pdf) (IEEE biçiminde, tek sütun, Türkçe)

## Yöntemler

| Kısaltma | Kod anahtarı | Açıklama |
|---|---|---|
| GRPO | `grpo` | Standart GRPO, yalnızca doğruluk ödülü |
| RLTR | `rltr` | Öğretilebilirlik ödülü: öğrenci başarısı, oransal önek τ~U[0,3; 0,9] |
| RLTR-Fixed | `sabit` | Sabit uzunlukta önek, T = 384 token |
| CLTR-α0.1 | `oneri` | Koşullu sızıntısız öğretim ödülü, doğruluk ağırlığı a = 0,1 |
| **CLTR** | `oneri_a1` | **Önerilen yöntem.** Öğrenci ödülü yalnızca doğru çıktılara verilir; önekte cevap görünüyorsa (sızıntı) bu ödül 0 olur; a = λ = 1 |
| CLTR-PC | `kismi` | CLTR'ye ek olarak yanlış ama tamamlanmış çıktılar kısmi kredi alır (0,5·s) |
| GRPO-TR | `ogretmen` (GSM8K) | GSM8K ön deneyindeki öğrenci ödüllü kol |

## Ana sonuç: MATH-500, 3 tohum, 16 örnek/soru

| Yöntem | Doğruluk (%) | Eğitimsiz modele göre fark |
|---|---|---|
| Eğitimsiz | 71,6 | – |
| GRPO | 74,0 | +2,4* |
| RLTR | 73,1 | +1,5* |
| RLTR-Fixed | 66,9 | −4,8* |
| CLTR-α0.1 | 71,5 | −0,1 |
| CLTR | 73,3 | +1,7* |
| CLTR-PC | 72,9 | +1,3* |

\* Soru düzeyinde eşleştirilmiş bootstrap ile 95% güven aralığı sıfırı içermiyor.

Ayrıntılı tablolar `sonuclar/tablolar/` klasöründe, şekiller `sonuclar/grafikler/` klasöründedir.

## Klasörler

```
kod/                 eğitim, değerlendirme, ödül ve analiz kodu
veri/                sabit eğitim, doğrulama ve test bölmeleri (veri_hazirla.py çıktısı)
kosular/<koşu>/      her koşunun ayarları (ayar.json) ve eğitim günlüğü (gunluk.json)
kosular/*.json[l]    önceden yazılmış kurallarla verilen seçim kararları
sonuclar/tablolar/   tabloNN_*.csv
sonuclar/grafikler/  sekilNN_*.{png,pdf}
rapor/ieee/          LaTeX kaynağı, kaynakça ve PDF
```

Model ağırlıkları (LoRA kontrol noktaları) ve ham üretim çıktıları boyutları nedeniyle depoya konmamıştır.

## Çalıştırma

```bash
python -m venv .venv && .venv/bin/pip install -r kod/requirements.lock.txt
cd kod
python veri_hazirla.py                  # veri bölmeleri
python test_ortak.py && python test_ogrenci.py
python arama.py mathlr                  # öğrenme oranı seçimi (GRPO, tohum 42)
python arama.py mathkol oneri_a1 42,43,44   # bir yöntemi 3 tohumla eğit ve doğrulamada ölç
python arama.py mathtest                # MATH-500 testi, eğitilmiş bütün koşular
python ozet.py mathkol                  # tablo ve şekiller
python semalar.py                       # yöntem şemaları
```

Yöntemlerin ayarları `kod/arama.py` dosyasındaki `MATH_KOLLAR` sözlüğünde, ödül fonksiyonları `kod/oduller.py` dosyasındadır. Raporu derlemek için: `cd rapor/ieee && tectonic main.tex`
