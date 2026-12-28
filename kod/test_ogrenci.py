"""Önek kesme kurallarının GPU'suz denetimi: python test_ogrenci.py"""
from transformers import AutoTokenizer
from ogrenci import onek_hazirla
from ortak import *

tok = AutoTokenizer.from_pretrained(URETICI)
sizan = temiz = 0
for v, T in (("gsm8k", 128), ("math", 384)):
    for x in oku(HAM / f"onolcum_{v}_uretici_dusunmesiz.jsonl")[:60]:
        for c in x["ciktilar"][:3]:
            kes, s = onek_hazirla(tok, c["ids"], x["soru"], x["cevap"], T, "kes")
            ham, _ = onek_hazirla(tok, c["ids"], x["soru"], x["cevap"], T, "ham")
            sif, _ = onek_hazirla(tok, c["ids"], x["soru"], x["cevap"], T, "sifirla")
            assert len(kes) <= len(ham) <= T and kes == ham[:len(kes)]
            assert sizinti_konumu(tok.decode(kes), x["soru"], x["cevap"]) is None   # kesilen önekte cevap kalmamalı
            assert (sif is None) == s and (s or kes == ham)
            sizan += s; temiz += not s
print(f"önek denetimleri geçti: {sizan} sızan, {temiz} temiz")


def test_oran():
    """RLTR öneki: uzunluk ⌊τ·|çıktı|⌋, aralıkta τ tekrarlanabilir ve sınırlar içinde."""
    from transformers import AutoTokenizer
    from ogrenci import oran_uzunluklari, onek_hazirla
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
    c = [tok.encode("x " * n) + [tok.eos_token_id] for n in (10, 100, 1000)]
    n = [len(x) - 1 for x in c]
    assert oran_uzunluklari(tok, c, 0.7) == [int(0.7 * k) for k in n]
    a, b = oran_uzunluklari(tok, c, (0.3, 0.9), 5), oran_uzunluklari(tok, c, (0.3, 0.9), 5)
    assert a == b and all(0.3 * k - 1 <= u <= 0.9 * k for u, k in zip(a, n))
    assert oran_uzunluklari(tok, c, (0.3, 0.9), 6) != a
    assert oran_uzunluklari(tok, [[tok.eos_token_id, 5]], 0.3) == [1]   # en az 1
    # ham kural: önek tam istenen uzunluk, cevap içerse bile kesilmez
    ids = tok.encode("2+2=4 so \\boxed{4} and more text here")
    o, z = onek_hazirla(tok, ids, "What is 2+2?", "4", len(ids) - 2, "ham")
    assert len(o) == len(ids) - 2 and z
    print("oran denetimleri geçti")


if __name__ == "__main__":
    test_oran()
