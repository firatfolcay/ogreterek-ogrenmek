"""Puanlama ve sızıntı tespiti için hızlı denetimler: python test_ortak.py"""
from ortak import *

assert son_kutu(r"a \boxed{\frac{1}{2}} b") == r"\frac{1}{2}"
assert son_kutu(r"\boxed{3") is None
for m, c, b in [(r"\boxed{1,200}", "1200", True), (r"\boxed{\$18.00}", "18", True), (r"\boxed{0.5}", r"\frac{1}{2}", True),
                (r"\boxed{19}", "18", False), ("cevap 18", "18", False), (r"\boxed{\dfrac{3}{4}}", r"\frac34", True),
                (r"\boxed{(1,2)}", "(2,1)", False), (r"\boxed{x+1}", "1+x", True)]:
    assert dogru_mu(m, c) == b, (m, c)
for cikti, soru, cevap, bek in [
        ("9 * 2 = 18 dollars", "16 eggs", "18", 8), ("She has 180 and 1.18", "q", "18", None),
        ("total 1,200.", "q", "1200", 6), ("so 18 left. \\boxed{18}", "there are 18", "18", 12),
        ("x^2 + 2", "q", "2", 6), ("gives \\frac{ 1}{2}", "q", "\\frac{1}{2}", 6), ("is 18.", "q", "18", 3), ("is -5", "q", "5", None)]:
    assert sizinti_konumu(cikti, soru, cevap) == bek, (cikti, sizinti_konumu(cikti, soru, cevap))
# Gerçek veri: altın cevap kendisiyle eşleşmeli
for v in ("gsm8k", "math"):
    d = oku(VERI / f"{v}_dogrulama.jsonl")
    kotu = [x["cevap"] for x in d if not dogru_mu(f"\\boxed{{{x['cevap']}}}", x["cevap"])]
    from ortak import _cevap_deseni
    soruda = sum(bool(_cevap_deseni(x["cevap"]).search(x["soru"])) for x in d) / len(d)
    print(v, "kendisiyle eşleşmeyen:", kotu, "| cevabı soruda geçen: %.1f%%" % (100 * soruda))
print("tüm denetimler geçti")
