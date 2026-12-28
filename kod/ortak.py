"""Ortak parçalar: veri bölmeleri, istem, puanlama ve cevap sızıntısı tespiti."""
import json, re, sys
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
VERI, HAM = KOK / "veri", KOK / "sonuclar" / "ham"
TABLO, GRAFIK = KOK / "sonuclar" / "tablolar", KOK / "sonuclar" / "grafikler"
URETICI, OGRENCI = "Qwen/Qwen3-1.7B", "Qwen/Qwen3-0.6B"
TALIMAT = "\nPlease reason step by step, and put your final answer within \\boxed{}."
TOHUM = 42


def oku(yol):
    return [json.loads(s) for s in open(yol, encoding="utf-8")]


def yaz(yol, satirlar):
    with open(yol, "w", encoding="utf-8") as f:
        for s in satirlar:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")


def istem_idleri(tok, soru, dusunme=False):
    metin = tok.apply_chat_template([{"role": "user", "content": soru + TALIMAT}],
                                    tokenize=False, add_generation_prompt=True,
                                    enable_thinking=dusunme)
    return tok(metin, add_special_tokens=False)["input_ids"]


def son_kutu(metin):
    """Metindeki son \\boxed{...} içeriği; yoksa None."""
    i = metin.rfind("\\boxed{")
    if i < 0:
        return None
    j, derinlik = i + 7, 1
    while j < len(metin) and derinlik:
        derinlik += {"{": 1, "}": -1}.get(metin[j], 0)
        j += 1
    return metin[i + 7:j - 1] if derinlik == 0 else None


def _denk(cevap, kutu):
    from math_verify import parse, verify
    try:
        return bool(verify(parse(f"\\boxed{{{cevap}}}", parsing_timeout=None),
                           parse(f"\\boxed{{{kutu}}}", parsing_timeout=None), timeout_seconds=None))
    except Exception:
        return False


class _Denetci:
    """Sembolik denetimi ayrı bir süreçte, süre sınırıyla çalıştırır.
    sympy bazı ifadelerde (ör. dev üsler) saatlerce CPU'da kalıp belleği doldurabiliyor; sinyal tabanlı süre
    tek bir büyük tamsayı işlemini kesemez. Süre aşılırsa süreç öldürülür, cevap yanlış sayılır."""
    SURE = 10.0
    ISCI = ("import sys, json; sys.path.insert(0, sys.argv[1]); from ortak import _denk\n"
            "for s in sys.stdin:\n    c, k = json.loads(s); print(int(_denk(c, k)), flush=True)")

    def __init__(self):
        self.p = None; self.zaman_asimi = 0

    def _baslat(self):
        import subprocess
        self.p = subprocess.Popen([sys.executable, "-c", self.ISCI, str(Path(__file__).parent)], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True, bufsize=1)

    def __call__(self, cevap, kutu):
        import json, select
        if self.p is None or self.p.poll() is not None:
            self._baslat()
        self.p.stdin.write(json.dumps([cevap, kutu]) + "\n"); self.p.stdin.flush()
        if select.select([self.p.stdout], [], [], self.SURE)[0]:
            satir = self.p.stdout.readline()
            if satir:
                return satir.strip() == "1"
        self.p.kill(); self.p.wait(); self.p = None; self.zaman_asimi += 1
        print(f"UYARI: denetim {self.SURE:.0f} sn'yi aştı, yanlış sayıldı (toplam {self.zaman_asimi}): {kutu[:80]!r}", flush=True)
        return False


_denetci = _Denetci()


def dogru_mu(metin, cevap):
    """Son kutudaki cevap altın cevaba denk mi? Kutusuz çıktı yanlış sayılır."""
    kutu = son_kutu(metin)
    if kutu is None:
        return False
    if kutu.replace(",", "").replace(" ", "").strip("$") == cevap.replace(",", "").replace(" ", ""):
        return True
    return _denetci(cevap, kutu)


_SAYI = re.compile(r"-?\d+(?:\.\d+)?")
_BILDIRIM = re.compile(r"\\boxed|final answer|answer is|answer:", re.I)


def _cevap_deseni(cevap):
    c = cevap.strip()
    if _SAYI.fullmatch(c.replace(",", "")):
        rakam = c.replace(",", "")
        tam, _, ondalik = rakam.lstrip("-").partition(".")
        parcali = re.sub(r"(?<=\d)(?=(\d{3})+$)", ",?", tam)
        govde = ("-" if rakam[0] == "-" else "") + parcali + (r"\." + ondalik if ondalik else r"(?:\.0+)?")
        return re.compile(r"(?<![\d.,^_\w{-])" + govde + r"(?![\d\w^]|[.,]\d)")
    return re.compile(r"\s*".join(re.escape(k) for k in c if not k.isspace()))


def sizinti_konumu(cikti, soru, cevap):
    """Cevabın çıktıda ilk göründüğü karakter konumu (yoksa None).

    Bildirim kalıbı (\\boxed, "answer is" ...) her zaman sızıntıdır. Cevap değeri ise
    soruda zaten geçmiyorsa sızıntı sayılır; aksi halde rastlantısal eşleşme olur.
    """
    konumlar = [m.start() for m in [_BILDIRIM.search(cikti)] if m]
    desen = _cevap_deseni(cevap)
    if not desen.search(soru):
        m = desen.search(cikti)
        if m:
            konumlar.append(m.start())
    return min(konumlar) if konumlar else None
