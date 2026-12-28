"""GSM8K ve MATH (zorluk 3-5) için sabit eğitim/doğrulama/test bölmeleri üretir."""
import random
from datasets import load_dataset
from ortak import VERI, TOHUM, yaz

norm = lambda s: " ".join(s.split()).lower()


def bol(ad, egitim, test):
    testler = {norm(x["soru"]) for x in test}
    gorulen, temiz = set(), []
    for x in egitim:
        k = norm(x["soru"])
        if k not in testler and k not in gorulen:
            gorulen.add(k)
            temiz.append(x)
    random.Random(TOHUM).shuffle(temiz)
    parcalar = {"dogrulama": temiz[:500], "egitim": temiz[500:], "test": test}
    for p, satirlar in parcalar.items():
        yaz(VERI / f"{ad}_{p}.jsonl", [{"id": f"{ad}-{p}-{i}", **s} for i, s in enumerate(satirlar)])
    print(ad, {p: len(s) for p, s in parcalar.items()}, "elenen:", len(egitim) - len(temiz))


g = load_dataset("openai/gsm8k", "main")
gs = lambda b: [{"soru": x["question"], "cevap": x["answer"].split("####")[-1].strip().replace(",", "")} for x in g[b]]
bol("gsm8k", gs("train"), gs("test"))

m = load_dataset("nlile/hendrycks-MATH-benchmark")
seviye = lambda x: int(str(x["level"]).split()[-1]) if str(x["level"]).split()[-1].isdigit() else 0
ms = lambda b, alt: [{"soru": x["problem"], "cevap": x["answer"], "seviye": seviye(x), "konu": x["subject"]}
                     for x in m[b] if seviye(x) >= alt]
bol("math", ms("train", 3), ms("test", 0))
