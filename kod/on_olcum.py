"""Eğitimsiz ön ölçüm. Test setine dokunmaz, yalnızca doğrulama bölmesini kullanır.

python on_olcum.py uret    -> üretici çıktıları (düşünmesiz ve düşünmeli)
python on_olcum.py ogrenci -> öğrencinin tek başına ve önekten devam başarısı
"""
import sys, time
from vllm import LLM, SamplingParams
from ortak import *

VERILER = ["gsm8k", "math"]
T_DEGERLERI = {"gsm8k": [32, 64, 128, 192], "math": [64, 128, 256, 384]}
SORU, ORNEK = 300, 8          # doğruluk ölçümü
ONEK_SORU, DEVAM = 100, 4     # önek ölçümü
DUSUNME_SORU = 100
AZAMI = 2048


def model(ad, uzunluk):
    return LLM(ad, dtype="bfloat16", gpu_memory_utilization=0.80, max_model_len=uzunluk,
               enable_prefix_caching=True, seed=TOHUM, disable_log_stats=True)


def uret():
    llm = model(URETICI, 9216)
    tok = llm.get_tokenizer()
    for v in VERILER:
        sorular = oku(VERI / f"{v}_dogrulama.jsonl")[:SORU]
        for mod, n_soru, n, azami in [("dusunmesiz", SORU, ORNEK, AZAMI), ("dusunmeli", DUSUNME_SORU, 1, 8192)]:
            t = time.time()
            q = sorular[:n_soru]
            cik = llm.generate([{"prompt_token_ids": istem_idleri(tok, x["soru"], mod == "dusunmeli")} for x in q],
                               SamplingParams(n=n, temperature=1.0 if mod == "dusunmesiz" else 0.6,
                                              top_p=1.0 if mod == "dusunmesiz" else 0.95, max_tokens=azami), use_tqdm=False)
            yaz(HAM / f"onolcum_{v}_uretici_{mod}.jsonl", [
                {**x, "ciktilar": [{"metin": o.text, "ids": list(o.token_ids), "bitti": o.finish_reason == "stop",
                                    "dogru": dogru_mu(o.text, x["cevap"])} for o in c.outputs]}
                for x, c in zip(q, cik)])
            print(f"SURE {v} {mod}: {time.time()-t:.0f} sn", flush=True)


def ogrenci():
    llm = model(OGRENCI, 4096)
    tok = llm.get_tokenizer()
    for v in VERILER:
        t = time.time()
        satirlar = oku(HAM / f"onolcum_{v}_uretici_dusunmesiz.jsonl")
        sp = SamplingParams(n=DEVAM, temperature=1.0, max_tokens=AZAMI)
        cik = llm.generate([{"prompt_token_ids": istem_idleri(tok, x["soru"])} for x in satirlar], sp, use_tqdm=False)
        yaz(HAM / f"onolcum_{v}_ogrenci_tek.jsonl", [
            {"id": x["id"], "dogru": [dogru_mu(o.text, x["cevap"]) for o in c.outputs],
             "uzunluk": [len(o.token_ids) for o in c.outputs]} for x, c in zip(satirlar, cik)])
        isler, istemler = [], []
        for x in satirlar[:ONEK_SORU]:
            taban = istem_idleri(tok, x["soru"])
            for i, c in enumerate(x["ciktilar"]):
                konum = sizinti_konumu(c["metin"], x["soru"], x["cevap"])
                # Sızıntıdan önce kalan token sayısı: çözülen metni konumu aşmayan en uzun önek
                guvenli = len(c["ids"])
                if konum is not None:
                    a, b = 0, len(c["ids"])
                    while a < b:
                        o = (a + b + 1) // 2
                        a, b = (o, b) if len(tok.decode(c["ids"][:o])) <= konum else (a, o - 1)
                    guvenli = a
                for T in T_DEGERLERI[v]:
                    sizdi = guvenli < min(T, len(c["ids"])) or len(c["ids"]) <= T
                    for kip, kes in [("ham", T)] + ([("cevap_oncesi", min(T, guvenli))] if sizdi else []):
                        onek = [k for k in c["ids"][:kes] if k not in tok.all_special_ids]
                        isler.append({"id": x["id"], "ornek": i, "T": T, "kip": kip, "sizdi": sizdi, "kesim": len(onek),
                                      "uzunluk": len(c["ids"]), "uretici_dogru": c["dogru"],
                                      "cevap": x["cevap"], "onek": tok.decode(onek)})
                        istemler.append({"prompt_token_ids": taban + onek})
        cik = llm.generate(istemler, sp, use_tqdm=False)
        for s, c in zip(isler, cik):
            onek, cevap = s.pop("onek"), s.pop("cevap")
            s["basari"] = [dogru_mu(onek + o.text, cevap) for o in c.outputs]
        yaz(HAM / f"onolcum_{v}_ogrenci_onek.jsonl", isler)
        print(f"SURE {v} ogrenci: {time.time()-t:.0f} sn, {len(istemler)} onek", flush=True)


if __name__ == "__main__":
    {"uret": uret, "ogrenci": ogrenci}[sys.argv[1]]()
