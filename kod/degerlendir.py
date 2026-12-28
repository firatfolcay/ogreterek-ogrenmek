"""Bir koşunun kontrol noktalarını ölçer: python degerlendir.py KOSU [--bolme dogrulama] [--adimlar 50,250] [--ogrenci]

Adım 0 eğitimsiz modeldir; bütün koşularda ortak olduğundan veri/bölme başına bir kez ölçülüp saklanır.
İki aşama ayrı süreçte çalışır: önce üretici, sonra (istenirse) öğrenci.
"""
import argparse, json, subprocess, sys, time
from ayarlar import KOSULAR, VERILER
from ortak import *


def yol(kosu, bolme, veri, adim, tur):
    k = KOSULAR / "_temel" if adim == 0 else KOSULAR / kosu
    k.mkdir(parents=True, exist_ok=True)
    return k / f"olcum_{veri}_{bolme}_adim{adim}_{tur}.jsonl"


def uretici(p, ayar, adimlar):
    kalan = [a for a in adimlar if not yol(p.kosu, p.bolme, ayar["veri"], a, "uretici").exists()]
    if not kalan:
        return
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    v = VERILER[ayar["veri"]]
    # Ölçümde uzunluk sınırı geniş tutulur; sınırda kalan çıktı yanlış sayılır
    llm = LLM(ayar["uretici"], dtype="bfloat16", gpu_memory_utilization=0.80, max_model_len=2048 + v["istem"], seed=TOHUM,
              enable_lora=True, max_lora_rank=max(32, ayar["lora_r"]), disable_log_stats=True)
    tok = llm.get_tokenizer()
    d = oku(VERI / f"{ayar['veri']}_{p.bolme}.jsonl")
    ist = [{"prompt_token_ids": istem_idleri(tok, x["soru"])} for x in d]
    for a in kalan:
        t = time.time()
        lora = LoRARequest(f"a{a}", a, str(KOSULAR / p.kosu / "kontrol" / f"checkpoint-{a}")) if a else None
        cik = llm.generate(ist, SamplingParams(n=p.n, temperature=1.0, max_tokens=2048), lora_request=lora, use_tqdm=False)
        yaz(yol(p.kosu, p.bolme, ayar["veri"], a, "uretici"), [
            {**x, "ciktilar": [{"ids": list(o.token_ids), "kutu": son_kutu(o.text), "bitti": o.finish_reason == "stop",
                                "dogru": dogru_mu(o.text, x["cevap"])} for o in c.outputs]} for x, c in zip(d, cik)])
        print(f"SURE uretici adim {a}: {time.time()-t:.0f} sn", flush=True)


def ogrenci(p, ayar, adimlar):
    etiket = f"ogrenci_R{round(100 * p.oran)}" if p.oran else f"ogrenci_T{p.T}"
    kalan = [a for a in adimlar if not yol(p.kosu, p.bolme, ayar["veri"], a, etiket).exists()]
    if not kalan:
        return
    from transformers import AutoTokenizer
    from ogrenci import OgrenciSunucusu, onek_basarisi, oran_uzunluklari
    tok = AutoTokenizer.from_pretrained(ayar["uretici"])
    v = VERILER[ayar["veri"]]
    s = OgrenciSunucusu(ayar["ogrenci"], v["azami"] + v["istem"] + (2048 if p.oran else p.T), 0.80, KOSULAR / p.kosu / "ogrenci_olcum.log")
    for a in kalan:
        t = time.time()
        d = oku(yol(p.kosu, p.bolme, ayar["veri"], a, "uretici"))
        duz = [(x["id"], x["soru"], x["cevap"], c) for x in d for c in x["ciktilar"][:4]]
        ids = [q[3]["ids"] for q in duz]
        # Oran ölçümü RLTR'nin aktarılabilirlik ölçümüdür (sızıntı kuralı yok); sabit T ölçümü önceki deneylerle aynı kalır
        T, kural = (oran_uzunluklari(tok, ids, p.oran), "ham") if p.oran else (p.T, "kes")
        b, z = onek_basarisi(s, tok, [q[1] for q in duz], [q[2] for q in duz], ids, T, kural, 4, v["azami"], TOHUM)
        yaz(yol(p.kosu, p.bolme, ayar["veri"], a, etiket),
            [{"id": q[0], "basari": bi, "sizdi": zi, "uretici_dogru": q[3]["dogru"]} for q, bi, zi in zip(duz, b, z)])
        print(f"SURE ogrenci adim {a}: {time.time()-t:.0f} sn", flush=True)
    s.kapat()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kosu"); p.add_argument("--bolme", default="dogrulama"); p.add_argument("--adimlar", default="")
    p.add_argument("--n", type=int, default=8); p.add_argument("--T", type=int, default=128)
    p.add_argument("--oran", type=float, default=0.0, help="verilirse önek = ⌊oran·|çıktı|⌋ (RLTR aktarılabilirliği)")
    p.add_argument("--ogrenci", action="store_true"); p.add_argument("--asama", default="")
    p = p.parse_args()
    ayar = json.loads((KOSULAR / p.kosu / "ayar.json").read_text())
    adimlar = [int(x) for x in p.adimlar.split(",")] if p.adimlar else \
        [0] + sorted(int(k.name.split("-")[1]) for k in (KOSULAR / p.kosu / "kontrol").glob("checkpoint-*"))
    if p.asama:
        {"uretici": uretici, "ogrenci": ogrenci}[p.asama](p, ayar, adimlar)
    else:
        for asama in ["uretici"] + (["ogrenci"] if p.ogrenci else []):
            subprocess.run([sys.executable, *sys.argv, "--asama", asama], check=True)
