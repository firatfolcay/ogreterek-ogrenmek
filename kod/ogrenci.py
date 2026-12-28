"""Dondurulmuş öğrenci: ayrı süreçte vLLM sunucusu ve önekten devam başarısı."""
import atexit, os, socket, subprocess, sys, time
from pathlib import Path
import requests
from ortak import dogru_mu, istem_idleri, sizinti_konumu


def guvenli_uzunluk(tok, ids, konum):
    """Çözülen metni `konum` karakterini aşmayan en uzun önekin token sayısı."""
    a, b = 0, len(ids)
    while a < b:
        o = (a + b + 1) // 2
        a, b = (o, b) if len(tok.decode(ids[:o])) <= konum else (a, o - 1)
    return a


def onek_hazirla(tok, ids, soru, cevap, T, kural):
    """(önek, sızdı mı) döndürür. kes: cevaptan önce kesilir; sifirla: sızan önek için None."""
    ids = [i for i in ids if i not in tok.all_special_ids]
    konum = sizinti_konumu(tok.decode(ids), soru, cevap)
    guvenli = len(ids) if konum is None else guvenli_uzunluk(tok, ids, konum)
    sizdi = guvenli < min(T, len(ids))
    if sizdi and kural == "sifirla":
        return None, True
    return ids[:min(T, guvenli) if kural == "kes" else T], sizdi


def _ebeveynle_ol():
    import ctypes, signal
    ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)   # PR_SET_PDEATHSIG


class OgrenciSunucusu:
    def __init__(self, model, baglam, pay, gunluk, uyku=False):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0)); self.port = s.getsockname()[1]
        self.model, self.baglam = model, baglam
        # Eğitim sürecinin dağıtık ortam değişkenleri sunucuya geçmemeli
        ortam = {k: d for k, d in os.environ.items() if k not in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT")}
        # uyku: sunucu yalnızca devam üretirken GPU belleği tutar; böylece üretici ile aynı belleği sırayla paylaşırlar
        self.uyku = uyku
        if uyku:
            ortam["VLLM_SERVER_DEV_MODE"] = "1"
        self.surec = subprocess.Popen(
            [str(Path(sys.executable).parent / "vllm"), "serve", model, "--host", "127.0.0.1", "--port", str(self.port), "--dtype", "bfloat16",
             "--gpu-memory-utilization", str(pay), "--max-model-len", str(baglam), "--max-num-seqs", "256",
             "--enable-prefix-caching", "--disable-uvicorn-access-log"] + (["--enable-sleep-mode"] if uyku else []), stdout=open(gunluk, "w"), stderr=subprocess.STDOUT, env=ortam,
            preexec_fn=_ebeveynle_ol)  # eğitim süreci öldürülse (ör. OOM) sunucu yetim kalıp GPU tutmasın
        atexit.register(self.kapat)
        for _ in range(300):
            if self.surec.poll() is not None:
                raise RuntimeError(f"Öğrenci sunucusu açılamadı, bkz. {gunluk}")
            try:
                if requests.get(f"http://127.0.0.1:{self.port}/health", timeout=2).ok:
                    if uyku: self._komut("sleep?level=1")
                    return
            except requests.RequestException:
                pass
            time.sleep(1)
        raise TimeoutError("Öğrenci sunucusu 300 saniyede hazır olmadı")

    def _komut(self, yol):
        y = requests.post(f"http://127.0.0.1:{self.port}/{yol}", timeout=600)
        if not y.ok:
            raise RuntimeError(f"Öğrenci sunucusu /{yol}: {y.status_code} {y.text[:300]}")

    def kapat(self):
        if self.surec.poll() is None:
            self.surec.terminate()
            try: self.surec.wait(20)
            except subprocess.TimeoutExpired: self.surec.kill()

    def devam(self, istemler, n, azami, tohum, parca=512):
        """Her istem (token listesi) için n devam metni. Sunucu istek başına en çok 1024 istem kabul eder."""
        if self.uyku: self._komut("wake_up")
        try:
            return self._devam(istemler, n, azami, tohum, parca)
        finally:
            if self.uyku: self._komut("sleep?level=1")

    def _devam(self, istemler, n, azami, tohum, parca):
        cikti = []
        for b in range(0, len(istemler), parca):
            p = istemler[b:b + parca]
            y = requests.post(f"http://127.0.0.1:{self.port}/v1/completions", timeout=1800, json=dict(
                model=self.model, prompt=p, n=n, temperature=1.0, max_tokens=azami, seed=tohum + b))
            if not y.ok:
                raise RuntimeError(f"Öğrenci sunucusu {y.status_code}: {y.text[:500]}")
            m = [c["text"] for c in sorted(y.json()["choices"], key=lambda c: c["index"])]
            assert len(m) == n * len(p)
            cikti += [m[i * n:(i + 1) * n] for i in range(len(p))]
        return cikti


def oran_uzunluklari(tok, ciktilar, tau, tohum=None):
    """RLTR öneki: ℓ = ⌊τ·|çıktı|⌋ (özel tokenlar sayılmaz, en az 1). tau sabit bir sayı ya da (alt, üst) aralığıdır;
    aralıkta τ her çıktı için ayrı çekilir."""
    import numpy as np
    n = [len([i for i in c if i not in tok.all_special_ids]) for c in ciktilar]
    t = np.full(len(n), tau) if np.isscalar(tau) else np.random.default_rng(tohum).uniform(*tau, len(n))
    return [max(1, int(np.floor(ti * ni))) for ti, ni in zip(t, n)]


def onek_basarisi(sunucu, tok, sorular, cevaplar, ciktilar, T, kural, K, azami, tohum, secili=None):
    """Her çıktı için öğrencinin başarı oranı ve sızıntı bayrağı. T tek sayı ya da çıktı başına liste olabilir.
    secili: verilirse yalnızca True olan çıktılar öğrenciye gönderilir; diğerlerinin ödülü 0."""
    T = T if isinstance(T, list) else [T] * len(ciktilar)
    hazir = [onek_hazirla(tok, c, s, a, t, kural) for c, s, a, t in zip(ciktilar, sorular, cevaplar, T)]
    sira = [i for i, (o, _) in enumerate(hazir) if o is not None and (secili is None or secili[i])]
    odul = [0.0] * len(hazir)
    if sira:
        d = sunucu.devam([istem_idleri(tok, sorular[i]) + hazir[i][0] for i in sira], K, azami, tohum)
        for i, metinler in zip(sira, d):
            on = tok.decode(hazir[i][0])
            odul[i] = sum(dogru_mu(on + m, cevaplar[i]) for m in metinler) / K
    return odul, [z for _, z in hazir]
