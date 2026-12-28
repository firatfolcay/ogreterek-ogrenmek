"""Tek bir GRPO koşusu: python egit.py --ad X --kol grpo|ogretmen --veri gsm8k ..."""
import json, os, time
os.environ.setdefault("USE_HUB_KERNELS", "NO")   # Hub'dan çalışma anında kod indirilmesin
from ayarlar import komut_satirindan
from ortak import TALIMAT, VERI, oku, istem_idleri


def main():
    a = komut_satirindan()
    if (a.klasor / "gunluk.json").exists():
        raise SystemExit(f"{a.klasor} zaten tamamlanmış; başka --ad verin")
    kontrol = sorted((a.klasor / "kontrol").glob("checkpoint-*"), key=lambda k: int(k.name.split("-")[1]))
    surdur = bool(kontrol) and (kontrol[-1] / "trainer_state.json").exists()
    if surdur:  # yarıda kalmış koşu: aynı ayarla kaldığı yerden sürer
        import dataclasses
        eski = json.loads((a.klasor / "ayar.json").read_text())
        assert eski == json.loads(json.dumps(dataclasses.asdict(a))), f"{a.ad} başka ayarla başlamış; sürdürülemez"
        print(f"SURDUR {a.ad}: {kontrol[-1].name}", flush=True)
    a.kaydet()
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer
    from oduller import odulleri_kur

    tok = AutoTokenizer.from_pretrained(a.uretici)
    d = oku(VERI / f"{a.veri}_egitim.jsonl")
    d = [x for x in d if len(istem_idleri(tok, x["soru"])) <= a.baglam - a.azami]
    veri = Dataset.from_list([{"prompt": [{"role": "user", "content": x["soru"] + TALIMAT}], "soru": x["soru"], "cevap": x["cevap"]} for x in d])
    # Eğitimdeki istem, ölçümdekiyle birebir aynı olmalı
    assert tok.apply_chat_template(veri[0]["prompt"], add_generation_prompt=True, enable_thinking=False, tokenize=True, return_dict=False) == istem_idleri(tok, d[0]["soru"])

    fonk, agirlik, sunucu = odulleri_kur(a, tok)
    assert a.soru * a.grup % a.mikro == 0
    cfg = GRPOConfig(
        output_dir=str(a.klasor / "kontrol"), max_steps=a.adim, learning_rate=a.lr, warmup_steps=a.isinma, lr_scheduler_type="constant_with_warmup",
        per_device_train_batch_size=a.mikro, gradient_accumulation_steps=a.soru * a.grup // a.mikro, num_generations=a.grup,
        max_completion_length=a.azami, temperature=a.sicaklik, beta=a.beta, reward_weights=agirlik, scale_rewards=a.olcek,
        vllm_importance_sampling_correction=a.oo != "kapali", vllm_importance_sampling_mode=a.oo if a.oo != "kapali" else "sequence_mask",
        chat_template_kwargs={"enable_thinking": False}, bf16=True, gradient_checkpointing=True, max_grad_norm=1.0,
        model_init_kwargs={"dtype": "bfloat16"}, use_vllm=True, vllm_mode="colocate", vllm_gpu_memory_utilization=a.vllm_pay, vllm_enable_sleep_mode=bool(a.uyku),
        vllm_max_model_length=a.baglam, logging_steps=1, save_steps=a.kayit, save_only_model=False, report_to="none", seed=a.tohum, data_seed=a.tohum)
    lora = LoraConfig(r=a.lora_r, lora_alpha=a.lora_r, lora_dropout=0.0, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    from transformers import TrainerCallback

    class Bellek(TrainerCallback):  # ana bellek sızıntısını izlemek için (RLTR koşusu 45 GB RSS ile OOM oldu)
        def on_log(self, args, state, control, logs=None, **kw):
            if logs is not None:
                import psutil
                logs["sistem/rss_gb"] = round(psutil.Process().memory_info().rss / 2**30, 2)
                print(f"RSS {state.global_step} {logs['sistem/rss_gb']} GB", flush=True)

    e = GRPOTrainer(model=a.uretici, args=cfg, train_dataset=veri, reward_funcs=fonk, peft_config=lora, processing_class=tok, callbacks=[Bellek()])
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    try:
        e.train(resume_from_checkpoint=str(kontrol[-1]) if surdur else None)
    finally:
        if sunucu: sunucu.kapat()
    e.save_model(str(a.klasor / "kontrol" / f"checkpoint-{a.adim}"))
    (a.klasor / "gunluk.json").write_text(json.dumps({"sure_sn": time.time() - t, "torch_tepe_gb": torch.cuda.max_memory_reserved() / 2**30,
                                                       "adimlar": e.state.log_history}, indent=1))
    print(f"BITTI {a.ad}: {time.time()-t:.0f} sn, torch tepe {torch.cuda.max_memory_reserved()/2**30:.1f} GB")


if __name__ == "__main__":
    main()
