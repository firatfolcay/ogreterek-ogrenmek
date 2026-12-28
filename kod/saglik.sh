#!/bin/bash
# Arka plan eğitim zincirinin sağlık denetimi. 5 dakikada bir bakar; bir sorun görürse hemen,
# görmezse en geç SURE saniye sonra durum özetiyle çıkar.
K="$(cd "$(dirname "$0")/.." && pwd)/kosular"
SURE=${1:-7200}
bas=$(date +%s)
n0=$(wc -l < $K/gunlukler/arama_math.log)
sorun() { echo "SORUN: $*"; ozet; exit 1; }
ozet() {
  L=$(ls -t $K/gunlukler/m_*.log 2>/dev/null | head -1)
  echo "zaman: $(date '+%d.%m %H:%M')"
  echo "son günlük: $(basename $L)  $(tail -c 400 $L | tr '\r' '\n' | grep -ao '[0-9]*/150 \[[^]]*\]' | tail -1)"
  echo "RSS: $(grep -ao 'RSS [0-9]* [0-9.]* GB' $L | tail -1)"
  echo "zincir: $(grep -a '^\[' $K/gunlukler/arama_math.log | tail -2 | tr '\n' ' ')"
  echo "UYARI sayısı (denetim süresi aşımı): $(cat $K/gunlukler/m_*.log | grep -ac 'UYARI: denetim')"
  echo "GPU: $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"
  echo "RAM kullanılan (MB): $(free -m | awk '/Mem/{print $3}')"
}
while true; do
  pgrep -f "arama.py math" >/dev/null || sorun "arama.py zinciri çalışmıyor (bitti ya da öldü)"
  tail -n +$((n0+1)) $K/gunlukler/arama_math.log | grep -aq "HATA\|Traceback" && sorun "zincir günlüğünde HATA/Traceback"
  L=$(ls -t $K/gunlukler/*.log | grep -v bellek_izleme | head -1)
  yas=$(( $(date +%s) - $(stat -c %Y $L) ))
  [ $yas -gt 3600 ] && sorun "$(basename $L) 60 dakikadır güncellenmedi (takılma?)"   # test üretimi sessizce ~40 dk sürebilir
  rss=$(ps -o rss= -C python --sort=-rss | head -1); [ "${rss:-0}" -gt 20000000 ] && sorun "bir python süreci 20 GB RAM'i aştı"
  yabanci=$(nvidia-smi --query-compute-apps=process_name,used_memory --format=csv,noheader | grep -v -i "python\|vllm\|kwin" | head -1)
  [ -n "$yabanci" ] && sorun "GPU'da başka uygulama: $yabanci"
  [ $(( $(date +%s) - bas )) -ge $SURE ] && { echo "SORUN YOK (periyodik denetim)"; ozet; exit 0; }
  sleep 300
done
