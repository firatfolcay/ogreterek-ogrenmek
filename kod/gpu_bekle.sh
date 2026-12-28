#!/bin/bash
# GPU'yu başka bir uygulama (ör. oyun) kullanıyorsa boşalana kadar bekler, sonra verilen komutu çalıştırır.
while true; do
  m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  if [ "$m" -lt 3000 ]; then break; fi
  sleep 60
done
echo "[$(date +%H:%M)] GPU boş ($m MiB), başlıyor: $*"
exec "$@"
