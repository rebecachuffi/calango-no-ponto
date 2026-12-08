#!/usr/bin/env bash
set -euo pipefail
PASTA="$HOME/onibus/dados/google_avaliacao"
case "${1:-}" in
  liga)
    sudo sed -i '/^CALANGO_DEMO=/d' /etc/calango.env
    echo "CALANGO_DEMO=$PASTA" | sudo tee -a /etc/calango.env > /dev/null
    sudo systemctl restart calango
    echo "Modo demonstração LIGADO (sem Google; só as viagens de exemplo)." ;;
  desliga)
    sudo sed -i '/^CALANGO_DEMO=/d' /etc/calango.env
    sudo systemctl restart calango
    echo "Modo demonstração DESLIGADO (Google de verdade)." ;;
  *) echo "Use: bash ~/calango/modo_demo.sh liga | desliga"; exit 1 ;;
esac
