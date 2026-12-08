#!/usr/bin/env bash
set -euo pipefail

APP="$HOME/calango"
DADOS="$HOME/onibus/dados"
echo "== 1/5 Conferindo os dados do coletor"
for f in "$DADOS/processado/ciclos.json" "$DADOS/estaticos/espaciais.json"; do
  [ -f "$f" ] || { echo "ERRO: não achei $f. O preparar_tudo.py já rodou?"; exit 1; }
done
echo "   ok: $(ls "$DADOS/processado" | grep -c trajetorias_) linhas processadas"

echo "== 2/5 Instalando programas (alguns minutos)"
sudo apt-get update -qq
sudo apt-get install -y -qq caddy python3-requests python3-pandas python3-scipy python3-shapely python3-pyproj > /dev/null
PY=/usr/bin/python3
if sudo apt-get install -y -qq python3-fastapi python3-uvicorn > /dev/null 2>&1 && $PY -c "import fastapi, uvicorn" 2>/dev/null; then
  echo "   FastAPI do Debian instalado"
else
  echo "   FastAPI não veio pelo apt: usando um ambiente virtual"
  sudo apt-get install -y -qq python3-venv > /dev/null
  $PY -m venv --system-site-packages "$APP/venv"
  "$APP/venv/bin/pip" install -q fastapi uvicorn
  PY="$APP/venv/bin/python"
fi

echo "== 3/5 Chave do Google"
if ! sudo test -f /etc/calango.env; then
  read -rsp "   Cole a chave do Google (não aparece na tela) e aperte Enter: " CHAVE; echo
  printf 'GOOGLE_MAPS_API_KEY=%s\n' "$CHAVE" | sudo tee /etc/calango.env > /dev/null
  sudo chmod 600 /etc/calango.env
  unset CHAVE
else
  echo "   já configurada (/etc/calango.env)"
fi

echo "== 4/5 Serviço do site"
sudo tee /etc/systemd/system/calango.service > /dev/null <<EOF
[Unit]
Description=Calango no Ponto (site)
After=network-online.target

[Service]
User=$USER
WorkingDirectory=$APP
EnvironmentFile=/etc/calango.env
Environment=CALANGO_DADOS=$DADOS
ExecStart=$PY -m uvicorn servidor:app --host 127.0.0.1 --port 8000 --no-access-log
Restart=always
RestartSec=5
Nice=5

[Install]
WantedBy=multi-user.target
EOF
sudo systemctl daemon-reload
sudo systemctl enable --now calango > /dev/null 2>&1
sudo systemctl restart calango

echo "== 5/5 Endereço seguro (https)"
IP=$(curl -s -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/instance/network-interfaces/0/access-configs/0/external-ip || true)
[ -n "$IP" ] || IP=$(curl -s https://api.ipify.org)
DOMINIO="${IP//./-}.sslip.io"
sudo tee /etc/caddy/Caddyfile > /dev/null <<EOF
$DOMINIO {
    encode gzip
    reverse_proxy 127.0.0.1:8000
}
EOF
sudo systemctl restart caddy

echo -n "   esperando o site subir"
for i in $(seq 1 30); do
  if curl -s localhost:8000/api/saude > /dev/null; then break; fi
  echo -n "."; sleep 2
done
echo
curl -s localhost:8000/api/saude && echo
echo
echo "PRONTO. Abra no celular:  https://$DOMINIO"
echo "(na primeira vez o https pode levar 1 ou 2 minutos para ficar pronto)"
