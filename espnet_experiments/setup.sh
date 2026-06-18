#!/bin/bash

set -euo pipefail

ESPNET_COMMIT="${ESPNET_COMMIT:-96bd74641ceb463096067223d0734f70bddd8def}"

#cloning ESPnet
if [ ! -d espnet ]; then
  git clone https://github.com/espnet/espnet.git
fi
cd espnet
git checkout "${ESPNET_COMMIT}"
cd tools
#cloning kaldi
if [ ! -d kaldi ]; then
  git clone https://github.com/kaldi-asr/kaldi.git
fi
#settling the setup
./setup_python.sh $(command -v python3)
cd ../..
pip install -e espnet
