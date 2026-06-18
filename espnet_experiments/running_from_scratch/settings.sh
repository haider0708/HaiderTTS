#!/bin/bash
set -euo pipefail

ESPNET_COMMIT="${ESPNET_COMMIT:-96bd74641ceb463096067223d0734f70bddd8def}"

if [ ! -e "$(basename "$1")" ]; then
  ln -s "$1" .
fi
#To install espnet
if [ ! -d espnet ]; then
  git clone https://github.com/espnet/espnet.git
fi
cd espnet
git checkout "${ESPNET_COMMIT}"
cd tools
if [ ! -d kaldi ]; then
  git clone https://github.com/kaldi-asr/kaldi.git
fi
cd ../..

#To install dependencies
pip install -e espnet

#To create soft links
if [ ! -e espnet/egs2/ljspeech/tts1/"$(basename "$1")" ]; then
  ln -s "$1" espnet/egs2/ljspeech/tts1
fi
