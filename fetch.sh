#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p models
while read -r sha path; do
 if ! echo "$sha  $path" | sha256sum -c --status; then
   curl -fL --retry 3 "https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/${path#models/}" -o "$path.part"
   echo "$sha  $path.part" | sha256sum -c -
   mv "$path.part" "$path"
 fi
done < checksums
sha256sum -c checksums
