#!/usr/bin/env bash
# Encrypt a folder for the one person who holds the key. usage: seal.sh <folder> <file>
set -euo pipefail
tar -C "$1" -cf - . | openssl cms -encrypt -binary -stream -aes-256-cbc -outform DER -out "$2" "$GITHUB_WORKSPACE/.github/us-read/public.pem"; ls -la "$2" | awk '{print "sealed", $5}'
