#!/bin/bash
set -euo pipefail
exec bash "$(dirname "$0")/apps/macos/build-macos-native.sh" "$@"
