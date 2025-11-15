#!/usr/bin/env bash
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "Using REPO_ROOT = $REPO_ROOT"

sudo docker run -it --rm \
  --name orbslam_room1 \
  -v "$REPO_ROOT/data:/dockerMount/data" \
  -v "$REPO_ROOT/scripts:/dockerMount/scripts" \
  -v "$REPO_ROOT/docker:/dockerMount/docker" \
  orbpy /bin/bash
