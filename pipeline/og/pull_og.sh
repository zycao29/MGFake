#!/bin/bash
# Copy the cluster's outputs for the OrangeGrid models into og/pulled/ (lab outputs untouched),
# plus the cluster logs.  Set OG_REMOTE=user@login-node:path/to/pipeline.
set -eu
OG=$(cd "$(dirname "$0")" && pwd)
R=${OG_REMOTE:?set OG_REMOTE=user@login-node:path/to/pipeline}
mkdir -p "$OG/pulled/outputs" "$OG/pulled/og"
for d in raw raw_paraphrase plan_sizes; do
  rsync -a -e "ssh -o PreferredAuthentications=publickey,keyboard-interactive,password -o LogLevel=ERROR" \
    --include='gpt-oss-20b.*' --include='gemma4-26b.*' --include='qwen3.6-35b.*' --include='qwen4-35b.*' \
    --exclude='*' "$R/outputs/$d/" "$OG/pulled/outputs/$d/" 2>/dev/null || true
done
rsync -a -e "ssh -o PreferredAuthentications=publickey,keyboard-interactive,password -o LogLevel=ERROR" \
  --exclude='pulled' "$R/og/logs" "$R/og/out" "$R/og/done" "$OG/pulled/og/" 2>/dev/null || true
ls -la "$OG/pulled/outputs"/*/
