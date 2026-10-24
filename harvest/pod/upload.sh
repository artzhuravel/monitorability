#!/usr/bin/env bash
# Upload the activations to Google Drive as one zip, streamed: no local copy of
# the zip is made (the pod disk would need another 136 GB), and the MD5 of the
# stream is compared with the one Drive reports afterwards.
#
#   REMOTE    rclone remote:folder (default gdrive:monitorability)
#   NAME      zip name (default acts-qwen3.8-27b-<date>.zip)
#   OUT       activations directory (default /workspace/acts)
#   PROBES    probe outputs to include if present (default /workspace/probes)
#   COMPRESS  0 = store (default; bf16 activations barely compress), 1-9 = deflate level
#
# The archive holds acts/ (layer files, done.npy, meta.json, verify.json),
# plan/ (needed to know what each row is), probes/ if present, and the logs.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
REMOTE=${REMOTE:-gdrive:monitorability}
NAME=${NAME:-acts-qwen3.8-27b-$(date +%Y%m%d).zip}
OUT=${OUT:-/workspace/acts}
PROBES=${PROBES:-/workspace/probes}
COMPRESS=${COMPRESS:-0}

if ! command -v rclone >/dev/null; then
    curl -fsSL https://rclone.org/install.sh | $(command -v sudo || true) bash
fi

remote_name=${REMOTE%%:*}
if ! rclone listremotes | grep -qx "$remote_name:"; then
    cat >&2 <<EOF
No rclone remote "$remote_name". Create one; the pod has no browser, so the
sign-in happens on your laptop (which needs rclone too: https://rclone.org/install/).
  1. On the pod run   rclone config   and answer:
       n (new remote) > name: $remote_name > storage: drive
       client_id / client_secret: leave empty
       scope: drive.file   (rclone can only see and change the files it creates)
       service_account_file: empty > advanced config: n
       "Use web browser to automatically authenticate?": n
     It prints a command:   rclone authorize "drive" "<long code>"
  2. Run that exact command on your laptop, sign in to Google in the browser,
     and copy the token it prints back into the pod prompt.
  3. Shared drive: n > keep this remote: y. Check with   rclone lsd $remote_name:
Then run this script again.
EOF
    exit 1
fi

# Never upload an incomplete or unverified extraction.
uv run python acts.py check --plan plan --acts "$OUT"
uv run python -c "import json,sys; sys.exit(0 if json.load(open('$OUT/verify.json'))['ok'] else 1)"

md5_file="$OUT.zip.md5"
echo "uploading to $REMOTE/$NAME"
uv run python zipstream.py --level "$COMPRESS" --md5-file "$md5_file" \
    "$OUT:acts" "plan:plan" "$PROBES:probes?" "$OUT.log:logs/acts.log?" "$PROBES.log:logs/probes.log?" \
    | rclone rcat "$REMOTE/$NAME" --drive-chunk-size 256M --stats 30s --stats-one-line -v

local_md5=$(cut -d' ' -f1 "$md5_file")
remote_md5=$(rclone md5sum "$REMOTE/$NAME" | cut -d' ' -f1)
if [ "$local_md5" != "$remote_md5" ]; then
    echo "MD5 MISMATCH: streamed $local_md5, Drive has $remote_md5. Upload again." >&2
    exit 1
fi
rclone copyto "$md5_file" "$REMOTE/$NAME.md5"
echo "uploaded $REMOTE/$NAME, md5 $local_md5 verified"
