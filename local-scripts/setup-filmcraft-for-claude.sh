#!/usr/bin/env bash
# Connect FilmCraft to the Claude desktop app, so Claude can work in your open FilmCraft window.
#   bash ~/filmcraft/local-scripts/setup-filmcraft-for-claude.sh
# 1. makes a private 64-character token (only you can read it),
# 2. rebuilds FilmCraft in Applications so it opens its control port (127.0.0.1:9886, this Mac
#    only) with that token,
# 3. adds a "filmcraft" entry to Claude's desktop config (a backup of the old config is kept).
set -euo pipefail

SRC="${FILMCRAFT_DIR:-$HOME/filmcraft}"
HERE="$(cd "$(dirname "$0")" && pwd)"
CLI="$SRC/target/release/filmcraft-cli"
TOKEN_DIR="$HOME/Library/Application Support/FilmCraft"
TOKEN_FILE="$TOKEN_DIR/control-token"
CONFIG="$HOME/Library/Application Support/Claude/claude_desktop_config.json"

[[ -f "$SRC/Cargo.toml" ]] || { echo "error: no FilmCraft source at $SRC" >&2; exit 1; }
[[ -f "$HERE/make-filmcraft-app.sh" ]] || { echo "error: make-filmcraft-app.sh must be next to this script" >&2; exit 1; }

echo "==> token"
mkdir -p "$TOKEN_DIR"
if [[ ! -s "$TOKEN_FILE" ]]; then
  (umask 077; python3 -c 'import secrets; print(secrets.token_hex(32), end="")' >"$TOKEN_FILE")
  echo "    made $TOKEN_FILE"
else
  echo "    keeping the existing one"
fi
chmod 600 "$TOKEN_FILE"

echo "==> FilmCraft app (builds FilmCraft and its helper; a few minutes)"
bash "$HERE/make-filmcraft-app.sh"
[[ -x "$CLI" ]] || { echo "error: $CLI was not built" >&2; exit 1; }

echo "==> Claude desktop config"
mkdir -p "$(dirname "$CONFIG")"
python3 - "$CONFIG" "$CLI" "$TOKEN_FILE" <<'PY'
import json, os, shutil, sys, time
config, cli, token_file = sys.argv[1:4]
data = {}
if os.path.exists(config) and os.path.getsize(config) > 0:
    shutil.copy2(config, config + ".backup-" + time.strftime("%Y%m%d-%H%M%S"))
    with open(config) as f:
        data = json.load(f)
token = open(token_file).read().strip()
data.setdefault("mcpServers", {})["filmcraft"] = {
    "command": cli,
    "args": ["mcp", "--bridge", "127.0.0.1:9886"],
    "env": {"FILMCRAFT_CONTROL_TOKEN": token},
}
tmp = config + ".tmp"
with open(tmp, "w") as f:
    json.dump(data, f, indent=2)
os.chmod(tmp, 0o600)
os.replace(tmp, config)
print("    added \"filmcraft\" to", config)
PY

cat <<'DONE'
==> done. Now:
   1. Quit the Claude desktop app completely (Claude › Quit Claude, or ⌘Q) and open it again.
   2. Open FilmCraft from Applications and open your project.
   Then tell Claude "FilmCraft is ready".
DONE
