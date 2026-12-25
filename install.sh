#!/usr/bin/env bash
# Velmo installer.
#
#   curl -fsSL https://raw.githubusercontent.com/bahaztariq/velmo/main/install.sh | bash
#   curl -fsSL https://raw.githubusercontent.com/bahaztariq/velmo/main/install.sh | bash -s -- --dry-run
#
# To install from a local checkout instead:
#   VELMO_SOURCE_DIR=$PWD bash install.sh
#
# Installs the `velmo` CLI and the Velmo Studio application files into
# ~/.velmo. Never overwrites existing configuration, and never installs
# system packages or uses sudo without asking first.
#
# Velmo was called Kerniq. An existing Kerniq install is updated in place: it stays in
# ~/.kerniq with its data, settings and keys, and gets the new application and CLI.
set -euo pipefail

configured() { [ -f "$1/config/velmo.env" ] || [ -f "$1/config/kerniq.env" ]; }
default_home() {
  if configured "$HOME/.kerniq" && ! configured "$HOME/.velmo"; then echo "$HOME/.kerniq"; else echo "$HOME/.velmo"; fi
}
DEFAULT_HOME="$(default_home)"  # the CLI picks its folder the same way (velmo_cli/paths.py)
VELMO_VERSION="${VELMO_VERSION:-${KERNIQ_VERSION:-main}}"
VELMO_HOME="${VELMO_HOME:-${KERNIQ_HOME:-$DEFAULT_HOME}}"
VELMO_REPO="${VELMO_REPO:-bahaztariq/velmo}"
# Set VELMO_SOURCE_DIR to install from a local checkout instead of downloading.
VELMO_SOURCE_DIR="${VELMO_SOURCE_DIR:-${KERNIQ_SOURCE_DIR:-}}"
DRY_RUN=0
ASSUME_YES=0
INSTALL_DEPS=0
MIN_RAM_MB=4096
MIN_DISK_GB=20

usage() {
  cat <<USAGE
Velmo installer

Options:
  --dry-run        Show what would happen without changing anything
  --yes, -y        Answer yes to prompts
  --install-deps   Offer to install missing dependencies (Docker) with sudo
  --version REF    Version (git tag or branch) to install [default: $VELMO_VERSION]
  --home DIR       Installation directory [default: $VELMO_HOME]
  -h, --help       Show this help
USAGE
}

while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1 ;;
    --yes|-y) ASSUME_YES=1 ;;
    --install-deps) INSTALL_DEPS=1 ;;
    --version) VELMO_VERSION="$2"; shift ;;
    --home) VELMO_HOME="$2"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
  esac
  shift
done

APP_DIR="$VELMO_HOME/app"
CONFIG_FILE="$VELMO_HOME/config/velmo.env"
OLD_CONFIG_FILE="$VELMO_HOME/config/kerniq.env"  # from before the rename
LOG_FILE="$VELMO_HOME/logs/install.log"

# ------------------------------------------------------------------ output
if [ -t 1 ]; then
  C_OK=$'\e[32m'; C_WARN=$'\e[33m'; C_ERR=$'\e[31m'; C_DIM=$'\e[2m'; C_B=$'\e[1m'; C_0=$'\e[0m'
  C_PINK=$'\e[38;2;255;141;240m'; C_SKY=$'\e[38;2;18;168;248m'; C_YEL=$'\e[38;2;255;192;0m'
else
  C_OK=; C_WARN=; C_ERR=; C_DIM=; C_B=; C_0=; C_PINK=; C_SKY=; C_YEL=
fi

log() { [ "$DRY_RUN" = 1 ] || { mkdir -p "$(dirname "$LOG_FILE")"; echo "[$(date -u +%FT%TZ)] $*" >>"$LOG_FILE"; }; }
step() { # step LABEL STATUS [ok|warn|err]
  local color="$C_OK"; [ "${3:-ok}" = warn ] && color="$C_WARN"; [ "${3:-ok}" = err ] && color="$C_ERR"
  printf "  %s ${C_DIM}%s${C_0} %s%s%s\n" "$1" "$(printf '%*s' $((30 - ${#1})) '' | tr ' ' .)" "$color" "$2" "$C_0"
  log "$1: $2"
}
note() { printf "  ${C_DIM}%s${C_0}\n" "$*"; log "$*"; }
fail() { printf "\n  ${C_ERR}Error:${C_0} %s\n" "$1"; [ -n "${2:-}" ] && printf "  ${C_DIM}%s${C_0}\n" "$2"; log "ERROR: $1"; exit 1; }
run() { # run CMD... (skipped in dry-run)
  if [ "$DRY_RUN" = 1 ]; then printf "  ${C_DIM}[dry-run] %s${C_0}\n" "$*"; else log "+ $*"; "$@"; fi
}
confirm() {
  [ "$ASSUME_YES" = 1 ] && return 0
  [ -r /dev/tty ] || return 1
  printf "  %s [y/N] " "$1"; read -r ans </dev/tty; [ "$ans" = y ] || [ "$ans" = Y ]
}

printf "\n%s▌%s▞%s▚%s %sVelmo installer%s %s(%s)%s\n\n" "$C_PINK" "$C_SKY" "$C_YEL" "$C_0" "$C_B" "$C_0" "$C_DIM" "$VELMO_VERSION" "$C_0"
[ "$DRY_RUN" = 1 ] && note "Dry run: nothing will be changed." && echo

# ------------------------------------------------------------------ system checks
[ "$(uname -s)" = Linux ] || fail "Velmo supports Linux only (found $(uname -s))."
DISTRO="unknown"
if [ -r /etc/os-release ]; then . /etc/os-release; DISTRO="${PRETTY_NAME:-$ID}"; fi
step "Linux distribution" "$DISTRO"

ARCH="$(uname -m)"
case "$ARCH" in
  x86_64|amd64) step "CPU architecture" "x86_64" ;;
  aarch64|arm64) step "CPU architecture" "arm64" ;;
  *) fail "Unsupported CPU architecture: $ARCH" "Velmo supports x86_64 and arm64." ;;
esac

RAM_MB=$(awk '/MemTotal/ {print int($2/1024)}' /proc/meminfo 2>/dev/null || echo 0)
if [ "$RAM_MB" -ge "$MIN_RAM_MB" ]; then step "Memory" "$((RAM_MB / 1024)) GB"
else step "Memory" "$((RAM_MB / 1024)) GB (4 GB+ recommended)" warn; fi

mkdir_probe="$VELMO_HOME"; while [ ! -d "$mkdir_probe" ]; do mkdir_probe="$(dirname "$mkdir_probe")"; done
DISK_GB=$(df -Pk "$mkdir_probe" | awk 'NR==2 {print int($4/1024/1024)}')
if [ "$DISK_GB" -ge "$MIN_DISK_GB" ]; then step "Free disk" "$DISK_GB GB"
else step "Free disk" "$DISK_GB GB (${MIN_DISK_GB} GB+ recommended)" warn; fi

for tool in curl tar; do command -v "$tool" >/dev/null || fail "$tool is required but not installed."; done

# ------------------------------------------------------------------ docker
SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO="sudo"
if ! command -v docker >/dev/null; then
  step "Docker" "Not installed" err
  if [ "$INSTALL_DEPS" = 1 ] && confirm "Install Docker using the official script (get.docker.com) with sudo?"; then
    run sh -c "curl -fsSL https://get.docker.com | $SUDO sh"
  else
    fail "Docker is required." "Install it (https://docs.docker.com/engine/install/) or re-run with --install-deps."
  fi
fi
if docker info >/dev/null 2>&1; then
  step "Docker" "$(docker version --format '{{.Server.Version}}' 2>/dev/null)"
elif [ "$DRY_RUN" = 1 ]; then
  step "Docker" "Installed, daemon not reachable" warn
else
  fail "Docker is installed but the daemon isn't reachable by $(id -un)." \
       "Start it (sudo systemctl start docker) and add yourself to the docker group: sudo usermod -aG docker $(id -un), then log in again."
fi
if docker compose version >/dev/null 2>&1; then
  step "Docker Compose" "$(docker compose version --short)"
else
  fail "Docker Compose v2 is required." "Install the docker-compose-plugin package for your distribution."
fi

# ------------------------------------------------------------------ nvidia
if command -v nvidia-smi >/dev/null; then
  if GPU_INFO=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null); then
    GPU_COUNT=$(printf '%s\n' "$GPU_INFO" | grep -c .)
    step "NVIDIA GPU" "$GPU_COUNT detected"
    step "NVIDIA driver" "$(printf '%s\n' "$GPU_INFO" | head -1 | cut -d, -f2 | tr -d ' ')"
    if docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -q nvidia; then
      step "NVIDIA Container Toolkit" "OK"
    else
      step "NVIDIA Container Toolkit" "Missing" warn
      note "GPU training needs it: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/"
    fi
  else
    step "NVIDIA GPU" "Driver not working" warn
    note "nvidia-smi failed. Fix the driver before training on GPU."
  fi
else
  step "NVIDIA GPU" "None (CPU mode)" warn
fi

# ------------------------------------------------------------------ uv (for the CLI)
# Remember whether the user's own shell will find `velmo`, before adding the folder for this script.
case ":$PATH:" in *":$HOME/.local/bin:"*) ON_PATH=1 ;; *) ON_PATH=0 ;; esac
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
  step "uv (Python tool installer)" "Not installed" warn
  if confirm "Install uv into ~/.local/bin (no sudo) to manage the velmo CLI?" || [ "$DRY_RUN" = 1 ]; then
    run sh -c "curl -LsSf https://astral.sh/uv/install.sh | sh"
  else
    fail "uv is required to install the velmo CLI." "See https://docs.astral.sh/uv/getting-started/installation/"
  fi
else
  step "uv" "$(uv --version | cut -d' ' -f2)"
fi

# ------------------------------------------------------------------ directories
echo
if [ -f "$OLD_CONFIG_FILE" ] && [ ! -f "$CONFIG_FILE" ]; then
  note "Found a Kerniq install. Updating it to Velmo; your data, accounts and models are kept."
fi
for d in config data/datasets data/projects data/experiments models artifacts checkpoints cache logs backups; do
  [ -d "$VELMO_HOME/$d" ] || run mkdir -p "$VELMO_HOME/$d"
done
step "Data directory" "$VELMO_HOME"

# ------------------------------------------------------------------ application files
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
if [ -n "$VELMO_SOURCE_DIR" ]; then
  [ -f "$VELMO_SOURCE_DIR/docker-compose.yml" ] || fail "VELMO_SOURCE_DIR has no docker-compose.yml: $VELMO_SOURCE_DIR"
  run cp -a "$VELMO_SOURCE_DIR/." "$TMP/src/"
  step "Application files" "From $VELMO_SOURCE_DIR"
else
  URL="https://github.com/$VELMO_REPO/archive/$VELMO_VERSION.tar.gz"
  run mkdir -p "$TMP/src"
  if [ "$DRY_RUN" = 1 ]; then run curl -fsSL "$URL"
  else
    curl -fsSL "$URL" | tar -xz -C "$TMP/src" --strip-components=1 \
      || fail "Could not download Velmo $VELMO_VERSION from $URL"
  fi
  step "Application files" "Downloaded $VELMO_VERSION"
fi

if [ -d "$APP_DIR" ]; then
  BACKUP="$VELMO_HOME/backups/app-$(date -u +%Y%m%d-%H%M%S)"
  run mv "$APP_DIR" "$BACKUP"
  note "Previous version kept for rollback in $BACKUP"
fi
run mkdir -p "$APP_DIR"
[ "$DRY_RUN" = 1 ] || cp -a "$TMP/src/." "$APP_DIR/"
run rm -rf "$APP_DIR/.git" "$APP_DIR/apps/api/.venv" "$APP_DIR/apps/cli/.venv" "$APP_DIR/apps/frontend/node_modules" "$APP_DIR"/engines/*/.venv
step "Installed to" "$APP_DIR"

# ------------------------------------------------------------------ configuration
if [ -f "$CONFIG_FILE" ]; then
  step "Configuration" "Kept existing"
elif [ -f "$OLD_CONFIG_FILE" ]; then
  # The CLI copies it to velmo.env. New secrets here would lock you out of the database.
  step "Configuration" "Kept existing (from Kerniq)"
else
  rand() { head -c 48 /dev/urandom | base64 | tr -dc 'A-Za-z0-9' | head -c "$1"; }
  if [ "$DRY_RUN" = 1 ]; then note "[dry-run] write $CONFIG_FILE with generated secrets"
  else
    umask 077
    cat >"$CONFIG_FILE" <<CFG
# Velmo configuration. Managed by the velmo CLI.
VELMO_BIND=127.0.0.1
VELMO_DB_PASSWORD=$(rand 32)
VELMO_HOME=$VELMO_HOME
VELMO_PORT=8988
VELMO_SECRET_KEY=$(rand 64)
VELMO_VERSION=$VELMO_VERSION
CFG
    umask 022
  fi
  step "Configuration" "Generated"
fi

# ------------------------------------------------------------------ CLI
# The old tool owns a `kerniq` command, which the new one also provides, so it has to go first.
if command -v uv >/dev/null && uv tool list 2>/dev/null | grep '^kerniq ' >/dev/null; then
  run uv tool uninstall --quiet kerniq
fi
run uv tool install --quiet --force --python 3.12 "$APP_DIR/apps/cli"
step "velmo CLI" "Installed"

# ------------------------------------------------------------------ verify
if [ "$DRY_RUN" = 0 ]; then
  VELMO_HOME="$VELMO_HOME" velmo --version >/dev/null 2>&1 || fail "velmo CLI did not run after install." "See $LOG_FILE"
  step "Verification" "OK"
fi

if [ "$DRY_RUN" = 1 ]; then
  printf "\n  %sDry run complete.%s Re-run without --dry-run to install.\n\n" "$C_B" "$C_0"; exit 0
fi
printf "\n  %sVelmo is installed.%s Start it with:\n\n" "$C_B" "$C_0"
[ "$ON_PATH" = 1 ] || printf '    export PATH="$HOME/.local/bin:$PATH"\n'
if [ -f "$OLD_CONFIG_FILE" ]; then printf "    velmo launch studio\n\n"  # on the port it already uses
else printf "    velmo launch studio --port 8988\n\n"; fi
[ "$VELMO_HOME" != "$(default_home)" ] && note "Using a custom home: export VELMO_HOME=$VELMO_HOME in your shell profile."
if [ -f "$OLD_CONFIG_FILE" ]; then
  note "The Kerniq services keep running until you launch Velmo, which then replaces them."
  note "Let running training jobs finish first, or they start again after the switch."
fi
[ "$ON_PATH" = 1 ] || note "The export line lets this terminal find velmo. For new terminals, run: uv tool update-shell"
note "First launch builds the images and can take a few minutes."
echo
