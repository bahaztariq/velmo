#!/usr/bin/env bash
# Kerniq installer.
#
#   curl -fsSL https://kerniq.ai/install.sh | bash
#   curl -fsSL https://kerniq.ai/install.sh | bash -s -- --dry-run
#
# Installs the `kerniq` CLI and the Kerniq Studio application files into
# ~/.kerniq. Never overwrites existing configuration, and never installs
# system packages or uses sudo without asking first.
set -euo pipefail

KERNIQ_VERSION="${KERNIQ_VERSION:-main}"
KERNIQ_HOME="${KERNIQ_HOME:-$HOME/.kerniq}"
KERNIQ_REPO="${KERNIQ_REPO:-bahaztariq/kerniq}"
# Set KERNIQ_SOURCE_DIR to install from a local checkout instead of downloading.
KERNIQ_SOURCE_DIR="${KERNIQ_SOURCE_DIR:-}"
DRY_RUN=0
ASSUME_YES=0
INSTALL_DEPS=0
MIN_RAM_MB=4096
MIN_DISK_GB=20

usage() {
  cat <<USAGE
Kerniq installer

Options:
  --dry-run        Show what would happen without changing anything
  --yes, -y        Answer yes to prompts
  --install-deps   Offer to install missing dependencies (Docker) with sudo
  --version REF    Version (git tag or branch) to install [default: $KERNIQ_VERSION]
  --home DIR       Installation directory [default: $KERNIQ_HOME]
  -h, --help       Show this help
USAGE
}

while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1 ;;
    --yes|-y) ASSUME_YES=1 ;;
    --install-deps) INSTALL_DEPS=1 ;;
    --version) KERNIQ_VERSION="$2"; shift ;;
    --home) KERNIQ_HOME="$2"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
  esac
  shift
done

APP_DIR="$KERNIQ_HOME/app"
CONFIG_FILE="$KERNIQ_HOME/config/kerniq.env"
LOG_FILE="$KERNIQ_HOME/logs/install.log"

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

printf "\n%s▌%s▞%s▚%s %sKerniq installer%s %s(%s)%s\n\n" "$C_PINK" "$C_SKY" "$C_YEL" "$C_0" "$C_B" "$C_0" "$C_DIM" "$KERNIQ_VERSION" "$C_0"
[ "$DRY_RUN" = 1 ] && note "Dry run: nothing will be changed." && echo

# ------------------------------------------------------------------ system checks
[ "$(uname -s)" = Linux ] || fail "Kerniq supports Linux only (found $(uname -s))."
DISTRO="unknown"
if [ -r /etc/os-release ]; then . /etc/os-release; DISTRO="${PRETTY_NAME:-$ID}"; fi
step "Linux distribution" "$DISTRO"

ARCH="$(uname -m)"
case "$ARCH" in
  x86_64|amd64) step "CPU architecture" "x86_64" ;;
  aarch64|arm64) step "CPU architecture" "arm64" ;;
  *) fail "Unsupported CPU architecture: $ARCH" "Kerniq supports x86_64 and arm64." ;;
esac

RAM_MB=$(awk '/MemTotal/ {print int($2/1024)}' /proc/meminfo 2>/dev/null || echo 0)
if [ "$RAM_MB" -ge "$MIN_RAM_MB" ]; then step "Memory" "$((RAM_MB / 1024)) GB"
else step "Memory" "$((RAM_MB / 1024)) GB (4 GB+ recommended)" warn; fi

mkdir_probe="$KERNIQ_HOME"; while [ ! -d "$mkdir_probe" ]; do mkdir_probe="$(dirname "$mkdir_probe")"; done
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
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
  step "uv (Python tool installer)" "Not installed" warn
  if confirm "Install uv into ~/.local/bin (no sudo) to manage the kerniq CLI?" || [ "$DRY_RUN" = 1 ]; then
    run sh -c "curl -LsSf https://astral.sh/uv/install.sh | sh"
  else
    fail "uv is required to install the kerniq CLI." "See https://docs.astral.sh/uv/getting-started/installation/"
  fi
else
  step "uv" "$(uv --version | cut -d' ' -f2)"
fi

# ------------------------------------------------------------------ directories
echo
for d in config data/datasets data/projects data/experiments models artifacts checkpoints cache logs backups; do
  [ -d "$KERNIQ_HOME/$d" ] || run mkdir -p "$KERNIQ_HOME/$d"
done
step "Data directory" "$KERNIQ_HOME"

# ------------------------------------------------------------------ application files
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
if [ -n "$KERNIQ_SOURCE_DIR" ]; then
  [ -f "$KERNIQ_SOURCE_DIR/docker-compose.yml" ] || fail "KERNIQ_SOURCE_DIR has no docker-compose.yml: $KERNIQ_SOURCE_DIR"
  run cp -a "$KERNIQ_SOURCE_DIR/." "$TMP/src/"
  step "Application files" "From $KERNIQ_SOURCE_DIR"
else
  URL="https://codeload.github.com/$KERNIQ_REPO/tar.gz/$KERNIQ_VERSION"
  run mkdir -p "$TMP/src"
  if [ "$DRY_RUN" = 1 ]; then run curl -fsSL "$URL"
  else
    curl -fsSL "$URL" | tar -xz -C "$TMP/src" --strip-components=1 \
      || fail "Could not download Kerniq $KERNIQ_VERSION from $URL"
  fi
  step "Application files" "Downloaded $KERNIQ_VERSION"
fi

if [ -d "$APP_DIR" ]; then
  BACKUP="$KERNIQ_HOME/backups/app-$(date -u +%Y%m%d-%H%M%S)"
  run mv "$APP_DIR" "$BACKUP"
  note "Previous version kept for rollback in $BACKUP"
fi
run mkdir -p "$APP_DIR"
[ "$DRY_RUN" = 1 ] || cp -a "$TMP/src/." "$APP_DIR/"
run rm -rf "$APP_DIR/.git" "$APP_DIR/apps/api/.venv" "$APP_DIR/apps/cli/.venv" "$APP_DIR/apps/frontend/node_modules"
step "Installed to" "$APP_DIR"

# ------------------------------------------------------------------ configuration
if [ -f "$CONFIG_FILE" ]; then
  step "Configuration" "Kept existing"
else
  rand() { head -c 48 /dev/urandom | base64 | tr -dc 'A-Za-z0-9' | head -c "$1"; }
  if [ "$DRY_RUN" = 1 ]; then note "[dry-run] write $CONFIG_FILE with generated secrets"
  else
    umask 077
    cat >"$CONFIG_FILE" <<CFG
# Kerniq configuration. Managed by the kerniq CLI.
KERNIQ_BIND=127.0.0.1
KERNIQ_DB_PASSWORD=$(rand 32)
KERNIQ_HOME=$KERNIQ_HOME
KERNIQ_PORT=8988
KERNIQ_SECRET_KEY=$(rand 64)
KERNIQ_VERSION=$KERNIQ_VERSION
CFG
    umask 022
  fi
  step "Configuration" "Generated"
fi

# ------------------------------------------------------------------ CLI
run uv tool install --quiet --force --python 3.12 "$APP_DIR/apps/cli"
step "kerniq CLI" "Installed"

# ------------------------------------------------------------------ verify
if [ "$DRY_RUN" = 0 ]; then
  KERNIQ_HOME="$KERNIQ_HOME" kerniq --version >/dev/null 2>&1 || fail "kerniq CLI did not run after install." "See $LOG_FILE"
  step "Verification" "OK"
  case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) note "Add ~/.local/bin to your PATH to use kerniq." ;; esac
fi

if [ "$DRY_RUN" = 1 ]; then
  printf "\n  %sDry run complete.%s Re-run without --dry-run to install.\n\n" "$C_B" "$C_0"; exit 0
fi
printf "\n  %sKerniq is installed.%s Start it with:\n\n" "$C_B" "$C_0"
printf "    kerniq launch studio --port 8988\n\n"
[ "$KERNIQ_HOME" != "$HOME/.kerniq" ] && note "Using a custom home: export KERNIQ_HOME=$KERNIQ_HOME in your shell profile."
note "First launch builds the images and can take a few minutes."
echo
