#!/bin/sh
# Build aicam-archive and load its launchd job.
#
# Rebuilding changes the program's code signature, and macOS then stops
# honouring its Full Disk Access. Only rerun this when the source has changed,
# and afterwards remove and re-add the program in System Settings.
set -eu
cd "$(dirname "$0")"
BIN="$HOME/aicam-bin/aicam-archive"
LABEL=com.brianegge.aicam-archive
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"

mkdir -p "$HOME/aicam-bin"
swiftc -O -o "$BIN.new" aicam-archive.swift
mv "$BIN.new" "$BIN"
cp "../$LABEL.plist" "$PLIST"
launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" "$PLIST"
echo "Grant Full Disk Access to $BIN, then run:"
echo "  launchctl kickstart -k gui/$(id -u)/$LABEL"
