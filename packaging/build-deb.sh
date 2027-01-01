#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT HUP INT TERM
mkdir -p "$stage/DEBIAN" dist
make install DESTDIR="$stage" PREFIX=/usr
install -m 644 packaging/linux/control "$stage/DEBIAN/control"
date_epoch=${SOURCE_DATE_EPOCH:-1767225600}
find "$stage" -exec touch -h -d "@$date_epoch" '{}' +
SOURCE_DATE_EPOCH="$date_epoch" dpkg-deb --root-owner-group --build "$stage" dist/nightscape_0.1.0_all.deb
