#!/bin/sh
# Installs FitTheSigma for the current user, without root. "./install.sh --remove" undoes it.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
data=${XDG_DATA_HOME:-$HOME/.local/share}
app=$data/fitthesigma
bin=$HOME/.local/bin
if [ "${1:-}" = "--remove" ]; then
    rm -rf "$app"
    rm -f "$bin/fitthesigma" "$data/applications/fitthesigma.desktop" \
        "$data/mime/packages/fitthesigma.xml" "$data/icons/hicolor/256x256/apps/fitthesigma.png"
else
    [ "$here" != "$app" ] || { echo "Run this from the extracted archive."; exit 1; }
    rm -rf "$app"
    mkdir -p "$app" "$bin" "$data/applications" "$data/mime/packages" "$data/icons/hicolor/256x256/apps"
    cp -R "$here/." "$app/"
    ln -sf "$app/FitTheSigma" "$bin/fitthesigma"
    cp "$here/fitthesigma.xml" "$data/mime/packages/"
    cp "$here/_internal/fitthesigma/resources/icon.png" "$data/icons/hicolor/256x256/apps/fitthesigma.png"
    sed "s|^Exec=.*|Exec=\"$app/FitTheSigma\" %f|" "$here/fitthesigma.desktop" > "$data/applications/fitthesigma.desktop"
fi
update-desktop-database "$data/applications" 2>/dev/null || true
update-mime-database "$data/mime" 2>/dev/null || true
echo "Done."
