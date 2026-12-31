#!/bin/sh
# Installs Plotessa for the current user, without root. "./install.sh --remove" undoes it.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
data=${XDG_DATA_HOME:-$HOME/.local/share}
app=$data/plotessa
bin=$HOME/.local/bin
if [ "${1:-}" = "--remove" ]; then
    rm -rf "$app"
    rm -f "$bin/plotessa" "$data/applications/plotessa.desktop" \
        "$data/mime/packages/plotessa.xml" "$data/icons/hicolor/256x256/apps/plotessa.png"
else
    [ "$here" != "$app" ] || { echo "Run this from the extracted archive."; exit 1; }
    rm -rf "$app"
    mkdir -p "$app" "$bin" "$data/applications" "$data/mime/packages" "$data/icons/hicolor/256x256/apps"
    cp -R "$here/." "$app/"
    ln -sf "$app/Plotessa" "$bin/plotessa"
    cp "$here/plotessa.xml" "$data/mime/packages/"
    cp "$here/_internal/plotessa/resources/icon.png" "$data/icons/hicolor/256x256/apps/plotessa.png"
    sed "s|^Exec=.*|Exec=\"$app/Plotessa\" %f|" "$here/plotessa.desktop" > "$data/applications/plotessa.desktop"
fi
update-desktop-database "$data/applications" 2>/dev/null || true
update-mime-database "$data/mime" 2>/dev/null || true
echo "Done."
