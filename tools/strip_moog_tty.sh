#!/usr/bin/env bash
# Strip (comment out) hard-coded ANSI/TTY cursor-control output in MOOG sources.
# Usage:
#   bash tools/strip_moog_tty.sh /path/to/moog17scat/src
# Then rebuild MOOG with:  make clean && make FFLAGS="-O2 -cpp -DNO_TTY"
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 /path/to/moog_source_dir" >&2
  exit 2
fi
SRC="$1"
if [[ ! -d "$SRC" ]]; then
  echo "Not a directory: $SRC" >&2
  exit 2
fi

# Fixed-form Fortran comments with 'c' in column 1.
comment() {
  local file="$1"
  local pattern="$2"
  local tmp="$(mktemp)"
  # Prepend 'c' in col 1 for lines matching PATTERN and not already commented.
  awk -v pat="$pattern" '
    $0 ~ pat && $0 !~ /^[cC]/ { print "c" $0; next } { print $0 }
  ' "$file" > "$tmp"
  mv "$tmp" "$file"
}

mapfile -t files < <(grep -RIlE "char\(27\)|\[\[[0-9;]*[A-Za-z]|clearsc|clearline|cursor|moveto" "$SRC" || true)

if [[ ${#files[@]} -eq 0 ]]; then
  echo "No candidate files with TTY/ANSI output found under $SRC"
  exit 0
fi

echo "Patching ${#files[@]} MOOG source files to disable TTY/ANSI output..."
for f in "${files[@]}"; do
  # Disable common cursor-control calls and raw ESC writes
  comment "$f" "char\\(27\\)"
  comment "$f" "\\[\\[[0-9;]*[A-Za-z]"
  comment "$f" "[Cc][Ll][Ee][Aa][Rr][Ss]?[Cc]?"
  comment "$f" "[Mm][Oo][Vv][Ee][Tt][Oo]"
  comment "$f" "[Cc][Uu][Rr][Ss][Oo][Rr]"
  comment "$f" "[Cc][Ll][Ee][Aa][Rr][Ll][Ii][Nn][Ee]"
done

cat <<EOF
Done.
Now rebuild MOOG with preprocessing and NO_TTY enabled, for example:

  cd "$SRC"
  make clean
  make FFLAGS="-O2 -cpp -DNO_TTY"

Then in SPECIES, keep launching MOOG with:
  script -q /dev/null --command=MOOGSILENT
EOF
