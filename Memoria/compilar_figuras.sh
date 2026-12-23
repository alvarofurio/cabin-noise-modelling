#!/bin/sh
# Compiles the given TikZ figures (or all of them) to PDF. main.tex uses figuras/pdf/NAME.pdf if it exists.
cd "$(dirname "$0")"
mkdir -p figuras/pdf
[ $# -eq 0 ] && set -- $(ls figuras/*.tex | sed 's#figuras/##; s#\.tex##' | grep -v nombres)
for f in "$@"; do
  s=$(date +%s)
  pdflatex -interaction=nonstopmode -halt-on-error -jobname="$f" -output-directory=figuras/pdf "\def\nombrefigura{$f}\input{figura_suelta}" > "figuras/pdf/$f.out" 2>&1 \
    && echo "$f: ok ($(( $(date +%s) - s )) s)" || { echo "$f: ERROR"; grep -A6 '^!' "figuras/pdf/$f.out" | head -12; }
  rm -f "figuras/pdf/$f.aux" "figuras/pdf/$f.log"
done
