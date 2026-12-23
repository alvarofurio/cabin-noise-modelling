#!/bin/sh
# Compiles the given TikZ figures (or all of them) to PDF. main.tex uses figures/pdf/NAME.pdf if it exists.
cd "$(dirname "$0")"
mkdir -p figures/pdf
[ $# -eq 0 ] && set -- $(ls figures/*.tex | sed 's#figures/##; s#\.tex##' | grep -v names)
for f in "$@"; do
  s=$(date +%s)
  pdflatex -interaction=nonstopmode -halt-on-error -jobname="$f" -output-directory=figures/pdf "\def\figfile{$f}\input{standalone_figure}" > "figures/pdf/$f.out" 2>&1 \
    && echo "$f: ok ($(( $(date +%s) - s )) s)" || { echo "$f: ERROR"; grep -A6 '^!' "figures/pdf/$f.out" | head -12; }
  rm -f "figures/pdf/$f.aux" "figures/pdf/$f.log"
done
