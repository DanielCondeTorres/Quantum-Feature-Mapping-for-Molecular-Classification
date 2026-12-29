# Build the IEEE conference paper and its supplementary figures.
#
#   make           -> main.pdf (10 pages) and supplement.pdf
#   make pages     -> print both page counts
#   make bundle    -> submission.zip, self-contained for Overleaf / PDF eXpress
#   make check     -> fail if a cited figure has not been generated
#   make clean     -> remove build artefacts (keeps the PDFs)
#   make distclean -> also remove the PDFs, figures/ and submission.zip
#
# Figures are read straight out of ../results/paper/ so they can never go
# stale. `make bundle` copies the ones the paper actually uses into figures/,
# which \graphicspath searches first, so the zip stands alone.
#
# ORDER MATTERS. supplement.tex pulls table and section numbers out of
# main.aux through the xr package, so main must be built first. A missing
# main.aux does not fail the build -- it silently prints every reference as
# ?? -- so `make` enforces the order and `make check-refs` catches it anyway.

TEX      := main.tex
PDF      := main.pdf
SUPTEX   := supplement.tex
SUPPDF   := supplement.pdf
SHARED   := supplementary-figures.tex
FIGDIR   := ../results/paper
BUNDLE   := submission.zip

LATEXMK  := latexmk -pdf -interaction=nonstopmode -halt-on-error

# Figures cited by \includegraphics: the five in the paper, then the eight in
# the supplement.
MAINFIGS := fig1_method fig7_invariance fig11_alignment fig15_pse_control \
            fig17_learning_curves
SUPFIGS  := fig10_baselines fig8_signal_location fig9_size_dependence \
            fig12_confusion fig13_operating_point fig14_role_importance \
            fig16_pse_quantum fig18_role_angles
FIGS     := $(MAINFIGS) $(SUPFIGS)

.PHONY: all pages bundle clean distclean check check-refs

all: $(PDF) $(SUPPDF)

$(PDF): $(TEX) refs.bib $(SHARED)
	$(LATEXMK) $(TEX)

# Depends on $(PDF), not just main.tex: xr needs main.aux to exist and be current.
$(SUPPDF): $(SUPTEX) $(SHARED) $(PDF)
	$(LATEXMK) $(SUPTEX)

pages: all
	@grep 'Output written on' main.log | sed -e 's/.*(\([0-9]*\) pages.*/paper:      \1 pages/'
	@grep 'Output written on' supplement.log | sed -e 's/.*(\([0-9]*\) pages.*/supplement: \1 pages/'

# A cross-reference that did not resolve prints as ??; latexmk still exits 0,
# so this is the only thing standing between us and a submitted ?? .
check-refs: all
	@if grep -q 'LaTeX Warning: Reference .* undefined' main.log supplement.log; then \
	  echo "UNRESOLVED CROSS-REFERENCE -- do not submit:"; \
	  grep 'Reference .* undefined' main.log supplement.log; exit 1; \
	fi; \
	echo "all cross-references resolved"

check:
	@missing=0; for f in $(FIGS); do \
	  if [ ! -f "$(FIGDIR)/$$f.pdf" ]; then echo "MISSING: $$f.pdf"; missing=1; fi; \
	done; \
	if [ $$missing -eq 1 ]; then \
	  echo "Run the commands in the Reproducibility section to regenerate."; exit 1; \
	fi; \
	echo "all $(words $(FIGS)) figures present"

bundle: check all check-refs
	rm -rf figures $(BUNDLE)
	mkdir -p figures
	for f in $(FIGS); do cp $(FIGDIR)/$$f.pdf figures/; done
	zip -r $(BUNDLE) $(TEX) $(SUPTEX) $(SHARED) refs.bib figures Makefile >/dev/null
	@echo "wrote $(BUNDLE) -- upload this to Overleaf"
	@echo "build main.tex there before supplement.tex, or its references print as ??"

clean:
	$(LATEXMK) -c $(TEX) 2>/dev/null || true
	$(LATEXMK) -c $(SUPTEX) 2>/dev/null || true
	rm -f *.aux *.bbl *.blg *.log *.out *.fls *.fdb_latexmk *.synctex.gz *.bak

distclean: clean
	rm -rf $(PDF) $(SUPPDF) figures $(BUNDLE)
