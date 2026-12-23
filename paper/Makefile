# Build the IEEE conference paper.
#
#   make           -> main.pdf (runs latex/bibtex/latex/latex as needed)
#   make pages     -> print the page count
#   make bundle    -> submission.zip, self-contained for Overleaf / PDF eXpress
#   make clean     -> remove build artefacts (keeps main.pdf)
#   make distclean -> also remove main.pdf, figures/ and submission.zip
#
# Figures are read straight out of ../results/paper/ so they can never go
# stale. `make bundle` copies the ones the paper actually uses into figures/,
# which \graphicspath searches first, so the zip stands alone.

TEX      := main.tex
PDF      := main.pdf
FIGDIR   := ../results/paper
BUNDLE   := submission.zip

# The figures cited by \includegraphics, main text and appendix together.
FIGS := fig1_method fig7_invariance fig11_alignment fig15_pse_control \
        fig17_learning_curves fig10_baselines fig8_signal_location \
        fig9_size_dependence fig12_confusion fig13_operating_point \
        fig14_role_importance fig16_pse_quantum fig18_role_angles

.PHONY: all pages bundle clean distclean check

all: $(PDF)

$(PDF): $(TEX) refs.bib
	latexmk -pdf -interaction=nonstopmode -halt-on-error $(TEX)

pages: $(PDF)
	@grep 'Output written on' main.log | sed -e 's/.*(\([0-9]*\) pages.*/pages: \1/'
	@echo '(set \appendixfalse in main.tex to drop the supplementary figures)'

# Fail loudly if the paper cites a figure that has not been generated.
check:
	@missing=0; for f in $(FIGS); do \
	  if [ ! -f "$(FIGDIR)/$$f.pdf" ]; then echo "MISSING: $$f.pdf"; missing=1; fi; \
	done; \
	if [ $$missing -eq 1 ]; then \
	  echo "Run the commands in Section 'Reproducibility' to regenerate."; exit 1; \
	fi; \
	echo "all $(words $(FIGS)) figures present"

bundle: check $(PDF)
	rm -rf figures $(BUNDLE)
	mkdir -p figures
	for f in $(FIGS); do cp $(FIGDIR)/$$f.pdf figures/; done
	zip -r $(BUNDLE) $(TEX) refs.bib figures Makefile >/dev/null
	@echo "wrote $(BUNDLE) -- upload this to Overleaf"

clean:
	latexmk -c $(TEX) 2>/dev/null || true
	rm -f *.aux *.bbl *.blg *.log *.out *.fls *.fdb_latexmk *.synctex.gz

distclean: clean
	rm -rf $(PDF) figures $(BUNDLE)
