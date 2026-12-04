MAIN := LFRic_formulation

.PHONY: all clean distclean

all: $(MAIN).pdf

$(MAIN).pdf: $(MAIN).tex
	latexmk -pdf -interaction=nonstopmode -halt-on-error $<

clean:
	latexmk -c $(MAIN).tex

distclean:
	latexmk -C $(MAIN).tex
