.PHONY: all clean

all: main.pdf supplement.pdf

main.pdf: references.bib tab_main.tex

%.pdf: %.tex $(wildcard figures/*.pdf)
	latexmk -pdf -interaction=nonstopmode -halt-on-error $<

clean:
	latexmk -c main.tex supplement.tex
