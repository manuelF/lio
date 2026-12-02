# Makefile for "Foundations of Molecular Modeling" (18 Marp Slide Decks)
#
# Usage:
#   make               Build any out-of-date PDFs in pdf/
#   make batch         Regenerate all 18 PDFs in one parallel Marp CLI pass
#   make rebuild       Clean and regenerate all PDFs from scratch
#   make pdf/09_*.pdf  Build a single deck
#   make html          Export interactive HTML decks into html/
#   make check         Audit page counts and check for raw LaTeX/HTML leaks
#   make clean         Remove generated PDFs and HTML exports

MARP       ?= npx -y @marp-team/marp-cli
MARP_FLAGS ?= --pdf --html --allow-local-files
PDF_DIR    ?= pdf
HTML_DIR   ?= html

# Auto-detect Chrome/Chromium unless CHROME_PATH is already provided
ifndef CHROME_PATH
  DETECTED_CHROME := $(firstword $(wildcard /usr/bin/google-chrome /usr/bin/google-chrome-stable /usr/bin/chromium /usr/bin/chromium-browser))
  ifneq ($(DETECTED_CHROME),)
    export CHROME_PATH := $(DETECTED_CHROME)
  endif
endif

SOURCES := $(sort $(wildcard [0-9][0-9]_*.md))
PDFS    := $(patsubst %.md,$(PDF_DIR)/%.pdf,$(SOURCES))
HTMLS   := $(patsubst %.md,$(HTML_DIR)/%.html,$(SOURCES))

.PHONY: all batch rebuild html check clean help

all: $(PDFS)

$(PDF_DIR):
	@mkdir -p $(PDF_DIR)

$(PDF_DIR)/%.pdf: %.md | $(PDF_DIR)
	$(MARP) $< -o $@ $(MARP_FLAGS)

batch: | $(PDF_DIR)
	$(MARP) $(SOURCES) $(MARP_FLAGS)
	mv -f $(SOURCES:.md=.pdf) $(PDF_DIR)/

rebuild: clean batch

$(HTML_DIR):
	@mkdir -p $(HTML_DIR)

html: $(HTMLS)

$(HTML_DIR)/%.html: %.md | $(HTML_DIR)
	$(MARP) $< -o $@ --html --allow-local-files

check: $(PDFS)
	@python3 -c 'import glob, os, re, subprocess; pdfs = sorted(glob.glob("$(PDF_DIR)/[0-9][0-9]_*.pdf")); rows = [(os.path.basename(p), int(re.search(r"Pages:\s+(\d+)", subprocess.check_output(["pdfinfo", p], text=True)).group(1)), len(re.findall(r"\\(?:frac|mathbf|nabla|AA|text)\b|</?(?:svg|div)\b", subprocess.check_output(["pdftotext", p, "-"], text=True)))) for p in pdfs]; print("\n".join(f"{n:52s} | {pg:2d} pages | leaks={lk}" for n, pg, lk in rows)); tot = sum(pg for _, pg, _ in rows); leaks = sum(lk for _, _, lk in rows); print(f"\nTotal: {len(rows)} PDFs, {tot} pages, {leaks} leaks"); raise SystemExit(1 if leaks else 0)'

clean:
	rm -f $(PDF_DIR)/[0-9][0-9]_*.pdf
	rm -rf $(HTML_DIR)

help:
	@echo "Foundations of Molecular Modeling — Marp PDF Build Targets:"
	@echo "  make          Build any out-of-date PDFs into $(PDF_DIR)/"
	@echo "  make batch    Regenerate all $(words $(SOURCES)) PDFs in one parallel Marp pass"
	@echo "  make rebuild  Clean and regenerate all PDFs"
	@echo "  make html     Export interactive HTML slides into $(HTML_DIR)/"
	@echo "  make check    Verify PDF page counts and zero LaTeX/HTML leaks"
	@echo "  make clean    Remove generated PDFs and HTML exports"
