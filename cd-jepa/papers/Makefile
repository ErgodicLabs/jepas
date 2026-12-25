PAPERS = \
	v1-homomorphic-baseline \
	v2-extended-infonce \
	v3-scaled-homomorphic \
	v4-page-context \
	v5-rectified-flow \
	v6-vljepa-llm-readout \
	v7-orthogonal-direct-sum \
	v8-joint-ortho-llm

BUILD_DIR = build

.PHONY: all clean $(PAPERS)

all: $(PAPERS)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(PAPERS): %: $(BUILD_DIR)
	latexmk -pdf -interaction=nonstopmode -outdir=$(BUILD_DIR) $@.tex

clean:
	rm -rf $(BUILD_DIR)
