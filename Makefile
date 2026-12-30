# make models  download the public models and write models/*.rvm and the reference values
# make test    all tests (native, then browser code)
# make page    the page web/dist/reverse-vector.html
CXX      ?= clang++
# Contraction is off: fused operations would give other numbers than the browser.
CXXFLAGS ?= -std=c++20 -O3 -Wall -Wextra -Werror -ffp-contract=off
CORE     := cpp/encoder.cpp cpp/search.cpp cpp/hand.cpp
HEADERS  := $(wildcard cpp/*.hpp) cpp/hands.inc tests/check.hpp tests/files.hpp
TESTS    := $(patsubst tests/%.cpp,build/%,$(wildcard tests/test_*.cpp))
OBJECTS  := $(CORE:cpp/%.cpp=build/%.o)

build/%.o: cpp/%.cpp $(HEADERS)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/test_%: tests/test_%.cpp $(OBJECTS)
	$(CXX) $(CXXFLAGS) $< $(OBJECTS) -o $@

build/solve build/speed build/trace: build/%: cpp/%.cpp $(OBJECTS)
	$(CXX) $(CXXFLAGS) $< $(OBJECTS) -o $@

# Each test is its own target, so "make -j4 test" runs them side by side.
run-%: build/%
	$<
test: $(TESTS:build/%=run-%) test-web test-solve

test-solve: build/solve
	python3 tests/test_solve.py

build/web/core.js: cpp/wasm_api.cpp $(CORE) $(HEADERS) Makefile
	@mkdir -p build/web
	em++ -std=c++20 -O3 -msimd128 -Wall -Wextra -Werror -ffp-contract=off cpp/wasm_api.cpp $(CORE) -o $@ \
	  -sMODULARIZE=1 -sEXPORT_NAME=ReverseCore -sSINGLE_FILE=1 -sSINGLE_FILE_BINARY_ENCODE=0 -sALLOW_MEMORY_GROWTH=1 -sSTACK_SIZE=1MB \
	  -sENVIRONMENT=web,worker,node -sEXPORTED_FUNCTIONS=_malloc,_free -sEXPORTED_RUNTIME_METHODS=ccall,HEAPF32,HEAPU8
test-web: build/web/core.js build/trace
	node tests/test_wasm.mjs

# Uses the page in Chromium (Python with Playwright). Pictures go to build/pictures.
test-page: web/dist/reverse-vector.html
	@mkdir -p build/pictures
	python3 tests/page.py build/pictures

web/dist/reverse-vector.html: web/index.html tools/build_page.mjs build/web/core.js models/tiny.rvm
	@mkdir -p web/dist
	node tools/build_page.mjs web/index.html build/web/core.js models/tiny.rvm $@
page: web/dist/reverse-vector.html

models/tiny.rvm:
	python3 tools/export_model.py tiny
models: models/tiny.rvm
	python3 tools/export_model.py l3
	python3 tools/export_model.py l6

.PHONY: test test-web test-solve test-page page models
.SECONDARY:
