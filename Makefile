CC       = gcc
CFLAGS   = -O2 -Wall -Wextra -Wshadow -std=c11
DBGFLAGS = -g -O0 -Wall -Wextra -Wshadow -std=c11 -fsanitize=address,undefined
LDLIBS   = -lm
PYTHON   = python3
BIN      = build

LIBSRC = csrc/spartan.c csrc/spartan_stream.c csrc/spartan_query.c csrc/stream.c csrc/config.c
SRC    = $(LIBSRC) csrc/main.c
HDR    = csrc/spartan.h csrc/spartan_stream.h csrc/spartan_query.h csrc/stream.h csrc/config.h
# one of the four streams make_tsb.py writes, standing for all of them
TSB    = tests/tsb/data/tsb_clean.frames

# the libraries onlinespartan loads: default design and STAGING_A
lib: $(BIN)/libspartan.so $(BIN)/libspartan_A.so

$(BIN):
	@mkdir -p $(BIN)

$(BIN)/libspartan.so: $(LIBSRC) $(HDR) | $(BIN)
	$(CC) $(CFLAGS) -fPIC -shared $(LIBSRC) -o $@ $(LDLIBS)

$(BIN)/libspartan_A.so: $(LIBSRC) $(HDR) | $(BIN)
	$(CC) $(CFLAGS) -fPIC -shared -DSTAGING_A $(LIBSRC) -o $@ $(LDLIBS)

# the command-line builds golden.py runs: release and sanitizer, both designs
$(BIN)/spartan_toy: $(SRC) $(HDR) | $(BIN)
	$(CC) $(CFLAGS) $(SRC) -o $@ $(LDLIBS)

$(BIN)/spartan_A: $(SRC) $(HDR) | $(BIN)
	$(CC) $(CFLAGS) -DSTAGING_A $(SRC) -o $@ $(LDLIBS)

$(BIN)/spartan_toy_dbg: $(SRC) $(HDR) | $(BIN)
	$(CC) $(DBGFLAGS) $(SRC) -o $@ $(LDLIBS)

$(BIN)/spartan_A_dbg: $(SRC) $(HDR) | $(BIN)
	$(CC) $(DBGFLAGS) -DSTAGING_A $(SRC) -o $@ $(LDLIBS)

$(TSB): tests/make_tsb.py
	$(PYTHON) tests/make_tsb.py

# every file a run writes must match tests/golden byte for byte, after any change to the C
golden-check: $(TSB) $(BIN)/spartan_toy_dbg $(BIN)/spartan_A_dbg $(BIN)/spartan_toy $(BIN)/spartan_A
	$(PYTHON) tests/golden.py check
	$(PYTHON) tests/golden.py check --release

clean:
	rm -rf $(BIN) tests/golden/_run

.PHONY: lib golden-check clean
