# Hand-written neural networks in C++17 — no external dependencies.
#
#   make            build both binaries into bin/
#   make ffn        feedforward baseline only
#   make gru        GRU with backpropagation-through-time only
#   make run        build, then run both from the project root
#   make clean
#
# Run the binaries FROM THE PROJECT ROOT: they read data/EURUSD_M15.csv
# by relative path.

CXX      ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra
BIN      := bin

.PHONY: all ffn gru run clean
all: $(BIN)/ffn $(BIN)/gru

$(BIN):
	mkdir -p $(BIN)

$(BIN)/ffn: src/main.cpp | $(BIN)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BIN)/gru: src/gru.cpp | $(BIN)
	$(CXX) $(CXXFLAGS) $< -o $@

ffn: $(BIN)/ffn
gru: $(BIN)/gru

run: all
	./$(BIN)/ffn
	./$(BIN)/gru

clean:
	rm -rf $(BIN)
