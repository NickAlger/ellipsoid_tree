# Performance tools for ellipsoid_tree. See README.md.
#
#   make bench          all 12 benchmark binaries build/b_<Family>_<Leaf>
#   make suite          15 suite binaries build/s_<Family>_<Leaf> (see run_suite.sh)
#   make suite INC=<other include dir> BUILD=<dir>   the same against another version
#   make tools          profiling tools (kernel costs, search counts, ...)
#   make protos         prototypes behind the review's measured gains
#   make instrumented   tools that need patched headers (instrument.py)
#   make kcert          benchmark + sheet test built with the K(s0) node test
#
# Each translation unit takes about a minute and up to ~1.5 GB; use make -j2
# on small machines.

CXX      ?= g++
EIGEN    ?= /usr/include/eigen3
INC      ?= ../../include
BUILD    := build
CXXFLAGS ?= -O3 -DNDEBUG -std=c++17 -g -fno-omit-frame-pointer -pthread
FLAGS     = $(CXXFLAGS) -I. -I$(INC) -I$(EIGEN)

FAMILIES := AABB Ball Ellipsoid
LEAVES   := Point Ball Ellipsoid Simplex
SLEAVES  := Point AABB Ball Ellipsoid Simplex
SUITE    := $(foreach f,$(FAMILIES),$(foreach l,$(SLEAVES),$(BUILD)/s_$(f)_$(l)))
BENCH    := $(foreach f,$(FAMILIES),$(foreach l,$(LEAVES),$(BUILD)/b_$(f)_$(l)))
TOOLS    := $(addprefix $(BUILD)/,kernels gjkiters counts fitcost nodetest qorder aniso)
TOOLS    += $(BUILD)/memtest
PROTOS   := $(addprefix $(BUILD)/,proto_fixed proto_pl proto_knn proto_topology proto_hierfit proto_flat_vs_fixed proto_kcert)
INSTR    := $(addprefix $(BUILD)/,phases counts2 aniso_counts)

.PHONY: all bench suite tools protos instrumented kcert clean
all: bench tools protos instrumented
bench: $(BENCH)
suite: $(SUITE)
tools: $(TOOLS)
protos: $(PROTOS)
instrumented: $(INSTR)
kcert: $(BUILD)/bk_Ellipsoid_Ellipsoid $(BUILD)/aniso_kcert

$(BUILD):
	mkdir -p $@

# b_<Family>_<Leaf>: one tree type per binary keeps compile memory bounded.
$(BUILD)/b_%: bench.cpp workloads.hpp | $(BUILD)
	$(CXX) $(FLAGS) -DFAMILY=$(word 1,$(subst _, ,$*)) -DLEAF=$(word 2,$(subst _, ,$*)) $< -o $@

# s_<Family>_<Leaf>: the full suite (suite.cpp) for one tree type.
$(BUILD)/s_%: suite.cpp workloads.hpp | $(BUILD)
	$(CXX) $(FLAGS) -DFAMILY=$(word 1,$(subst _, ,$*)) -DLEAF=$(word 2,$(subst _, ,$*)) $< -o $@

$(BUILD)/%: %.cpp workloads.hpp | $(BUILD)
	$(CXX) $(FLAGS) $< -o $@

# Instrumented headers (timers, counters) and the K(s0) variant.
$(BUILD)/inc: instrument.py | $(BUILD)
	python3 instrument.py $@
$(BUILD)/inc_kcert: instrument.py | $(BUILD)
	python3 instrument.py $@ --kcert

$(INSTR): $(BUILD)/%: %.cpp workloads.hpp $(BUILD)/inc
	$(CXX) $(CXXFLAGS) -I. -I$(BUILD)/inc -I$(EIGEN) $< -o $@

$(BUILD)/bk_Ellipsoid_Ellipsoid: bench.cpp workloads.hpp $(BUILD)/inc_kcert
	$(CXX) $(CXXFLAGS) -I. -I$(BUILD)/inc_kcert -I$(EIGEN) -DFAMILY=Ellipsoid -DLEAF=Ellipsoid $< -o $@
$(BUILD)/aniso_kcert: aniso.cpp workloads.hpp $(BUILD)/inc_kcert
	$(CXX) $(CXXFLAGS) -I. -I$(BUILD)/inc_kcert -I$(EIGEN) $< -o $@

clean:
	rm -rf $(BUILD)
