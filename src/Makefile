# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
# Configurable settings (override on command line, e.g. make MODE=debug)
MODE        ?= release
CXX         ?= clang++
# Match CMakeLists.txt, which is the canonical build.
CXXSTD      ?= c++17

# Architectures: set to "arm64", "x86_64", or "arm64 x86_64" for universal
ARCHS       ?= $(shell uname -m)

# Common warning & language flags
WARNFLAGS   = -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow

# Optimization / debug
ifeq ($(MODE),release)
	OPTFLAGS  = -O3 -DNDEBUG
else ifeq ($(MODE),relassert)
	OPTFLAGS  = -O3
else
	OPTFLAGS  = -O0 -g -fno-omit-frame-pointer
endif

# Architecture flags
ifeq ($(shell uname -s),Darwin)
ARCHFLAGS   = $(addprefix -arch ,$(ARCHS))
endif

# Base compile flags
CXXFLAGS    = $(OPTFLAGS) $(WARNFLAGS) -std=$(CXXSTD) $(ARCHFLAGS) -pthread

# Enable automatic dependency generation
DEPFLAGS    = -MMD -MP

# Linker flags (extend if needed, e.g. -L/path -lfoo)
LDFLAGS     = $(ARCHFLAGS) -pthread

TARGET1     = cubicalripser
TARGET2     = tcubicalripser

SRCS        = image_io.cpp dense_cubical_grids.cpp coboundary_enumerator.cpp \
              coboundary_enumerator_periodic.cpp joint_pairs.cpp compute_pairs.cpp \
              compute_pairs_modp.cpp persistence.cpp ph_2d.cpp critical_pairs.cpp

OBJDIR      = build
OBJS        = $(SRCS:%=$(OBJDIR)/%.o)
# Both programs are built from cubicalripser.cpp; tcubicalripser with
# CRIPSER_TCONSTRUCTION defined, so that it computes the T-construction.
OBJS1       = $(OBJDIR)/cubicalripser.cpp.o $(OBJS)
OBJS2       = $(OBJDIR)/tcubicalripser.cpp.o $(OBJS)
DEPS        = $(OBJS1:.o=.d) $(OBJDIR)/tcubicalripser.cpp.d

.DEFAULT_GOAL := all

.PHONY: all c-api clean dirs
all: $(TARGET1) $(TARGET2)

# Use the same shared-library export rules and header as the CMake build.
c-api:
	cmake -S .. -B $(OBJDIR)/native -DCMAKE_BUILD_TYPE=Release -DBUILD_PYTHON=OFF -DBUILD_C_API=ON -DBUILD_TESTING=OFF
	cmake --build $(OBJDIR)/native --config Release --target cripser_c

dirs:
	@mkdir -p $(OBJDIR)

$(TARGET1): $(OBJS1)
	$(CXX) $(LDFLAGS) -o $@ $^

$(TARGET2): $(OBJS2)
	$(CXX) $(LDFLAGS) -o $@ $^

# Pattern rule for object files
$(OBJDIR)/%.cpp.o: %.cpp | dirs
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(DEPFLAGS) -c $< -o $@

$(OBJDIR)/tcubicalripser.cpp.o: cubicalripser.cpp | dirs
	$(CXX) $(CXXFLAGS) $(DEPFLAGS) -DCRIPSER_TCONSTRUCTION -c $< -o $@

# Shorter suffix-style alternative (maps %.cpp to build/%.cpp.o)
%.o: ;

# $(wildcard ...): without it, make treats a not-yet-generated .d as a target to
# remake and falls through to the built-in "link an executable from %.o" rule,
# printing spurious "no such file or directory: build/<x>.cpp.d.o" errors on a
# clean build.
-include $(wildcard $(DEPS))

clean:
	rm -rf $(OBJDIR) $(TARGET1) $(TARGET2)
