#  This file is part of the OpenPhase (R) software library.
#
#  Copyright (c) 2009-2026 Ruhr-Universitaet Bochum,
#                Universitaetsstrasse 150, D-44801 Bochum, Germany
#            AND 2018-2026 OpenPhase Solutions GmbH,
#                Universitaetsstrasse 136, D-44799 Bochum, Germany.
#
#  This program is free software: you can redistribute it and/or modify
#  it under the terms of the GNU General Public License as published by
#  the Free Software Foundation, either version 3 of the License, or
#  (at your option) any later version.

DEPTH = ../../..
include $(DEPTH)/Makefile.defs

OBJDIR := $(DEPTH)$(OBJDIR)
SRC := $(wildcard *.cpp)
SRC := $(notdir $(SRC))
SRC := $(filter-out $(EXCLUDE), $(SRC))

OBJS = $(SRC:%.cpp=$(OBJDIR)/%.o)
DEPS = $(patsubst %.o,%.d,$(OBJS))

.PHONY: all clean

all: $(OBJS)

$(OBJDIR)/%.o: %.cpp Makefile
	$(CXX) -MMD $(CXXFLAGS) $(INCLUDES) -c $< -o $@

clean:
	rm -f $(OBJS) $(DEPS)

-include $(DEPS)
