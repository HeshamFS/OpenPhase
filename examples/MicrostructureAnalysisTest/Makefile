# Standard makefile for OpenPhase executable

.PHONY : all clean cleanall

DEPTH = ../..

SRC := $(wildcard *.cpp)
PROGS := $(basename $(SRC))

include $(DEPTH)/Makefile.defs

INCLUDES += ${EXTERNAL_INCLUDES}
LDFLAGS = -L$(DEPTH)/lib ${EXTERNAL_LIBS}
LIBSRC = $(DEPTH)/lib/$(LIBNAME)

MAKE := make SETTINGS="$(SETTINGS)"

all: $(PROGS)

%: %.cpp $(SRC) $(LIBSRC) Makefile
	$(CXX) $(CXXFLAGS) $(INCLUDES) $< -o $@ $(LDFLAGS) $(LIBSOP) $(STDLIBS) $(RUNPATH)

clean:
	rm -rf *.bak *.o .g* .d* $(PROGS)

cleanall:
	rm -f *.bak *.o .g* .d* *.log $(PROGS)
	rm -rf VTK/ RawData/ TextData/ TestOut/
