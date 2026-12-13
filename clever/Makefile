# clang's build is 4-6% faster than gcc's on x86, on linux its -flto needs lld
CXX = clang++
CC = clang
FLAGS = -std=c++20 -Wall -Wextra -pthread -Ibuild
CFLAGS = -std=c99 -Wall -O3 -DNDEBUG
LDFLAGS ?=
# Keep the Android target separate from CC/CXX. This guarantees that BOTH the
# C and C++ compile/link commands receive the same Android triple and API level.
ANDROID_TARGET_FLAGS ?=
ifeq ($(shell uname -s),Linux)
FLAGS += -fuse-ld=lld
endif
# windows gives the uci thread 1 mb of stack, a search that has to run there needs most of that
STACK =
ifneq (,$(findstring windows,$(shell $(CXX) -dumpmachine)))
STACK = -Wl,--stack,8388608
endif
SRC = $(wildcard src/*.cpp)
LIB = $(filter-out src/main.cpp, $(SRC))
NET = default.bin
# native = this machine, release builds pick a level that runs elsewhere, e.g. make ARCH=x86-64-v3
ARCH = native
all: build/net.h
	$(CC) $(ANDROID_TARGET_FLAGS) $(CFLAGS) -march=$(ARCH) -c -o build/tbprobe.o src/fathom/tbprobe.c
	$(CXX) $(ANDROID_TARGET_FLAGS) $(FLAGS) -O3 -DNDEBUG -flto -march=$(ARCH) $(SRC) build/tbprobe.o $(STACK) $(LDFLAGS) -o build/clever-girl2

debug: build/net.h
	$(CC) $(ANDROID_TARGET_FLAGS) $(CFLAGS) -c -o build/tbprobe.o src/fathom/tbprobe.c
	$(CXX) $(ANDROID_TARGET_FLAGS) $(FLAGS) -g -fsanitize=address,undefined $(SRC) build/tbprobe.o $(LDFLAGS) -o build/clever-girl2-debug

perft: build/net.h
	$(CC) $(ANDROID_TARGET_FLAGS) $(CFLAGS) -march=$(ARCH) -c -o build/tbprobe.o src/fathom/tbprobe.c
	$(CXX) $(ANDROID_TARGET_FLAGS) $(FLAGS) -O3 -DNDEBUG -flto -march=$(ARCH) tests/perft.cpp $(LIB) build/tbprobe.o $(LDFLAGS) -o build/perft
	./build/perft
# the net gets built into the binary as a byte array, read only so it can be shared, 60 bytes of
# padding first so the weights after the 4 byte marker are 64 byte aligned
build/net.h: $(NET)
	mkdir -p build
	(head -c 60 /dev/zero; cat $(NET)) > build/net.bin
	xxd -i -n default_net build/net.bin | sed 's/^unsigned char/alignas(64) const unsigned char/; s/^unsigned int/const unsigned int/' > build/net.h

clean:
	rm -rf build
