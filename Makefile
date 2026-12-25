CC          := gcc
WIN_CC      := $(shell command -v x86_64-w64-mingw32-gcc-posix 2>/dev/null || echo x86_64-w64-mingw32-gcc)
ANDROID_CC  ?= aarch64-linux-android24-clang
SRC         := pristine.c
NET         := net.bin
EXE         := pristine
ANDROID_EXE := pristine-android-arm64-neon

CFLAGS_COMMON := -std=c17 -Wall -Wextra -Wshadow -Wformat=2 -pthread -DNET_FILE='"$(NET)"'
LDFLAGS       := -pthread -lm
WIN_LDFLAGS   := -static -Wl,-Bstatic -lpthread -Wl,-Bdynamic -lm

.PHONY: all release portable avx2 popcnt linux win-avx2 win-popcnt win android dist debug bench clean

all: release

release: $(SRC) $(NET)
	$(CC) $(CFLAGS_COMMON) -O3 -march=native -flto=auto -s $(SRC) -o $(EXE) $(LDFLAGS)

portable: $(SRC) $(NET)
	$(CC) $(CFLAGS_COMMON) -O3 -s $(SRC) -o $(EXE) $(LDFLAGS)

avx2: $(SRC) $(NET)
	$(CC) $(CFLAGS_COMMON) -O3 -march=x86-64-v3 -flto=auto -s $(SRC) -o $(EXE)-avx2 $(LDFLAGS)

popcnt: $(SRC) $(NET)
	$(CC) $(CFLAGS_COMMON) -O3 -march=x86-64-v2 -flto=auto -s $(SRC) -o $(EXE)-popcnt $(LDFLAGS)

linux: release avx2 popcnt

win-avx2: $(SRC) $(NET)
	$(WIN_CC) $(CFLAGS_COMMON) -O3 -march=x86-64-v3 -flto=auto -s $(SRC) -o $(EXE)-avx2.exe $(WIN_LDFLAGS)

win-popcnt: $(SRC) $(NET)
	$(WIN_CC) $(CFLAGS_COMMON) -O3 -march=x86-64-v2 -flto=auto -s $(SRC) -o $(EXE)-popcnt.exe $(WIN_LDFLAGS)

win: win-avx2 win-popcnt

# Android API 24+, AArch64 baseline ARMv8-A Advanced SIMD (NEON).
android: $(SRC) $(NET)
	$(ANDROID_CC) $(CFLAGS_COMMON) -O3 -march=armv8-a+simd -fPIE -fvisibility=hidden $(SRC) -o $(ANDROID_EXE) -pie -Wl,-z,relro,-z,now,-z,max-page-size=16384 $(LDFLAGS)

dist: linux win

debug: $(SRC) $(NET)
	$(CC) $(CFLAGS_COMMON) -O1 -g -fsanitize=address,undefined $(SRC) -o $(EXE) $(LDFLAGS)

bench: release
	./$(EXE) bench

clean:
	rm -f $(EXE) $(EXE).exe $(EXE)-avx2 $(EXE)-avx2.exe $(EXE)-popcnt $(EXE)-popcnt.exe $(ANDROID_EXE)
