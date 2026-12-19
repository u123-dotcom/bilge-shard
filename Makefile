CXX := clang++
CXXFLAGS := -O3 -std=c++17 -fPIC -Wall -Wextra -Wno-unused-function -mcpu=apple-m2
LDFLAGS := -shared -lpthread

TARGET := libbilgeshard.dylib
SRCS := csrc/engine.cpp
HDRS := csrc/bilgeshard.h csrc/quant.h csrc/qwen3_ops.h csrc/streamer.h

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SRCS) $(HDRS)
	$(CXX) $(CXXFLAGS) $(SRCS) $(LDFLAGS) -o $(TARGET)

clean:
	rm -f $(TARGET)
