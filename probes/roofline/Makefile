METAL = xcrun metal
METALLIB = xcrun metallib
CXX = clang++

METAL_FLAGS = -O3 -std=metal3.2
CXX_FLAGS = -O3 -std=c++17 -fobjc-arc -Wall -Wextra
LDFLAGS = -framework Metal -framework Foundation

all: roofline roofline.metallib

roofline.air: roofline.metal
	$(METAL) $(METAL_FLAGS) -c $< -o $@

roofline.metallib: roofline.air
	$(METALLIB) $< -o $@

roofline: main.mm
	$(CXX) $(CXX_FLAGS) $< -o $@ $(LDFLAGS)

run: all
	./roofline

clean:
	rm -f roofline roofline.air roofline.metallib

.PHONY: all run clean
