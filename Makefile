# Makefile for cuBLAS GemmBatched Test

# Compiler and flags
NVCC = nvcc
CFLAGS = -O3
LIBS = -lcublas

# Target executable
TARGET = cublas_gemm_batched_test

# Source files
SRC = cublas_gemm_batched_test.cu

# Build directory
BUILD_DIR = build

# Default target
all: $(TARGET)

# Compile the program
$(TARGET): $(SRC)
	@echo "Compiling $(TARGET)..."
	$(NVCC) $(CFLAGS) -o $(TARGET) $(SRC) $(LIBS)
	@echo "Build successful!"

# Debug build
debug: CFLAGS = -g -G
debug: clean $(TARGET)
	@echo "Debug build complete."

# Optimized build with architecture specification
# Adjust -arch=sm_XX according to your GPU
# Common options: sm_70 (V100), sm_75 (T4), sm_80 (A100), sm_86 (RTX 30xx), sm_89 (RTX 40xx)
arch: CFLAGS = -O3 -arch=sm_86
arch: clean $(TARGET)
	@echo "Architecture-specific build complete."

# Run the test
run: $(TARGET)
	@echo "Running $(TARGET)..."
	@./$(TARGET)

# Clean build artifacts
clean:
	@echo "Cleaning..."
	@rm -f $(TARGET) *.o
	@rm -rf $(BUILD_DIR)
	@echo "Clean complete."

# Create build directory
$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

# Install (optional - copy to a bin directory)
install: $(TARGET)
	@echo "Installing $(TARGET) to /usr/local/bin..."
	@sudo cp $(TARGET) /usr/local/bin/
	@echo "Installation complete."

# Uninstall
uninstall:
	@echo "Uninstalling $(TARGET)..."
	@sudo rm -f /usr/local/bin/$(TARGET)
	@echo "Uninstall complete."

# Help
help:
	@echo "Available targets:"
	@echo "  make          - Build the program (optimized)"
	@echo "  make debug    - Build with debug symbols"
	@echo "  make arch     - Build with GPU architecture optimization"
	@echo "  make run      - Build and run the test"
	@echo "  make clean    - Remove build artifacts"
	@echo "  make install  - Install to /usr/local/bin (requires sudo)"
	@echo "  make uninstall- Uninstall from /usr/local/bin"
	@echo "  make help     - Show this help message"

.PHONY: all debug arch run clean install uninstall help
