.PHONY: build check run test clean fmt lint

# A.V.E. - Aggression Velocity Engine

CARGO := cargo
BUILD_DIR := target/debug
RELEASE_DIR := target/release

# Default target - fast check first
default: check build

# Fast type/check only (no binary)
check:
	$(CARGO) check

# Full debug build
build:
	$(CARGO) build

# Run with check first
run: check
	$(CARGO) run

# Release build (optimized)
release:
	$(CARGO) build --release

# Run release build
run-release: release
	$(CARGO) run --release

# Run in demo mode
demo: check
	TESTNET=true $(CARGO) run

# Clean build artifacts
clean:
	$(CARGO) clean

# Format code
fmt:
	$(CARGO) fmt

# Run tests
test:
	$(CARGO) test

# Watch for changes (requires cargo-watch)
watch:
	cargo watch -x check -x run

# Show build info
info:
	@echo "A.V.E. (Aggression Velocity Engine)"
	@echo "Build: $(BUILD_DIR)"
	@echo "Release: $(RELEASE_DIR)"
