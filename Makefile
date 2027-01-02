.DEFAULT_GOAL := help
SHELL := /bin/bash

# Configurable variables (override via `make <target> VAR=value`)
BUILD_DIR  ?= build-host
JOBS       ?= $(shell nproc 2>/dev/null || echo 4)
UV         ?= uv
GRADLE     ?= ./gradlew
ADB        ?= adb
DEVICE     ?=
APP_ID     := app.kiddos.pocketscan
ACTIVITY   := $(APP_ID)/.MainActivity
DEBUG_APK  := app/build/outputs/apk/debug/app-debug.apk

# Optional filters
# Examples:
#   make test-cpp FILTER=TableScene
#   make bench DATASETS="piano table2" MODELS="da2_518"
#   make deploy DEVICE=<adb-serial>
FILTER     ?=
DATASETS   ?=
MODELS     ?=

ADB_FLAGS  := $(if $(DEVICE),-s $(DEVICE),)
BENCH_ARGS := $(if $(DATASETS),--datasets $(DATASETS),) $(if $(MODELS),--models $(MODELS),)
CTEST_ARGS := --test-dir $(BUILD_DIR) --output-on-failure $(if $(FILTER),-R "$(FILTER)",)

.PHONY: help setup sync models depth-cache \
        build-host test-cpp test-android test-device test \
        bench bench-force \
        apk apk-release install deploy launch devices logcat \
        clean-host clean-android

help: ## Show this help message
	@echo "PocketScan Makefile — common targets:"
	@echo ""
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z0-9_-]+:.*## / {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)
	@echo ""
	@echo "Examples:"
	@echo "  make test                                # Run C++ (ctest) + Android JVM unit tests"
	@echo "  make test-cpp FILTER=TableScene          # Run filtered CTest suite"
	@echo "  make bench                               # Run full multi-dataset benchmark"
	@echo "  make bench DATASETS=\"piano\" MODELS=\"da2_518\""
	@echo "  make bench-force                         # Re-dump keyframes & re-run TFLite + benchmark"
	@echo "  make apk                                 # Compile debug APK"
	@echo "  make deploy                              # Compile, install, and launch on connected phone"
	@echo "  make deploy DEVICE=<serial>              # Deploy to a specific adb device"

# --- Setup ---

setup: sync models depth-cache ## Sync Python env, download/export models, and prepare test depth cache

sync: ## Install/sync Python dependencies with uv
	$(UV) sync

models: ## Download/export missing .tflite depth models
	./scripts/setup_native_deps.sh

depth-cache: ## Precompute LiteRT disparities for table_scene integration tests
	$(UV) run python scripts/benchmark/prepare_table_scene_test_depth.py

# --- Host C++ Build & Tests ---

build-host: ## Configure (if needed) and build host C++ tests & pipeline runner
	@if [ ! -f "$(BUILD_DIR)/CMakeCache.txt" ]; then \
		cmake -S app/src/main/cpp -B "$(BUILD_DIR)"; \
	fi
	cmake --build "$(BUILD_DIR)" -j "$(JOBS)"

test-cpp: build-host ## Build and run host C++ GoogleTest suite (use FILTER=<regex> to subset)
	ctest $(CTEST_ARGS)

test-android: ## Run Android JVM unit tests
	$(GRADLE) testDebugUnitTest

test-device: ## Run Android instrumented tests on a connected device/emulator
	$(GRADLE) connectedDebugAndroidTest

test: test-cpp test-android ## Run both host C++ tests and Android JVM unit tests

# --- Benchmarks ---

bench: build-host ## Run multi-dataset benchmark (optional: DATASETS="..." MODELS="...")
	$(UV) run python scripts/benchmark/run_all_datasets.py $(BENCH_ARGS)

bench-force: build-host ## Force-dump keyframes & re-run TFLite inference + benchmark
	$(UV) run python scripts/benchmark/run_all_datasets.py --force-dump $(BENCH_ARGS)

# --- Android APK & Phone Deployment ---

apk: ## Build debug APK
	$(GRADLE) assembleDebug
	@echo "Built APK: $(DEBUG_APK)"

apk-release: ## Build release APK
	$(GRADLE) assembleRelease

install: apk ## Build debug APK and install on connected phone (optional: DEVICE=<serial>)
	$(ADB) $(ADB_FLAGS) install -r "$(DEBUG_APK)"

deploy: install launch ## Build debug APK, install on phone, and launch the app

launch: ## Launch PocketScan on connected phone without rebuilding
	$(ADB) $(ADB_FLAGS) shell am start -n "$(ACTIVITY)"

devices: ## List connected adb devices
	$(ADB) devices -l

logcat: ## Stream PocketScan logcat output from connected phone
	$(ADB) $(ADB_FLAGS) logcat -v time PocketScan:V ReconstructionService:V ArScanFragment:V AndroidRuntime:E '*:S'

# --- Clean ---

clean-host: ## Remove host CMake build directory
	rm -rf "$(BUILD_DIR)"

clean-android: ## Run Gradle clean
	$(GRADLE) clean
