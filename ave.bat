@echo off
REM A.V.E. (Aggression Velocity Engine) Build Commands

if "%1"=="" goto usage
if "%1"=="check" goto check
if "%1"=="build" goto build
if "%1"=="run" goto run
if "%1"=="demo" goto demo
if "%1"=="release" goto release
if "%1"=="clean" goto clean
goto usage

:check
    cargo check
    goto end

:build
    cargo build
    goto end

:run
    cargo run
    goto end

:demo
    set TESTNET=true
    cargo run
    goto end

:release
    cargo build --release
    goto end

:clean
    cargo clean
    goto end

:usage
    echo A.V.E. Build Commands
    echo.
    echo Usage: ave [command]
    echo.
    echo Commands:
    echo   check   - Fast type check
    echo   build   - Debug build
    echo   run     - Build and run
    echo   demo    - Build and run in testnet mode
    echo   release - Release build
    echo   clean   - Clean build artifacts
    goto end

:end
