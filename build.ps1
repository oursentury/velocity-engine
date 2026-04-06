# A.V.E. Build Script
# Usage: .\build.ps1 [check|build|run|demo|clean]

param([string]$Command = "build")

switch ($Command) {
    "check"   { cargo check }
    "build"   { cargo build }
    "run"     { cargo run }
    "demo"    { $env:TESTNET="true"; cargo run }
    "release" { cargo build --release }
    "clean"   { cargo clean }
    "fmt"     { cargo fmt }
    default   { Write-Host "Usage: .\build.ps1 [check|build|run|demo|release|clean|fmt]" }
}
