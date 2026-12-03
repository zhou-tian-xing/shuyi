@echo off
rem AddressSanitizer build of the engine, for the CPU v5 heap corruption.
rem Same toolchain as run_vcvars.bat: MSVC's ASan is the only sanitizer available
rem here (this MinGW has no libasan), and it reports the exact line.
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cmake -S . -B build-asan -G "Visual Studio 17 2022" -A x64 ^
  -DCMAKE_BUILD_TYPE=RelWithDebInfo ^
  -DCMAKE_CXX_FLAGS="/fsanitize=address /Zi" ^
  -DCMAKE_EXE_LINKER_FLAGS="/fsanitize=address"
if errorlevel 1 exit /b 1
cmake --build build-asan --target shuyi_engine --config RelWithDebInfo
