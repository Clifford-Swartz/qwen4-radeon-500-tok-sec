@echo off
setlocal
cd /d "%~dp0"

if defined VCVARS64 (
  call "%VCVARS64%"
) else if exist "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" (
  call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
) else if exist "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" (
  call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
)

if not defined ROCM (
  echo Please set ROCM=C:\path\to\_rocm_sdk_devel ^(or C:\Program Files\AMD\ROCm\6.x^) before running.
  exit /b 1
)
set "ROCM_F=%ROCM:\=/%"
set "PATH=%ROCM%\bin;%ROCM%\lib\llvm\bin;%PATH%"

"%ROCM%\lib\llvm\bin\clang++.exe" -x hip --offload-arch=gfx1100 ^
  --rocm-path="%ROCM_F%" --rocm-device-lib-path="%ROCM_F%/lib/llvm/amdgcn/bitcode" ^
  -O3 -std=c++17 -fno-math-errno -fno-trapping-math -ffp-contract=off -fgpu-approx-transcendentals ^
  -D__HIP_PLATFORM_AMD__ -D_CRT_SECURE_NO_WARNINGS ^
  -Icsrc/hip_compat -Icsrc -I"%ROCM_F%/include" -L"%ROCM_F%/lib" ^
  csrc/engine_iq.cu -o qwen4_fast_iq_hip.exe -lamdhip64 -lhipblas

echo BUILD_EXIT=%errorlevel%
