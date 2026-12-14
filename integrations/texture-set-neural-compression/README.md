# Texture Set Neural Compression Sample — Pinecone Integration Profile

**Maintainer:** Lewis James Seals Jr. / ljrseals-dev  
**Upstream:** https://github.com/GameTechDev/TextureSetNeuralCompressionSample  
**Pinned upstream commit:** `ecfdd22d815b8483775066746dbf549666167097`  
**Integration status:** Profile staged; upstream source is not vendored, built, or installed by this change.

## Purpose and boundary

This profile lets Pinecone Neural retain the source identity, requirements, provenance, and approved setup plan for the Intel Texture Set Neural Compression sample.

Pinecone Neural is a Python agent/memory harness, not a Windows graphics runtime or package manager. Its current tool registry exposes session memory and bounded arithmetic; it does not expose a shell, arbitrary process execution, filesystem installation, or GPU control. This profile therefore does **not** add an execution tool or grant model output authority to install software. The host operator remains responsible for reviewing and running any approved Windows build steps.

Do not copy the DirectX sample into Pinecone's Python application package. Keep it as a separate, isolated source checkout/worktree and let Pinecone hold only its integration record and planning context.

## Upstream state and provenance

- Upstream repository is archived and read-only. Its README explicitly says Intel will not maintain it or accept patches.
- The pinned revision is the upstream `main` tip observed during preparation: `ecfdd22d815b8483775066746dbf549666167097` (archive notice commit, 2026-11-23).
- The source-code license is MIT. The root LICENSE explicitly says assets have their own licenses; preserve and review each asset-folder LICENSE independently.
- No upstream release artifacts were listed.
- Preserve Intel copyright and license notices in copied or modified source. Do not rebrand Intel-authored source as Pinecone-authored work.

## Compatibility gate

This sample is a Windows-only Direct3D 12 application. The upstream CMake platform module stops configuration on non-Windows systems.

Documented requirements:
- Windows with Developer Mode enabled.
- A GPU and driver supporting DirectX 12 Cooperative Vectors; upstream names Intel Graphics Lunar Lake or newer and Intel Arc B-Series or newer as examples.
- Visual Studio 2022 or newer with C++20 support.
- CMake 3.8 or newer (the root CMake file itself declares 3.5; resolve this documentation mismatch before treating the minimum as settled).
- DirectX 12 Agility SDK 717 (preview or later).
- DirectX Compiler 8.2502.8 or later (the checked-in batch file requests NuGet package `Microsoft.Direct3D.DXC` version `1.8.2505.28`).

This is not a supported install target for the Pinecone Linux/Python container. Do not attempt to build it in the Pinecone Docker image.

## Dependency and execution safety

Do **not** run upstream `dependencies.bat` unattended. Static inspection shows that it downloads NuGet packages with PowerShell, copies DLLs/headers/libraries into the source tree, and deletes its temporary `nuget_packages` directory. The script does not establish package hashes or signatures before copying the files. Obtain dependencies through an approved channel, verify publisher/signature and SHA-256 against independently obtained trusted values, and record the results before any execution.

The sample loads `mlp_*.bin` model-weight blobs and BC1 texture assets. Treat binary assets as untrusted input until their formats, sizes, and parsing bounds have been reviewed. Do not run the resulting executable with elevated privileges.

## Operator installation plan (not executed)

1. Create a separate fork or mirror under the owner's control. The upstream is archived; do not attempt to push changes to it.
2. Preserve the upstream commit and all license files. Record the fork's source commit and SHA-256 inventory.
3. Review CMake files, dependency scripts, source loaders, shaders, binary model blobs, and every asset license. Record findings before running build scripts.
4. On a compatible Windows workstation only, install the documented compiler/toolchain and verify the GPU/driver Cooperative Vector support.
5. Acquire the required Agility SDK and DXC versions from trusted Microsoft distribution channels; verify signatures/hashes before use. Prefer a manually controlled dependency staging process over the upstream batch script.
6. Configure and build in a disposable, non-admin workspace. The upstream documented build sequence is:

   ```powershell
   cmake -S . -B build -DDX12_SDK_VERSION=717
   cmake --build build --config Release
   ```

7. Run only after static review and build verification, on the compatible GPU. The sample executable is `dino_danger.exe`; its documented data-directory argument is `--data-dir ../../..`. The `--texture-mode 2` option selects Neural textures.
8. Record exact OS, GPU, driver, compiler, CMake, SDK/DXC versions, hashes, build output, test output, and runtime results. Mark anything not performed as **NOT RUN**.

## Pinecone Neural integration contract

- Pinecone may retrieve and summarize this profile as planning context.
- No model-generated shell commands, PowerShell, CMake, or executable paths may be invoked by the agent.
- Any future host-side installer must be a separately reviewed, explicit operator action with least privilege, isolated working directory, integrity verification, backups/rollback, bounded output/time, and a deny-by-default allowlist.
- This profile alone does not constitute a completed installation, a security certification, or a successful build.

## Current Intel SDK follow-up

Intel now also publishes a separate, non-archived TSNC SDK at https://github.com/intel/tsnc. Its current README documents a Windows development setup with Visual Studio 2022, CMake 4.0+, and GPU drivers supporting Shader Model 6.10, plus recursive submodules and a CTest unit-test suite. This is a distinct SDK repository, not a silent replacement for the requested GameTechDev sample. Before choosing a long-term engine integration, compare its API, license/dependency inventory, shader/runtime requirements, and migration path against this pinned sample. No code from `intel/tsnc` is vendored by this profile.

## Validation record

- Repository and source metadata inspected: yes.
- Static review of README, root CMake, platform CMake, dependency batch file, license, TSNC loader header/source, and inference shader: partial reconnaissance only.
- Dependency downloads: **NOT RUN**.
- Build: **NOT RUN**.
- GPU runtime test: **NOT RUN**.
- Installation to a Windows host: **NOT RUN**.
