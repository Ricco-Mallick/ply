#!/usr/bin/env bash
# Build unmodified OpenMVS with the vcpkg revision used for its upstream release.
set -euo pipefail
variant=${1:?cpu or cuda-sm75}
source_dir=$(realpath "${2:?OpenMVS checkout}")
ports=$(realpath "${3:?vcpkg checkout}")
build=$(realpath -m "${4:?build directory}")
output=$(realpath -m "${5:?artifact directory}")
case "$variant" in
  cpu) cuda=OFF ;;
  cuda-sm75) cuda=ON ;;
  *) echo "Unknown build: $variant" >&2; exit 2 ;;
esac
name="openmvs-linux-x86_64-$variant"
bundle="$build/package"
mkdir -p "$bundle/bin" "$bundle/licenses" "$output"
opts=(-DCMAKE_BUILD_TYPE=Release -DOpenMVS_BUILD_VIEWER=OFF -DOpenMVS_USE_PYTHON=OFF
      -DOpenMVS_ENABLE_IPO=OFF -DOpenMVS_ENABLE_TESTS=OFF "-DOpenMVS_USE_CUDA=$cuda"
      "-DCMAKE_TOOLCHAIN_FILE=$ports/scripts/buildsystems/vcpkg.cmake" -DVCPKG_TARGET_TRIPLET=x64-linux-release)
if [[ $cuda == ON ]]; then
  opts+=("-DCUDAToolkit_ROOT=${CUDA_PATH:?CUDA toolkit}" -DCMAKE_CUDA_ARCHITECTURES=75)
fi
cmake -S "$source_dir" -B "$build" -G Ninja "${opts[@]}"
tools=(InterfaceCOLMAP DensifyPointCloud ReconstructMesh RefineMesh TextureMesh)
cmake --build "$build" --parallel 2 --target "${tools[@]}"
for tool in "${tools[@]}"; do
  path=$(find "$build/bin" -type f -name "$tool" -print -quit)
  install -m755 "$path" "$bundle/bin/$tool"
done
if [[ $cuda == ON ]]; then
  cuobjdump --list-elf "$bundle/bin/DensifyPointCloud" > "$build/cuda-objects.txt"
  grep -q sm_75 "$build/cuda-objects.txt"
  # The build host has no NVIDIA driver. Use the toolkit stub only for the CLI check.
  mkdir -p "$build/driver-stub"
  ln -sf "$CUDA_PATH/lib64/stubs/libcuda.so" "$build/driver-stub/libcuda.so.1"
  export LD_LIBRARY_PATH="$build/driver-stub:$CUDA_PATH/lib64:${LD_LIBRARY_PATH:-}"
fi
for tool in "${tools[@]}"; do
  deps=$(ldd "$bundle/bin/$tool")
  if [[ $deps == *"not found"* ]]; then echo "$deps" >&2; exit 1; fi
  # OpenMVS v2.4.0 exits nonzero even on --help. Check identifying output instead.
  (cd "$build" && "$bundle/bin/$tool" --help) > "$build/$tool-help.txt" 2>&1 || true
  grep -q 'OpenMVS x64 v2.4.0' "$build/$tool-help.txt"
  grep -q 'Available options' "$build/$tool-help.txt"
done
# The CUDA build uses the NVIDIA driver and CUDA 12 runtime libraries on the target worker.
cp "$source_dir/LICENSE" "$source_dir/COPYRIGHT.md" "$bundle/licenses/"
while IFS= read -r -d '' notice; do
  package=$(basename "$(dirname "$notice")")
  install -m644 "$notice" "$bundle/licenses/$package.txt"
done < <(find "$build/vcpkg_installed/x64-linux-release/share" -mindepth 2 -maxdepth 2 -name copyright -print0)
git -C "$source_dir" archive --format=tar.gz --prefix=openmvs/ HEAD > "$bundle/openmvs-source.tar.gz"
printf '%s\n' "OpenMVS $(git -C "$source_dir" rev-parse HEAD)" "vcpkg $(git -C "$ports" rev-parse HEAD)" "$variant" > "$bundle/BUILD.txt"
tar -C "$bundle" -czf "$output/$name.tar.gz" .
(cd "$output" && sha256sum "$name.tar.gz" > "$name.tar.gz.sha256")
