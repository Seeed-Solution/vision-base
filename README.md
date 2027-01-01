# vision-base

Shared runtime for camera analytics on edge devices: it pulls video streams, runs
a detection model on the local accelerator, tracks objects, applies configurable
rules and publishes events over MQTT. Applications add a configuration file or a
small Python hook; they do not write their own capture or inference code.

| Part | Where |
|---|---|
| `vb-runtime`, the native process: sources, decoders, tracker, analyzers | `core-cpp/vb` |
| `vision_base`, the Python orchestration: config, supervision, MQTT, health | `core-py/vision_base` |
| Schemas and test fixtures | `contracts` |
| Base images | `docker/base-{cpu,rk,jetson}.Dockerfile` |

Backends: CPU (ONNX Runtime, for development), Rockchip RK3576/RK3588 (RKNN),
NVIDIA Jetson (TensorRT) and Hailo. There is no Hailo base image yet.

Start with [docs/quickstart.md](docs/quickstart.md); for hooks, plugins, models
and backends see [docs/extending.md](docs/extending.md).

## Use it from an application

Pin a release tag or commit. The Python package has no dependencies:

```bash
pip install "vision-base @ git+https://github.com/Seeed-Solution/vision-base@<tag>#subdirectory=core-py"
```

Images start `FROM` a published base image **by digest**. The package and
`vb-runtime` must agree on major.minor; this is checked at startup. What may
change between releases is listed under "The stable surface" in
[docs/extending.md](docs/extending.md).

Applications depend on this repository, never the other way round;
`tools/check_boundary.py` enforces it.

## Build and test

Needs CMake, Ninja, OpenSSL, GStreamer and libjpeg-turbo headers, ONNX Runtime
1.20.1 in `/opt/onnxruntime` and [uv](https://docs.astral.sh/uv/). The
`native-python` job in [ci.yml](.github/workflows/ci.yml) is the complete recipe.

```bash
uv sync
cmake -S core-cpp/vb -B build/vb -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DVB_BACKENDS=cpu -DVB_WITH_GST=ON -DVB_WITH_JPEG=ON
cmake --build build/vb && ctest --test-dir build/vb
VB_RUNTIME_BIN=$PWD/build/vb/vb-runtime uv run pytest
```

Without the optional libraries, use `-DVB_BACKENDS="" -DVB_WITH_GST=OFF
-DVB_WITH_JPEG=OFF`; the tests that need them are skipped.

## Build vb-runtime on a Jetson

TensorRT and CUDA cannot be redistributed, so the Jetson binary is compiled on a
Jetson and passed to `docker/base-jetson.Dockerfile` as an image. The last
verified environment is JetPack 6.2 (L4T R36.4.3), CUDA 12.6.68, TensorRT 10.3.0
on an Orin Nano. A different JetPack needs its own build.

```bash
sudo apt-get install -y build-essential cmake ninja-build pkg-config libssl-dev libturbojpeg0-dev \
  libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev
export PATH=/usr/local/cuda/bin:$PATH

cmake -S core-cpp/vb -B build/trt -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DVB_BACKENDS=trt -DVB_WITH_GST=ON -DVB_WITH_JPEG=ON -DVB_WITH_TLS=ON \
  -DCMAKE_CUDA_ARCHITECTURES=87
cmake --build build/trt
ctest --test-dir build/trt --output-on-failure
build/trt/vb-runtime --version

mkdir -p build/artifact/opt/vb/bin
cp build/trt/vb-runtime build/artifact/opt/vb/bin/
printf 'FROM scratch\nCOPY opt /opt\n' | docker build -t vb-jetson-artifact:local -f - build/artifact
docker build -f docker/base-jetson.Dockerfile -t vb-base-jetson:local \
  --build-arg ARTIFACT_IMAGE=vb-jetson-artifact:local \
  --build-arg VB_RUNTIME_SHA256="$(sha256sum build/trt/vb-runtime | cut -d' ' -f1)" .
```

`87` is the Orin GPU architecture. In the last device run the `offline` test
failed (37 of 38 passed); report its result with every release instead of
treating it as passed. For the release manifest, record the L4T, CUDA and
TensorRT versions, the cmake command, the SHA-256 of `vb-runtime` and the digest
of the artifact image.

## Prove what an image was built from

Labels can be wrong, so `tools/vb_release.py` checks the image itself. It reads
the reviewed base manifest (`releases/v<version>/<platform>.json`), builds the
app image without pushing it, and takes the parent of the **final** stage from
BuildKit's provenance. It needs a buildx builder that can export OCI archives
(`docker buildx create --use`) and a full checkout of this repository, because it
looks the base manifest up in `origin/main`.

```bash
python3 tools/vb_release.py build releases/v0.2.1/rk.json --id <run-id> --base-arg BASE_IMAGE \
  --context . --dockerfile Dockerfile.rk --app <name> --app-commit <sha> \
  --manifest-ref releases/v0.2.1/rk.json@<sha> --oci app.tar --record record.json
python3 tools/vb_release.py verify releases/v0.2.1/rk.json record.json --local app.tar --out local.json
```

This result is acceptance without a push and can never be registered. After an
approved push, repeat `verify` with `--published <repo>@<digest>` and then run
`register` with `--tag <tag>`, which prints the registry entry only if the
registry resolves `<repo>:<tag>` to that digest. Both need the same `app.tar`: the parent is read from its provenance,
never from the record, and the record must equal the copy `build` sealed in it.
Nothing is signed, so keep the archive where only the build can write. No release manifest exists before the first release
from this repository.

## Releases

Tags are `vMAJOR.MINOR.PATCH`. The version is set in `vision_base/__init__.py`
and `core-cpp/vb/include/vb/runtime.h`, and CI checks that both match the tag;
the test double `core-py/vision_base/tests/fake_runtime.py` repeats it. See
[CHANGELOG.md](CHANGELOG.md), and [ORIGIN.md](ORIGIN.md) for the history before
this repository.

## License

[Apache-2.0](LICENSE). Third-party code is listed in the `THIRD_PARTY.md` and
`NOTICE` files next to it. Model weights are not covered.
