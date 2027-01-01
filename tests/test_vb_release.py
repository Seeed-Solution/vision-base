"""Tests for tools/vb_release.py on OCI archives built in memory; no docker, no network."""
import copy
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import vb_release as vr  # noqa: E402

BASE_NAME, APP_NAME, APP_TAG = "registry.test:5000/vb-base-rk", "registry.test:5000/team/app", "0.2.1-dddddddd"
COMMIT, OTHER = "c" * 40, "registry.test/other"


def digest(data) -> str:
    return "sha256:" + hashlib.sha256(data if isinstance(data, bytes) else json.dumps(data).encode()).hexdigest()


def image(layers, *, labels=None, env=(), arch="arm64"):
    """(manifest, config) of an image; layers are only names."""
    config = {"os": "linux", "architecture": arch, "config": {"Labels": labels, "Env": list(env)},
              "rootfs": {"diff_ids": [digest(layer.encode()) for layer in layers]}}
    return {"schemaVersion": 2, "config": {"digest": digest(config)}, "layers": []}, config


def provenance(final, deps=f"{OTHER}@{digest(b'deps')}"):
    """Two stages as BuildKit records them: deps is built, then copied onto the final parent."""
    def source(name, ref):
        return {"id": name, "op": {"Op": {"source": {"identifier": f"docker-image://{ref}"}}}}
    return {"buildDefinition": {"internalParameters": {"buildConfig": {"llbDefinition": [
        source("step0", deps), source("step1", final),
        {"id": "step2", "inputs": ["step0:0"], "op": {"Op": {"exec": {"mounts": [{"dest": "/"}]}}}},
        {"id": "step3", "inputs": ["step1:0", "step2:0"], "op": {"Op": {"file": {"actions": [
            {"Action": {"copy": {}}, "input": 0, "secondaryInput": 1}, {"Action": {"mkdir": {}}, "input": 2}]}}}},
        {"id": "step4", "inputs": ["step3:0"], "op": {"Op": {}}}]}}}}


def archive(path, parts, predicate):
    """Write an OCI archive with the image and its provenance, like `buildx --output type=oci`."""
    manifest, config = parts
    statement = {"predicate": predicate}
    proof = {"config": {"digest": digest(b"{}")}, "layers": [
        {"digest": digest(statement), "annotations": {"in-toto.io/predicate-type": "https://slsa.dev/provenance/v1"}}]}
    index = {"manifests": [{"digest": digest(manifest)}, {"digest": digest(proof), "annotations": {
        "vnd.docker.reference.type": "attestation-manifest", "vnd.docker.reference.digest": digest(manifest)}}]}
    with tarfile.open(path, "w") as tar:
        def add(name, data):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        for item in (manifest, config, statement, proof, index):
            add("blobs/sha256/" + digest(item)[7:], json.dumps(item).encode())
        add("index.json", json.dumps({"manifests": [{"digest": digest(index)}]}).encode())
    return path


class FakeSources:
    def __init__(self):
        self.images, self.merged, self.tags = {}, {}, {}

    def base_manifest(self, path, commit):
        vr.need((path, commit) in self.merged, f"cannot read {path} at {commit}")
        return self.merged[path, commit]

    def push(self, name, parts):
        ref = f"{name}@{digest(parts[0])}"
        self.images[ref] = vr.image_facts(digest(parts[0]), *parts)
        return ref

    def tag_digest(self, ref):
        vr.need(ref in self.tags, f"cannot read {ref}")
        return self.tags[ref]

    def image(self, ref):
        vr.need(ref in self.images, f"cannot read {ref}")
        return self.images[ref]


class Case:
    """A reviewed base, an app built from it, and the record `build` would write."""

    def __init__(self, tmp_path):
        self.dir, self.sources = tmp_path, FakeSources()
        base = image(["os", "vb"], env=["A=1"])
        self.base_ref = self.sources.push(BASE_NAME, base)
        value = {"url": "https://example.test/f", "sha256": "1" * 64}
        self.manifest = {
            "schema": "vb.base-release/1", "target": "rk", "platform": "linux/arm64",
            "image": {"repo": BASE_NAME, "tag": "0.2.1-cccccccc", "digest": digest(base[0]), "config_digest": digest(base[1])},
            "source": {"repo": vr.BASE_REPO, "commit": COMMIT, "tag": "v0.2.1", "dockerfile_sha256": "2" * 64},
            "system_image": "debian@" + digest(b"debian"), "runtime": {"sha256": "3" * 64, "version": "0.2.1 tls:on"},
            "acceptance": {"device": "board", "steps": "stream", "result": "pass"}, "sdk": {"rknn": "2.3.2"},
            "inputs": {name: value for name in ("rknn_api.h", "librknnrt.so", "librga.so", "onnxruntime")}}
        self.labels = vr.labels(self.manifest, "run-1")
        self.app = image(["os", "vb", "app"], labels=self.labels, env=["A=1"])
        self.build_from(self.base_ref)

    def record_for(self, parts, parent, record_id="run-1"):
        return {"schema": "vb.app-build/1", "id": record_id, "app": "demo", "app_commit": "d" * 40,
                "dockerfile_sha256": "4" * 64, "platform": "linux/arm64", "base_manifest": f"releases/v0.2.1/rk.json@{COMMIT}",
                "base_manifest_sha256": hashlib.sha256(json.dumps(self.manifest).encode()).hexdigest(),
                "output": {"config_digest": digest(parts[1]), "local_manifest_digest": digest(parts[0])},
                "final_stage": {"parent": parent, "parent_config_digest": self.sources.image(parent)["config_digest"]}}

    def files(self):
        self.sources.merged["releases/v0.2.1/rk.json", COMMIT] = json.dumps(self.manifest).encode()
        paths = self.dir / "rk.json", self.dir / "record.json"
        paths[0].write_text(json.dumps(self.manifest))
        paths[1].write_bytes(vr.dump(self.record))
        return paths

    def build_from(self, parent, parts=None, deps=None):
        """Make the archive and a truthful, sealed record of an app built on `parent`."""
        self.app = parts or self.app
        self.oci = archive(self.dir / "app.tar", self.app, provenance(parent, *[deps] if deps else []))
        self.record = self.record_for(self.app, parent)
        vr.seal(self.oci, vr.dump(self.record))

    def local(self, oci=None):
        return vr.verify(*self.files(), oci or self.oci, self.sources)

    def published(self, parts=None):
        return vr.verify(*self.files(), self.oci, self.sources, self.sources.push(APP_NAME, parts or self.app))

    def register(self, verification=None, tag=APP_TAG):
        if verification is None:            # what a published result for this record looks like
            record = self.files()[1]
            verification = {"schema": "vb.app-verification/1", "scope": "published", "registration_eligible": True,
                            "record_id": self.record["id"], "record_sha256": digest(record.read_bytes())[7:],
                            "config_digest": digest(self.app[1]), "image": self.sources.push(APP_NAME, self.app)}
        self.sources.tags.setdefault(f"{APP_NAME}:{APP_TAG}", digest(self.app[0]))
        return vr.register(*self.files(), self.oci, verification, tag, self.sources)

    def refused_everywhere(self, message):
        for step in (self.local, self.published, self.register):
            refused(message, step)


@pytest.fixture
def case(tmp_path):
    return Case(tmp_path)


def refused(message, call, *args, **kwargs):
    with pytest.raises(vr.Refused, match=message):
        call(*args, **kwargs)


def test_local_build_passes_without_a_push(case):
    result = case.local()
    assert result["scope"] == "local" and result["registration_eligible"] is False
    assert "image" not in result and "must not be registered" in result["note"]
    assert list(case.sources.images) == [case.base_ref]
    case.register()                         # the hand-made published result is valid, so refusals below mean something


def test_published_image_is_verified_and_registered(case):
    result = case.published()
    assert result["scope"] == "published" and result["registration_eligible"] is True
    assert case.register(result) == {digest(case.app[0]): {
        "image_repo": APP_NAME, "tag": APP_TAG, "provenance_status": "verified", "base_provenance": {
            "base_repo": "Seeed-Solution/vision-base", "base_commit": COMMIT,
            "base_image_digest": case.manifest["image"]["digest"], "build_record": "run-1"}}}


def test_registered_tag_must_name_the_verified_image(case):
    result = case.published()
    refused("cannot read .*:9.9.9", case.register, result, "9.9.9")
    case.sources.tags[f"{APP_NAME}:old"] = digest(b"older image")
    refused("old is sha256:.* in the registry, not the verified", case.register, result, "old")
    case.register(result)
    case.sources.tags[f"{APP_NAME}:{APP_TAG}"] = digest(b"moved")     # the tag moved after a good registration
    refused("not the verified", case.register, result)


@pytest.mark.parametrize("tag", ["", " ", "1.0 ", "1.0\n", ".1", "-1", "a/b", "a:b", "版本", "a" * 129,
                                 f"{APP_TAG}@{digest(b'x')}", f"{APP_NAME}:{APP_TAG}"])
def test_bad_tag_is_refused_before_the_registry_is_asked(case, tag, monkeypatch):
    monkeypatch.setattr(case.sources, "tag_digest", lambda ref: pytest.fail(f"asked for {ref}"))
    refused("bad image tag", case.register, case.published(), tag)


@pytest.mark.parametrize("tag", ["latest", "_x", "20270101-global", "a" * 128])
def test_any_docker_tag_can_be_registered(case, tag):
    case.sources.tags[f"{APP_NAME}:{tag}"] = digest(case.app[0])
    assert case.register(case.published(), tag)[digest(case.app[0])]["tag"] == tag


def test_repository_of_the_entry_has_no_tag(case):
    ref = case.sources.push(f"{APP_NAME}:{APP_TAG}", case.app)
    refused("already has a tag", case.register, vr.verify(*case.files(), case.oci, case.sources, ref))


def test_tag_digest_hashes_what_the_registry_returns(monkeypatch):
    sources, calls = vr.Sources(), []
    monkeypatch.setattr(sources, "_read", lambda what, *command: calls.append(command) or b"raw manifest")
    assert sources.tag_digest("r/app:1") == digest(b"raw manifest")
    assert calls == [("docker", "buildx", "imagetools", "inspect", "r/app:1", "--raw")]


def test_recompressed_push_is_tied_by_its_config(case):
    manifest = case.app[0] | {"annotations": {"recompressed": "yes"}}
    assert case.published((manifest, case.app[1]))["registration_eligible"] is True


def test_local_result_is_never_registered(case):
    local = case.local()
    refused("only a published", case.register, local)
    edited = local | {"scope": "published", "registration_eligible": True}
    refused("names no published image", case.register, edited)
    refused("cannot read", case.register, edited | {"image": f"{APP_NAME}@{local['config_digest']}"})
    other = case.sources.push(OTHER, image(["os", "vb", "x"], labels=case.labels))
    refused("another image", case.register, edited | {"image": other})


def test_record_or_verification_of_another_image(case):
    other = image(["os", "vb", "other"], labels=case.labels)
    refused("is another image", case.published, other)
    case.oci = archive(case.dir / "o.tar", other, provenance(case.base_ref))
    case.refused_everywhere("belongs to another image")


@pytest.mark.parametrize("honest", [True, False])
def test_same_layers_and_labels_but_another_parent_config(case, honest):
    twin = case.sources.push(BASE_NAME, image(["os", "vb"], env=["A=2"]))
    assert case.sources.image(twin)["layers"] == case.sources.image(case.base_ref)["layers"]
    case.build_from(twin, image(["os", "vb", "app"], labels=case.labels, env=["A=2"]))
    if not honest:                          # a record edited to name the reviewed base
        case.record = case.record_for(case.app, case.base_ref)
    case.refused_everywhere("final stage parent is" if honest else "another parent than the provenance")


@pytest.mark.parametrize("honest", [True, False])
def test_final_stage_parent_swapped_while_deps_used_the_base(case, honest):
    swapped = case.sources.push(OTHER, image(["os", "vb"]))
    case.build_from(swapped, deps=case.base_ref)
    assert vr.read_oci(case.oci)["parent"] == swapped
    if not honest:
        case.record = case.record_for(case.app, case.base_ref)
    case.refused_everywhere("final stage parent is" if honest else "another parent than the provenance")


@pytest.mark.parametrize("ref", ["releases/v0.2.1/rk.json@" + "0" * 40, "releases/v9.9.9/rk.json@" + COMMIT,
                                 "releases/v0.2.1/jetson.json@" + COMMIT])
def test_base_manifest_reference_must_resolve(case, ref):
    case.record["base_manifest"] = ref
    case.refused_everywhere("cannot read|is not this base manifest")


def test_base_manifest_must_equal_the_merged_one(case):
    paths = case.files()
    case.sources.merged["releases/v0.2.1/rk.json", COMMIT] += b"\n"
    refused("another base manifest", vr.verify, *paths, case.oci, case.sources)


def test_git_reads_only_merged_manifests(monkeypatch):
    sources = vr.Sources()
    for path, commit in (("README.md", "0" * 40), ("releases/none.json", "HEAD")):
        refused("cannot read", sources.base_manifest, path, commit)
    calls = []
    monkeypatch.setattr(sources, "_read", lambda what, *command: calls.append(command) or b"x")
    assert sources.base_manifest("p", COMMIT) == b"x"
    assert calls == [("git", "merge-base", "--is-ancestor", COMMIT, "origin/main"), ("git", "cat-file", "blob", f"{COMMIT}:p")]


@pytest.mark.parametrize("field, value", [("app", "different"), ("app_commit", "e" * 40), ("dockerfile_sha256", "5" * 64)])
def test_record_edited_after_the_build(case, field, value):
    case.published()
    case.record[field] = value
    case.refused_everywhere("differs from the one sealed")


def test_archive_needs_exactly_one_sealed_record(case):
    vr.seal(case.oci, vr.dump(case.record))
    case.refused_everywhere("holds 2 sealed")
    archive(case.oci, case.app, provenance(case.base_ref))
    case.refused_everywhere("holds 0 sealed")


def run_build(case, monkeypatch, parent):
    """`build` with docker replaced by an archive that was built on `parent`; returns the exit status."""
    monkeypatch.setattr(vr.subprocess, "run", lambda command, **_: archive(
        command[command.index("--output") + 1].partition("dest=")[2], case.app, provenance(parent)))
    return vr.main(["build", str(case.files()[0]), "--id", "run-1", "--base-arg", "BASE", "--context", ".",
                    "--dockerfile", __file__, "--app", "demo", "--app-commit", "d" * 40, "--manifest-ref",
                    case.record["base_manifest"], "--oci", str(case.dir / "new.tar"),
                    "--record", str(case.dir / "new.json")], case.sources)


def test_build_seals_the_record_it_writes(case, monkeypatch):
    assert run_build(case, monkeypatch, case.base_ref) == 0
    assert vr.read_oci(case.dir / "new.tar")["sealed"] == [(case.dir / "new.json").read_bytes()]
    result = vr.verify(case.files()[0], case.dir / "new.json", case.dir / "new.tar", case.sources)
    assert result["scope"] == "local"


def test_parent_for_another_platform(case, monkeypatch):
    foreign = image(["os", "vb"], env=["A=1"], arch="amd64")
    case.manifest["image"] |= {"digest": digest(foreign[0]), "config_digest": digest(foreign[1])}
    parent = case.sources.push(BASE_NAME, foreign)
    case.build_from(parent, image(["os", "vb", "app"], labels=vr.labels(case.manifest, "run-1")))
    case.refused_everywhere("platform mismatch")
    assert run_build(case, monkeypatch, parent) == 1
    assert not (case.dir / "new.json").exists() and not (case.dir / "new.tar").exists()


def test_parent_config_must_match_registry_manifest_and_record(case):
    case.record["final_stage"]["parent_config_digest"] = digest(b"x")
    case.refused_everywhere("parent config digest differs")
    case.manifest["image"]["config_digest"] = digest(b"x")
    case.build_from(case.base_ref)
    case.refused_everywhere("parent config digest differs")


def leaves(data, path=()):
    for key, value in data.items():
        yield from leaves(value, path + (key,)) if isinstance(value, dict) else [path + (key,)]


@pytest.mark.parametrize("document", ["manifest", "record"])
def test_every_field_is_required_and_unknown_ones_are_refused(case, document):
    complete = getattr(case, document)
    paths = list(leaves(complete))
    assert len(paths) >= 12
    for path in paths:
        for change in ("drop", "blank"):
            broken = copy.deepcopy(complete)
            parent = broken
            for key in path[:-1]:
                parent = parent[key]
            if change == "drop":
                del parent[path[-1]]
            else:
                parent[path[-1]] = ""
            setattr(case, document, broken)
            refused("fields missing|bad value", case.local)
    setattr(case, document, complete | {"pushed_digest": "x"})
    refused("unknown", case.local)


def test_jetson_manifest_needs_its_sdk(case):
    case.manifest["target"] = "jetson"
    refused("unknown|missing", case.local)


def test_wrong_platform(case):
    case.build_from(case.base_ref, image(["os", "vb", "app"], labels=case.labels, arch="amd64"))
    case.refused_everywhere("platform mismatch")


@pytest.mark.parametrize("old", sorted(vr.HISTORICAL_BASES))
def test_historical_base_cannot_claim_the_new_source(case, old):
    case.manifest["image"]["digest"] = old
    refused("built from retail-vision", case.local)


def test_old_source_repository_is_refused(case):
    case.manifest["source"]["repo"] = "Seeed-Solution/retail-vision"
    refused("source.repo", case.local)


@pytest.mark.parametrize("label", ["base_repo", "base_commit", "base_image_digest", "build_record"])
@pytest.mark.parametrize("value", [None, "wrong"])
def test_each_label_is_checked(case, label, value):
    labels = {k: v for k, v in (case.labels | {vr.LABEL + label: value}).items() if v}
    case.build_from(case.base_ref, image(["os", "vb", "app"], labels=labels))
    case.refused_everywhere(f"label {vr.LABEL}{label}")


def test_parent_layers_must_come_first(case):
    case.build_from(case.base_ref, image(["os", "changed", "app"], labels=case.labels))
    case.refused_everywhere("first layers")


def test_base_manifest_edited_after_the_build(case):
    case.manifest["acceptance"]["result"] = "fail"
    refused("another base manifest", case.local)


def test_archive_needs_provenance_and_intact_blobs(case):
    predicate = provenance("scratch-like")
    refused("has no digest", vr.read_oci, archive(case.dir / "a.tar", case.app, predicate))
    refused("no single build result", vr.read_oci, archive(case.dir / "b.tar", case.app, {}))
    data = case.oci.read_bytes()
    (case.dir / "c.tar").write_bytes(data.replace(b'"architecture": "arm64"', b'"architecture": "arm65"'))
    refused("corrupt blob", vr.read_oci, case.dir / "c.tar")


def test_build_arguments_pin_the_parent_by_digest(case):
    args = vr.build_args(case.manifest, "run-1", "BASE_IMAGE")
    assert f"BASE_IMAGE={case.base_ref}" in args and "0.2.1-cccccccc" not in " ".join(args)
    assert [a for a in args if a.startswith(vr.LABEL)] == [f"{k}={v}" for k, v in case.labels.items()]
    case.manifest["image"]["digest"] = "0.2.1-cccccccc"
    refused("image.digest", vr.load_manifest, case.files()[0])


def test_command_line_writes_nothing_when_refused(case, capsys):
    manifest, record = map(str, case.files())
    out = case.dir / "out.json"
    assert vr.main(["verify", manifest, record, "--local", str(case.oci), "--out", str(out)], case.sources) == 0
    register = ["register", manifest, record, str(out), "--local", str(case.oci)]
    assert vr.main([*register, "--tag", APP_TAG], case.sources) == 1
    assert "REFUSED" in capsys.readouterr().err
    with pytest.raises(SystemExit) as missing:
        vr.main(register, case.sources)
    assert missing.value.code == 2 and "--tag" in capsys.readouterr().err
    out.write_bytes(vr.dump(case.published()))
    case.sources.tags[f"{APP_NAME}:{APP_TAG}"] = digest(case.app[0])
    assert vr.main([*register, "--tag", APP_TAG], case.sources) == 0
    assert json.loads(capsys.readouterr().out)[digest(case.app[0])]["tag"] == APP_TAG
    assert vr.main([*register, "--tag", "other"], case.sources) == 1
    output = capsys.readouterr()
    assert output.out == "" and "REFUSED" in output.err
    out.unlink()
    case.record["id"] = "run-2"
    assert vr.main(["verify", *map(str, case.files()), "--local", str(case.oci), "--out", str(out)], case.sources) == 1
    assert not out.exists()


def test_the_released_0_2_1_manifests_are_valid_and_distinct():
    folder = Path(vr.__file__).resolve().parents[1] / "releases/v0.2.1"
    found = {path.stem: vr.load_manifest(path) for path in folder.glob("*.json")}
    assert set(found) == {"rk", "jetson"}
    for target, manifest in found.items():
        image, source = manifest["image"], manifest["source"]
        assert manifest["target"] == target and source["tag"] == folder.name
        assert image["repo"].endswith(f"/vb-base-{target}") and image["tag"] == f"0.2.1-{source['commit'][:8]}"
        assert manifest["runtime"]["version"].split()[0] == "0.2.1"
    rk, jetson = found["rk"], found["jetson"]
    assert rk["source"]["commit"] == jetson["source"]["commit"]
    digests = [m["image"][name] for m in (rk, jetson) for name in ("digest", "config_digest")]
    assert len(set(digests)) == 4 and rk["runtime"]["sha256"] != jetson["runtime"]["sha256"]
