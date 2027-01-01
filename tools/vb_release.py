#!/usr/bin/env python3
"""Tie an app image to the reviewed base image it was really built from.

Labels are claims, and two base images can share every layer while their ENV or
entrypoint differ.  So the chain is: base manifest (releases/<tag>/<target>.json,
merged into main) -> OCI archive written by `build`, whose BuildKit provenance
names the parent of the final stage -> build record -> verification.

  args     MANIFEST --id ID --base-arg BASE|BASE_IMAGE     print the docker build arguments
  build    MANIFEST --id ID --base-arg ... --context DIR --dockerfile FILE --app NAME
           --app-commit SHA --manifest-ref PATH@SHA --oci OUT.tar --record OUT.json
  verify   MANIFEST RECORD --local OCI.tar [--published REPO@DIGEST] --out OUT.json
  register MANIFEST RECORD VERIFICATION --local OCI.tar --tag TAG
                                                          print the image registry entry

`build` never pushes; keep its archive, every later step reads the parent from it
and never from the record, and compares the record with the copy sealed in it.  Without --published the result is local acceptance and
can never be registered.  `register` repeats every check on the published image
and asks the registry whether TAG names that same image, because tags can move.

The provenance is not signed: it is as trustworthy as the builder and the place
where the archive is kept.  Needs docker buildx with a builder that can export OCI
archives.  Run it from a full checkout of this repository with an up-to-date origin/main.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile

BASE_REPO = "Seeed-Solution/vision-base"
LABEL = "org.seeed.vb."
SEALED_RECORD = "vb-build-record.json"      # member that `build` adds to its OCI archive
DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
COMMIT = re.compile(r"[0-9a-f]{40}")
SHA256 = re.compile(r"[0-9a-f]{64}")
TEXT = re.compile(r"\S(.*\S)?", re.S)
TAG = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}")      # what Docker accepts
PINNED = re.compile(r"[^@\s]+@sha256:[0-9a-f]{64}")
# Base images built from retail-vision; they can never be presented as vision-base builds.
HISTORICAL_BASES = {
    "sha256:e579fcd0059abc1e92b0fe0fac7c22d5b617a44700fc23d306b2a185a2591f18",
    "sha256:8595b2531d5730dd2a7c591d8e078c9cf9b35d8ae7e3b5f56a03bca39f3dc886",
    "sha256:08a96f368b280a536b0a24b30c17048c462582f063a9448665cff007e1fcfd15",
    "sha256:4cd2edbdacf29268e61e73192af18e636eabab6c43e44bf9d8a387b0a37d4195",
}
MANIFEST_FIELDS = {
    "schema": re.compile(r"vb\.base-release/1"), "target": re.compile("rk|jetson"),
    "platform": re.compile("linux/arm64"),
    "image": {"repo": TEXT, "tag": TEXT, "digest": DIGEST, "config_digest": DIGEST},
    "source": {"repo": re.compile(re.escape(BASE_REPO)), "commit": COMMIT, "tag": re.compile(r"v\d+\.\d+\.\d+"),
               "dockerfile_sha256": SHA256},
    "system_image": PINNED,
    "runtime": {"sha256": SHA256, "version": TEXT},
    "acceptance": {"device": TEXT, "steps": TEXT, "result": TEXT},
}
INPUT = {"url": re.compile(r"https://\S+"), "sha256": SHA256}
TARGET_FIELDS = {
    "rk": {"sdk": {"rknn": TEXT},
           "inputs": {n: INPUT for n in ("rknn_api.h", "librknnrt.so", "librga.so", "onnxruntime")}},
    "jetson": {"sdk": {"l4t": TEXT, "cuda": TEXT, "tensorrt": TEXT, "build_command": TEXT,
                       "artifact_image": DIGEST}},
}
RECORD_FIELDS = {
    "schema": re.compile(r"vb\.app-build/1"), "id": re.compile(r"[a-z0-9][a-z0-9._-]+"),
    "app": TEXT, "app_commit": COMMIT, "dockerfile_sha256": SHA256, "platform": TEXT,
    "base_manifest": re.compile(r"releases/[^@\s]+@[0-9a-f]{40}"), "base_manifest_sha256": SHA256,
    "output": {"config_digest": DIGEST, "local_manifest_digest": DIGEST},
    "final_stage": {"parent": PINNED, "parent_config_digest": DIGEST},
}


class Refused(Exception):
    """The evidence does not hold; the message names the failed check."""


def need(condition, message: str) -> None:
    if not condition:
        raise Refused(message)


def check_fields(data, fields: dict, where: str) -> None:
    """Exactly these fields, each matching its pattern: nothing missing, nothing unknown."""
    need(isinstance(data, dict), f"{where}: must be an object")
    need(set(data) == set(fields), f"{where}: fields missing {sorted(set(fields) - set(data))}, "
                                   f"unknown {sorted(set(data) - set(fields))}")
    for name, rule in fields.items():
        if isinstance(rule, dict):
            check_fields(data[name], rule, f"{where}.{name}")
        else:
            need(isinstance(data[name], str) and rule.fullmatch(data[name]), f"{where}.{name}: bad value {data[name]!r}")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def dump(data: dict) -> bytes:
    return (json.dumps(data, indent=2) + "\n").encode()


def load_manifest(path: Path) -> dict:
    data = json.loads(path.read_bytes())
    target = data.get("target") if isinstance(data, dict) else None
    check_fields(data, MANIFEST_FIELDS | TARGET_FIELDS.get(target, {}), path.name)
    need(data["image"]["digest"] not in HISTORICAL_BASES, "the base image was built from retail-vision, not vision-base")
    return data


def load_record(path: Path) -> dict:
    data = json.loads(path.read_bytes())
    check_fields(data, RECORD_FIELDS, path.name)
    return data


def parent_ref(manifest: dict) -> str:
    return f"{manifest['image']['repo']}@{manifest['image']['digest']}"


def labels(manifest: dict, record_id: str) -> dict[str, str]:
    return {LABEL + "base_repo": manifest["source"]["repo"], LABEL + "base_commit": manifest["source"]["commit"],
            LABEL + "base_image_digest": manifest["image"]["digest"], LABEL + "build_record": record_id}


def build_args(manifest: dict, record_id: str, base_arg: str) -> list[str]:
    need(RECORD_FIELDS["id"].fullmatch(record_id), f"bad record id {record_id!r}")
    out = ["--platform", manifest["platform"], "--build-arg", f"{base_arg}={parent_ref(manifest)}"]
    for name, value in labels(manifest, record_id).items():
        out += ["--label", f"{name}={value}"]
    return out


# --- images -----------------------------------------------------------------

def image_facts(manifest_digest: str, manifest: dict, config: dict) -> dict:
    return {"manifest_digest": manifest_digest, "config_digest": manifest["config"]["digest"],
            "platform": f"{config.get('os')}/{config.get('architecture')}",
            "labels": config.get("config", {}).get("Labels") or {}, "layers": config["rootfs"]["diff_ids"]}


def read_oci(path: Path) -> dict:
    """Facts of the single image in an OCI archive, its final-stage parent and its sealed records."""
    with tarfile.open(path) as tar:
        def blob(descriptor: dict):
            algorithm, value = descriptor["digest"].split(":")
            data = tar.extractfile(f"blobs/{algorithm}/{value}").read()
            need(sha256(data) == value, f"corrupt blob {descriptor['digest']}")
            return json.loads(data)

        pending, images, proofs = json.load(tar.extractfile("index.json"))["manifests"], [], []
        while pending:
            entry = pending.pop()
            data = blob(entry)
            if "manifests" in data:
                pending += data["manifests"]
            elif (entry.get("annotations") or {}).get("vnd.docker.reference.type") == "attestation-manifest":
                proofs.append((entry["annotations"]["vnd.docker.reference.digest"], data))
            else:
                images.append((entry["digest"], data))
        need(len(images) == 1, f"expected one image in the archive, found {len(images)}")
        digest, manifest = images[0]
        facts = image_facts(digest, manifest, blob(manifest["config"]))
        statements = [blob(layer) for subject, proof in proofs if subject == digest for layer in proof["layers"]
                      if layer.get("annotations", {}).get("in-toto.io/predicate-type", "").startswith(
                          "https://slsa.dev/provenance/")]
        need(len(statements) == 1, "the archive needs one provenance statement (--provenance=mode=max)")
        sealed = [tar.extractfile(member).read() for member in tar.getmembers() if member.name == SEALED_RECORD]
        return facts | {"parent": final_stage_parent(statements[0]["predicate"]), "sealed": sealed}


def seal(archive: Path, record: bytes) -> None:
    member = tarfile.TarInfo(SEALED_RECORD)
    member.size = len(record)
    with tarfile.open(archive, "a") as tar:
        tar.addfile(member, io.BytesIO(record))


def final_stage_parent(predicate: dict) -> str:
    """Follow the root filesystem of the result back to the image it started from.

    Other stages are also listed in the provenance, so the list of used images
    proves nothing; only this path identifies the final stage's parent.
    """
    config = (predicate.get("buildConfig")
              or predicate.get("buildDefinition", {}).get("internalParameters", {}).get("buildConfig") or {})
    steps = {step["id"]: step for step in config.get("llbDefinition", [])}
    used = {ref.split(":")[0] for step in steps.values() for ref in step.get("inputs", [])}
    results = [step for name, step in steps.items() if name not in used]
    need(len(results) == 1, "provenance has no single build result")
    step = results[0]
    while True:
        op, inputs = step["op"].get("Op") or {}, step.get("inputs", [])
        if "source" in op:
            source = op["source"]["identifier"]
            need(source.startswith("docker-image://"), f"the final stage starts from {source}, not an image")
            name, _, digest = source.removeprefix("docker-image://").partition("@")
            need(DIGEST.fullmatch(digest), f"the final stage parent {name} has no digest")
            head, slash, last = name.rpartition("/")
            return f"{head}{slash}{last.split(':')[0]}@{digest}"
        if not op or "merge" in op:            # result marker, COPY --link
            index = 0
        elif "exec" in op:
            roots = [mount for mount in op["exec"]["mounts"] if mount.get("dest") == "/"]
            index = roots[0].get("input", 0) if len(roots) == 1 else -1
        elif "file" in op:                     # an action's input is a step input or an earlier action
            actions = op["file"]["actions"]
            index = actions[-1].get("input", 0)
            while index >= len(inputs):
                index = actions[index - len(inputs)].get("input", 0)
        else:
            index = -1
        need(0 <= index < len(inputs), f"cannot follow the root filesystem through {sorted(op)}")
        step = steps[inputs[index].split(":")[0]]


class Sources:
    """Reads published images and merged base manifests; never writes."""

    def _read(self, what: str, *command: str) -> bytes:
        result = subprocess.run(command, capture_output=True, cwd=Path(__file__).resolve().parents[1])
        need(result.returncode == 0, f"cannot read {what}: {result.stderr.decode().strip()}")
        return result.stdout

    def base_manifest(self, path: str, commit: str) -> bytes:
        self._read(f"{commit} on origin/main", "git", "merge-base", "--is-ancestor", commit, "origin/main")
        return self._read(f"{path} at {commit}", "git", "cat-file", "blob", f"{commit}:{path}")

    def _inspect(self, ref: str, *extra: str) -> bytes:
        return self._read(ref, "docker", "buildx", "imagetools", "inspect", ref, *extra)

    def image(self, ref: str) -> dict:
        need(PINNED.fullmatch(ref), f"{ref} is not repo@digest")
        digest, raw = ref.partition("@")[2], self._inspect(ref, "--raw")
        need("sha256:" + sha256(raw) == digest, f"{ref}: the registry returned other content")
        manifest = json.loads(raw)
        need("config" in manifest, f"{ref} is an index; use the digest of the image itself")
        return image_facts(digest, manifest, json.loads(self._inspect(ref, "--format", "{{json .Image}}")))

    def tag_digest(self, ref: str) -> str:
        return "sha256:" + sha256(self._inspect(ref, "--raw"))


# --- commands ---------------------------------------------------------------

def build(manifest_path: Path, args, sources) -> dict:
    manifest = load_manifest(manifest_path)
    dockerfile = Path(args.dockerfile)
    with tempfile.TemporaryDirectory(dir=Path(args.oci).resolve().parent) as tmp:
        archive = Path(tmp) / "image.tar"
        subprocess.run(["docker", "buildx", "build", *build_args(manifest, args.id, args.base_arg),
                        "--provenance=mode=max", "--output", f"type=oci,dest={archive}",
                        "--file", str(dockerfile), args.context], check=True)
        image = read_oci(archive)
        record = {
            "schema": "vb.app-build/1", "id": args.id, "app": args.app, "app_commit": args.app_commit,
            "dockerfile_sha256": sha256(dockerfile.read_bytes()), "platform": image["platform"],
            "base_manifest": args.manifest_ref, "base_manifest_sha256": sha256(manifest_path.read_bytes()),
            "output": {"config_digest": image["config_digest"], "local_manifest_digest": image["manifest_digest"]},
            "final_stage": {"parent": image["parent"], "parent_config_digest": manifest["image"]["config_digest"]},
        }
        check_fields(record, RECORD_FIELDS, "record")
        check_build(manifest_path, manifest, record, image, sources)
        seal(archive, dump(record))
        archive.replace(args.oci)
    return record


def check_build(manifest_path: Path, manifest: dict, record: dict, image: dict, sources) -> None:
    """Every check on a build; `image` comes from the archive, so its parent is evidence, not a claim."""
    path, _, commit = record["base_manifest"].partition("@")
    need(path == f"releases/{manifest['source']['tag']}/{manifest['target']}.json", f"{path} is not this base manifest")
    need(sha256(sources.base_manifest(path, commit)) == record["base_manifest_sha256"]
         == sha256(manifest_path.read_bytes()), "the record was made with another base manifest")
    need((image["config_digest"], image["manifest_digest"])
         == (record["output"]["config_digest"], record["output"]["local_manifest_digest"]), "the record belongs to another image")
    need(image["parent"] == record["final_stage"]["parent"],
         f"the record names another parent than the provenance: {image['parent']}")
    parent = parent_ref(manifest)
    need(image["parent"] == parent, f"final stage parent is {image['parent']}, not {parent}")
    base = sources.image(parent)
    need(record["platform"] == image["platform"] == base["platform"] == manifest["platform"], "platform mismatch")
    need(base["config_digest"] == manifest["image"]["config_digest"] == record["final_stage"]["parent_config_digest"],
         "parent config digest differs between registry, manifest and record")
    for name, value in labels(manifest, record["id"]).items():
        need(image["labels"].get(name) == value, f"label {name} is {image['labels'].get(name)!r}, expected {value!r}")
    need(image["layers"][:len(base["layers"])] == base["layers"], "the parent's layers are not the first layers")


def verify(manifest_path: Path, record_path: Path, local: Path, sources, published: str | None = None) -> dict:
    record, image = load_record(record_path), read_oci(local)
    check_build(manifest_path, load_manifest(manifest_path), record, image, sources)
    need(len(image["sealed"]) == 1, f"the archive holds {len(image['sealed'])} sealed build records, expected 1")
    need(image["sealed"][0] == record_path.read_bytes(), "the record differs from the one sealed at build time")
    result = {"schema": "vb.app-verification/1", "scope": "published" if published else "local",
              "registration_eligible": bool(published), "record_id": record["id"],
              "record_sha256": sha256(record_path.read_bytes()), "config_digest": record["output"]["config_digest"]}
    if not published:
        return result | {"note": "local acceptance only, must not be registered"}
    # A push may recompress layers and so change the manifest; the config, which
    # fixes labels, platform and layer contents, stays the same.
    need(sources.image(published)["config_digest"] == result["config_digest"], f"{published} is another image")
    return result | {"image": published}


def register(manifest_path: Path, record_path: Path, local: Path, verification: dict, tag: str, sources) -> dict:
    need(verification.get("scope") == "published" and verification.get("registration_eligible") is True,
         "only a published verification can be registered")
    need(PINNED.fullmatch(str(verification.get("image"))), "the verification names no published image")
    repo, digest = verification["image"].split("@")
    need(":" not in repo.rpartition("/")[2], f"{repo} already has a tag; verify the image as repo@digest")
    need(TAG.fullmatch(tag), f"bad image tag {tag!r}; give only the tag, without repository or digest")
    need(verify(manifest_path, record_path, local, sources, verification["image"]) == verification,
         "the verification does not match a fresh one")
    found = sources.tag_digest(f"{repo}:{tag}")
    need(found == digest, f"{repo}:{tag} is {found} in the registry, not the verified {digest}")
    manifest = load_manifest(manifest_path)
    return {digest: {"image_repo": repo, "tag": tag, "provenance_status": "verified", "base_provenance": {
        name.removeprefix(LABEL): value for name, value in labels(manifest, verification["record_id"]).items()}}}


def main(argv: list[str] | None = None, sources=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("args", "build", "verify", "register"):
        sub = commands.add_parser(name)
        sub.add_argument("manifest", type=Path)
        if name in ("args", "build"):
            sub.add_argument("--id", required=True)
            sub.add_argument("--base-arg", required=True, choices=("BASE", "BASE_IMAGE"))
        else:
            sub.add_argument("record", type=Path)
            sub.add_argument("--local", type=Path, required=True)
        if name == "build":
            for option in ("context", "dockerfile", "app", "app-commit", "manifest-ref", "oci"):
                sub.add_argument("--" + option, required=True)
            sub.add_argument("--record", dest="out", type=Path, required=True)
        elif name == "verify":
            sub.add_argument("--published")
            sub.add_argument("--out", type=Path, required=True)
        elif name == "register":
            sub.add_argument("verification", type=Path)
            sub.add_argument("--tag", required=True)
    args = parser.parse_args(argv)
    sources = sources or Sources()
    try:
        if args.command == "args":
            print("\n".join(build_args(load_manifest(args.manifest), args.id, args.base_arg)))
            return 0
        if args.command == "register":
            verification = json.loads(args.verification.read_bytes())
            print(json.dumps(register(args.manifest, args.record, args.local, verification, args.tag, sources), indent=2))
            return 0
        result = build(args.manifest, args, sources) if args.command == "build" else verify(
            args.manifest, args.record, args.local, sources, args.published)
    except Refused as error:
        print(f"REFUSED: {error}", file=sys.stderr)
        return 1
    args.out.write_bytes(dump(result))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
