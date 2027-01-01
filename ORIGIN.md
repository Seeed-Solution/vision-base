# Origin

This repository was extracted from
[Seeed-Solution/retail-vision](https://github.com/Seeed-Solution/retail-vision) at
`019f7b545776f609080cb688432221ef340f2a7a`. The first commit published here is
`1d2ed7161e196ef0a381b2765bd0276830ada637`: 143 commits and 413 files, every file
identical to the source commit.

## How

- `git-filter-repo a40bce548d2c` with `--preserve-commit-hashes`, keeping the
  runtime, the Python package, their contracts, tools, tests, docs and base images.
- `core-py/retail_core/tests/fixtures/tracker_sequence.json` became
  `contracts/fixtures/vb/tracker_sequence.json`. Nothing else was renamed.
- In commit titles, pull request numbers became `Seeed-Solution/retail-vision#N`.
  Commit ids inside messages are unchanged and refer to `retail-vision`.
- 21 of the 164 source commits touched nothing that was kept and were dropped.

## Commit ids

| retail-vision | What it is | Here |
|---|---|---|
| `019f7b545776f609080cb688432221ef340f2a7a` | extraction point; source of the `0.2.0-019f7b54` base images | `1d2ed7161e196ef0a381b2765bd0276830ada637` |
| `aab0a32677f2781f86d17083186a802e6c226636` | tag `vision-base-v0.1.0` | `8d9ca8aa45ad2823c617075e0434efa1344ca63f` |
| `b725207438c0bd527422233f411d244f270847e5` | source of the `0.1.0-b7252074` base images | dropped merge, no equivalent |
| `b7d1b49ed17344a7b78071fb33a2cfea155f8d7b` | its first parent | `6ad937650aa70586e02b215196ed89a0bdae2cfb`, whose 393 files equal those in `b7252074` |

## What stays in retail-vision

- The tag `vision-base-v0.1.0`; existing install commands keep working. No tag was
  copied here.
- Base images `0.1.0-b7252074` and `0.2.0-019f7b54`, and the images built on them.
  They keep naming `Seeed-Solution/retail-vision` as their source and are not
  rebuilt or relabelled.
