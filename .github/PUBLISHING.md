# Publishing kaldi-rust

A merge that changes `dist/SHA256SUMS` on `main` **starts PyPI publication**.
Review the five files and the exact version before merging. Ordinary documentation
changes do not publish. Use Python 3.11+ at the repository root.

## Prepare a release PR

1. Start a `codex/release-*` branch from current main. Review the bullets under
   [Unreleased](../CHANGELOG.md), including compatibility notes. Confirm the
   training run, development WER and alignment tests relevant to this release.
2. Run `python tools/release.py prepare 0.1.0a11` with the intended next version.
   This promotes Unreleased into dated notes, creates a fresh Unreleased section
   and updates Cargo, the lockfile, current installation pins, Colab and MFA CI.
   Use a higher alpha or stable version. Review the diff before building.
3. Build the macOS core with `uv build --wheel --python 3.11 --out-dir dist`.
   Run `tools/build_mfa_macos.sh target/native-NEW dist` with a fresh build
   directory on Apple Silicon. Test the three MFA wheels on Python 3.11–3.13.
   Verify official `mfa version`, `rust-mfa align --help` and real recordings.
4. Stage a Linux core wheel in `dist` for the packaging tests. Use the Linux
   build command in [MFA CI](workflows/mfa-compatibility.yml) with output
   directory `dist`. Run the checks below and commit the five wheels, version
   changes and manifest together. Use `git add -f` for the five new ignored
   wheel paths only. Push the release branch to run [native Linux CI](workflows/build-linux-wheel.yml).
5. Download its `kaldi-rust-linux-x86_64` artifact. Compare its SHA-256 against
   the job log, replace the staged Linux wheel with that artifact, regenerate
   the manifest and repeat the checks. Commit the final binary and manifest.
   Confirm the final branch checks and obtain review before merging.

```sh
set -e
python tools/release.py manifest
python tools/release.py check
python tools/release.py notes
version=$(python tools/release.py version)
python tools/check_release_wheels.py dist/kaldi_rust-"$version"-*.whl
for wheel in dist/kaldi_rust-"$version"-*.whl; do
  python tools/third_party_notices.py --wheel "$wheel"
done
python -m pytest -q tests/test_release.py tests/test_mfa_packaging.py tests/test_parallel_alignment.py
```

## Publication and recovery

The [publishing workflow](workflows/publish-pypi.yml) uses the protected `pypi`
environment. It checks metadata, notices and SHA-256 values, publishes to
[PyPI](https://pypi.org/project/kaldi-rust/), installs the public MFA extra on
Linux, and checks all public file hashes. Only the final job can write repository
contents. It creates a GitHub Release with tag `v<version>` at the workflow commit
and copies the matching changelog entry. Alpha releases are marked as prereleases.

If verification or GitHub publication fails after upload, **re-run failed jobs**
on the same workflow run. Check `python tools/release.py verify-public` from
that exact commit. An existing matching tag and notes are safe to retry.
Investigate conflicting tags or notes without moving a tag. Never replace PyPI
files. If a published file needs a correction, prepare a new version. Manual
dispatch is for a missed upload on the reviewed main commit before publication.
