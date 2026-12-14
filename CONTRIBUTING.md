# Contributing

We welcome focused contributions to the SWE-KERNEL-BENCH harness. Follow the
installation and CPU test instructions in [README.md](README.md).

Use the [issue tracker](https://github.com/IBM/swe-kernel-bench-harness/issues)
to discuss bugs and substantial changes. Report vulnerabilities privately as
described in [SECURITY.md](SECURITY.md).

1. Fork the repository and create a branch for your change.
2. Follow the existing code style and keep the change focused.
3. Run affected tests and update relevant documentation.
4. Sign off each commit.
5. Open a [pull request](https://github.com/IBM/swe-kernel-bench-harness/pulls)
   describing the problem, change and validation.

A maintainer reviews changes before merge. Public CPU CI uses Python 3.11;
Travis execution also requires enabled integration and available build credits.

## Developer Certificate of Origin

Each commit must include a sign-off confirming acceptance of the
[Developer Certificate of Origin 1.1](https://developercertificate.org/).
Use `git commit -s` with your configured name and email:

```text
Signed-off-by: Your Name <your.email@example.com>
```

## Licenses and measurement identity

Original harness software follows [Apache-2.0](LICENSE). Preserve existing
copyright notices, licenses and attribution. Include appropriate copyright and
SPDX notices in new source files.

Changes to timing or correctness code can change the evaluator fingerprint.
Preserve staged worker bytes during packaging-only changes, and validate
measurement changes against the applicable protocol. Keep fixes in the shared
harness or shared result policy.

Follow the [Code of Conduct](CODE_OF_CONDUCT.md) in project discussions.
