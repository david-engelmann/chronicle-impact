# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `0.1.x` | Yes |

## Reporting a Vulnerability

If you discover a security vulnerability in `chronicle-impact` (including memory safety, FFI boundary issues in `chronicle-py`, certificate verification bypasses in `proofmark` integration, or malicious `.dbn.zst` parsing crashes/DoS), please report it privately via GitHub Security Advisories at:

`https://github.com/david-engelmann/chronicle-impact/security/advisories/new`

Please include:
- A clear description of the issue and impact
- Minimal reproduction steps or fixture
- Affected commit SHA, crate/package version, and platform

We aim to acknowledge reports within 72 hours and coordinate a fix before public disclosure. Do not open public issues for unpatched vulnerabilities.
