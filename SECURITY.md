# Security policy

## Reporting a vulnerability

If you find a security issue in this repository's code (not in a
third-party dependency — report those upstream), please open a private
report via GitHub's "Report a vulnerability" feature on this repository,
or contact the maintainers directly rather than opening a public issue.

## What this project does and does not claim about security

This project benchmarks **performance and economics** of multi-tenant GPU
serving (LoRA adapter isolation, GPU partitioning/MIG). Per the project's
own mandatory engineering principles (see [CLAUDE.md](CLAUDE.md)):

- **Successful multi-LoRA serving is not evidence of secure multi-tenant
  isolation.** Measuring that adapter A's output differs correctly from
  adapter B's output says nothing about cross-tenant data isolation,
  memory-safety between tenants, or resistance to a malicious co-tenant.
- **MIG partition performance measurements are not evidence of complete
  end-to-end tenant security.**
- Do not cite this project's benchmark results as a security certification
  for any production multi-tenant deployment.

## What must never be committed to this repository

- SSH keys, API credentials, authentication tokens.
- Private IP addresses, internal hostnames.
- Customer information or confidential provider configurations/commercial
  agreements.
- Proprietary GPU IQ commercial-platform code.
- Unapproved/private model checkpoints or training datasets.
- Unsanitized infrastructure logs.

Automated secret scanning and large-file detection run in CI
(`.github/workflows/security.yml`). If a secret is accidentally committed,
treat it as compromised immediately (rotate it) — do not rely on a
force-push/history-rewrite alone to "remove" it.

## Infrastructure disclosure

This project's benchmarks were developed on specific third-party
infrastructure. Per [CLAUDE.md](CLAUDE.md), that infrastructure is not
named or described in public artifacts (results, dashboards, documentation)
beyond generic hardware specifications (GPU model, VRAM, driver/CUDA
version) until the infrastructure owner explicitly authorizes more specific
disclosure.
