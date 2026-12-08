## What does this PR change?

<!-- One or two sentences. -->

## Which track(s) does this affect?

<!-- A-P, or "none (infra/tooling)" -->

## Scientific-integrity checklist

- [ ] No measured data was fabricated, interpolated, or silently replaced.
- [ ] Any new benchmark result includes a `known_limitations` list in its
      manifest and, if historical, a `LIMITATIONS.md`.
- [ ] If this PR claims a performance improvement or regression, it
      specifies the experiment profile (`smoke`/`development`/`research`/
      `endurance`) that produced the evidence.
- [ ] If this PR claims a bottleneck was identified, it is backed by
      profiling evidence (Nsight Systems/Compute or equivalent), not
      wall-clock timing alone.
- [ ] If this PR touches a correctness-sensitive model/serving adapter, it
      includes or references a Track A correctness check.
- [ ] No secrets, internal hostnames/IPs, customer data, or confidential
      infrastructure details are included.
- [ ] New third-party code/datasets are reflected in `NOTICE` with correct
      license information.

## Reproduction

<!-- Exact command(s) to reproduce any new result. -->
