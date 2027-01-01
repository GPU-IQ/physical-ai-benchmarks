# GPU-IQ | Robot-side inference policy
Architecture decision 01 / Proposed interface / 31 December 2026

**Product thesis.** A robot manufacturer should be able to change inference providers without rewriting the behavior that governs observation freshness, fallback and task completion. GPU-IQ owns that software and the evidence needed to configure it. The robot OEM defines permissible behaviors and retains authority over actuation.

## Ownership boundary

| Owner | Responsibility |
|---|---|
| Robot OEM | Motion controller, independent safety functions, approved modes, fallback and task criteria |
| GPU-IQ SDK | Local vs remote eligibility, authorized service class, observation lifecycle, return validation and task outcome accounting |
| Operator and AI Grid partners | Site and accelerator selection, admission, scheduling, failover, network policy and metering |
| Hardware integrator | Qualified server profiles, firmware, thermals, power, isolation and reproducible builds |

NVIDIA describes intent-aware routing in [AI Grid](https://www.nvidia.com/en-eu/glossary/ai-grid/) and identifies [control plane partners](https://blogs.nvidia.com/blog/telecom-ai-grids-inference/). Use an operator-supported interface. This proposal assumes no specific NVIDIA API or endorsement.

## One request

1. Capture both views and state together. Assign a session epoch, observation sequence, task ID and local monotonic capture time. Verify the OEM policy allows disclosure and remote execution.
2. Reserve time for local validation and fallback. Use measured end-to-end latency by service class, payload and load. If the predicted tail exceeds remaining time, decline offload. Unknown health or an unqualified model fails closed to the OEM policy.
3. Send one authenticated, tenant-scoped request with a relative expiry, model digest, preprocessing and action schema versions, observation digest, allowed region and service class. The provider may decline. Never compare monotonic timestamps across hosts.
4. Accept a reply once only. Check identity, epoch, sequence, model, current state, local age, finite values, dimensions, units and gripper convention. A newer observation can invalidate an older result before expiry. Reject stale or mismatched replies. Only the local OEM controller may authorize execution.
5. Record rejection reason, on-time actions used, task outcome, energy, cost and provider route. Keep raw camera data off by default. No delayed retry after expiry.

## Qualification plan

Use a common protocol with separately qualified deployments. Begin with the current RTX PRO 6000 reference. Request access through the SI to a single AMD Instinct MI300X or MI325X. [AMD's ROCm vLLM documentation](https://rocm.docs.amd.com/en/docs-7.2.2/how-to/rocm-for-ai/inference/benchmark-docker/vllm.html) covers the runtime. The custom OpenVLA-OFT implementation requires independent testing. Never infer AMD support within a particular operator grid.

- Match model and component hashes, views, state, tokens, masks, action denormalization and gripper decisions. Test reordered mixed-robot batches for leakage and report continuous action errors by horizon.
- Run the same paired LIBERO initial states under controlled delay, jitter, outage and overload. Advance simulation while responses are pending. Separate policy-imposed idle time from stale-action effects. Keep the 150 ms replay target exploratory.
- Compare local-only, fixed remote and adaptive policies on Orin Nano and Thor. Measure total robot energy including radios and encoding. Hold task mix and network traces constant across providers.
- Compare cost per successful task including retries, idle infrastructure and network service. Report task success and uncertainty beside energy, latency and cost. Require OEM review before physical deployment.

## Partner pilot

SI provides matched hardware access and measured wall power. Telco supplies service class definitions, a test endpoint and path telemetry. Robotics partner supplies task deadlines and permitted fallback. Initial deployment runs in shadow mode with no actuator authority. No external service or partner integration is assumed.
