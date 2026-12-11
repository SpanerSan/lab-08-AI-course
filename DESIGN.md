# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved or recomputed? | Why |
|---|---|---|
| Fee, seed and learning settings | Saved | Identify the experiment and reject incompatible resumes. |
| Q values | Saved | Preserve learned action values without replay. |
| Visit counts | Saved | Restore each pair's decaying step size. |
| Environment stock and episode day | Saved | Resume at the correct point within an episode. |
| Demand RNG state | Saved | Continue the same demand sequence. |
| Agent RNG state | Saved | Continue the same exploration sequence independently. |
| Total days | Saved | Report cumulative training and validate counts. |
| Format version and checksum | Saved | Reject incompatible and accidentally corrupted files. |
| Shop parameters and legal mask | Recomputed | Deterministically derived from the saved fee and supplied shop. |
| Illegal Q entries | Recomputed | The mask restores negative infinity; JSON stores zero placeholders instead. |
| Current observation | Recomputed | Taken from the restored environment stock. |
| Greedy policy, score, optimum and table hash | Recomputed | Derived from Q and the scoring model when requested. |

Replaying from the initial seed would take time proportional to all previous training days on every resume, rather than just new days. It would also depend on retaining exactly the same simulator, learner and random-number behaviour. Saving both RNG states, visit counts and environment position avoids replay. The update is performed before resetting a truncated episode, exactly as in the supplied reference loop.

## 2. Tools and storage

- Checkpoint: versioned JSON, with a SHA-256 checksum over canonical payload bytes. Unlike pickle it is inspectable and does not execute arbitrary serialized Python objects. The small table makes JSON overhead acceptable. Standard JSON cannot represent infinity, so the constant half-life is encoded as a string and illegal Q entries are restored from the mask. Atomic replacement uses a temporary file in the destination directory.
- Command line: argparse, instead of Click, because it is included in Python and already supports required arguments and subcommands.
- Tests: unittest rather than pytest, to avoid another dependency. Subprocess tests exercise the public CLI; reference-loop tests compare the actual Q arrays.
- Dependency pinning: pip requirements with exact NumPy version, rather than uv.lock, because the only external dependency is NumPy and the package runs directly from the repository root.
- CI: GitHub Actions rather than a manual testing checklist. The push trigger runs the same test command documented for local execution, using Python 3.12.

## 3. Failure behaviour

| Failure | Behaviour | Test |
|---|---|---|
| Missing or truncated checkpoint | Error on stderr, nonzero status | test_errors |
| Invalid days or seed count | Reject before writing | test_errors, test_compare |
| Resume setting mismatch | Reject without replacing checkpoint | test_errors |
| Unsupported checkpoint version | Reject with error | test_errors |
| Wrong learning or episode-boundary behaviour | Detect table difference | test_matches_reference, test_resume_bitwise |
| Incorrect action selection or backup | Detect with instructor checks | test_backup, test_q_learning |

A checksum is not authentication: an attacker who changes the payload and recomputes its checksum can potentially construct a plausible false checkpoint. Authenticating untrusted checkpoints would require a trusted signature or keyed MAC and key management. Concurrent writers to the same path are not coordinated; locking would be needed for that use case.

## 4. AI-use declaration

I used OpenAI ChatGPT as a coding assistant. It inspected the assignment and supplied core module, transferred the Lab 07 learner functions, and generated the package, checkpoint implementation, CLI, tests, dependency pin, GitHub Actions workflow, README and this design document. It also made incremental commits directly to my repository through the GitHub integration. I created the public repository from the instructor's template. The supplied lab08_core.py was retained unchanged. The implementation and documentation were substantially AI-generated, not independently authored by me. The tests are intended to verify the reference loop and resumability; their execution status must be checked separately. I am responsible for reviewing and understanding the submitted code, including why visit counts, both RNG states and the environment position are necessary for exact continuation.
