# Release scripts

These scripts record release candidates and verify the bytes crates.io serves.
They were imported from
[Wireframe at commit 20c5d49](https://github.com/leynos/wireframe/tree/20c5d4914f82bd8579075462a4b7ef0386479609/scripts/release),
which adapted its registry transport and verification modules from
[Netsuke at commit 56d1e0a](https://github.com/leynos/netsuke/tree/56d1e0a224cec931eed9b55948b5f112113aba69/scripts/release).
The release ADR records Chutoro's use of these scripts. The driver checks the
workspace and every packaged manifest against the allowlist, and its
`bootstrap` command selects the next unpublished crate for the one-time manual
upload that Trusted Publishing cannot perform.

| Module                                                   | Role                                                          |
| -------------------------------------------------------- | ------------------------------------------------------------- |
| `crates_io_registry_http`, `crates_io_transport_http`    | Send allowlisted requests and bound the retries               |
| `crates_io_transport_cli`                                | Run a registry probe or archive download                      |
| `crates_io_transport_records`                            | Save the response and bounded retry diagnostics               |
| `release_registry_response`, `release_crates_io_adapter` | Translate registry responses into typed observations          |
| `release_reconcile_crates`, `verify_crates_io_bytes`     | Decide what those observations permit                         |
| `release_digest`, `release_digest_files`                 | Hash files and compare digests                                |
| `workspace_candidate`                                    | Record the packaged archives and bind them to a commit        |
| `release_inventory`                                      | Check the allowlist, workspace, and packaged manifests        |
| `release_workspace_cli`                                  | Run the recorded, surveyed, and verified steps of a release   |
| `release_bootstrap`                                      | Select and drive a one-crate manual first upload              |
| `release_workspace_registry`                             | Read version and archive observations from crates.io          |
| `release_workspace_policy`                               | Plan publication or rehearsal and check archive identity      |
| `rehearsal_report`                                       | Check lading's archive outcomes for every candidate crate     |
| `release_consumer`                                       | Materialize the documented registry consumer and its evidence |
| `release_published_survey`                               | Find the newest published release for the weekly check        |
| `consumer-smoke.sh`, `github-release.sh`                 | Build the consumer from a candidate or crates.io; announce it |

The [release guide](../../docs/releasing-crates.md) describes how these scripts
fit into the release. Run their tests with `make test-release-scripts`. The
modules use Python 3.14.
