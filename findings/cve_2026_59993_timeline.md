# CVE-2026-59993 (GHSA-2xcv-h2pg-m99c) Disclosure & Patch Timeline

**Vulnerability Summary:** Client-side TLS 1.3 `ServerHello` cipher-suite mismatch after `HelloRetryRequest` (`RFC 8446 Sec 4.1.4`) in **h2o/picotls** (evaluated at commit `3b0dfef`), leading to a NULL-pointer dereference denial of service when running as a TLS 1.3 client.

- **CVE ID:** `CVE-2026-59993`
- **GitHub Security Advisory:** `GHSA-2xcv-h2pg-m99c` — https://github.com/h2o/picotls/security/advisories/GHSA-2xcv-h2pg-m99c
- **CVSS v3.1 Score:** `6.5` (Medium) — `CVSS:3.1/AV:N/AC:L/PR:N/UI:R/S:U/C:N/I:N/A:H`
- **Upstream Issue:** https://github.com/h2o/picotls/issues/605 (*"Several TLS 1.3 Implementation Details Diverge from RFC 8446 Requirements"*)
- **Fix Pull Request:** https://github.com/h2o/picotls/pull/608 (*"When running as a client, reject 2nd HRR and also cipher-suite mismatch in 2nd Hello message"*)
- **Merge Commit SHA:** `a06ca417a16f9126808bf5cabe6c5e6e0f16ecae` (short: `a06ca41`)

## Verified Chronological Timeline (UTC, from GitHub API records)

| Date & Time (UTC) | Milestone | Reference |
|---|---|---|
| `2026-06-15T08:41:02Z` | Initial multi-item RFC 8446 non-compliance report filed by Dongliang Zhao (`Zhaodl1`) | Issue `#605` created |
| `2026-06-29T07:02:45Z` | Maintainer Kazuho Oku (`kazuho`) opens fix PR rejecting 2nd HRR and post-HRR cipher-suite mismatch | PR `#608` opened |
| `2026-06-29T07:15:13Z` | Fix PR merged into `h2o/picotls` main branch (`a06ca417a16f9126808bf5cabe6c5e6e0f16ecae`) | PR `#608` merged |
| `2026-06-29T07:19:43Z` | Security advisory `GHSA-2xcv-h2pg-m99c` published (`CVE-2026-59993`, CVSS 3.1 `6.5`) | Advisory published |
| `2026-07-10T16:48:33Z` | Security advisory metadata updated (`CVE-2026-59993` assigned/linked) | Advisory updated |
| `2026-07-15T01:43:49Z` | Parent tracking issue closed after all reported items resolved | Issue `#605` closed |

## Root Cause & RefineFSM Detection Path

1. **Alphabet Representative Construction:** RefineFSM's structured plaintext mutator varied `ServerHello.cipher_suite` (`SH[cs=cs']`) and injected a repeated `HelloRetryRequest` (`HRR_2`) at state `EXPECT_SECOND_SERVER_HELLO`.
2. **State Machine Learning & Temporal Checking:** `decode_server_hello` verified only that the selected cipher suite appeared in the client's offered list, omitting consistency comparison against the preceding HRR's cipher suite (`RFC 8446 Sec 4.1.4`), and shared a `case` branch between `EXPECT_SERVER_HELLO` and `EXPECT_SECOND_SERVER_HELLO`.
3. **Upstream Resolution:** Both defects (Findings `#15` and `#16` in `findings/findings_47.csv`) were confirmed and patched by Kazuho Oku in PR `#608` (`a06ca41`) within 14 days of disclosure, resulting in `CVE-2026-59993`.
