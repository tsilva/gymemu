# External S3 transport

Normal R2 configuration stays unchanged. An operator may explicitly select
`GYMEMU_R2_TRANSPORT=external-s3` and a separately reviewed loopback signing
adapter for an authorized invocation. This mode adds no runner dependency, starts
no service, and grants no access.

Provide a complete environment set for each selected role:

| Role | Prefix | Access placeholder | Secret placeholder |
| --- | --- | --- | --- |
| Models/private artifacts | `GYMEMU_MODELS_R2` | `gymemu_models_access_placeholder` | `gymemu_models_secret_placeholder` |
| Public inference artifacts | `GYMEMU_PUBLIC_R2` | `gymemu_public_access_placeholder` | `gymemu_public_secret_placeholder` |

Each prefix needs `_ENDPOINT_URL`, `_ACCESS_KEY_ID` and `_SECRET_ACCESS_KEY`.
The endpoint must be explicit HTTP loopback at `127.0.0.1`, with a selected
unprivileged port and no path, userinfo, query or fragment. Signing credentials
stay in the separately approved native proxy and trusted adapter; they never
enter the application. Public placeholders are mandatory in this mode.

Set `GYMEMU_R2_ORIGIN_URL` to the public HTTPS R2 account endpoint (32 lowercase
hexadecimal account ID). The selecting host must pin both role signers to that
same upstream account. Each role may use a different local transport address;
existing upload receipts keep the original account endpoint so they can be
retried through either transport. An account change still rejects the receipt.

Missing/invalid settings stop before profile loading, source retrieval or SDK
construction. Roles are not mixed, and failures never use a profile, cached
login or another endpoint. Ordinary standalone mode retains its existing R2
environment/profile behavior.

The actual client still uses SigV4 and its existing path-style S3 configuration,
checksum metadata and bounded retries. The selecting host must provide a
compatible scoped native proxy and signer; a loopback URL alone establishes
neither identity nor access. Review multipart create/part/complete/abort,
conditional writes and read behavior with synthetic actual-client tests before
activation. W&B, Hugging Face, remote job admission and publishing remain
separate transports and authorizations.

Checksum verification accepts equivalent header casing from HTTP intermediaries
and still rejects missing, conflicting or incorrect checksum metadata. Upload
receipts are recorded only after both size and checksum checks succeed.
