# Hosted personal edition

This branch packages the full OCR studio and classic editor as one container.
The server is intentionally single-user: the original app stores uploads and
recent documents on disk and has no per-user isolation.

## Deploy

Choose a container host with HTTPS and at least 1 GB of memory. With that limit, eleven
pages in a row peaked at 720 MB on ARM, and five at 844 MB with the Intel image, emulated on a Mac. The image uses the ONNX
models, which are downloaded and checked when it is built. Select this branch and let the host build its
Dockerfile. Configure:

- `GLYPHEDIT_PASSWORD`: a strong unique password of at least 16 characters,
  stored as a secret in the hosting platform (never in Git).
- `GLYPHEDIT_ALLOW_WEAK_PASSWORD`: optional explicit opt-in (`1`) to a shorter
  password. Strong passwords are strongly recommended for this public endpoint.
  No username is needed.
- `GLYPHEDIT_PUBLIC_HOST`: the exact hostname of the HTTPS service, without
  scheme, port or path. On Railway, `RAILWAY_PUBLIC_DOMAIN` is also recognized.
- `PORT`: supplied by the host; defaults to 8080.
- Health check path: `/healthz`.

The Docker image enables password-protected hosted mode by default and refuses
to start if the password is missing or too short without explicit opt-in. Use the provider's HTTPS
endpoint, not direct HTTP. Do not publish this as a multi-user service or
share its password. The browser presents a password-only login screen.
Login attempts are rate-limited globally after five failures in five minutes.
The signed session cookie expires after 12 hours or a server restart.
All document routes and static assets require authentication.

After a start the fonts are indexed, which takes up to a minute. `/api/ready` says when
documents can be edited.
After deployment, sign in, open a sample, test OCR and export in iPhone Safari.
`/healthz` only shows that the server runs.

Files are processed on the cloud host and temporarily stored in its container
filesystem. Do not upload sensitive documents unless the host and its data
handling are acceptable to you. Delete documents using the app after exporting.
No persistent volume is configured: redeployment or container replacement
can remove projects. There is no automatic expiry guarantee.

## Local behavior

`sh run.sh` continues to use the original loopback-only configuration. Hosted
settings are not required for local use.

The server image was tested on a Mac with a limit of 1 GB, not under real traffic. Review the third-party
software licenses before distribution and confirm the hosting charges before
starting a paid service.
