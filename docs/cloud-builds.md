# Building and publishing without the PC

`.github/workflows/android.yml`. The user chose GitHub for the signing key, with their approval of every run (29 Dec 2026).

- **`check`** (main, pull requests, `release/*`): unit tests and an unsigned Play bundle. No secrets, no model files.
- **`publish`** (`release/*` only): waits for the user's approval in GitHub, then builds the signed bundle with the model files and puts it on the
  internal testing track, with the text of `docs/play/release-notes.txt` (at most 500 characters). Other tracks and anything in review stay a separate, explicit step. Bump `versionCode` first; tag `play-<versionCode>` afterwards.

- **`release/dry-*`:** the same job with the real keys and the same approval, but the Play edit is thrown away: nothing is published.
- **`release/promote-*`:** cut from the release branch's version; no build: the bundle already on internal goes to open testing (`beta`), after the same approval.
- **While Google reviews an earlier version the commit fails** (`ERROR_IF_IN_REVIEW`, HTTP 400) and nothing is published. That is on purpose:
  the API's default would cancel the running review. Use a dry run, and publish when the review is over.

## The repository is public
Logs and artifacts can be read by anyone. No APK/AAB is ever an artifact, and the spike build (it holds the collector token) is not built here.

## Set up once (done 29 Dec 2026)
1. GitHub environment `play`: required reviewer = the user, deployment branches = `release/*` only. "Prevent self-review" stays off (one person).
   Free for public repositories; on a private repository with GitHub Free, environment secrets do not exist.
2. Environment secrets: `UPLOAD_STORE_BASE64`, `UPLOAD_STORE_PASSWORD`, `UPLOAD_KEY_PASSWORD`, `PLAY_KEY_JSON`, `METRICS_PROPERTIES` (the text of `metrics.properties`),
   `MODELS_ENDPOINT` (`https://<account>.r2.cloudflarestorage.com/<bucket>`), `MODELS_KEY_ID`, `MODELS_SECRET` (R2 token: Object Read only, this bucket only).
3. The private R2 bucket `my-eyes-app`, for app models only, apart from the training bucket. A file lies at `models/<sha256>/<file name>`.
4. `apps/android-spike/models.sha256`, committed: one `<sha256>  <file name>` line for each model file (`modesty_320`, `cellmap`, `faces_192`, `small_child_112`).
   A new model = upload, new lines here, and the matching `.json` sidecars in the same commit.

## Checked on 29 Dec 2026 (cloud container, not on a GitHub runner)
Unsigned and throwaway-key signed `bundlePlayRelease` pass on Linux without the PC; 209 unit tests pass. The model download works with a temporary read-only R2 key. 31 Dec: main with all four model files builds the same way, 242 tests pass. 
**31 Dec 2026, the first real run:** `release/0.6.8` (versionCode 20) was signed with the real key and published to the internal track from a GitHub runner, without the PC:
4 minutes of checks, the user's approval, 4 minutes of build and upload. versionCode 19 was given to a rehearsal that never ran.
Cloud sessions may not push tags: `v0.6.8` and `play-20` belong on `cac8d59` (head of `release/0.6.8`) and still have to be pushed from the PC.
