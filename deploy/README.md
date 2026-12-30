# Deploying the viewer on a Linux EC2 host

Status: **prepared, not deployed.** Nothing here creates AWS resources. The code changes keep the Mac's behaviour
unchanged; every Linux/EC2 difference is switched on by configuration.

Target: one EC2 instance (Amazon Linux 2023 or Ubuntu 24.04, x86_64) that runs

| service | port (loopback unless noted) | unit |
|---|---|---|
| viewer (FastAPI/uvicorn) + test scheduler + talk-bench tests it launches | 8377 (ALB-facing) | `talkbench-viewer.service` |
| LLM proxy for ai-agent-system (records every call) | 8399 | `talkbench-llm-proxy@8399.service` |
| LLM proxy for the user simulator (optional, waits out 429s) | 8398 | `talkbench-llm-proxy@8398.service` |
| talkdesk-mcp-server, one per domain | 3031 Cedarway, 3034 Harborstone, 3035 Everfield (`deploy/etc/mcp-<name>.env`) | `talkbench-mcp@<name>.service` (or started from the Provision page) |
| ai-agent-system (Quarkus **dev** mode) | 8080 | `ai-agent-system.service` |
| its Postgres ×2, Kafka, RustFS (docker compose) | 5432, 5433, 9092, 9001/9002 | `ai-agent-deps.service` |
| secrets from SSM / Secrets Manager → `.env` files | — | `talkbench-secrets.service` (oneshot) |

## Why systemd and not containers

The viewer is not a self-contained web app: it starts `uv run talk-bench …` in the ai-ds-research checkout as
detached process groups, finds live runs with `ps` + `/proc`, signals them, edits the checkouts' `.env` /
`talkbench.yaml` / sample YAMLs from the Settings page, signs JWTs with the key next to `make_jwt.py`, and starts
MCP servers from the Provision page. In containers all of that needs a shared PID namespace, the checkouts
bind-mounted read-write, uv and both Python projects inside the viewer image — i.e. the host. ai-agent-system
runs in Quarkus dev mode on purpose (the dev profile verifies the local JWT and serves `/dev/llm-calls` for the
LLM calls page), which is a Maven process, not an image. So: services on the host under systemd, and Docker only
for ai-agent-system's stateful dependencies, using that repo's own `docker-compose.yml` (as the Mac does with Podman).

## 1. What tied the viewer to the Mac (inventory) and what changed

| where | Mac-specific thing | now |
|---|---|---|
| `app/main.py` `_live_processes`, `_mcp_processes` | `ps -axo …` (BSD flags) | `ps -A -o …` off macOS (procps-ng); same output format, checked in a Linux container |
| `app/main.py` `_lsof_cwd_stdout` | `lsof` for a process's cwd/stdout | `/proc/<pid>/cwd`, `/proc/<pid>/fd/1` on Linux; lsof elsewhere |
| `app/main.py` `_clone_dir` (Sync) | `cp -c` = APFS clonefile | `cp --reflink=auto -R -p` off macOS (clones on XFS/Btrfs; AL2023's XFS has reflink) |
| `app/main.py` `_uv_bin`, `_child_env` | uv looked up in PATH, `~/.local/bin`, `/opt/homebrew/bin` | `VIEWER_UV` pins it for a service with a bare PATH (Homebrew dirs are skipped when absent) |
| `app/main.py` `SOURCE_REPO_CANDIDATES` | `~/GitHub/ai-ds-research`, `~/Documents/tau2-bench-fork/…` | already overridable: `VIEWER_SOURCE_REPOS` |
| `app/main.py` `LOCAL_AGENT_TOKEN_FILE` | `~/.ai-agent-system-local-jwt/token.jwt` | already overridable: `VIEWER_LOCAL_AGENT_TOKEN_FILE` |
| `app/main.py` `_is_local_platform` | "local platform" = api_base_url on localhost | also the host of `VIEWER_LOCAL_AGENT_API` |
| `app/main.py` `_require_local` / `_is_local_request` (Settings save, Provision/generate, MCP start/stop/check, renew JWT, LLM calls page) | only requests made at localhost on the Mac | `VIEWER_ADMIN_AUTH` = `local` (default, unchanged) / `proxy` / `alb`, see §4; logic in `app/admin_auth.py` |
| `app/static/index.html` | "only on the Mac that runs the viewer (open it at localhost)" | the server's `admin_note` replaces it when another auth mode is on |
| `tools/llm_proxy.py` | binds 127.0.0.1 only; records to `<repo>/data/.llm-calls` | `--host`; pass `--out <VIEWER_DATA_DIR>/.llm-calls` when the data dir is elsewhere |
| `tools/restart_llm_proxy_8399.sh` | Azure resource URL and `~/.config/openssl/p256-first.cnf` hard-coded; `lsof` | `LLM_PROXY_UPSTREAM` / `_PORT` / `_ARGS` / `_OPENSSL_CONF` (env or viewer `.env`); `ss` when no lsof |
| viewer `.env` | `VIEWER_SOURCE_REPOS`, `VIEWER_TEST_OPENSSL_CONF`, `VIEWER_TEST_LOCAL_PROJECT_CONFIG`, `VIEWER_ROUTER_RECORDS` hold `/Users/…` / `~/Documents/…` paths | set per host (the OpenSSL P-256 workaround is for the office network; EC2 should not need it) |
| `tau2_user_sim/` | nothing Mac-specific | — |
| ngrok tunnel to :8377 (outside the repo) | public, no auth | replaced by the ALB (or nginx) with SSO, §4 |

Left as is (portable): `os.killpg` / `start_new_session` process groups, `fcntl` locks, `ps -o etime= -p`
(same on procps), the scheduler thread, all paths under `VIEWER_DATA_DIR`.

Outside this repo, also Mac-specific (fix in their own config on the host):

- ai-agent-system module `.env`: `_DEV_MP_JWT_VERIFY_PUBLICKEY_LOCATION=/Users/…/publicKey.pem`,
  `POSTGRES_SSL_ROOT_CERT=/etc/ssl/cert.pem` (AL2023: `/etc/pki/tls/certs/ca-bundle.crt`, Ubuntu:
  `/etc/ssl/certs/ca-certificates.crt`), Homebrew `JAVA_HOME`.
- `split-talkbench.yaml` is copied by hand into `multi-agent-base-agent/target/classes` and must be copied again
  after every clean build.
- The `ai-agent-server` launch config in ai-ds-research's `.claude/launch.json` (absolute Mac paths): not used on EC2.

## 2. Host prerequisites

- Instance: ~8 vCPU / 32 GB (e.g. m7i.2xlarge) — *estimate*: Quarkus dev + Kafka + 2×Postgres + CPU torch in
  talk-bench. Root volume 30 GB+; a separate gp3 volume (XFS) at `/var/lib/talkbench` for run data (~50 GB today, growing).
- Packages (AL2023): `git procps-ng lsof alsa-lib openssl ca-certificates docker` + the compose plugin,
  `java-25-amazon-corretto-devel` (*verify the package name; JDK 25 is required — Java 21 fails with class version 69*),
  Apache Maven 3.9.x unpacked to `/opt/maven` (the distro Maven may be older). Ubuntu: `procps lsof libasound2t64
  libssl3 ca-certificates docker.io docker-compose-v2` + a JDK 25 build.
- uv in `/opt/talkbench/.local/bin` (`curl -LsSf https://astral.sh/uv/install.sh | sh` as the `talkbench` user);
  uv installs Python 3.12 for talk-bench and the viewer itself.
- The AWS CLI v2 (preinstalled on AL2023) for `sync_secrets.py`.

## 3. Layout and install

```
/opt/talkbench/                      home of the `talkbench` system user
  talkbench-runs-viewer/             this repo
  ai-ds-research/                    talk-bench, talk-bench-talkdesk (+ vendor/tau2-bench)
  ai-agent-system/
/var/lib/talkbench/data/             VIEWER_DATA_DIR (runs, .test_jobs, .llm-calls, .settings_history …)
/var/lib/talkbench/local-jwt/        make_jwt.py, private.pem (from AWS), publicKey.pem, token.jwt
/var/lib/talkbench/secrets/          maven.env (from AWS)
/etc/talkbench/                      viewer.env, llm-proxy-<port>.env, mcp-<name>.env, secrets.map (root-owned, no secrets)
```

```bash
sudo useradd --system --create-home --home-dir /opt/talkbench --shell /bin/bash talkbench
sudo usermod -aG docker talkbench            # only if talkbench should run compose itself; the deps unit runs as root
sudo install -d -o talkbench -g talkbench -m 0750 /var/lib/talkbench/{data,local-jwt,secrets}
# as talkbench: clone the three repos into /opt/talkbench, then
cd ~/talkbench-runs-viewer && uv sync --extra aws
cd ~/ai-ds-research/talk-bench && uv sync && cd ../talk-bench-talkdesk && uv sync
sudo install -d -m 0755 /etc/talkbench
sudo cp deploy/etc/viewer.env deploy/etc/llm-proxy-8399.env /etc/talkbench/
sudo cp deploy/etc/secrets.map.example /etc/talkbench/secrets.map      # then edit names/paths
sudo cp deploy/systemd/*.service /etc/systemd/system/ && sudo systemctl daemon-reload
```

Viewer `.env` on the host (non-secret part; secrets are merged in by `talkbench-secrets`):

```
VIEWER_DATA_DIR=/var/lib/talkbench/data
VIEWER_SOURCE_REPOS=/opt/talkbench/ai-ds-research
VIEWER_UV=/opt/talkbench/.local/bin/uv
VIEWER_LOCAL_AGENT_API=http://localhost:8080
VIEWER_LOCAL_AGENT_TOKEN_FILE=/var/lib/talkbench/local-jwt/token.jwt
VIEWER_LOCAL_LLM_PROXY=http://localhost:8399
VIEWER_ADMIN_AUTH=local,alb
VIEWER_ADMIN_USERS=<e-mails or @domain>
VIEWER_ALB_ARN=<the ALB's ARN>
# optional: VIEWER_TEST_ENV_OPENAI_BASE_URL=http://localhost:8398/openai/v1 (with talkbench-llm-proxy@8398)
```

Start order (systemd dependencies encode it): `talkbench-secrets` → `ai-agent-deps` → `talkbench-llm-proxy@8399`
→ `ai-agent-system` (first start downloads/compiles; `/q/health` answers after ~1.5 min) → `talkbench-mcp@<name>`
→ `talkbench-viewer`.

```bash
sudo systemctl enable --now talkbench-secrets ai-agent-deps talkbench-llm-proxy@8399 ai-agent-system talkbench-viewer
curl -s localhost:8377/api/runs | head -c 200; curl -s localhost:8080/q/health
```

## 4. Access and admin auth (SECURITY REVIEW REQUIRED)

Today the Mac's viewer is public through ngrok without auth, and the admin endpoints answer only localhost. On
EC2 put the whole viewer behind SSO and let named admins use the admin endpoints. `VIEWER_ADMIN_AUTH` (comma list,
any method passing is enough) — implementation in `app/admin_auth.py`, tests of it were run ad hoc, not in CI:

- **`alb` (recommended on AWS).** HTTPS listener with an ACM certificate and an `authenticate-oidc` action
  (Okta/Google/Cognito) in front of the instance's port 8377; the security group of the instance admits 8377
  only from the ALB's security group. The viewer verifies the ES256 signature of `x-amzn-oidc-data` with the
  ALB's public key for its `kid` (from `public-keys.auth.elb.<region>.amazonaws.com`, cached), checks the
  `signer` header equals `VIEWER_ALB_ARN` and that the token has not expired, then looks the `email` claim up in
  `VIEWER_ADMIN_USERS`. Needs PyJWT (`uv sync --extra aws`) and outbound HTTPS to that key endpoint. Set
  `UVICORN_HOST` in `/etc/talkbench/viewer.env` to the instance's private IP.
- **`proxy`.** nginx + oauth2-proxy on the instance (`deploy/nginx/talkbench-viewer.conf`). nginx always
  overwrites `X-Forwarded-Email`; the viewer believes that header only from `VIEWER_TRUSTED_PROXIES` (default
  loopback). uvicorn must run with `--no-proxy-headers` (the unit does), otherwise every admin request is refused
  — fail closed.
- **`local`** (default). Unchanged Mac rule; on EC2 it still admits an SSH tunnel (`ssh -L 8377:localhost:8377`).

For `proxy`/`alb`, a POST/PUT/PATCH/DELETE must also be same-site (Origin, when sent, must match Host;
`Sec-Fetch-Site: cross-site` is refused), because the ALB/oauth2-proxy session cookie rides along on any
request. Points for the review: the allow-list format (`@domain` admits a whole domain), whether `alb` should
also check `iss`/`client` claims, whether non-admin endpoints that start/cancel/delete tests and runs (open to
every viewer user today, as on the Mac) should be admin-only too, and key-endpoint reachability.

## 5. Secrets (SSM Parameter Store / Secrets Manager)

No secret goes into git or into a systemd unit. `deploy/sync_secrets.py` (oneshot at boot, re-run after
rotation) reads `/etc/talkbench/secrets.map` and merges values into the files each component already reads:
the viewer `.env`, `talk-bench/.env`, `talk-bench-talkdesk/.env`, ai-agent-system's root and module `.env`,
`maven.env`, and whole files such as `local-jwt/private.pem` and Talkdesk `oauthclient*.json` (mode 0600,
atomic, other lines kept; `--dry-run` lists key names only). The instance role needs read access to exactly
those parameters/secrets (`ssm:GetParametersByPath`, `ssm:GetParameter`, `kms:Decrypt` on their key,
`secretsmanager:GetSecretValue`) — nothing else.

Keep secrets out of the viewer unit's environment: tests inherit the viewer's pre-`.env` environment, so a
key there would override the checkouts' own `.env`. That is why the viewer unit's EnvironmentFile holds only
`UVICORN_HOST`/`UVICORN_PORT`.

The Settings page still edits `.env` files on the host; a key also kept in AWS is overwritten again at the next
`sync_secrets.py` run — change those in AWS.

## 6. ai-agent-system, its JWT, the LLM proxy and the MCP server

- **Build:** JDK 25, Maven 3.9, Quarkus 3.40. The build needs Talkdesk's Nexus (`settings.xml` server `td`,
  `REGISTRY_USERNAME`/`REGISTRY_PASSWORD` → `maven.env`); reachable from EC2 only with network access to Nexus
  (VPN/peering). Otherwise copy `~/.m2/repository` (~1.8 GB) and set `MAVEN_ARGS=-o` in the unit. A Mac's
  repository lacks the Linux native jars (e.g. `brotli4j:native-linux-x86_64`), so offline fails on a fresh Linux
  host; the first EC2 host (Dec 2026) uses a drop-in instead — a settings file mirroring `*` to Maven Central
  (`MAVEN_SETTINGS`) plus `-nsu -Daether.enhancedLocalRepository.trackingFilename=some_dummy_file_name` in
  `MAVEN_ARGS`, so the copied internal artifacts resolve and only public ones are downloaded.
  The unit's `ExecStartPre` runs `process-classes -am` first: dev mode with `-pl` finds the sibling modules' beans
  only through their `target/classes/META-INF/jandex.idx`.
- **No Docker for Quarkus Dev Services:** `talkbench` is not in the `docker` group (root-equivalent), so set
  `QUARKUS_OBSERVABILITY_ENABLED=false` and `QUARKUS_DEVSERVICES_ENABLED=false` in a drop-in — otherwise startup
  fails on `grafana.endpoint`, which the Grafana LGTM dev service supplies on the Mac.
  The `api-gw` stub image is in Talkdesk's registry and is not started (dev mode does not need it).
- **Module `.env` on the host:** `OPENAI_API_BASE=http://127.0.0.1:8399/` (through the proxy, as on the Mac),
  `_DEV_MP_JWT_VERIFY_PUBLICKEY_LOCATION=/var/lib/talkbench/local-jwt/publicKey.pem`, `_ALGORITHM=RS256`,
  `_ISSUER=https://local.ai-agent-system.dev`, `_AUDIENCES=ai-agent-platform`, `POSTGRES_SSL_ROOT_CERT=<distro CA bundle>`,
  `KAFKA_HOST=localhost:9092`, `SPLIT_IO_LOCALHOST_SPLIT_FILE` → the split file (copy it after each clean build).
- **JWT:** `make_jwt.py` (only needs `pyjwt[crypto]`; the viewer runs it with talk-bench-talkdesk's venv or
  `uv run --with pyjwt[crypto]`) signs RS256, `iss`/`aud` as above, `aid`/`sub` = account id, 30 days. Put
  `make_jwt.py` and `publicKey.pem` in `/var/lib/talkbench/local-jwt/`, `private.pem` from AWS; the viewer re-signs
  `token.jwt` when it has <1 h left. Generate a **new** key pair for the EC2 host rather than copying the Mac's.
- **LLM proxy:** `talkbench-llm-proxy@8399` with `LLM_PROXY_UPSTREAM` = the Azure OpenAI resource; it holds no
  key (the caller's passes through, never written) and records to `/var/lib/talkbench/data/.llm-calls`, where the
  viewer's LLM call views read. On the Mac 8399 currently chains to an 8398 proxy; do the same with a second instance
  if wanted. The OpenSSL P-256 workaround should not be needed on EC2.
- **Local Postgres/RustFS credentials** are only used between ai-agent-system and its own containers: generate new
  ones on the host (both `.env` files take the same values) instead of copying the Mac's.
- **Agent systems and the LLM calls page on a fresh platform:** the database starts empty. The task-fix loop's
  `local_init.py` (MCP record + empty agent system) and `staged_deploy_multi.py <template> <sid> <mid> <name> 99`
  (with talk-bench-talkdesk's venv, `TD_API`, `TALKDESK_BEARER_TOKEN_FILE`, `TALKDESK_ACCOUNT_ID`,
  `TALKDESK_MCP_URL=http://localhost:<mcp port>`) recreate one from a deployed template; Run test then lists it.
  The LLM calls page's runtime models and per-call choices live in `~/.ai-agent-system-local/llm-calls.json` of
  the service user (read at platform start; it names key variables such as `BASETEN_API_KEY`, never keys).
  The page checks every model with one real request (keys read from the platform's
  `virtual-agent-fulfillment-server-quarkus/.env` in `VIEWER_AI_AGENT_SYSTEM_DIR`, default the viewer checkout's
  sibling `ai-agent-system`) and offers only the ones that answer. Anyone can pick models and add a Baseten
  model; other endpoints (a local vLLM / Ollama server, ...) and removing models need an admin (the SSH tunnel).
- **Harborstone and Everfield agents** (Talkdesk and ElevenLabs): `talk-bench-talkdesk/docs/hosted-agents-runbook.md` in ai-ds-research.
- **MCP server:** for the local ai-agent-system a plain `http://localhost:<port>` works (the platform's SSRF guard
  does not apply to MCP URLs). For the cloud Talkdesk platforms (QA/STG) the MCP URL must be public: keep
  `--ngrok` (`NGROK_AUTHTOKEN`), or publish it through the ALB on its own host/path **without** OIDC but with
  `TALKBENCH_MCP_TOKEN` bearer auth — the URL is baked in at `talkdesk-agent provision`.
- **talk-bench:** Python 3.12 via uv, torch CPU wheels from the pytorch-cpu index, the speechbrain model in
  `pretrained_models/` (copy it or let it download), Azure Speech SDK needs `alsa-lib`/`libasound2` + OpenSSL.

## 6b. Keeping the checkouts current

`deploy/repo_sync.py` fast-forwards each checkout to its upstream branch: fetch, then `--ff-only`. Uncommitted
local edits stay: untouched files are left alone; edits to files the update also changes are carried over with
`--autostash` only after `git merge-tree` shows they merge cleanly. Local commits, a conflicting carry-over or an
untracked file in the way → that checkout is skipped and reported, never forced.

- **EC2:** `talkbench-repo-sync.timer` (every 10 min) runs it for the viewer, ai-ds-research and ai-agent-system as
  `talkbench`, then restarts what changed: the viewer for `app/`/deps, `talkbench-llm-proxy@*` for the proxy,
  `talkbench-mcp@*` for talk-bench code, `ai-agent-system` for any change there (dev-mode hot reload is not dependable
  across many commits). Restarts that would cut a running test (MCP, proxy, platform) wait for the next run.
  Status and deferred restarts: `/var/lib/talkbench/repo-sync.json`; log: `journalctl -u talkbench-repo-sync`.
  The private Talkdesk repos need GitHub read access: a token in talkbench's git credential store
  (`git config --global credential.https://github.com.helper "store --file=/opt/talkbench/.config/git/credentials"`,
  file mode 600, line `https://x-access-token:<token>@github.com`). Replace it there when the token changes.
  The systemd units themselves are not reinstalled automatically: after a change in `deploy/systemd/`, copy and
  `systemctl daemon-reload` by hand.
- **Mac:** `deploy/launchd/com.talkbench.repo-sync.plist` (every 15 min, no restarts, a notification when a checkout
  is skipped); log `~/Library/Logs/talkbench-repo-sync.log`. The Mac viewer still needs a manual restart after an
  update that touches `app/`.

## 7. Still to do by hand

1. AWS account/VPC choice, the instance (+ instance profile/IAM role with the read-only secret permissions above),
   EBS data volume, and an ALB with an ACM certificate + OIDC app registration (Okta/IT) — or nginx + oauth2-proxy.
2. Security groups: 8377 from the ALB only; nothing else inbound (SSH via SSM Session Manager preferably). Note that
   compose publishes Postgres/Kafka/RustFS on 0.0.0.0 by default — keep them closed in the SG, or add a compose
   override binding them to 127.0.0.1.
3. **Security review** of `app/admin_auth.py`, the ALB/OIDC setup and the admin allow-list (§4).
4. Create the SSM parameters / Secrets Manager secrets named in `secrets.map`, then rotate the keys that lived on the
   Mac and are moving (Azure, ElevenLabs, Talkdesk OAuth clients, ngrok) if policy requires.
5. Network access to Talkdesk Nexus for the Maven build (or an offline `~/.m2` copy), and to the internal registry if
   the api-gw stub is ever needed.
6. Data migration: `rsync -a` the Mac's `data/` (dotfiles included: stars, notes, deleted runs, schedules, test
   jobs, settings history, `.llm-calls`) to `/var/lib/talkbench/data`. Old test jobs and run configs keep Mac paths
   (`/Users/…`): browsing works, *Resume* of a run started on the Mac does not.
7. The uncommitted local fixes this setup relies on must be committed/pushed in their repos before cloning on EC2
   (e.g. talkdesk-mcp-server's MCP protocol-version change in `server.py`, the split file), and ai-agent-system's
   `/dev/llm-calls` endpoint must be in the checked-out branch.
8. Decide who replaces the public ngrok link for reviewers (SSO accounts), and turn the Mac viewer/ngrok off after the
   switch so two schedulers don't run the same scheduled tests.
9. Access with no public IP and no VPN route: an EC2 Instance Connect Endpoint in the VPC and
   `ssh -o ProxyCommand="aws ec2-instance-connect open-tunnel --instance-id <id> --instance-connect-endpoint-id <eice>" ec2-user@<id>`
   (SG: tcp 22 from the endpoint's SG); `-L 8377:localhost:8377` to open the viewer.
10. First boot checks: `systemctl status talkbench-*`, `journalctl -u ai-agent-system -f`, the Run test page's local
   platform status (platform / token / proxy / MCP rows), one short local test, then the LLM calls page as an admin.
