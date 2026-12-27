# Deploying on Vercel

One Vercel project runs two container services on one domain, plus a hosted PostgreSQL database.
`vercel.json` defines the services, the routing and the private link between them.

| Service | Image | Role | Public paths |
| --- | --- | --- | --- |
| `api` | `Dockerfile.api` | FastAPI over the stored results, with the recorded clip baked in | `/api/*`, `/docs`, `/openapi.json` |
| `dashboard` | `Dockerfile.dashboard` | Streamlit, small image without the video or PyTorch | everything else |

The dashboard owns no data: every count and image comes from the API.
It reaches the API through a Vercel service binding, which sets `API_BASE_URL` automatically.

Vercel functions have no volume and stop when idle, so three things live outside the running containers:

- Rows live in PostgreSQL.
- The 659 MB clip is downloaded into the API image at build time by `scripts/bootstrap_dataset.py`, which fails the build if the size or SHA-256 prefix is wrong.
- The evidence frames of the verified run are committed under `seeds/evidence`.

The detection worker is not deployed.
A full CPU pass takes hours and a function may run for minutes, so the deployment serves the results of a run that was verified locally.

## First deployment

### 1. Import the repository

In Vercel, choose Add New, Project, and import the GitHub repository with the root directory unchanged.
The framework preset must be **Services**.
Do not set a `PORT` variable: both containers listen on Vercel's default port 80.

### 2. Attach PostgreSQL

Add a Postgres database to the project from the Storage tab, for example Neon.
The API needs its connection string in `DATABASE_URL`.
Neon sets that name itself; for another provider, add the variable by hand.
A plain `postgres://` or `postgresql://` URL works, because `app/config.py` adds the driver name.

### 3. Load the verified results

Run this once, from the machine that holds the processed local database, against the new empty database.
Use the direct (unpooled) connection string, which Neon calls `DATABASE_URL_UNPOOLED`.

```bash
pg_dump -d flytbase_analyst --no-owner --no-acl | psql "<direct connection string>" -v ON_ERROR_STOP=1 --single-transaction
```

It copies the schema, the video index, the captions and the patrol runs, about 60 MB.
If any statement fails, nothing is written.

### 4. Set the optional variables

| Variable | Effect |
| --- | --- |
| `OPENROUTER_API_KEY` | Enables the LLM assistant and LLM perception. Without it both use the deterministic path. |
| `LLM_MODEL`, `VISION_MODEL` | Override the default models. |

Redeploy after changing any variable.

## Checks after a deployment

```bash
curl https://<domain>/api/health
curl https://<domain>/api/ready
curl https://<domain>/api/videos
```

`/api/ready` fails until `DATABASE_URL` is set, and `/api/videos` must list one video.
Then open the dashboard and look at Video intelligence and Rule events, which load frames from the clip and from `seeds/evidence`.

## Later changes

Containers do not run migrations at start, so several instances never race to change the schema.
Apply a new migration before deploying the code that needs it:

```bash
DATABASE_URL="<direct connection string>" .venv/bin/alembic upgrade head
```

`POST /api/videos/{id}/process` only queues a job in PostgreSQL.
To run it, start the worker on a machine that has the dataset, the weights and the `inference` extra:

```bash
DATABASE_URL="<direct connection string>" .venv/bin/python -m app.worker --once
```

A new successful job replaces the previous result set, so copy its evidence JPEGs from `artifacts/evidence` to `seeds/evidence`, commit them and redeploy.

## Limits

- Container functions and Services are in beta on Vercel.
- Both images are larger than the standard function size and rely on Vercel's large functions beta (up to 5 GB). New projects have it by default; for an existing project set `VERCEL_SUPPORT_LARGE_FUNCTIONS=1`.
- A function stops after 5 idle minutes in production, so the first visit after a quiet period is slower.
- Streamlit keeps a WebSocket open, and Vercel closes it at the function's maximum duration (300 s by default). The page reconnects by itself, but if it reaches a different instance, the assistant's chat history and an unfinished live patrol start again.
- A response may not exceed 4.5 MB.
- The public API has no authentication. It serves footage from a public research dataset. Do not register private footage on this deployment.
