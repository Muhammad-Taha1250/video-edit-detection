# Deployment Guide: VideoGuard (`v5_twostage`)

Target architecture for live demo:
- **Frontend (React + Vite):** Vercel
- **API Gateway (Node.js + Express):** Render (Web Service)
- **AI Inference Engine (Flask + Docker, CPU-only):** Render (Docker Web Service)
- **Database (MySQL):** Hosted MySQL (e.g., Aiven Free MySQL or TiDB Cloud Serverless)

```
Vercel Frontend (VITE_API_URL)
   │  HTTPS + CORS (CORS_ORIGIN)
   ▼
Express API on Render (PORT, DB_*, AI_SERVICE_URL)
   │  Multipart POST /analyze + GET /jobs/:id + GET /frames/:id/:file
   ▼
Flask Docker AI Service on Render (MODEL_SET=v5_twostage, THRESHOLD_MODE=balanced, MAX_DURATION_SEC=60)
```

---

## (a) Push Repository to GitHub

The repository's [.gitignore](file:///Users/tahasmacbook/Downloads/frontend%204/.gitignore) excludes external `~/fyp_data`, `node_modules/`, `ai-service/venv/`, `server/uploads/`, `dist/`, all datasets/caches (`ai-service/cache_*/`, `ai-service/dataset/generated*/`, `ai-service/dataset/sources*/`), legacy models, and `ai-service/models/v5_two_stage/fold_models/`, while **explicitly keeping the 28.19 MB of frozen production artifacts committable**:
- `ai-service/models/v5_two_stage/rf_candidate_model.pkl` (`12.61 MB`)
- `ai-service/models/v5_two_stage/cut_detector.joblib` (`7.14 MB`)
- `ai-service/models/v5_two_stage/framedrop_detector.joblib` (`8.44 MB`)
- `ai-service/models/v5_two_stage/thresholds.json` (`155 B`)

Because the largest model file is `12.61 MB` (well under GitHub's `100 MB` file limit), **Git LFS is not required**.

```bash
# 1. Verify large directories are ignored and frozen models are NOT ignored
git check-ignore -v ai-service/venv ai-service/dataset/generated_balanced ai-service/cache_htvd ai-service/models/v5_two_stage/fold_models
git check-ignore -v ai-service/models/v5_two_stage/rf_candidate_model.pkl \
                    ai-service/models/v5_two_stage/thresholds.json \
                    ai-service/models/v5_two_stage/cut_detector.joblib \
                    ai-service/models/v5_two_stage/framedrop_detector.joblib

# 2. Review status (ensure no ~/fyp_data or .mp4/.MOV datasets appear)
git status

# 3. Stage, commit, and push to GitHub
git add -A
git commit -m "Freeze v5_twostage deployment build, docs, and Render/Vercel configs"
git remote add origin https://github.com/<your-username>/<your-repo>.git   # omit if already set
git push -u origin ui-t5
```

---

## (b) Deploy AI Service (Flask, Docker) on Render

1. In Render Dashboard, click **New + -> Web Service** and connect your GitHub repo/branch (`ui-t5`).
2. Configure build settings:
   - **Runtime:** `Docker`
   - **Root Directory:** `ai-service`
   - **Dockerfile Path:** `Dockerfile` (uses CPU-only [requirements-prod.txt](file:///Users/tahasmacbook/Downloads/frontend%204/ai-service/requirements-prod.txt), zero `torch`, copies `service/`, `pipeline/`, and the `28.19 MB` frozen model files from `models/v5_two_stage/`)
   - **Instance Type:** `Free` (`512 MB` RAM, CPU-only)
   - **Health Check Path:** `/health`
3. Set **Environment Variables**:
   - `MODEL_SET` = `v5_twostage`
   - `THRESHOLD_MODE` = `balanced`
   - `MAX_DURATION_SEC` = `60`
   - `MAX_UPLOAD_MB` = `500`
   - `HOST` = `0.0.0.0`
   - `PYTHONUNBUFFERED` = `1`
   *(Render automatically injects `PORT`; [app.py](file:///Users/tahasmacbook/Downloads/frontend%204/ai-service/service/app.py) binds `0.0.0.0:$PORT`.)*
4. Deploy and note the service URL, e.g. `https://videoguard-ai.onrender.com`.

### Free-Tier RAM & Cold-Start Notes
- **Memory budget (`512 MB` limit):** [features_v2.py](file:///Users/tahasmacbook/Downloads/frontend%204/ai-service/pipeline/features_v2.py) downscales uploads to `640x360` and streams frames one-by-one from FFmpeg with `n_jobs=1` and zero PyTorch (`torch_loaded: false`). Measured peak RSS for a full 60 s 1080p clip is **`205.14 MB`** (`< 400 MB`), fitting safely inside Render's `512 MB` RAM limit.
- **60 s cap:** Keep `MAX_DURATION_SEC=60` so uploads stay within free-tier memory and request latency.
- **Cold starts:** Render Free sleeps after 15 minutes of inactivity (~30–60 s spin-up). Wait until `/health` returns `{"models_loaded": true}` before uploading.

---

## (c) Database Setup (MySQL Dependency)

**Requirement:** [server/index.js](file:///Users/tahasmacbook/Downloads/frontend%204/server/index.js) **requires MySQL** for `users`, `videos`, `analysis_results`, `edit_segments`, and `detected_frames` (there is no in-memory DB fallback). For live deployment, provision a free hosted MySQL database such as **Aiven Free MySQL** or **TiDB Cloud Serverless** (~5 min setup).

1. Create a free MySQL instance and copy `DB_HOST`, `DB_PORT`, `DB_USER`, `DB_PASSWORD`, and `DB_NAME` (e.g., `defaultdb` on Aiven).
2. Run the base schema + Phase 2 migration + demo user seed against your hosted DB (replace `defaultdb` if your DB is named `video_edit_detection`):
   ```bash
   # Use your hosted MySQL connection flags (-h, -P, -u, -p)
   # If using a DB name other than video_edit_detection, edit/omit the USE line first:
   sed 's/video_edit_detection/defaultdb/g' server/schema.sql | mysql -h <DB_HOST> -P <DB_PORT> -u <DB_USER> -p<DB_PASSWORD> --ssl-mode=REQUIRED
   sed 's/video_edit_detection/defaultdb/g' server/migrations/002_phase2.sql | mysql -h <DB_HOST> -P <DB_PORT> -u <DB_USER> -p<DB_PASSWORD> --ssl-mode=REQUIRED

   # Seed required default user_id=1 referenced during uploads
   mysql -h <DB_HOST> -P <DB_PORT> -u <DB_USER> -p<DB_PASSWORD> --ssl-mode=REQUIRED defaultdb -e \
     "INSERT IGNORE INTO users (user_id, username, email, password_hash) VALUES (1, 'demo', 'demo@videoguard.local', 'demo');"
   ```
   *(Migrations `003`–`006` run automatically on Express startup.)*

---

## (d) Deploy Express Backend on Render

1. In Render Dashboard, click **New + -> Web Service** using the same GitHub repo.
2. Configure build settings:
   - **Runtime:** `Node` (Node 20+)
   - **Root Directory:** `server`
   - **Build Command:** `npm install`
   - **Start Command:** `npm start`
   - **Health Check Path:** `/api/health`
3. Set **Environment Variables** (example values):
   - `AI_SERVICE_URL` = `https://videoguard-ai.onrender.com` *(exact URL from Step b, no trailing slash)*
   - `CORS_ORIGIN` = `https://videoguard-demo.vercel.app` *(exact Vercel URL from Step e; you can update this after Vercel deploys)*
   - `DB_HOST` = `<your-mysql-host>` (e.g. `mysql-xxxx.aivencloud.com`)
   - `DB_PORT` = `25060`
   - `DB_USER` = `avnadmin`
   - `DB_PASSWORD` = `<your-mysql-password>`
   - `DB_NAME` = `defaultdb`
   - `DB_SSL` = `true`
4. Deploy and note the Express URL, e.g. `https://videoguard-api.onrender.com`.

*How Express talks to remote Flask:* When `AI_SERVICE_URL` is non-local, `server/index.js` automatically sends the uploaded file via `multipart/form-data` (`AbortSignal.timeout(90000)` to tolerate cold start) instead of passing a local disk path. Flask saves it temporarily to `/tmp/videoguard_uploads/` and deletes it right after inference.

---

## (e) Deploy Frontend on Vercel

1. In Vercel Dashboard, click **Add New -> Project** and import your GitHub repo.
2. Configure build settings:
   - **Root Directory:** `.` (repository root)
   - **Framework Preset:** `Vite`
   - **Build Command:** `npm run build`
   - **Output Directory:** `dist`
   - *(SPA routing rewrites are configured in [vercel.json](file:///Users/tahasmacbook/Downloads/frontend%204/vercel.json).)*
3. Set **Environment Variables**:
   - `VITE_API_URL` = `https://videoguard-api.onrender.com` *(Express URL from Step d, no trailing slash)*
4. Deploy, copy your Vercel URL (e.g., `https://videoguard-demo.vercel.app`), and verify `CORS_ORIGIN` on the Render Express service matches it.

---

## Pre-Demo Warm-Up Checklist (2 Minutes Before Presenting)

```bash
curl -fsS https://videoguard-ai.onrender.com/health
curl -fsS https://videoguard-api.onrender.com/api/health
```
Confirm both return `"status": "ok"` and Flask reports `"models_loaded": true, "model_set": "v5_twostage", "default_threshold_mode": "balanced"`. Keep one tab open to avoid Render Free sleeping during Q&A.

---

## Local Demo Fallback (Offline Backup)

If live Wi-Fi or Render Free cold-starts fail during the demo, run all three services locally with one command (requires local MySQL running on port `3306`):

```bash
./scripts/start_all.sh
```

- Opens **Frontend** at `http://localhost:5173`, **Express** at `http://127.0.0.1:4000`, and **Flask (`v5_twostage`, `balanced`, `60 s` cap)** at `http://127.0.0.1:5001`.
- Curated upload clips and expected verdicts live in `~/fyp_data/demo_videos/` (`EXPECTED_VERDICTS.md`).
- Stop everything cleanly afterwards with `./scripts/stop_all.sh`.

