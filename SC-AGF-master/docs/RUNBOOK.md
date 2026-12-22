# IntelliFusionGuard Operations & Disaster Recovery Runbook

## 1. Readiness & Health Probes
- **Liveness:** `GET /health/live` -> HTTP `200` when the FastAPI process is responsive.
- **Readiness:** `GET /health/ready` -> HTTP `200` only when DB connectivity passes and at least one active model in `models/registry.json` is loaded and SHA-256 verified. Returns HTTP `503` otherwise.

## 2. Model Promotion & Rollback
1. Train & calibrate offline (`ifg-train`), inspect `results/compare.json` and calibration ECE/Brier.
2. Register candidate in `models/registry.json` with `"shadow": true` to score live traffic silently without altering user verdicts.
3. Promote by updating `"active": true, "shadow": false` on the candidate and keeping the prior champion entry inactive.
4. **Instant Rollback (< 1 min):** Flip `"active": true` back to the prior champion `run_id` in `models/registry.json` and restart API pods (`docker compose restart api`).

## 3. Database Backup & Restore
- **PostgreSQL:**
  - Backup: `pg_dump -U ifg -Fc intellifusionguard > backup_$(date +%Y%m%d).dump`
  - Restore: `pg_restore -U ifg -d intellifusionguard --clean --if-exists backup_YYYYMMDD.dump`
- **SQLite (dev):** Use `.backup` command (`sqlite3 data/app.db ".backup data/app_backup.db"`) so WAL frames are flushed safely.

## 4. Secret Rotation
1. Generate a new ≥32-char secret key (`python -c "import secrets; print(secrets.token_hex(32))"`).
2. Update `IFG_SECRET_KEY` in the secret manager / `.env` and restart API containers (existing browser sessions sign in again cleanly).

## 5. Feedback Promotion Workflow
1. Reviewers adjudicate pending reports in the **Review** tab (or `POST /api/v1/admin/feedback/{id}/review`).
2. Export accepted items: `ifg-promote-feedback --tag cand_YYYYMMDD`.
3. Validate combined dataset (`ifg-validate-data`) before launching offline retrain (`ifg-train`).
