# Project 1 Learnings: Churn Prediction API

Personal study notes. Not for the public README (keep it in a `docs/` folder or a private note if you prefer).
Format: concept, then the one-line interview version, then where I went wrong.

---

## 1. Core ML concepts

### Imbalanced data and metrics
- Dataset: 73.5% stayed, 26.5% churned. "Always predict no churn" scores 73.5% accuracy with **recall = 0** on churners.
- **Precision** = correct flags / all flags. **Recall** = caught churners / all churners. Say each as a sentence with its denominator.
- **ROC-AUC** measures *ranking* across all thresholds. It is threshold-independent. Precision, recall and F1 depend on the threshold.
- Confusion matrix layout in sklearn: `[[TN, FP], [FN, TP]]`. `.ravel()` gives `tn, fp, fn, tp`.
- Interview line: *"High accuracy, zero recall on the minority class."*

### Threshold
- The model outputs a probability. The threshold turns it into yes/no. Default 0.5 is arbitrary.
- Choosing it is a **business decision** (cost of a discount vs. value of a retained customer).
- Pick it on **out-of-fold predictions from training data**, never the test set. The test set must not inform *any* decision: features, hyperparameters, threshold, model choice.
- The threshold is **learned from data**, so it is saved inside the model artifact, not in `config.py`. Config holds what *I* decide. The artifact holds what *the data* decided.
- Each model needs its **own** threshold (calibration differs; logistic regression 0.364 vs XGBoost 0.349).
- Lowering the threshold: recall up, precision down. At 0.5: precision 0.657 / recall 0.559. At 0.364 (logreg): 0.550 / 0.701.

### Data leakage and train/test discipline
- Leakage = test-set information influencing training. Fitting a scaler/encoder before splitting is the classic case.
- Rule of thumb: **does the step learn something from the data?** (mean, category list, threshold) If yes, it goes after the split, inside the pipeline. Fixed rules (convert text to number, drop ID) can go anywhere.
- Stratified split keeps the churn ratio the same in train and test.
- Cross-validation makes estimates **less noisy**. It does not make a threshold "apply more widely".
- Out-of-fold (OOF) predictions: every training row is predicted by a model that never saw it.

### Model comparison (honest reporting)
- CV ROC-AUC: logistic regression 0.8462 ± 0.0126, XGBoost 0.8465 ± 0.0115. The gap (0.0003) is about 40x smaller than the spread. **They tied.**
- Complex models only win when there is structure a simple one can't capture (non-linear interactions). Here the data is small and mostly additive.
- Never keep whichever hyperparameters score best on the test set. Tune with CV on training data only.
- I shipped XGBoost for headroom and to practice tooling, and said so plainly. That is a defensible answer. Pretending it won is not.

### Pipeline mechanics
- `Pipeline` bundles **preprocessing + model**. Saving the whole pipeline prevents **training-serving skew**.
- `ColumnTransformer` drops unlisted columns by default. Compute `categorical_cols` by exclusion so none are silently lost.
- Check shapes against expectations: 3 numeric + 1 binary + 41 one-hot = 45 features.
- `OneHotEncoder(handle_unknown="ignore")` sets **all dummies to zero** for an unseen category: silent degradation, not an error.
- `predict_proba(X)[:, 1]` is the churn column. Confusing the columns is a classic bug.
- `clone(...)` gives an unfitted copy so two pipelines don't share fitted state.
- Missing values can hide as strings (`" "`), so `info()` showed zero nulls. `TotalCharges` blanks were 11 rows, all `tenure = 0` (new customers).

---

## 2. Engineering concepts

| Concept | Mental model | Key point |
|---|---|---|
| Virtual environment | Separate toolbox per project | **Isolates** packages. `requirements.txt` is what **pins/reproduces** them. Venvs aren't portable, so rebuild them |
| `PATH` / activation | Windows searches `PATH` left to right | Activation prepends `.venv\Scripts\`. Per terminal session |
| Jupyter kernel | The Python process that runs cells | Register the venv kernel or the notebook uses a different environment |
| `src/` layout | Separate shipped code from exploration | Notebooks can't be imported, tested or run in CI |
| `__file__`-based paths | Anchor to where the code sits | Relative paths depend on the **working directory**, not the file |
| Editable install | A link to `src/` | Edits apply immediately. A normal install **copies** code. Installs are per-**environment**, not per-folder |
| Pydantic | Bouncer at the door | Validate at the boundary, then trust the data inside |
| 422 vs 4xx/5xx | Whose fault | 4xx = client, 5xx = server. Bad input must never be a 500 |
| `def` vs `async def` | Thread pool vs event loop | Blocking model call in `async def` stalls every request |
| Docker layers | Cached build steps | One invalidated layer rebuilds everything after it, so install dependencies before copying code |
| `0.0.0.0` | Listen on **all interfaces** | Default `127.0.0.1` accepts only in-container connections. It is not the container's IP |
| `EXPOSE` vs `-p` | Documentation vs publishing | `EXPOSE` opens nothing. `-p host:container` publishes the port |
| Exec-form `CMD` | No shell | `${PORT}` isn't expanded. Use `sh -c` plus `exec` so signals reach uvicorn |
| 12-factor config | Env vars for per-environment values | Paths and ports from env vars, modeling constants in code |
| Health check | "Is the container alive?" | Mine checks the artifact loads, not that inference works (liveness vs readiness) |

### Testing principles
- Test behavior that would hurt if broken **silently**.
- Use tiny hand-made data. Tests must not need the CSV or `model.joblib` (they don't exist on a clean clone or in CI).
- **A test you've never seen fail is a test you can't trust.** Do the deliberate-break exercise:
  - Removing `df.copy()` fails `test_clean_features_does_not_mutate_input`.
  - Changing `>=` to `>` fails the boundary test.
  - Changing `extra="forbid"` to `"ignore"` initially failed **nothing**, which exposed a test passing for the wrong reason (a missing field also causes 422). Fixed with a request that is valid plus one extra field.
- Patch the name where it is **looked up** (`api.predict_one`, not `predict.predict_one`).
- Unit tests check behavior against a spec. They can't tell you the model is good or stays good (drift, bad retrain, bad threshold, leakage).
- On a fresh clone: 9 passed, 1 skipped (the 45-feature test needs the CSV).

---

## 3. Design decisions and alternatives

| Decision | Chosen | Alternatives | Tradeoff |
|---|---|---|---|
| Model | XGBoost (logreg baseline) | Random forest, LightGBM | Tied on AUC. Chosen for headroom and practice |
| Serving | FastAPI | Flask, BentoML, SageMaker | Built-in validation and docs vs managed scaling |
| Config | Plain Python module + env vars | YAML, Pydantic Settings | Simple enough for one project |
| Model in image | Commit 350 KB artifact | Train in build, S3/registry | Simple vs stale-artifact risk, doesn't scale |
| Dependencies | `pip freeze` | pip-tools, Poetry, uv | Reproducible but mixes direct and transitive deps |
| Deploy | Render | Fly.io, AWS/GCP + K8s | Easiest first deploy vs control |
| Validation | `Literal` + `extra="forbid"` | Accept anything the encoder tolerates | Strict means schema updates when categories change |

---

## 4. Things I got wrong (and the correction)

These are the gaps interviewers find. Re-read before interviews.

1. **Pipeline contents.** I said "preprocessing, i.e. clean and encode." Correction: the pipeline holds the **learned** transforms (impute, scale, encode) plus the model. Fixed cleaning happens before it.
2. **Precision mixed up with AUC.** I said "84% of flagged were correct." That was ROC-AUC. Real precision was 209/318 = 65.7%. Say metrics with their denominators.
3. **"A random yes/no would give similar results."** Wrong. A coin flip gives recall about 50% and precision about 27% (the base rate). Better framing: the model ranks well (AUC 0.84), but 0.5 is a conservative operating point.
4. **Venv "freezes" versions.** It isolates. The requirements file pins.
5. **Hard-coded column lists.** The sharp consequence is that new columns are **silently dropped**, not just "dependent on the dataset".
6. **`../data/...` vs `__file__`.** Relative paths fail because they depend on the **working directory**. I'd said "machines differ".
7. **Install scope.** I said it fails "from a different folder". Correct: installs are per **environment**.
8. **Editable install.** The point is removing the edit, reinstall, rerun loop. It's not for testing the install.
9. **`.copy()` test.** The failure is within that one test (mutating the caller's DataFrame), not "the test after it". Pandas 3 copy-on-write does **not** prevent this.
10. **Why a boundary test.** A clearly high probability passes under both `>=` and `>`. Only an input exactly at the threshold tells them apart.
11. **Misspelled field.** Produces **both** a "missing" and an "extra_forbidden" error. The setting is `extra="forbid"`, not `Literal`.
12. **5xx.** Server-side fault, not "the model's side".
13. **Stale model in container.** It wouldn't show up as errors. Predictions just silently differ. Detect with a model version in `/health`, comparing against `metrics.json`, CI builds.
14. **Which files supply runtime content.** Not `Dockerfile` and `.dockerignore` (build instructions). It's `model.joblib` and `requirements-api.txt`.
15. **`0.0.0.0`.** Not the container's IP. It means all interfaces.
16. **`EXPOSE`.** Documentation only.
17. **`docker run -rm`.** Must be `--rm`. A single dash is parsed as `-r -m`.
18. **422 echoing input.** The real risk isn't that the client learns something new. It's that error bodies get stored in client logs and monitoring tools (privacy, GDPR).
19. **Cold start.** The model file is tiny. The bigger costs are importing pandas/sklearn/xgboost and starting the container.
20. **`/health` cost.** The load is tiny. The more relevant free-tier issue is keeping the instance awake. The platform needs the check to route traffic and decide a deploy is ready.
21. **Fresh-clone test counts.** I assumed training tests need files. They use synthetic data, so 9 passed and 1 skipped.

### Git and tooling mistakes (real ones from this project)
- **A test existed locally but was never committed.** `git status` caught it. Always read `git status`.
- **`origin` remote missing in `churn-api`.** The first push came from the `churn-clean` clone. Fix: `git remote add origin ...`, `git fetch`, check `git log --graph` for "ahead" vs "diverged", then `git push -u origin main`. Never force-push to fix it.
- **Worked in the wrong folder** (`churn-clean` vs `churn-api`). Check the prompt path.
- **PowerShell `>` wrote `requirements.txt` as UTF-16.** Git saw it as binary. Re-encode with `Out-File -Encoding utf8`.
- **Duplicate commit messages** and a `master`/`main` mismatch. Cosmetic, but tidy history matters.
- **Pasted terminal output got garbled** when running multiple commands. Run one at a time.

### Habit gaps
- I often **skipped the "predict first" step.** Predicting before running is how mental-model gaps show up.
- I sometimes didn't paste outputs that were requested, so the checks couldn't be confirmed.

---

## 5. Debugging playbook

1. Read the error literally (what exactly does it say, which line).
2. Form a hypothesis **before** asking.
3. Narrow it down with one small command per hypothesis.
4. Examples from this project:
   - Venv not active: `where.exe python` showed no `.venv` path first.
   - `KeyError: 'TotalCharges'`: the fake test data didn't look like real data.
   - `/health` unreachable: port mapping didn't match the port the app was listening on.
   - `origin does not appear to be a git repository`: `git remote -v` is empty.
   - Binary diff on `requirements.txt`: check the first bytes (`255 254` = UTF-16).

---

## 6. Interview Q&A (practice answering out loud)

1. **Why isn't accuracy the headline metric?** Imbalanced classes. Always-no gets 73.5% with zero recall.
2. **How did you choose the threshold, and why not on the test set?** OOF predictions on training data, tied to a business rule. Using the test set would bias the final score.
3. **XGBoost and logistic regression tied. Why ship XGBoost?** Honest answer: headroom, practice, baseline documented. Simpler model is a legitimate choice.
4. **What is training-serving skew and how did you prevent it?** Whole pipeline saved, same `clean_features` code in both paths, threshold stored in the artifact.
5. **Why validate input if the encoder handles unknown categories?** The encoder silently degrades. Validation turns a confident wrong answer into a clear 422.
6. **Why `def` not `async def`?** Blocking CPU-bound call, so a thread pool keeps the server responsive.
7. **How does your Docker build stay fast?** Dependencies before code, so the install layer is cached.
8. **How would you know the deployed model is stale or degrading?** Model version in `/health`, monitoring, metrics tracking. (Project 3.)
9. **What would you do with more time?** Tuning with CV, startup model loading, readiness check, strip `input` from errors, CI, monitoring.
10. **Real-time vs batch scoring?** Batch (nightly) often suffices for retention campaigns. Real-time needs an always-on instance and an SLA.

---

## 7. Command cheat sheet (PowerShell)

```powershell
# environment
python -m venv .venv ; .venv\Scripts\Activate.ps1
where.exe python
pip install -e .                       # editable install
pip freeze | Out-File -Encoding utf8 requirements.txt

# project
python -m churn.train
pytest -v
uvicorn churn.api:app --reload

# docker
docker build -t churn-api .
docker run --rm -p 8000:8000 churn-api
docker run --rm -e PORT=10000 -p 10000:10000 churn-api
docker ps

# git
git status ; git ls-files ; git log --oneline --graph --all -8
git remote -v ; git fetch origin ; git push -u origin main
```

---

## 8. Exam topic mapping (cloud ML certs)

- Train/validation/test splits, leakage, CV, metrics for imbalanced data.
- Threshold selection and calibration.
- Containerizing and deploying a model endpoint; health checks; real-time vs batch inference.
- Reproducibility: pinned dependencies, fixed seeds, artifact versioning.
- Managed equivalents to know: SageMaker endpoints, Vertex AI endpoints, Azure ML online endpoints.

---

## 9. Open items before calling Project 1 done

- [ ] Root route (`/` redirects to `/docs`) with test, pushed
- [ ] `MODEL_CARD.md`
- [ ] CI workflow (tests + Docker build) and passing badge
- [ ] `.env.example`
- [ ] README reviewed, numbers verified against `metrics.json`
- [ ] Delete `churn-clean`
- [ ] Resume bullets using real numbers (test ROC-AUC 0.846, recall 0.719 at threshold 0.349)
