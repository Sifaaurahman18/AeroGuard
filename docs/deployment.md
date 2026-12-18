# Deployment

AeroGuard runs on CPU and needs no paid services or API keys. Model bundles are in `models/`.

## Free public hosting of the dashboard: Streamlit Community Cloud

1. Push the repository to a **public** GitHub repository (models are in the package).
2. Sign in at <https://share.streamlit.io> with GitHub and choose **Create app**.
3. Repository: your repository; branch: `main`; main file: `app/streamlit_app.py`.
4. Under advanced settings, choose Python 3.12. Dependencies come from `requirements.txt`, which
   also installs the `aeroguard` package (the final `.` line).

Resources on the free tier are limited and apps sleep when unused. The first prediction after a
wake-up is slower while PyTorch loads.

## Running the API on a server

```bash
pip install -r requirements.txt
uvicorn api.main:app --host 0.0.0.0 --port 8000 --workers 1
```

- `AEROGUARD_MODELS_DIR` points to another bundle directory if needed.
- Uploads are limited to 20 MB and 200,000 rows.
- The API has no authentication or rate limiting. Put it behind a reverse proxy that provides
  these before exposing it to the internet.

## Tested environments

| Environment | Python | numpy | pandas | scikit-learn | torch | Result |
|---|---|---|---|---|---|---|
| Development (conda) | 3.12 | 2.5.5 | 3.1.2 | 1.10.0 | 2.15.0 | full test suite |
| Minimum versions (installed wheel) | 3.12 | 1.26.4 | 2.2.3 | 1.6.1 | 2.4.1 | 45 core tests pass |

Predictions agreed between the two environments to within 4e-6 cycles. The Colab notebook was
executed end to end locally. It has not yet been run on Google Colab itself.

## Security notes

- Shipped models use a pickle-free format (D009). Loading a legacy `.joblib` bundle still uses
  pickle: never load one from an untrusted source.
- The API and dashboard never accept model uploads.
