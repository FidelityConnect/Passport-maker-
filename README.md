# Fidelity Passport Studio

A simple internal tool for processing candidate passport photos in bulk.

## What it does
1. Upload up to 50 photos at once
2. Auto-detects the face and crops to the correct passport template (Kenya, Saudi Arabia, Qatar, UAE, UK)
3. Replaces the background with pure white
4. Applies light auto-enhancement (brightness/contrast/sharpness)
5. Optionally renames files using an uploaded Excel/CSV sheet (columns: `filename`, `name`)
6. Lets you preview everything before downloading
7. Downloads all processed photos as one ZIP

## Running it locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
Then open the local URL Streamlit prints (usually http://localhost:8501).

## Deploying on Render
1. Push this folder to a GitHub repo.
2. On Render, create a new **Web Service** from that repo.
3. Build command: `pip install -r requirements.txt`
4. Start command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
5. Deploy — Render will give you a live URL your team can use directly, no installation needed on their end.

## Notes
- First run downloads a background-removal model (~170MB, one-time, then cached).
- If a photo has no clearly detectable face, it's still background-whitened and enhanced, but not auto-cropped — flagged in the preview so it can be handled manually.
- Rename sheet is optional — without it, files keep their original names (converted to .png).
