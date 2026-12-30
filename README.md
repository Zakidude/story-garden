# Story Garden

An AI story generator built for the BMS College of Engineering AI & ML Skill Lab. It combines a small GPT-style decoder-only Transformer trained on TinyStories with an interactive floral garden interface.

## Team 52 — MEENA

- Sohini Pallapothu
- Rohan R
- Syed Nemathulla Zaki
- Nandu S
- Naveena Thimmol

## Browser edition
The browser edition runs the same trained model locally in a Web Worker using ONNX Runtime Web and an INT8-quantized checkpoint. It does not send story prompts to a remote AI service or require the Dell laptop to be running. The initial model/runtime download is about 34 MB, and generation speed depends on the device. The garden interface is the same as the local app.

To serve it yourself, serve the files in `web/public/` on a static web host with the headers in `web/public/vercel.json`. For production on Vercel, use `web/public` as the deployment directory. Export the model again with `python export_onnx.py` (requires ONNX and ONNX Runtime in addition to the local dependencies). The browser model is in `web/public/model.onnx`.

## Run the app

Install Python and Git, then clone this repository. In the project directory:

```bash
python -m pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:8765 in a browser. On Windows, you can also double-click **Start Story Generator.bat** once the dependencies are installed. Enter a story opening and generate a continuation. Hover over flowers to see them sway and scatter petals.

After installation, inference works offline on CPU (a compatible GPU is optional). The model, tokenizer, and garden assets are included. No external AI API or Colab session is required. The checkpoint here contains the same trained inference weights, without optimizer state. The full resumable training backup is retained separately.

## Model and training

- Architecture: educational decoder-only Transformer, 14,585,856 parameters.
- Dataset: [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories); training expanded from 20,000 to 99,987 stories.
- Training: 29,200 cumulative optimizer updates, using Google Colab T4.
- Full held-out validation loss on the expanded dataset: 1.8171 → 1.5617 → 1.4823.
- Final perplexity: 4.40.
- Decoding: temperature, top-k sampling, repetition penalty and no-repeat four-gram control; a character-aware second candidate can be used when the first misses named characters or repeats them awkwardly. Prefer a complete sentence ending where available.
- Stories come from the trained model, not an external AI service. Candidate selection and sentence-boundary trimming do not guarantee coherent characters, plots, or endings; occasional errors remain.

## Project layout

| File | Purpose |
| --- | --- |
| `app.py` | Flask API and local model inference |
| `index.html` | Interactive garden UI with self-contained visual assets |
| `ministory/` | Model, tokenizer/data preparation and training source |
| `checkpoint_round2/` | Inference weights, tokenizer, evaluation and metrics |
| `Mini_Story_Generator_Final.ipynb` | Training notebook (cleaned outputs; full recovery cell needs the separate full training backup) |
| `test_app.py` | Automated local inference smoke test |
| `web/public/` | Deployable static garden, quantized ONNX model, tokenizer, runtime, and browser worker |
| `export_onnx.py` | Export and verify the quantized model against PyTorch |
| `test_browser.py` | Browser tokenization, live inference and responsive layout test |

Run `python test_app.py` to check model metadata, prompt generation and basic input validation.

This is an educational project; it is not a recreation of Google's Meena chatbot.
