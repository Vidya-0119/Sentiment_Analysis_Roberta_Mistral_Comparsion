# README
This folder contains scripts and files for training various models including Llama2-7b, Llama2-13b, Llama3-8b, and Mistral-7b. The process includes adjusting the `class_names` list according to the dataset you are using and optionally adding the `model_name` if you want to push your model to the Huggingface Hub.

## Files and Directories

1. `train_llama_7b.py`
2. `train_llama_13b.py`
3. `train_llama_8b.py`
4. `train_mistral_7b.py`
5. `test.py`

## Instructions

### 1. Adjust the `class_names` List

Before running the training scripts, ensure that the `class_names` list in each script matches the classes in your dataset. This list defines the output labels for the model.

### 2. Adding `model_name`

If you intend to push your model to the Huggingface Hub, you need to specify the `model_name`. This can be added in the script where the model is defined or in the `test.py` script.

### Training Scripts

Each script is designed to train a specific model:

- `train_llama2_7b.py`: Script to train the Llama2-7b model.
- `train_llama2_13b.py`: Script to train the Llama2-13b model.
- `train_llama3_8b.py`: Script to train the Llama3-8b model.
- `train_mistral_7b.py`: Script to train the Mistral-7b model.

### Testing and Generating Output

The `test.py` script will load the trained model and create a CSV file with the output labels. This is useful for evaluating the model's performance on your test dataset.

#### Example Usage

1. **Train a Model:**
   ```bash
   python train_llama2_7b.py
   ```

2. **Test the Model and Generate CSV:**
   ```bash
   python test.py
   ```

### Pushing to Huggingface Hub

If you want to push your model to the Huggingface Hub, ensure you have set the `model_name` in the scripts and follow these steps:

1. Install the Huggingface CLI tool:
   ```bash
   pip install huggingface_hub
   ```

2. Log in to your Huggingface account:
   ```bash
   huggingface-cli login
   ```

3. Push your model to the hub

Ensure your `model_name` is unique and descriptive to avoid conflicts with existing models.

## Text Sentiment Analysis

`sentiment_analysis.py` adds text sentiment predictions to MIntRec-1 and MIntRec-2 TSV files. It uses a pretrained Hugging Face three-class sentiment model and writes CSV files with `sentiment` and `sentiment_score` columns.

```bash
python Phase-1/Textual-LLM/sentiment_analysis.py
```

To keep TSV output instead of the default CSV format:

```bash
python Phase-1/Textual-LLM/sentiment_analysis.py --output-format tsv
```

Useful options:

```bash
# CPU smoke test on five rows per file
python Phase-1/Textual-LLM/sentiment_analysis.py --limit 5 --variant original --dataset all

# Process MIntRec-1 debiased data only
python Phase-1/Textual-LLM/sentiment_analysis.py --variant debiased --dataset m1

# Process MIntRec-2 on a GPU
python Phase-1/Textual-LLM/sentiment_analysis.py --variant all --dataset m2 --device 0
```

## Llama Text Sentiment Analysis

`llama_sentiment_analysis.py` prompts a Llama checkpoint to output one sentiment label:
`positive`, `negative`, or `neutral`. The output column is `llama_sentiment`.

For a merged fine-tuned checkpoint:

```bash
python Phase-1/Textual-LLM/llama_sentiment_analysis.py --model C:\models\llama-mintrec
```

For a LoRA/PEFT adapter directory:

```bash
python Phase-1/Textual-LLM/llama_sentiment_analysis.py ^
  --model C:\models\llama-mintrec-adapter ^
  --base-model meta-llama/Llama-2-7b-hf
```

Use `--limit 5` for a smoke test and `--no-4bit` only if the model should be loaded without 4-bit quantization.

## Running Mistral and LLaMA on CPU with Ollama

`ollama_sentiment_analysis.py` can run either model through an already-installed local Ollama service. It does not install Ollama or download model weights automatically. For a small CPU test, use one model per run:

```bash
# Run after Ollama and the Mistral model are installed
python Phase-1/Textual-LLM/ollama_sentiment_analysis.py --model mistral:7b-instruct --sentiment-column mistral_sentiment --model-output-name mistral --variant original --dataset m1 --limit 5

# Run separately after Ollama and the LLaMA model are installed
python Phase-1/Textual-LLM/ollama_sentiment_analysis.py --model llama3.2:3b --sentiment-column llama_sentiment --model-output-name llama --variant original --dataset m1 --limit 5
```

Once you decide to install Ollama and download models, pull them with:

```bash
ollama pull mistral:7b-instruct
ollama pull llama3.2:3b
```

The script writes CSVs under `Dataset/Sentiment-LLM/` and defaults to five rows per split. Set `--limit 0` only when ready to process all rows; CPU inference over the complete datasets may take a long time. The machine needs network access only when you choose to pull the models. Audio/video sentiment still requires the corresponding media files and specialist model predictions.

## Audio Emotion and Sentiment

`audio_sentiment_analysis.py` extracts audio from MIntRec-1 video clips and classifies vocal emotion using the audio-specific `superb/hubert-base-superb-er` model. It writes `audio_emotion`, `audio_emotion_score`, and `audio_sentiment` columns. The sentiment is a coarse polarity mapping from the model's four emotion labels (`hap` to positive, `ang`/`sad` to negative, and `neu` to neutral); it is not a direct three-class sentiment model and does not use transcript text.

Download the MIntRec-1 raw clips and arrange them under `<video-root>/<season>/<episode>/<clip>.mp4` (for example, `MIntRec-1/video/S04/E11/450.mp4`). Install FFmpeg and make sure `ffmpeg` is available on `PATH`. The model weights are downloaded from Hugging Face on first run.

```bash
# CPU smoke test on five clips per split
python Phase-1/Textual-LLM/audio_sentiment_analysis.py --video-root MIntRec-1/video --limit 5

# Process the debiased MIntRec-1 clips on GPU 0
python Phase-1/Textual-LLM/audio_sentiment_analysis.py --video-root MIntRec-1/video --variant debiased --device 0
```

This script currently supports MIntRec-1, whose TSV rows provide season, episode, and clip identifiers matching the video paths. It requires the separately downloaded raw videos; the TSV files and precomputed audio features alone are not used as raw audio input.

## Conclusion

By following the steps above, you can train, test, and optionally share your models with the community on Huggingface Hub. Adjust the `class_names` list according to your dataset and specify the `model_name` if needed. Use the `test.py` script to evaluate your models and generate results in a CSV format.

For any issues or contributions, please feel free to open an issue or a pull request on the repository. Happy training!