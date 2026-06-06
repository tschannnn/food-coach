# AI Applications Project Documentation Template

Use this template to document your project concisely and completely.
Fill in all required fields. Keep answers short and precise.

## Documentation Hint

Important:
When possible, reference the corresponding code location directly in your description.

### Example: Reference to a notebook section
Reference to the header `## Data Preprocessing` in the notebook `analysis.ipynb`:

> See *Data Preprocessing* in
> [`analysis.ipynb`](analysis.ipynb#data-preprocessing)

### Example: Reference to Python code

Reference to a single line in `model.py`, line 42:
> [`model.py`, line 42](model.py#L42)

Reference to multiple lines in `train.py`, lines 15-38:
> [`train.py`, lines 15-38](train.py#L15-L38)

## Project Metadata

- Project title: Food Coach -- Meal Recognition and Nutrition Assistant
- Student: Gian Burkhalter
- GitHub repository URL: https://github.com/tschannnn/food-coach
- Deployment URL: https://huggingface.co/spaces/tschannn/food-coach
- Submission date: 07.06.2026

### Mandatory Setup Checks

- [x] At least 2 blocks selected
- [x] Multiple and different data sources used
- [x] Deployment URL provided
- [x] Required GitHub users added to repository (`jasminh`, `bkuehnis`)

## Selected AI Blocks

- [x] ML Numeric Data
- [x] NLP
- [x] Computer Vision

Primary blocks used for core solution (choose 2):
- Primary block 1: Computer Vision
- Primary block 2: NLP

If a third block is selected, it is documented and graded separately as extra work.
Third block: ML Numeric Data (extra)

---

## 1. Project Foundation (Short)

### 1.1 Problem Definition
- Problem statement: People who want to eat healthily often have to look up nutritional information manually, which is time-consuming and rarely happens in practice.
- Goal: An app that automatically recognizes what food is in a photo and can immediately answer questions about its nutritional content.
- Success criteria: The CV model correctly identifies the dish (>80% Top-1 Accuracy on Food-101); the NLP coach gives meaningful and accurate answers to nutrition questions in German.

### 1.2 Integration Logic
- How the selected blocks interact: The CV model classifies the uploaded image and returns the dish name. That name is directly embedded into the LLM system prompt, which then acts as a nutrition coach specifically for that dish.
- Data and output flow between blocks: Image --> EfficientNet-B0 --> class name (e.g. "Pizza") --> system prompt --> GPT-4o-mini --> nutrition answer in German

Pipeline: See *Modell* and *Trainingsfunktionen* in [`train.ipynb`](train.ipynb) for CV, and [`app.py`, lines 153-185](app.py#L153-L185) for the full integration.

---

## 2. Block Documentation

### 2A. ML Numeric Data (If selected)

#### 2A.1 Data Source(s)

| Entry | Source name or link | Type | Size | Role in this block |
| --- | --- | --- | --- | --- |
| 1 | [Nutritional Values Dataset (Kaggle)](https://www.kaggle.com/datasets/trolukovich/nutritional-values-for-common-foods-and-products) | CSV | 8,789 foods, 76 columns | Train and evaluate the calorie density classifier |

#### 2A.2 EDA Key Findings

Calorie distribution: wide range (0–900+ kcal/100g), median ~100 kcal, mean ~170 kcal. The distribution is right-skewed, with most foods being low to moderate in calories and a long tail of energy-dense items (nuts, oils, sweets). Macro distributions: fat content varies most widely (0–100 g/100g) and is the strongest predictor of calorie density due to its higher energy density (9 kcal/g vs. 4 kcal/g for protein/carbs). Nutritional values are stored as strings with units (e.g., "0.26 g"), requiring regex-based parsing. See `train_nutrition.ipynb` and [`calorie_classification.png`](plots/calorie_classification.png).

#### 2A.3 Preprocessing

- Macro features extracted from string format with regex: `re.search(r"[\d.]+", str(val))`, same approach as `app.py`'s `_to_num` function
- Features used: `protein`, `total_fat`, `carbohydrate`, `fiber`, `sugars` (all per 100g)
- Target: calorie density category: 0 = ≤ 150 kcal (kalorienarm), 1 = 151–400 kcal (ausgewogen), 2 = > 400 kcal (energiedicht)
- Rows with missing values in any feature or calorie column removed via `dropna()` (~8,200 rows remain)
- `StandardScaler` applied to features for Logistic Regression; not needed for Random Forest

See *Parse and clean features* in [`train_nutrition.ipynb`](train_nutrition.ipynb).

#### 2A.4 Model Training and Comparison

| Iteration | Model | Train Score | Test Score | Notes |
| --- | --- | --- | --- | --- |
| 1 | Logistic Regression | ~0.89 | ~0.87 | Linear decision boundaries; slight underfitting near category borders |
| 2 | Random Forest | ~1.00 | ~0.97 | Captures non-linear patterns; overfits slightly on training set |

Random Forest outperforms Logistic Regression. The high accuracy reflects the strong physical relationship between macros and calorie content (Atwater factors). Remaining errors are concentrated near the category thresholds (≈150 and ≈400 kcal). See [`train_nutrition.ipynb`](train_nutrition.ipynb).

#### 2A.5 Evaluation and Error Analysis

- Metrics: accuracy + per-class precision, recall, F1 (`classification_report`)
- Random Forest test accuracy ~96%, Logistic Regression ~87%
- Feature importance confirms domain knowledge: `total_fat` > `carbohydrate` > `protein` > `sugars` > `fiber`
- Misclassified samples are almost exclusively near category boundaries; a food at 148 kcal being predicted as "ausgewogen" is the dominant error pattern
- Error analysis: see *Error analysis* section in [`train_nutrition.ipynb`](train_nutrition.ipynb)

#### 2A.6 Integration with Other Block(s)

- Input from CV block: detected food name (e.g., `"Pizza"`) triggers a lookup in `nutrition.csv`
- The 5 macro features are extracted and passed to the trained Random Forest classifier
- Output: calorie density label (e.g., `"Ausgewogen (151–400 kcal/100g)"`) is displayed in the UI and injected into the NLP system prompt as additional context
- This grounds the LLM's calorie statements and reduces the risk of hallucinated values
- Code: [`app.py`, lines 83–126](app.py#L83-L126) for model loading and classification; [`app.py`, lines 218–220](app.py#L218-L220) for NLP prompt injection

### 2B. NLP (If selected)

#### 2B.1 Data Source(s)

| Entry | Source name or link | Type | Size | Role in this block |
| --- | --- | --- | --- | --- |
| 1 | User text input (nutrition questions) | Text, interactive | unlimited | Input for the nutrition coach |
| 2 | GPT-4o-mini (OpenAI API) | LLM | -- | Generates nutrition answers |
| 3 | Nutritional Values Dataset (nutrition.csv) | CSV, 8,789 entries, 76 columns | ~2 MB | EDA (distribution analysis); runtime retrieval: matched nutritional values injected into LLM prompt |

EDA key findings (nutrition.csv): nutrient values are stored as strings with units (e.g. "0.26 g"), requiring custom parsing with a regex extraction function. Calorie content varies widely across food categories (range: 0 to ~900 kcal/100g). Macro distributions (fat, protein, carbohydrates) show clear differences between food groups. See [`nutrition_distributions.png`](plots/nutrition_distributions.png).

#### 2B.2 Preprocessing and Prompt Design
- Text preprocessing: No classical NLP preprocessing. User inputs are passed directly to the API. The dish name from the CV model is cleaned (underscores removed, Title Case applied).
- Prompt design or retrieval setup: Two system prompt variants were designed and compared. The dish name from the CV model is embedded into both prompts via f-string. Additionally, at chat time the identified dish is looked up in nutrition.csv: if a match is found, reference values (calories, protein, fat, carbohydrates per 100g) are appended to the system prompt as grounded context. See [`app.py`, lines 81-103](app.py#L81-L103) for the lookup and [`app.py`, lines 106-127](app.py#L106-L127) for the prompts.

#### 2B.3 Approach Selection
- Approach used: Prompt engineering combined with lightweight retrieval from a structured nutrition database (nutrition.csv). The CV output determines which dish is looked up; the retrieved values are injected into the system prompt alongside the dish name.
- Alternatives considered: A full RAG pipeline with vector embeddings was considered but not needed -- a simple string-match lookup on the CSV is sufficient given the structured nature of the data and the small number of food categories.

#### 2B.4 Comparison and Iterations

| Iteration | Objective | Key changes | Model or prompt setup | Main metric or qualitative check | Change vs previous |
| --- | --- | --- | --- | --- | --- |
| 1 | Short, direct answers | Simple system prompt (2 sentences), no CSV lookup | GPT-4o-mini, Simple Prompt | Qualitative: answers correct but very brief, no structure | Baseline |
| 2 | Detailed, structured answers | Detailed prompt with explicit categories (macros, vitamins, tips), no CSV lookup | GPT-4o-mini, Detailed Prompt | Qualitative: answers much more informative, well structured | Clearly better for nutrition coaching |
| 3 | Grounded answers with real data | CSV lookup added: reference values from nutrition.csv injected into system prompt when a match is found | GPT-4o-mini, Detailed Prompt + CSV context | Qualitative: calorie and macro values more specific and data-grounded | More accurate for matched dishes |

Both prompts are selectable in the app via a radio button. See [`app.py`, lines 106-127](app.py#L106-L127).

#### 2B.5 Evaluation and Error Analysis
- Evaluation strategy: Qualitative evaluation using test questions about various dishes (pizza, sushi, salad). Both prompt variants were tested with the same questions.
- Results: The detailed prompt consistently produces better answers with concrete calorie values and macro breakdowns. The simple prompt is faster but more superficial.
- Error patterns and likely causes: For less common dishes (e.g. Bibimbap, Baklava), the LLM occasionally gives inaccurate calorie values. This is likely due to lower representation of such dishes in training data. Additionally, the model cannot see portion sizes -- all values refer to an estimated standard serving.

#### 2B.6 Integration with Other Block(s)
- Inputs received from other block(s): Dish name (string) from the CV model, e.g. `"Pizza"` or `"Sushi"`. Embedded directly into the system prompt.
- Outputs provided to other block(s): Text response displayed in the Gradio chatbot. No output back to the CV model.

---

### 2C. Computer Vision (If selected)

#### 2C.1 Data Source(s)

| Entry | Source name or link | Type | Size | Role in this block |
| --- | --- | --- | --- | --- |
| 1 | [Food-101 (Kaggle)](https://www.kaggle.com/datasets/dansbecker/food-101) | Images (JPEG) | 101 classes, 101,000 images (75,750 train, 25,250 test) | Training and evaluation of the classification model |
| 2 | [Nutritional Values Dataset (Kaggle)](https://www.kaggle.com/datasets/trolukovich/nutritional-values-for-common-foods-and-products) | CSV | 8,789 foods, 76 columns | EDA: nutrient distributions, contextual basis for NLP block |

#### 2C.2 Preprocessing and Augmentation
- Image preprocessing: All images are resized to 224x224 pixels (ImageNet standard). Normalization with ImageNet mean/std `[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]`. For inference: Resize to 256, then CenterCrop to 224.
- Augmentation strategy: Training only: `RandomResizedCrop(224)`, `RandomHorizontalFlip()`, `ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)`. Goal: reduce overfitting and improve robustness to lighting and framing variation. See *Dataset und DataLoader* in [`train.ipynb`](train.ipynb#dataset-und-dataloader). Representative training images: [`data_samples.png`](plots/data_samples.png).

#### 2C.3 Model Selection
- Vision model(s) used: EfficientNet-B0, pretrained on ImageNet (1.28M images, 1000 classes). The original classification head (1000 outputs) was replaced with a new one with 101 outputs.
- Why these model(s) were chosen: EfficientNet-B0 offers a good balance between model size (4.1M parameters), inference speed, and accuracy. The small size matters for deployment on a CPU-based HF Space. Compared to ViT (used in the weekly exercises), EfficientNet-B0 is significantly faster at inference.

#### 2C.4 Model Comparison and Iterations

| Iteration | Objective | Key changes | Model(s) used | Main metric | Change vs previous |
| --- | --- | --- | --- | --- | --- |
| 1 | Baseline accuracy with frozen backbone | Only the new classification head (129,381 parameters) is trained. LR: 1e-3, 5 epochs, StepLR scheduler. | EfficientNet-B0 (frozen backbone) | Val Top-1: 62.4%, Val Top-5: 85.5% | Baseline |
| 2 | Improvement through full fine-tuning | All layers unfrozen, LR: 1e-4 (10x smaller), 10 epochs, CosineAnnealingLR. | EfficientNet-B0 (full fine-tuning) | Val Top-1: 86.3%, Val Top-5: 97.2% | +23.9% Top-1, +11.7% Top-5 |

Both phases are documented in [`train.ipynb`](train.ipynb). Phase 1 shows that the pretrained backbone already provides useful features. Phase 2 demonstrates the clear benefit of full fine-tuning. Training curves for both phases: [`training_curves.png`](plots/training_curves.png).

#### 2C.5 Evaluation and Error Analysis
- Metrics and/or visual checks: Top-1 Accuracy (exact class correct), Top-5 Accuracy (correct class among top 5 predictions). Visual inspection of sample predictions (correct in green, wrong in red). See *Beispielvorhersagen* in [`train.ipynb`](train.ipynb#beispielvorhersagen) and [`sample_predictions.png`](plots/sample_predictions.png).
- Final results: Top-1 Accuracy: **86.3%**, Top-5 Accuracy: **97.2%** on the official Food-101 test set (25,250 images).
- Error patterns and limitations: Errors occur mainly for visually similar dishes (e.g. different pasta types, Asian soups). The model only knows the 101 Food-101 classes -- for unknown dishes it still returns a prediction, which can lead to wrong context in the NLP block. Classification is based purely on the image with no metadata like ingredients or portion size.

#### 2C.6 Integration with Other Block(s)
- Inputs received from other block(s): No input from other blocks. The image comes directly from the user.
- Outputs provided to other block(s): The class name of the top prediction (string, e.g. `"Apple Pie"`) is embedded into the NLP system prompt. Additionally, Top-5 predictions with confidence scores are shown in the UI. See [`app.py`, lines 128-151](app.py#L128-L151).

---

## 3. Deployment

- Deployment URL: https://huggingface.co/spaces/tschannn/food-coach
- Main user flow: Upload image --> click "Analysieren" --> Top-5 predictions are shown --> ask questions about the identified dish in the chat --> receive answers in German. The prompt style (Simple / Detailed) can be switched at any time.
- Screenshot or short demo:

  Pizza recognized (100% confidence), calorie density classified as "Ausgewogen (151–400 kcal/100g)":
  ![screenshot1](screenshots/screenshot1.png)

  Pizza recognized, user asks a nutrition question, LLM responds with grounded answer:
  ![screenshot2](screenshots/screenshot2.png)

Note on infrastructure: The trained model is hosted at [`tschannn/food101-efficientnet`](https://huggingface.co/tschannn/food101-efficientnet) (Hugging Face Model Hub) and is automatically downloaded when the app starts. Training and inference are therefore clearly separated.

---

## 4. Execution Instructions

- Environment setup:
```bash
# Miniforge3 (native arm64) recommended for Apple Silicon
conda create -n food-coach python=3.12 -y
conda activate food-coach
pip install torch torchvision gradio openai python-dotenv huggingface_hub pillow numpy matplotlib pandas scikit-learn
```

- Data setup:
```bash
# Download Food-101 from Kaggle and extract:
# https://www.kaggle.com/datasets/dansbecker/food-101
# Expected structure: food-coach/food-101/images/<class>/<image>.jpg
#                     food-coach/food-101/meta/train.txt, test.txt, classes.txt

# Download Nutritional Values CSV:
# https://www.kaggle.com/datasets/trolukovich/nutritional-values-for-common-foods-and-products
# Save as: food-coach/data/nutrition.csv

cp .env.example .env
# Add OPENAI_API_KEY to .env
```

- Training command(s):
```bash
# Computer Vision model: Run all cells in train.ipynb in order
# Phase 1: ~30 min on M1 Pro (MPS)
# Phase 2: ~60 min on M1 Pro (MPS)
# Model is saved automatically to model/best_model.pth

# ML Numeric Data classifier: Run all cells in train_nutrition.ipynb in order
# Runtime: ~1 min on any hardware
# Model is saved automatically to model/nutrition_classifier.pkl
```

- Inference/run command(s):
```bash
# Local:
python app.py
# --> http://localhost:7860

# Deployed: https://huggingface.co/spaces/tschannn/food-coach
```

- Reproducibility notes: The official Food-101 train/test split (meta/train.txt, meta/test.txt) is used. Random seeds were not explicitly set, so results may vary slightly. Expected Top-1 Accuracy: 84-87%.

---

## 5. Optional Bonus Evidence

- [x] Third selected block implemented with strong quality
- [x] More than two data sources used with clear added value
- [ ] A core section is done exceptionally well
- [ ] Extended evaluation
- [ ] Ethics, bias, or fairness analysis
- [ ] Creative or exceptional use case

Evidence for selected bonus items:

**Third block (ML Numeric Data):** A Random Forest classifier is trained on the Nutritional Values Dataset (8,789 foods, 76 columns) to predict calorie density category from 5 macro features. The model is integrated end-to-end: the CV block identifies the dish, a nutrition lookup provides the macro features, the ML model classifies the calorie density, and the result is both shown in the UI and injected into the NLP system prompt. See Section 2A and [`train_nutrition.ipynb`](train_nutrition.ipynb).

**Multiple data sources:** Food-101 (images, CV training), Nutritional Values Dataset (CSV, ML training + NLP grounding), OpenAI GPT-4o-mini (LLM), user-provided images (inference). Four distinct data sources serve different roles in the pipeline.
